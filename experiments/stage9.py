"""Stage 9: a key taken where the model must say what a name refers to (a look).

    python -m experiments.stage9 scan [MODEL]   states for the validation titles and their other titles: every prompt, every other layer
    python -m experiments.stage9 says [MODEL]   what the model writes when asked for the article
    python -m experiments.stage9 embedder       a small model built to match texts by meaning, for scale
    python -m experiments.stage9 look NAME [MODEL]   the lookup tables, inside each model
    python -m experiments.stage9 show NAME
    python -m experiments.stage9 layers NAME    keep each model's best layer for each key, from a look
    python -m experiments.stage9 fit            the 30,000 fit titles at those layers, and a shared space for each key
    python -m experiments.stage9 across NAME    lookup across models through the shared spaces
    python -m experiments.stage9 show-across NAME

Stage 8 found that a key taken from a bare name records the name's wording:
another name in different letters finds its article 1% of the time among a
million. But nothing there asked the model what the name refers to. Here the
name is put inside a short prompt that does ask, and the state is taken at the
prompt's LAST token, where the model is about to answer, at every other layer.

Everything is inside ONE model: the other title and the article's title are
read by the same model and compared with no rotation. If a state cannot be
found by meaning inside one model, it cannot be found across models.

The lists are stage 8's: the 100,000 validation titles as the index and the
20,000 other titles that lead to them as the queries. Beside the model's
states, for scale:

  letters alone      each name as a bag of three-letter runs (stage 8)
  the model's words  the model is asked for the article and what it WRITES is looked up by letters
  an embedder        a small model trained to put texts with the same meaning together
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

from experiments import stage0 as s0
from experiments import stage6 as s6
from experiments import stage8 as s8
from platos_key import experiment as ex
from platos_key import hub as hub_mod
from platos_key import maps

OUT = ex.ROOT / "docs" / "data" / "stage9"
WORK = ex.DATA / "stage9"
PROMPTS = json.loads(ex.TEMPLATES.with_name("meaning_prompts.json").read_text())
ASKS = "article"                    # the prompt whose answer the model is also made to write
EMBEDDER = "BAAI/bge-base-en-v1.5"
STRIDE = 2
TOKENS = 16_384                     # tokens in one batch
NEW_TOKENS = 12
SEED = 9
LISTS = ("val", "alias")
GROUPS = s8.GROUPS
LAYERS = ex.TEMPLATES.with_name("meaning_layers.json")
ACROSS = (("article", "last"), ("aka", "last"), ("word", "last"), ("bare", "mean"))   # the keys carried between models
K = s6.K


def prompts_for(model: str) -> list[str]:
    """Every prompt in the first model. `is` did nothing there (D31) and is
    left out of the others."""
    return [p for p in PROMPTS if model == ex.MODELS[0] or p != "is"]


def keys_of() -> list[tuple[str, str]]:
    """(prompt, kind): the last token's state for every prompt, and for the
    bare name the mean over its tokens as well (stage 7's key)."""
    return [(p, "last") for p in PROMPTS] + [("bare", "mean")]


def depths(n_layers: int) -> list[int]:
    return list(range(STRIDE, n_layers + 1, STRIDE))


def texts_of(lst: str) -> list[str]:
    return s6.names_of("val") if lst == "val" else [r["alias"] for r in s8.aliases("val")]


def scan_path(model: str, prompt: str, kind: str, lst: str):
    return WORK / "scan" / f"{ex.SHORT[model]}-{prompt}-{kind}-{lst}.npy"


# ---- the states ----------------------------------------------------------------------

@torch.no_grad()
def states(lm, rows: list[list[int]], layers: list[int], out_last: np.ndarray, out_mean: np.ndarray | None) -> None:
    """The state at each row's last token at every layer asked for, written
    into ``out_last`` (n, layers, width). With ``out_mean``, the mean over the
    row's tokens too, the lead token left out."""
    order = np.argsort([len(r) for r in rows], kind="stable")
    lo = 0
    while lo < len(rows):
        longest = len(rows[order[min(lo + 1023, len(rows) - 1)]])
        size = max(16, min(1024, TOKENS // longest))
        idx = order[lo: lo + size]
        lo += size
        ids, mask, shift = lm.batch([rows[i] for i in idx])
        hs = lm.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        out_last[idx] = torch.stack([hs[l][:, -1] for l in layers], dim=1).float().cpu().numpy().astype(np.float16)
        if out_mean is not None:
            inside = mask.clone()
            inside[torch.arange(len(idx), device=lm.device), torch.from_numpy(shift).to(lm.device)] = 0
            weight = inside[..., None].float()
            count = weight.sum(1).clamp_min(1.0)
            out_mean[idx] = torch.stack([(hs[l].float() * weight).sum(1) / count for l in layers],
                                        dim=1).cpu().numpy().astype(np.float16)
        del hs
        lm._done()


def cmd_scan(models: list[str]):
    (WORK / "scan").mkdir(parents=True, exist_ok=True)
    for m in models:
        todo = [(p, lst) for p in prompts_for(m) for lst in LISTS if not scan_path(m, p, "last", lst).exists()]
        if not todo:
            continue
        lm = s0.load(m)
        layers = depths(lm.n_layers)
        for p, lst in todo:
            rows = s6.token_rows(lm, [PROMPTS[p].replace("{name}", t) for t in texts_of(lst)])
            shape = (len(rows), len(layers), lm.width)
            tmp = {k: scan_path(m, p, k, lst).with_suffix(".tmp.npy") for k in (("last", "mean") if p == "bare" else ("last",))}
            out = {k: np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape) for k, path in tmp.items()}
            states(lm, rows, layers, out["last"], out.get("mean"))
            for k, path in tmp.items():
                out[k].flush()
                del out[k]
                path.rename(scan_path(m, p, k, lst))
            s0.log(ex.SHORT[m], p, lst, len(rows), "read;", int(np.mean([len(r) for r in rows])), "tokens each;",
                   int(ex.temperature()), "C")
        lm.close()


# ---- what the model writes ------------------------------------------------------------

def says_path(model: str):
    return WORK / "says" / f"{ex.SHORT[model]}.json"


@torch.no_grad()
def written(lm, ids: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """The next NEW_TOKENS tokens, greedy. As ``Lm.plain``, but the next token
    is worked out for the last position only (the first model was run with
    ``Lm.plain``, which gives the same tokens and takes far more memory)."""
    out = np.zeros((ids.shape[0], NEW_TOKENS), dtype=np.int64)
    for step in range(NEW_TOKENS):
        h = lm.model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1]
        nxt = lm.model.lm_head(h).argmax(-1)
        out[:, step] = nxt.cpu().numpy()
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        mask = torch.cat([mask, torch.ones_like(nxt[:, None])], dim=1)
    lm._done()
    return out


def cmd_says(models: list[str]):
    """Each other title put in the prompt that asks for the article, and the
    model left to write. What it writes up to the closing quote is kept. The
    first 2,000 article titles are asked too: a model that cannot give a title
    back when handed it has not understood the prompt."""
    (WORK / "says").mkdir(parents=True, exist_ok=True)
    for m in models:
        if says_path(m).exists():
            continue
        lm = s0.load(m)
        got = {}
        for lst, texts in (("alias", texts_of("alias")), ("val", texts_of("val")[:2000])):
            rows = s6.token_rows(lm, [PROMPTS[ASKS].replace("{name}", t) for t in texts])
            order = np.argsort([len(r) for r in rows], kind="stable")
            said = [""] * len(rows)
            for lo in range(0, len(rows), 256):
                idx = order[lo: lo + 256]
                ids, mask, _ = lm.batch([rows[i] for i in idx])
                for i, text in zip(idx, lm.text(written(lm, ids, mask))):
                    said[i] = text.split('"')[0].split("\n")[0].strip()
            got[lst] = said
            s0.log(ex.SHORT[m], lst, len(said), "answers written")
        says_path(m).write_text(json.dumps(got, ensure_ascii=False) + "\n")
        lm.close()


# ---- the embedder -----------------------------------------------------------------------

def embedder_path(lst: str):
    return WORK / "embedder" / f"{lst}.npy"


@torch.no_grad()
def cmd_embedder():
    """A model trained to put texts of the same meaning together (110 million
    parameters, a fourteenth of the smallest model here): its vector for each
    name, as its makers say to take it (the first token's state, length 1)."""
    from transformers import AutoModel, AutoTokenizer
    (WORK / "embedder").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(EMBEDDER)
    model = AutoModel.from_pretrained(EMBEDDER).to("cuda").eval()
    for lst in LISTS:
        if embedder_path(lst).exists():
            continue
        texts = texts_of(lst)
        out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
        order = np.argsort([len(t) for t in texts], kind="stable")
        for lo in range(0, len(texts), 512):
            idx = order[lo: lo + 512]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
            vec = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=1)
            out[idx] = vec.cpu().numpy().astype(np.float16)
            ex.pace()
        np.save(embedder_path(lst), out)
        s0.log("embedder", lst, len(texts), "names read")


# ---- lookup -------------------------------------------------------------------------------

def centred(index: torch.Tensor, query: torch.Tensor, scaled: bool):
    """Both sets with the index's mean taken off and rows of length 1. With
    ``scaled`` every direction is first divided by its spread over the index."""
    mu = index.mean(0)
    a, b = index - mu, query - mu
    if scaled:
        sd = a.std(0).clamp_min(1e-6)
        a, b = a / sd, b / sd
    return s6.unit(a), s6.unit(b)


def score(query, index, own, group, shuffled) -> dict:
    rank, nearest = s6.ranks_by_size(query, index, own, [index.shape[0]])
    control, _ = s6.ranks_by_size(query[:2000], index, shuffled[:2000], [index.shape[0]])
    return {"groups": s8.by_group(rank[0], group), "control": float((control[0] == 0).mean()), "nearest": nearest}


def evaluate(name: str, models: list[str]):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    rows = s8.aliases("val")
    titles = texts_of("val")
    group = np.array([r["group"] for r in rows])
    own = torch.tensor([r["row"] for r in rows], device="cuda")
    shuffled = own[torch.randperm(len(own), generator=torch.Generator().manual_seed(SEED)).cuda()]

    def kept(path, make):
        if not path.exists():
            path.write_text(json.dumps(make()) + "\n")
        return json.loads(path.read_text())

    def examples(nearest: np.ndarray, g: str = "other_name", n: int = 40) -> list:
        pick = np.random.default_rng(SEED).permutation(np.flatnonzero(group == g))[:n]
        return [[rows[i]["alias"], rows[i]["title"], titles[int(nearest[i])]] for i in pick]

    def letters():
        got = score(s8.letter_bags([r["alias"] for r in rows]), s8.letter_bags(titles), own, group, shuffled)
        return {"groups": got["groups"], "control": got["control"]}

    def embedder():
        index = s6.unit(torch.from_numpy(np.load(embedder_path("val"))).cuda())
        query = s6.unit(torch.from_numpy(np.load(embedder_path("alias"))).cuda())
        got = score(query, index, own, group, shuffled)
        return {"groups": got["groups"], "control": got["control"], "examples": examples(got["nearest"])}

    def says(m):
        said = json.loads(says_path(m).read_text())
        exact = np.array([s8.plain(s) == s8.plain(r["title"]) for s, r in zip(said["alias"], rows)])
        back = float(np.mean([s8.plain(s) == s8.plain(t) for s, t in zip(said["val"], titles)]))
        got = score(s8.letter_bags(said["alias"]), s8.letter_bags(titles), own, group, shuffled)
        pick = np.random.default_rng(SEED).permutation(np.flatnonzero(group == "other_name"))[:40]
        return {"writes_the_title": {**{g: float(exact[group == g].mean()) for g in GROUPS}, "all": float(exact.mean())},
                "a_title_given_back": back, "looked_up_by_letters": got["groups"], "control": got["control"],
                "examples": [[rows[i]["alias"], rows[i]["title"], said["alias"][i]] for i in pick]}

    def states_of(m, prompt, kind):
        index = np.load(scan_path(m, prompt, kind, "val"), mmap_mode="r")
        query = np.load(scan_path(m, prompt, kind, "alias"), mmap_mode="r")
        out = {}
        best = (-1.0, None)
        for j, layer in enumerate(depths(index.shape[1] * STRIDE)):
            a = torch.from_numpy(np.ascontiguousarray(index[:, j])).cuda().float()
            b = torch.from_numpy(np.ascontiguousarray(query[:, j])).cuda().float()
            out[str(layer)] = {}
            # the scaled measure changed nothing in the first model (D31) and is not repeated in the others
            for way in ("plain", "scaled") if m == ex.MODELS[0] else ("plain",):
                got = score(*centred(a, b, way == "scaled")[::-1], own, group, shuffled)
                out[str(layer)][way] = {"groups": got["groups"], "control": got["control"]}
                if way == "plain" and got["groups"]["other_name"][0] > best[0]:
                    best = (got["groups"]["other_name"][0], {"layer": layer, "examples": examples(got["nearest"])})
            del a, b
            torch.cuda.empty_cache()
            ex.pace()
        return {"layers": out, "best_for_another_name": best[1]}

    result = {"letters_alone": kept(part_dir / "letters.json", letters)}
    s0.log("letters alone : done")
    if embedder_path("alias").exists():
        result["embedder"] = kept(part_dir / "embedder.json", embedder)
        s0.log("embedder : done")
    result["models"] = {}
    for m in models:
        block = {"keys": {}}
        if says_path(m).exists():
            block["says"] = kept(part_dir / f"{ex.SHORT[m]}-says.json", lambda: says(m))
        for prompt, kind in keys_of():
            if not scan_path(m, prompt, kind, "alias").exists():
                continue
            block["keys"][f"{prompt}|{kind}"] = kept(part_dir / f"{ex.SHORT[m]}-{prompt}-{kind}.json",
                                                     lambda: states_of(m, prompt, kind))
            s0.log(ex.SHORT[m], prompt, kind, ": done")
        result["models"][m] = block
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": "stage 9, a look: other titles of the 100,000 validation titles, each model's own states, no rotation",
         "registered": False, "names_in_index": len(titles), "other_titles": len(rows),
         "groups": {g: int((group == g).sum()) for g in GROUPS}, "prompts": PROMPTS, "embedder": EMBEDDER,
         **result, "manifest": ex.manifest()}, indent=1, ensure_ascii=False) + "\n")
    s0.log("written:", out / "result.json")


def cmd_show(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    cols = GROUPS + ("all",)
    line = lambda label, g: print(f"  {label:44s}" + "".join(f"{g[c][0]:>11.3f} ({g[c][1]:.3f})" for c in cols))
    print(f"{res['other_titles']} other titles among {res['names_in_index']} article titles; groups {res['groups']}")
    print("first hit right (right within ten)\n" + f"  {'':44s}" + "".join(f"{c:>19s}" for c in cols))
    line("letters alone", res["letters_alone"]["groups"])
    if "embedder" in res:
        line("embedder", res["embedder"]["groups"])
    for m, block in res["models"].items():
        print(f"\n{m}")
        if "says" in block:
            s = block["says"]
            print(f"  writes the article's title when asked:      " + "".join(f"{s['writes_the_title'][c]:>19.3f}" for c in cols)
                  + f"   (gives a title back when handed it: {s['a_title_given_back']:.3f})")
            line("what it writes, looked up by letters", s["looked_up_by_letters"])
        for key, got in block["keys"].items():
            layers = got["layers"]
            at = str(got["best_for_another_name"]["layer"])
            line(f"{key}, layer {at} (best for another name)", layers[at]["plain"]["groups"])
        print("\n  another name, first hit right, by layer (plain / every direction scaled)")
        some = next(iter(block["keys"].values()))["layers"]
        print(f"  {'':16s}" + "".join(f"{l:>7s}" for l in some))
        for key, got in block["keys"].items():
            for way in next(iter(got["layers"].values())):
                print(f"  {key + ' ' + way:22s}"[:24].ljust(24) + "".join(
                    f"{got['layers'][l][way]['groups']['other_name'][0]:7.3f}" for l in got["layers"]))
        worst = max(v[way]["control"] for got in block["keys"].values() for v in got["layers"].values() for way in v)
        print(f"  control (each other title scored against a random article), the highest anywhere: {worst:.4f}")


# ---- across models ------------------------------------------------------------------------

def chosen_layers() -> dict:
    return json.loads(LAYERS.read_text())


def cmd_layers(name: str):
    """Each model's layer for each key carried between models: the one best
    for another name inside that model, in the look ``name``."""
    res = json.loads((OUT / name / "result.json").read_text())
    out = {f"{p}|{k}": {m: block["keys"][f"{p}|{k}"]["best_for_another_name"]["layer"] for m, block in res["models"].items()}
           for p, k in ACROSS}
    LAYERS.write_text(json.dumps(out, indent=1) + "\n")
    for key, at in out.items():
        print(key, {ex.SHORT[m]: l for m, l in at.items()})


def fit_path(model: str, prompt: str, kind: str):
    return WORK / "fit" / f"{ex.SHORT[model]}-{prompt}-{kind}.npy"


def hub_path(prompt: str, kind: str):
    return WORK / f"hub-{prompt}-{kind}.pt"


def cmd_fit():
    """The 30,000 fit titles through each prompt, the state at the chosen
    layer, then one shared space for each key. Titles only: no pair of names
    goes into the fit."""
    at = chosen_layers()
    fit = s6.names_of("fit")
    (WORK / "fit").mkdir(parents=True, exist_ok=True)
    for m in ex.MODELS:
        todo = [(p, k) for p, k in ACROSS if not fit_path(m, p, k).exists()]
        if not todo:
            continue
        lm = s0.load(m)
        for p, k in todo:
            rows = s6.token_rows(lm, [PROMPTS[p].replace("{name}", t) for t in fit])
            last = np.zeros((len(rows), 1, lm.width), dtype=np.float16)
            mean = np.zeros_like(last) if k == "mean" else None
            states(lm, rows, [at[f"{p}|{k}"][m]], last, mean)
            np.save(fit_path(m, p, k), (last if mean is None else mean)[:, 0])
            s0.log(ex.SHORT[m], p, k, "fit titles read at layer", at[f"{p}|{k}"][m])
        lm.close()
    report = {}
    for p, k in ACROSS:
        key = f"{p}|{k}"
        if not hub_path(p, k).exists():
            bases = {}
            for m in ex.MODELS:
                bases[(m, key)] = maps.basis(ex.to_device(np.load(fit_path(m, p, k)).astype(np.float32)))
                ex.pace()
            hub = hub_mod.fit_hub(bases, K, after_step=ex.pace)
            hub_mod.save(hub, hub_path(p, k))
            del bases, hub
            torch.cuda.empty_cache()
        hub = hub_mod.load(hub_path(p, k), device="cpu")
        report[key] = {"rounds": hub.iterations, "last_move": hub.change}
        s0.log("shared space for", key, report[key])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fit.json").write_text(json.dumps({"layers": at, "k": K, "fitting_names": len(fit), "spaces": report,
                                              "manifest": ex.manifest()}, indent=1) + "\n")


def evaluate_across(name: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    import itertools
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    at = chosen_layers()
    rows = s8.aliases("val")
    group = np.array([r["group"] for r in rows])
    own = torch.tensor([r["row"] for r in rows], device="cuda")
    shuffled = own[torch.randperm(len(own), generator=torch.Generator().manual_seed(SEED)).cuda()]
    results = {}
    for p, k in ACROSS:
        key = f"{p}|{k}"
        path = part_dir / f"{p}-{k}.json"
        if not path.exists():
            hub = hub_mod.load(hub_path(p, k))
            index, query = {}, {}
            for m in ex.MODELS:
                for lst, into in (("val", index), ("alias", query)):
                    arr = np.load(scan_path(m, p, k, lst), mmap_mode="r")
                    j = depths(arr.shape[1] * STRIDE).index(at[key][m])
                    z = torch.from_numpy(np.ascontiguousarray(arr[:, j])).cuda().float()
                    into[m] = s6.unit(hub.into((m, key), z))
                    del z
                ex.pace()
            got = {"across": {}, "within": {}, "pooled": {}}
            for a, b in itertools.permutations(ex.MODELS, 2):
                got["across"][f"{a}>{b}"] = s8.by_group(s8.rank_of(query[a], index[b], own), group)
                ex.pace()
            for a in ex.MODELS:
                got["within"][a] = s8.by_group(s8.rank_of(query[a], index[a], own), group)
                pooled = s6.unit(torch.stack([index[m] for m in ex.MODELS if m != a]).mean(0))
                got["pooled"][a] = s8.by_group(s8.rank_of(query[a], pooled, own), group)
                del pooled
            # every model's reading of a name, joined: the other title read by all five against the titles read by all five
            every = s8.by_group(s8.rank_of(s6.unit(torch.stack(list(query.values())).mean(0)),
                                           s6.unit(torch.stack(list(index.values())).mean(0)), own), group)
            got["all_five_joined"] = every
            got["control"] = s8.by_group(s8.rank_of(query[ex.MODELS[0]], index[ex.MODELS[1]], shuffled), group)
            del index, query, hub
            torch.cuda.empty_cache()
            path.write_text(json.dumps(got) + "\n")
        results[key] = json.loads(path.read_text())
        s0.log(key, ": done")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": "stage 9, a look: other titles of the 100,000 validation titles looked up ACROSS models through a shared space",
         "registered": False, "names_in_index": len(s6.names_of("val")), "other_titles": len(rows),
         "groups": {g: int((group == g).sum()) for g in GROUPS}, "layers": at, "k": K, "keys": results,
         "manifest": ex.manifest()}, indent=1) + "\n")
    s0.log("written:", out / "result.json")


def cmd_show_across(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    cols = GROUPS + ("all",)
    med = lambda blocks, c, i: float(np.median([b[c][i] for b in blocks]))
    print(f"{res['other_titles']} other titles among {res['names_in_index']} article titles, through a shared space of {res['k']}")
    print("first hit right (right within ten); medians over models or pairs of models\n" + f"  {'':40s}" + "".join(f"{c:>19s}" for c in cols))
    for key, got in res["keys"].items():
        print(f"{key}   layers {[res['layers'][key][m] for m in ex.MODELS]}")
        for way, label in (("within", "within one model"), ("across", "across models"), ("pooled", "index pooled over the other four")):
            blocks = list(got[way].values())
            print(f"  {label:40s}" + "".join(f"{med(blocks, c, 0):>11.3f} ({med(blocks, c, 1):.3f})" for c in cols))
        print(f"  {'all five joined, both sides':40s}" + "".join(f"{got['all_five_joined'][c][0]:>11.3f} ({got['all_five_joined'][c][1]:.3f})" for c in cols))
        lo = min(b["other_name"][0] for b in got["across"].values())
        hi = max(b["other_name"][0] for b in got["across"].values())
        print(f"  another name across models: {lo:.3f} to {hi:.3f} over the 20 pairs;  control {got['control']['all'][0]:.4f}")
        print("  another name within each model: " + "  ".join(f"{ex.SHORT[m]} {b['other_name'][0]:.3f}" for m, b in got["within"].items()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    chosen = lambda args: ex.MODELS if args == ["all"] else [m for m in ex.MODELS if ex.SHORT[m] in args] or ex.MODELS[:1]
    if cmd == "scan":
        cmd_scan(chosen(sys.argv[2:]))
    elif cmd == "says":
        cmd_says(chosen(sys.argv[2:]))
    elif cmd == "embedder":
        cmd_embedder()
    elif cmd == "look":
        evaluate(sys.argv[2], chosen(sys.argv[3:]))
    elif cmd == "show":
        cmd_show(sys.argv[2])
    elif cmd == "layers":
        cmd_layers(sys.argv[2])
    elif cmd == "fit":
        cmd_fit()
    elif cmd == "across":
        evaluate_across(sys.argv[2])
    elif cmd == "show-across":
        cmd_show_across(sys.argv[2])
    else:
        sys.exit(__doc__)
