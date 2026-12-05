"""Stage 9: a key taken where the model must say what a name refers to (a look).

    python -m experiments.stage9 scan [MODEL]   states for the validation titles and their other titles: every prompt, every other layer
    python -m experiments.stage9 says [MODEL]   what the model writes when asked for the article
    python -m experiments.stage9 embedder       a small model built to match texts by meaning, for scale
    python -m experiments.stage9 look NAME      the lookup tables
    python -m experiments.stage9 show NAME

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
                for i, text in zip(idx, lm.text(lm.plain(ids, mask, new_tokens=NEW_TOKENS))):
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
            for way in ("plain", "scaled"):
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
            for way in ("plain", "scaled"):
                print(f"  {key + ' ' + way:22s}"[:24].ljust(24) + "".join(
                    f"{got['layers'][l][way]['groups']['other_name'][0]:7.3f}" for l in got["layers"]))
        worst = max(v[way]["control"] for got in block["keys"].values() for v in got["layers"].values() for way in v)
        print(f"  control (each other title scored against a random article), the highest anywhere: {worst:.4f}")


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
    else:
        sys.exit(__doc__)
