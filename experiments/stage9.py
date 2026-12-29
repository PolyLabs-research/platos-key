"""Stage 9: a key taken where the model must say what a name refers to.

The look, inside one model at a time:
    python -m experiments.stage9 scan [MODEL]   states for the validation titles and their other titles: every prompt, every other layer
    python -m experiments.stage9 says [MODEL]   what the model writes when asked for the article
    python -m experiments.stage9 embedder       a small model built to match texts by meaning, for scale
    python -m experiments.stage9 look NAME [MODEL]
    python -m experiments.stage9 show NAME
Across models:
    python -m experiments.stage9 layers NAME... keep each model's best layer for each key, from the looks named
    python -m experiments.stage9 fit            the 30,000 fit titles at those layers, a shared space for each key
    python -m experiments.stage9 look-across NAME   the validation names through the shared spaces
The reading:
    python -m experiments.stage9 fresh          other titles of the million test articles that stage 8 did not read
    python -m experiments.stage9 index          the million and the fresh other titles, in the shared spaces
    python -m experiments.stage9 read NAME      once
    python -m experiments.stage9 judge NAME     (also prints a look-across)

Stage 8 found that a key taken from a bare name records the name's wording:
another name in different letters finds its article 1% of the time among a
million. But nothing there asked the model what the name refers to. Here the
name is put inside a short prompt that does ask, and the state is taken at the
prompt's LAST token, where the model is about to answer.

The look is inside ONE model: the other title and the article's title are read
by the same model and compared with no rotation. Then each model's best layer
is kept, one shared space is fitted for each key on titles alone, and names
are looked up across models, as in stages 6 to 8.

Beside the model's states, for scale:

  letters alone      each name as a bag of three-letter runs (stage 8)
  the model's words  the model is asked for the article and what it WRITES is looked up by letters
  an embedder        a small model trained to put texts with the same meaning together
"""
from __future__ import annotations

import copy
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
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage9.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage9.json"
ACROSS = (("article", "last"), ("aka", "last"), ("bare", "mean"))   # the keys carried between models in the look
READ = (("article", "last"), ("bare", "mean"))                      # the keys read among the million (D33)
K = s6.K


def prompts_for(model: str) -> list[str]:
    """Every prompt in the first model. `is` did nothing there (D31) and is
    left out of the others; so is `word`, the weakest of the three that
    worked, to spare a hot machine that other work shares (D32)."""
    return [p for p in PROMPTS if model == ex.MODELS[0] or p not in ("is", "word")]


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

def shared_start(lm, prompt: str) -> list[int] | None:
    """The tokens every row of a long prompt begins with (all of it before the
    name's opening quote), or None for a short prompt."""
    head = PROMPTS[prompt].split("{name}")[0].rstrip('"').rstrip()
    tokens = s6.token_rows(lm, [head])[0] if head else []
    return tokens if len(tokens) >= 20 else None


class Reading:
    """While it lives, the model stops at the deepest layer asked for and its
    final normalisation is left off, so that the last state it returns is that
    layer's own state, as a full run would give it."""

    def __init__(self, lm, layers: list[int], whole: bool):
        # the last layer's state is the one AFTER the final normalisation, so a run that needs it is left whole
        self.inner, self.top, self.whole = lm.model.model, max(layers), whole or max(layers) >= lm.n_layers

    def __enter__(self):
        self.layers, self.norm = self.inner.layers, self.inner.norm
        if not self.whole:
            self.inner.layers, self.inner.norm = self.layers[: self.top], torch.nn.Identity()

    def __exit__(self, *exc):
        self.inner.layers, self.inner.norm = self.layers, self.norm


def padded_batches(rows, padded, max_batch=1024):
    """Stage 9's original batch boundaries for rows sorted by token length."""
    lo = 0
    while lo < len(padded):
        longest = len(rows[padded[min(lo + 1023, len(padded) - 1)]])
        size = min(max_batch, max(16, min(1024, TOKENS // longest)))
        yield np.array(padded[lo:lo + size])
        lo += size


@torch.no_grad()
def states(lm, rows: list[list[int]], layers: list[int], out_last=None, out_mean=None, start: list[int] | None = None,
           whole: bool = True, each=None, mean: bool = False, max_batch: int = 1024) -> None:
    """The state at each row's last token at every layer asked for, written
    into ``out_last`` (n, layers, width). With ``out_mean`` (or ``mean``), the
    mean over the row's tokens too, the lead token left out. With ``each``
    nothing is written: ``each(indices, last, mean or None)`` is called for
    every batch, the states as (b, layers, width).

    ``start``: tokens that begin most rows. They are run once and the rows that
    begin with them run only their own tokens after it, in batches of one
    length (so no padding). The states are the same to rounding (D32).
    ``whole=False`` leaves out the blocks above the deepest layer asked for."""
    if max_batch < 1:
        raise ValueError("max_batch must be positive")
    mean = mean or out_mean is not None

    def keep(idx, last, avg):
        if each is not None:
            each(idx, last, avg)
            return
        out_last[idx] = last.cpu().numpy().astype(np.float16)
        if avg is not None:
            out_mean[idx] = avg.cpu().numpy().astype(np.float16)

    n_start = len(start) if start else 0
    apart = [i for i, r in enumerate(rows) if n_start and len(r) > n_start and r[:n_start] == start]
    if apart and mean:
        raise ValueError("the mean over a row is not taken for rows with a shared start")
    padded = sorted(set(range(len(rows))) - set(apart), key=lambda i: len(rows[i]))
    with Reading(lm, layers, whole):
        for idx in padded_batches(rows, padded, max_batch):
            ids, mask, shift = lm.batch([rows[i] for i in idx])
            hs = lm.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            avg = None
            if mean:
                inside = mask.clone()
                inside[torch.arange(len(idx), device=lm.device), torch.from_numpy(shift).to(lm.device)] = 0
                weight = inside[..., None].float()
                count = weight.sum(1).clamp_min(1.0)
                avg = torch.stack([(hs[l].float() * weight).sum(1) / count for l in layers], dim=1)
            keep(idx, torch.stack([hs[l][:, -1] for l in layers], dim=1).float(), avg)
            del hs
            lm._done()
        if apart:
            base = lm.model.model(input_ids=torch.tensor([start], device=lm.device), use_cache=True).past_key_values
            by_length: dict[int, list[int]] = {}
            for i in apart:
                by_length.setdefault(len(rows[i]) - n_start, []).append(i)
            for length, members in sorted(by_length.items()):
                size = min(max_batch, max(16, min(512, 2 * TOKENS // (n_start + length))))
                for lo in range(0, len(members), size):
                    idx = np.array(members[lo: lo + size])
                    cache = copy.deepcopy(base)
                    cache.batch_repeat_interleave(len(idx))
                    ids = torch.tensor([rows[i][n_start:] for i in idx], device=lm.device)
                    hs = lm.model.model(input_ids=ids, past_key_values=cache, output_hidden_states=True).hidden_states
                    keep(idx, torch.stack([hs[l][:, -1] for l in layers], dim=1).float(), None)
                    del hs, cache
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
            states(lm, rows, layers, out["last"], out.get("mean"), start=shared_start(lm, p))
            for k, path in tmp.items():
                out[k].flush()
                del out[k]
                path.rename(scan_path(m, p, k, lst))
            s0.log(ex.SHORT[m], p, lst, len(rows), "read;", int(np.mean([len(r) for r in rows])), "tokens each;",
                   int(ex.temperature()), "C")
        lm.close()


# ---- what the model writes ------------------------------------------------------------

def says_path(model: str, which: str = "val"):
    return WORK / "says" / (f"{ex.SHORT[model]}.json" if which == "val" else f"{ex.SHORT[model]}-{which}.json")


@torch.no_grad()
def written(lm, ids: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """The next NEW_TOKENS tokens, greedy. As ``Lm.plain``, but the next token
    is worked out for the last position only (the look in the first model used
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


def write_answers(lm, model: str, which: str, lists: dict) -> None:
    """Each name put in the prompt that asks for the article, and the model
    left to write. What it writes up to the closing quote is kept."""
    (WORK / "says").mkdir(parents=True, exist_ok=True)
    got = {}
    for lst, texts in lists.items():
        rows = s6.token_rows(lm, [PROMPTS[ASKS].replace("{name}", t) for t in texts])
        order = np.argsort([len(r) for r in rows], kind="stable")
        said = [""] * len(rows)
        for lo in range(0, len(rows), 256):
            idx = order[lo: lo + 256]
            ids, mask, _ = lm.batch([rows[i] for i in idx])
            for i, text in zip(idx, lm.text(written(lm, ids, mask))):
                said[i] = text.split('"')[0].split("\n")[0].strip()
        got[lst] = said
        s0.log(ex.SHORT[model], which, lst, len(said), "answers written")
    says_path(model, which).write_text(json.dumps(got, ensure_ascii=False) + "\n")


def cmd_says(models: list[str]):
    """The other titles of the validation list, and its first 2,000 article
    titles: a model that cannot give a title back when handed it has not
    understood the prompt."""
    for m in models:
        if says_path(m).exists():
            continue
        lm = s0.load(m)
        write_answers(lm, m, "val", {"alias": texts_of("alias"), "val": texts_of("val")[:2000]})
        lm.close()


# ---- the embedder -----------------------------------------------------------------------

def embedder_path(lst: str):
    return WORK / "embedder" / f"{lst}.npy"


@torch.no_grad()
def embed(lists: dict) -> None:
    """A model trained to put texts of the same meaning together (110 million
    parameters, a fourteenth of the smallest model here): its vector for each
    name, as its makers say to take it (the first token's state, length 1)."""
    from transformers import AutoModel, AutoTokenizer
    todo = {lst: texts for lst, texts in lists.items() if not embedder_path(lst).exists()}
    if not todo:
        return
    (WORK / "embedder").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(EMBEDDER)
    model = AutoModel.from_pretrained(EMBEDDER).to("cuda").eval()
    for lst, texts in todo.items():
        part = embedder_path(lst).with_suffix(".part.npy")
        out = np.lib.format.open_memmap(str(part), mode="w+", dtype=np.float16, shape=(len(texts), model.config.hidden_size))
        order = np.argsort([len(t) for t in texts], kind="stable")
        for lo in range(0, len(texts), 512):
            idx = order[lo: lo + 512]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
            vec = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=1)
            out[idx] = vec.cpu().numpy().astype(np.float16)
            ex.pace()
        out.flush()
        del out
        part.rename(embedder_path(lst))
        s0.log("embedder", lst, len(texts), "names read")
    del model
    torch.cuda.empty_cache()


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


# ---- fresh other titles, for the reading ---------------------------------------------------

def fresh_path():
    return WORK / "aliases-fresh.jsonl"


def fresh() -> list[dict]:
    with open(fresh_path(), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def cmd_fresh():
    """Other titles that lead to the million test articles, drawn afresh:
    stage 8's rules, another seed, and none of the 20,000 that stage 8 read."""
    from libzim.reader import Archive
    archive = Archive(str(s6.SOURCES / "wikipedia.zim"))
    titles = s6.names_of("test")
    rows = {t: i for i, t in enumerate(titles)}
    lowered = {t.lower() for name in ("val", "test") for t in s6.names_of(name)}
    used = {r["alias"] for r in s8.aliases("test")}
    where: dict[int, int] = {}
    redirects = []
    for i in range(archive.entry_count):
        entry = archive.get_entry_by_id(i)
        if entry.path.startswith("_"):
            continue
        if entry.is_redirect:
            redirects.append(i)
            continue
        row = rows.get(entry.title.strip())
        if row is not None:
            where[i] = row
    found, already = [], 0
    for i in redirects:
        entry = archive.get_entry_by_id(i)
        alias = entry.title.strip()
        if (not 3 <= len(alias) <= 60 or alias == "null" or "(disambiguation)" in alias
                or alias.startswith(s6.OTHER_NAMESPACES) or "\n" in alias):
            continue
        target = entry.get_redirect_entry()
        for _ in range(3):
            if not target.is_redirect:
                break
            target = target.get_redirect_entry()
        row = where.get(target._index)
        if row is None:
            continue
        if alias.lower() in lowered and alias.lower() != target.title.strip().lower():
            continue
        if alias in used:
            already += 1
            continue
        found.append((alias, row))
    pick = np.random.default_rng(SEED).permutation(len(found))[:s8.N_ALIASES]
    WORK.mkdir(parents=True, exist_ok=True)
    groups = {g: 0 for g in GROUPS}
    with open(fresh_path(), "w", encoding="utf-8") as f:
        for j in pick:
            alias, row = found[j]
            g = s8.group_of(alias, titles[row])
            groups[g] += 1
            f.write(json.dumps({"alias": alias, "row": int(row), "title": titles[row], "group": g}, ensure_ascii=False) + "\n")
    record = {"source": "Kiwix wikipedia_en_all_maxi_2026-08.zim", "seed": SEED, "redirects": len(redirects),
              "test_articles_found": len(where), "other_titles_not_used_by_stage_8": len(found),
              "left_out_as_used_by_stage_8": already, "kept": int(len(pick)), "groups": groups,
              "sha256": s6.checksum(fresh_path())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fresh.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record)


# ---- across models ------------------------------------------------------------------------

def chosen_layers() -> dict:
    return json.loads(LAYERS.read_text())


def cmd_layers(names: list[str]):
    """Each model's layer for each key carried between models: the one best
    for another name inside that model, in the looks named."""
    models = {}
    for name in names:
        models.update(json.loads((OUT / name / "result.json").read_text())["models"])
    out = {f"{p}|{k}": {m: models[m]["keys"][f"{p}|{k}"]["best_for_another_name"]["layer"] for m in ex.MODELS}
           for p, k in ACROSS}
    LAYERS.write_text(json.dumps(out, indent=1) + "\n")
    for key, at in out.items():
        print(key, {ex.SHORT[m]: l for m, l in at.items()})


def fit_path(model: str, prompt: str, kind: str):
    return WORK / "fit" / f"{ex.SHORT[model]}-{prompt}-{kind}.npy"


def hub_path(prompt: str, kind: str):
    return WORK / f"hub-{prompt}-{kind}.pt"


def space_path(which: str, prompt: str, kind: str, model: str):
    """A list's keys in the shared space. ``which``: val and alias (the look),
    test and fresh (the reading)."""
    return WORK / "space" / f"{which}-{prompt}-{kind}-{ex.SHORT[model]}.npy"


def read_key(lm, texts: list[str], prompt: str, kind: str, layer: int, each, *, max_batch: int = 1024) -> None:
    """Every text through the prompt; ``each(indices, states (b, width))`` gets
    the key at ``layer``. The blocks above it are left out."""
    rows = s6.token_rows(lm, [PROMPTS[prompt].replace("{name}", t) for t in texts])
    states(lm, rows, [layer], start=shared_start(lm, prompt), whole=False, mean=kind == "mean", max_batch=max_batch,
           each=lambda idx, last, avg: each(idx, (avg if kind == "mean" else last)[:, 0]))


def cmd_fit():
    """The 30,000 fit titles through each prompt, the state at the chosen
    layer, then one shared space for each key. Titles only: no pair of names
    goes into the fit. Then the look's two lists put into each space, from the
    states the scan kept."""
    at = chosen_layers()
    fit = s6.names_of("fit")
    (WORK / "fit").mkdir(parents=True, exist_ok=True)
    (WORK / "space").mkdir(parents=True, exist_ok=True)
    for m in ex.MODELS:
        todo = [(p, k) for p, k in ACROSS if not fit_path(m, p, k).exists()]
        if not todo:
            continue
        lm = s0.load(m)
        for p, k in todo:
            got = np.zeros((len(fit), lm.width), dtype=np.float16)

            def keep(idx, z, got=got):
                got[idx] = z.cpu().numpy().astype(np.float16)

            read_key(lm, fit, p, k, at[f"{p}|{k}"][m], keep)
            np.save(fit_path(m, p, k), got)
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
        hub = hub_mod.load(hub_path(p, k))
        for m in ex.MODELS:
            for which in LISTS:
                if space_path(which, p, k, m).exists():
                    continue
                arr = np.load(scan_path(m, p, k, which), mmap_mode="r")
                j = depths(arr.shape[1] * STRIDE).index(at[key][m])
                z = torch.from_numpy(np.ascontiguousarray(arr[:, j])).cuda().float()
                np.save(space_path(which, p, k, m), hub.into((m, key), z).float().cpu().numpy().astype(np.float16))
                del z
            ex.pace()
        del hub
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fit.json").write_text(json.dumps({"layers": at, "k": K, "fitting_names": len(fit), "spaces": report,
                                              "manifest": ex.manifest()}, indent=1) + "\n")


def cmd_index():
    """For the reading: the million test titles and the fresh other titles,
    each model's keys at the chosen layers, kept in the shared spaces. Also the
    embedder's vectors for both lists and what the first model writes for the
    fresh other titles. Nothing is compared here."""
    at = chosen_layers()
    hubs = {(p, k): hub_mod.load(hub_path(p, k)) for p, k in READ}
    lists = {"test": s6.names_of("test"), "fresh": [r["alias"] for r in fresh()]}
    (WORK / "space").mkdir(parents=True, exist_ok=True)
    for m in ex.MODELS:
        todo = [(p, k, which) for p, k in READ for which in lists if not space_path(which, p, k, m).exists()]
        need_says = m == ex.MODELS[0] and not says_path(m, "fresh").exists()
        if not todo and not need_says:
            continue
        lm = s0.load(m)
        for p, k, which in todo:
            key, texts = f"{p}|{k}", lists[which]
            part = space_path(which, p, k, m).with_suffix(".part.npy")
            out = np.lib.format.open_memmap(str(part), mode="w+", dtype=np.float16, shape=(len(texts), K))

            def keep(idx, z, out=out, key=key):
                out[idx] = hubs[(p, k)].into((m, key), z).float().cpu().numpy().astype(np.float16)

            read_key(lm, texts, p, k, at[key][m], keep)
            out.flush()
            del out
            part.rename(space_path(which, p, k, m))
            s0.log(ex.SHORT[m], key, which, len(texts), "names read at layer", at[key][m], f"{ex.temperature():.0f} C")
        if need_says:
            write_answers(lm, m, "fresh", {"alias": lists["fresh"], "val": lists["test"][:2000]})
        lm.close()
    embed({"test": lists["test"], "fresh": lists["fresh"]})


def joined(load, keys: list[str]) -> torch.Tensor:
    return s6.unit(torch.cat([s6.unit(torch.from_numpy(load(key)).cuda()) for key in keys], dim=1))


def scored(query: torch.Tensor, index: torch.Tensor, own: torch.Tensor, group: np.ndarray) -> dict:
    """First hit and within ten by group, and the first-hit rate against the
    first n rows of the index for every n (its rows are in a random order)."""
    sizes = [n for n in s6.SIZES if n <= index.shape[0]]
    ranks, _ = s6.ranks_by_size(query, index, own, sizes)
    out = s8.by_group(ranks[-1], group)
    out["by_size"] = {str(n): {g: float((ranks[i][group == g] == 0).mean()) for g in GROUPS} for i, n in enumerate(sizes)}
    return out


def variants(split: str) -> list[str]:
    if split == "test":
        return [f"{p}|{k}" for p, k in READ]
    return [f"{p}|{k}" for p, k in ACROSS] + ["article|last+aka|last"]


def evaluate_across(name: str, split: str):
    import itertools
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    index_list, query_list = ("val", "alias") if split == "val" else ("test", "fresh")
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    rows = s8.aliases("val") if split == "val" else fresh()
    titles = s6.names_of(index_list)
    group = np.array([r["group"] for r in rows])
    own = torch.tensor([r["row"] for r in rows], device="cuda")
    shuffled = own[torch.randperm(len(own), generator=torch.Generator().manual_seed(SEED)).cuda()]

    def kept(path, make):
        if not path.exists():
            path.write_text(json.dumps(make()) + "\n")
        return json.loads(path.read_text())

    def one(variant):
        keys = variant.split("+")
        load = lambda which, m: joined(lambda key: np.load(space_path(which, *key.split("|"), m)), keys)
        index = {m: load(index_list, m) for m in ex.MODELS}
        query = {m: load(query_list, m) for m in ex.MODELS}
        got = {"across": {}, "within": {}, "pooled": {}}
        for a, b in itertools.permutations(ex.MODELS, 2):
            got["across"][f"{a}>{b}"] = scored(query[a], index[b], own, group)
            ex.pace()
        for a in ex.MODELS:
            got["within"][a] = scored(query[a], index[a], own, group)
            pooled = s6.unit(torch.stack([index[m] for m in ex.MODELS if m != a]).mean(0))
            got["pooled"][a] = scored(query[a], pooled, own, group)
            del pooled
            ex.pace()
        # every model's reading joined on both sides: the other title read by all five against the titles read by all five
        got["all_five_joined"] = scored(s6.unit(torch.stack(list(query.values())).mean(0)),
                                        s6.unit(torch.stack(list(index.values())).mean(0)), own, group)
        got["control"] = s8.by_group(s8.rank_of(query[ex.MODELS[0]], index[ex.MODELS[1]], shuffled), group)
        del index, query
        torch.cuda.empty_cache()
        return got

    def letters():
        return scored(s8.letter_bags([r["alias"] for r in rows]), s8.letter_bags(titles), own, group)

    def embedder():
        return scored(s6.unit(torch.from_numpy(np.load(embedder_path(query_list))).cuda()),
                      s6.unit(torch.from_numpy(np.load(embedder_path(index_list))).cuda()), own, group)

    def says():
        m = ex.MODELS[0]
        said = json.loads(says_path(m, "val" if split == "val" else "fresh").read_text())
        exact = np.array([s8.plain(x) == s8.plain(r["title"]) for x, r in zip(said["alias"], rows)])
        got = scored(s8.letter_bags(said["alias"]), s8.letter_bags(titles), own, group)
        return {"writes_the_title": {**{g: float(exact[group == g].mean()) for g in GROUPS}, "all": float(exact.mean())},
                "a_title_given_back": float(np.mean([s8.plain(x) == s8.plain(t) for x, t in zip(said["val"], titles)])),
                "looked_up_by_letters": got}

    results = {}
    for variant in variants(split):
        results[variant] = kept(part_dir / f"{variant.replace('|', '-').replace('+', '_and_')}.json", lambda: one(variant))
        s0.log(split, variant, ": done")
    extra = {"letters_alone": kept(part_dir / "letters.json", letters)}
    torch.cuda.empty_cache()
    s0.log(split, "letters alone : done")
    extra["embedder"] = kept(part_dir / "embedder.json", embedder)
    extra["first_model_says"] = kept(part_dir / "says.json", says)
    torch.cuda.empty_cache()
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 9: fresh other titles of the million test titles, looked up through the shared spaces, read once"
                  if split == "test" else
                  "stage 9, a look: other titles of the 100,000 validation titles, looked up through the shared spaces"),
         "registered": split == "test", "split": split, "names_in_index": len(titles), "other_titles": len(rows),
         "groups": {g: int((group == g).sum()) for g in GROUPS}, "layers": chosen_layers(), "k": K, "prompts": PROMPTS,
         "embedder": EMBEDDER, "variants": results, **extra, "manifest": ex.manifest()}, indent=1) + "\n")
    s0.log("written:", out / "result.json", "- commit it before reading it" if split == "test" else "")


def guard(name: str):
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=ex.ROOT, capture_output=True, text=True)

    for path in (PREDICTIONS, BARS):
        if git("ls-files", "--error-unmatch", str(path.relative_to(ex.ROOT))).returncode != 0:
            sys.exit(f"refusing: {path.name} is not committed")
    if (OUT / name).exists():
        sys.exit(f"refusing: {name} has been read already")


def summary(res: dict) -> dict:
    """Every figure a prediction may name: ``variant|way|group|first`` and
    ``|ten`` (medians over models or pairs of models), the yardsticks, and a
    few differences."""
    out = {}
    cols = GROUPS + ("all",)
    med = lambda blocks, g, i: float(np.median([b[g][i] for b in blocks]))
    for variant, block in res["variants"].items():
        for way in ("across", "within", "pooled"):
            blocks = list(block[way].values())
            for g in cols:
                out[f"{variant}|{way}|{g}|first"] = med(blocks, g, 0)
                out[f"{variant}|{way}|{g}|ten"] = med(blocks, g, 1)
        out[f"{variant}|across|other_name|first|lowest_pair"] = min(b["other_name"][0] for b in block["across"].values())
        for g in cols:
            out[f"{variant}|joined|{g}|first"] = block["all_five_joined"][g][0]
            out[f"{variant}|joined|{g}|ten"] = block["all_five_joined"][g][1]
        out[f"{variant}|control|all|first"] = block["control"]["all"][0]
    for label, key in (("letters", "letters_alone"), ("embedder", "embedder")):
        for g in cols:
            out[f"{label}|{g}|first"] = res[key][g][0]
            out[f"{label}|{g}|ten"] = res[key][g][1]
    says = res["first_model_says"]
    out["says|other_name|exact"] = says["writes_the_title"]["other_name"]
    out["says|other_name|first"] = says["looked_up_by_letters"]["other_name"][0]
    first = ex.MODELS[0]
    o = lambda v, way: out[f"{v}|{way}|other_name|first"]
    for v in ("article|last", "aka|last", "article|last+aka|last"):
        if v not in res["variants"]:
            continue
        for way in ("within", "across", "pooled", "joined"):
            out[f"other_name|{v}|{way}|over_bare"] = o(v, way) / max(o("bare|mean", way), 1e-9)
            out[f"other_name|{v}|{way}|minus_embedder"] = o(v, way) - out["embedder|other_name|first"]
            out[f"other_name|{v}|{way}|minus_letters"] = o(v, way) - out["letters|other_name|first"]
        out[f"other_name|{v}|first_model_within|minus_says"] = (
            res["variants"][v]["within"][first]["other_name"][0] - out["says|other_name|first"])
        out[f"same|{v}|within|minus_bare"] = out[f"{v}|within|same|first"] - out["bare|mean|within|same|first"]
        out[f"shares_word|{v}|within|minus_bare"] = out[f"{v}|within|shares_word|first"] - out["bare|mean|within|shares_word|first"]
        # what passing between models costs: another name, and the same name in other dress
        kept = {g: out[f"{v}|across|{g}|first"] / max(out[f"{v}|within|{g}|first"], 1e-9) for g in ("other_name", "same")}
        out[f"other_name|{v}|across_over_within"] = kept["other_name"]
        out[f"same|{v}|across_over_within"] = kept["same"]
        out[f"{v}|across_over_within|other_name_minus_same"] = kept["other_name"] - kept["same"]
        out[f"other_name|{v}|joined_minus_within"] = o(v, "joined") - o(v, "within")
        each = {m: b["other_name"][0] for m, b in res["variants"][v]["within"].items()}
        bare = {m: b["other_name"][0] for m, b in res["variants"]["bare|mean"]["within"].items()}
        out[f"{v}|within|other_name|first|lowest_model"] = min(each.values())
        out[f"other_name|{v}|within|minus_bare|lowest_model"] = min(each[m] - bare[m] for m in each)
    if "article|last+aka|last" in res["variants"]:
        best_one = max(o("article|last", "within"), o("aka|last", "within"))
        out["other_name|both_minus_best_one|within"] = o("article|last+aka|last", "within") - best_one
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    cols = GROUPS + ("all",)
    print(f"{res['split']}: {res['other_titles']} other titles among {res['names_in_index']} article titles; groups {res['groups']}")
    print("layers:", {key: [at[m] for m in ex.MODELS] for key, at in res["layers"].items()})
    print("first hit right (right within ten); medians over models or pairs of models\n" + f"  {'':46s}" + "".join(f"{c:>19s}" for c in cols))
    row = lambda label, key: print(f"  {label:46s}" + "".join(
        f"{got[key.format(g=c, k='first')]:>11.3f} ({got[key.format(g=c, k='ten')]:.3f})" for c in cols))
    row("letters alone", "letters|{g}|{k}")
    row("embedder", "embedder|{g}|{k}")
    for variant in res["variants"]:
        for way, label in (("within", "within one model"), ("across", "across models"), ("pooled", "index pooled over four"),
                           ("joined", "all five joined, both sides")):
            row(f"{variant}, {label}"[:46], variant + "|" + way + "|{g}|{k}")
    print(f"\n  the first model writes the title for {got['says|other_name|exact']:.3f} of the other names; "
          f"its words looked up by letters find {got['says|other_name|first']:.3f}")
    print("\n  another name, first hit, as the index grows (medians)")
    sizes = list(next(iter(res["variants"].values()))["all_five_joined"]["by_size"])
    print(f"  {'':46s}" + "".join(f"{int(n):>10,d}" for n in sizes))
    curve = lambda blocks: "".join(f"{float(np.median([b['by_size'][n]['other_name'] for b in blocks])):>10.3f}" for n in sizes)
    print(f"  {'letters alone':46s}" + curve([res["letters_alone"]]))
    print(f"  {'embedder':46s}" + curve([res["embedder"]]))
    for variant, block in res["variants"].items():
        print(f"  {variant + ', within one model':46s}" + curve(list(block["within"].values())))
        print(f"  {variant + ', across models':46s}" + curve(list(block["across"].values())))
    print("\n  another name within each model, first hit:")
    for variant, block in res["variants"].items():
        print(f"  {variant:28s}" + "  ".join(f"{ex.SHORT[m]} {b['other_name'][0]:.3f}" for m, b in block["within"].items()))
    print()
    for key in sorted(k for k in got if k.startswith(("other_name|", "same|", "shares_word|")) or "control" in k
                      or "lowest" in k or "across_over_within" in k):
        print(f"  {key:62s} {got[key]:8.4f}")
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    print()
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:62s} {v:8.4f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    chosen = lambda args: ex.MODELS if args == ["all"] else [m for m in ex.MODELS if ex.SHORT[m] in args] or ex.MODELS[:1]
    if cmd == "scan":
        cmd_scan(chosen(sys.argv[2:]))
    elif cmd == "says":
        cmd_says(chosen(sys.argv[2:]))
    elif cmd == "embedder":
        embed({lst: texts_of(lst) for lst in LISTS})
    elif cmd == "look":
        evaluate(sys.argv[2], chosen(sys.argv[3:]))
    elif cmd == "show":
        cmd_show(sys.argv[2])
    elif cmd == "fresh":
        cmd_fresh()
    elif cmd == "layers":
        cmd_layers(sys.argv[2:])
    elif cmd == "fit":
        cmd_fit()
    elif cmd == "look-across":
        evaluate_across(sys.argv[2], "val")
    elif cmd == "index":
        cmd_index()
    elif cmd == "read":
        evaluate_across(sys.argv[2], "test")
    elif cmd == "judge":
        cmd_judge(sys.argv[2])
    else:
        sys.exit(__doc__)
