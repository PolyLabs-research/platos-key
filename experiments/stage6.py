"""Stage 6: lookup at a larger scale.

    python -m experiments.stage6 titles      sample article titles from a copy of Wikipedia
    python -m experiments.stage6 names       organisation and journal names from a copy of OpenAlex
    python -m experiments.stage6 layers      choose each model's layer for a bare name (a small scan)
    python -m experiments.stage6 hub         fit one shared space on 30,000 bare titles
    python -m experiments.stage6 index       every model's key for every name, put into the shared space
    python -m experiments.stage6 look        lookup among up to 100,000 validation titles
    python -m experiments.stage6 read NAME   among 1,000,000 test titles, and the OpenAlex names, once
    python -m experiments.stage6 judge NAME

So far a key was looked up among a few thousand candidates. Here the index
grows to a million, to see how the first-hit rate falls with its size.

What a model reads is the bare name and nothing else. Its key is the state at
the name's last token. No fact is involved, so nothing has to be recalled and
any list of names will do. The shared space is fitted afresh on bare titles
(30,000 of them), since the earlier one was fitted on keys taken inside
sentences.

The sources are not in the repository. ``data/sources/wikipedia.zim`` is a
Kiwix copy of English Wikipedia (2026-08) and ``data/sources/openalex`` the
OpenAlex snapshot in Parquet; the lists drawn from them are kept in the data
folder and recorded here by count, rule, seed and checksum.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import sys

import numpy as np
import torch

from experiments import stage0 as s0
from platos_key import experiment as ex
from platos_key import hub as hub_mod
from platos_key import likeness, maps

OUT = ex.ROOT / "docs" / "data" / "stage6"
WORK = ex.DATA / "stage6"
SOURCES = ex.DATA / "sources"
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage6.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage6.json"
LAYERS = ex.TEMPLATES.with_name("bare_name_layers.json")
SEED = 6
N_FIT, N_VAL, N_TEST = 30_000, 100_000, 1_000_000
N_OPENALEX = 100_000
OTHER_NAMESPACES = ("Category:", "Portal:", "Template:", "Wikipedia:", "File:", "Help:", "Draft:", "Module:", "Book:",
                    "MediaWiki:", "Talk:", "User:", "TimedText:")
DEPTHS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
K = 512
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)
LISTS = ("fit", "val", "test", "institutions", "journals")


def list_path(name: str):
    return WORK / "names" / f"{name}.txt"


def names_of(name: str) -> list[str]:
    return list_path(name).read_text(encoding="utf-8").split("\n")


def checksum(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- the lists -------------------------------------------------------------------

def cmd_titles():
    """Every entry of the Wikipedia file once, in order. Kept: an article (not a
    redirect, not an asset, not a page of another namespace or a disambiguation
    page) whose title has 3 to 60 characters, once whatever its letter case.
    Then a seeded sample, cut into fit, validation and test."""
    from libzim.reader import Archive
    archive = Archive(str(SOURCES / "wikipedia.zim"))
    kept, seen, counts = [], set(), {"entries": archive.entry_count}
    for i in range(archive.entry_count):
        entry = archive.get_entry_by_id(i)
        if entry.path.startswith("_") or entry.is_redirect:
            continue
        title = entry.title.strip()
        if (not 3 <= len(title) <= 60 or title == "null" or "(disambiguation)" in title
                or title.startswith(OTHER_NAMESPACES) or "\n" in title):
            continue
        low = title.lower()
        if low in seen:
            continue
        seen.add(low)
        kept.append(title)
    counts["kept"] = len(kept)
    order = np.random.default_rng(SEED).permutation(len(kept))[: N_FIT + N_VAL + N_TEST]
    cuts = {"fit": order[:N_FIT], "val": order[N_FIT: N_FIT + N_VAL], "test": order[N_FIT + N_VAL:]}
    (WORK / "names").mkdir(parents=True, exist_ok=True)
    record = {"source": "Kiwix wikipedia_en_all_maxi_2026-08.zim", "seed": SEED, "counts": counts, "lists": {}}
    for name, idx in cuts.items():
        list_path(name).write_text("\n".join(kept[i] for i in idx), encoding="utf-8")
        record["lists"][name] = {"names": int(len(idx)), "sha256": checksum(list_path(name))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "titles.json").write_text(json.dumps(record, indent=1) + "\n")
    print(counts, {k: v["names"] for k, v in record["lists"].items()}, "e.g.", [kept[i] for i in cuts["val"][:8]])


def cmd_names():
    """Names from OpenAlex: research organisations and journals. Kept: 3 to 80
    characters, once whatever the letter case, and not a title of the Wikipedia
    lists; then a seeded sample of each. The organisations' country, city and
    kind are kept beside them for later use as facts."""
    import glob

    import pyarrow.dataset as ds
    taken = {t.lower() for name in ("fit", "val", "test") for t in names_of(name)}
    record = json.loads((OUT / "titles.json").read_text())
    record["openalex"] = {"snapshot": "2026-06-26"}
    rng = np.random.default_rng(SEED + 1)
    for name, table, kind in (("institutions", "institutions", None), ("journals", "sources", "journal")):
        files = sorted(glob.glob(str(SOURCES / "openalex" / table / "*" / "*.parquet")))
        cols = ["display_name", "country_code", "type"] + (["geo"] if table == "institutions" else ["host_organization_name"])
        rows = ds.dataset(files, format="parquet").to_table(columns=cols).to_pylist()
        kept, seen = [], set()
        for r in rows:
            title = (r["display_name"] or "").strip()
            if not 3 <= len(title) <= 80 or "\n" in title or (kind and r["type"] != kind):
                continue
            low = title.lower()
            if low in seen or low in taken:
                continue
            seen.add(low)
            kept.append((title, r))
        pick = rng.permutation(len(kept))[:N_OPENALEX]
        list_path(name).write_text("\n".join(kept[i][0] for i in pick), encoding="utf-8")
        with open(WORK / "names" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i in pick:
                title, r = kept[i]
                geo = r.get("geo") or {}
                f.write(json.dumps({"name": title, "country_code": r.get("country_code"), "type": r.get("type"),
                                    "country": geo.get("country"), "city": geo.get("city"),
                                    "publisher": r.get("host_organization_name")}, ensure_ascii=False) + "\n")
        record["openalex"][name] = {"rows": len(rows), "kept": len(kept), "names": int(len(pick)), "sha256": checksum(list_path(name))}
        print(name, record["openalex"][name], "e.g.", [kept[i][0] for i in pick[:5]])
    (OUT / "titles.json").write_text(json.dumps(record, indent=1) + "\n")


# ---- reading a bare name -----------------------------------------------------------

def token_rows(lm, texts: list[str]) -> list[list[int]]:
    """Each name's tokens with the lead token in front."""
    rows = []
    for lo in range(0, len(texts), 50_000):
        got = lm.tok(texts[lo: lo + 50_000], add_special_tokens=lm.adds_lead)["input_ids"]
        rows += got if lm.adds_lead else [[lm.lead] + r for r in got]
    return rows


@torch.no_grad()
def last_states(lm, rows: list[list[int]], layers: list[int], each=None, batch_size: int = 1024):
    """The state at each name's last token at the layers asked for. Only the
    blocks up to the deepest of them are run. Without ``each`` the states come
    back as float16 arrays, one per layer; with it, ``each(indices, states of
    the deepest layer)`` is called for every batch and nothing is kept."""
    top = max(layers)
    whole = lm.model.model.layers
    out = {l: np.zeros((len(rows), lm.width), dtype=np.float16) for l in layers} if each is None else None
    order = np.argsort([len(r) for r in rows], kind="stable")
    lm.model.model.layers = whole[:top] if top > 0 else whole[:1]
    try:
        for lo in range(0, len(rows), batch_size):
            idx = order[lo: lo + batch_size]
            ids, mask, _ = lm.batch([rows[i] for i in idx])
            hs = lm.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            if each is None:
                for l in layers:
                    out[l][idx] = hs[l][:, -1].float().cpu().numpy().astype(np.float16)
            else:
                each(idx, hs[top][:, -1].float())
            lm._done()
    finally:
        lm.model.model.layers = whole
    return out


def candidate_layers(n_layers: int) -> list[int]:
    return sorted({int(round(d * n_layers)) for d in DEPTHS})


def cmd_layers():
    """For each model the layer at which a bare name is best looked up in the
    others: 20,000 fit titles to fit a rotation for each pair of models and
    candidate layers, 10,000 validation titles to look up among."""
    fit, val = names_of("fit")[:20_000], names_of("val")[:10_000]
    states = {}
    for m in ex.MODELS:
        path = WORK / "scan" / f"{ex.SHORT[m]}.npz"
        if not path.exists():
            lm = s0.load(m)
            layers = candidate_layers(lm.n_layers)
            got = last_states(lm, token_rows(lm, fit + val), layers)
            lm.close()
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, layers=np.array(layers), **{str(l): got[l] for l in layers})
        z = np.load(path)
        states[m] = {int(l): z[str(l)] for l in z["layers"]}
        s0.log(ex.SHORT[m], "candidate layers", sorted(states[m]))
    n_fit = len(fit)
    labels = torch.arange(len(val), device="cuda")
    bases, held = {}, {}
    for m in ex.MODELS:
        for l, arr in states[m].items():
            bases[(m, l)] = maps.basis(ex.to_device(arr[:n_fit].astype(np.float32)))
            held[(m, l)] = ex.to_device(arr[n_fit:].astype(np.float32)).to(torch.float64)
            ex.pace()
    score = {key: [] for key in bases}
    table = {}
    for a, b in itertools.combinations(ex.MODELS, 2):
        best_for = {}
        for la in states[a]:
            for lb in states[b]:
                ab = maps.fit_bases(bases[(a, la)], bases[(b, lb)], K)
                ba = maps.fit_bases(bases[(b, lb)], bases[(a, la)], K)
                hit = 0.5 * (float((likeness.rank_of_same(ab(held[(a, la)]) - ab.mu_b, held[(b, lb)] - ab.mu_b, labels) == 0).double().mean())
                             + float((likeness.rank_of_same(ba(held[(b, lb)]) - ba.mu_b, held[(a, la)] - ba.mu_b, labels) == 0).double().mean()))
                table[f"{ex.SHORT[a]}@{la}|{ex.SHORT[b]}@{lb}"] = hit
                best_for[(a, la)] = max(best_for.get((a, la), 0.0), hit)
                best_for[(b, lb)] = max(best_for.get((b, lb), 0.0), hit)
            ex.pace()
        for key, v in best_for.items():
            score[key].append(v)
        s0.log(ex.SHORT[a], ex.SHORT[b], "best cell", max(v for k, v in table.items() if k.startswith(ex.SHORT[a] + "@") and f"|{ex.SHORT[b]}@" in k))
    chosen = {}
    for m in ex.MODELS:
        mean = {l: float(np.mean(score[(m, l)])) for l in states[m]}
        chosen[m] = max(mean, key=lambda l: (mean[l], -l))
        print(f"{ex.SHORT[m]:9s} chosen layer {chosen[m]:2d} |", "  ".join(f"{l}:{v:.3f}" for l, v in sorted(mean.items())))
    LAYERS.write_text(json.dumps(chosen, indent=1) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "layers.json").write_text(json.dumps(
        {"what": "lookup of a bare title between each pair of models and candidate layers: first hit right among 10,000"
                 " validation titles, pair rotation on 512 components fitted on 20,000 fit titles, mean of the two directions",
         "chosen": chosen, "cells": table, "manifest": ex.manifest()}, indent=1) + "\n")


def bare_layers() -> dict[str, int]:
    return {m: int(l) for m, l in json.loads(LAYERS.read_text()).items()}


def hub_path():
    return WORK / "hub.pt"


def cmd_hub():
    """One shared space of 512 dimensions, fitted on the 30,000 fit titles."""
    fit = names_of("fit")
    at = bare_layers()
    bases = {}
    for m in ex.MODELS:
        lm = s0.load(m)
        got = last_states(lm, token_rows(lm, fit), [at[m]])[at[m]]
        lm.close()
        bases[(m, at[m])] = maps.basis(ex.to_device(got.astype(np.float32)))
        s0.log(ex.SHORT[m], "fit titles read at layer", at[m])
    hub = hub_mod.fit_hub(bases, K, after_step=ex.pace)
    hub_mod.save(hub, hub_path())
    (OUT / "hub.json").write_text(json.dumps(
        {"layers": at, "k": K, "fitting_names": len(fit), "rounds": hub.iterations, "last_move": hub.change,
         "manifest": ex.manifest()}, indent=1) + "\n")
    s0.log("shared space fitted: rounds", hub.iterations, f"last move {hub.change:.1e}")


def index_path(name: str, model: str):
    return WORK / "index" / f"{name}-{ex.SHORT[model]}.npy"


def cmd_index():
    """Every model's key for every name of the validation, test and OpenAlex
    lists, put into the shared space and kept as float16 (names by 512)."""
    at = bare_layers()
    hub = hub_mod.load(hub_path())
    (WORK / "index").mkdir(parents=True, exist_ok=True)
    for m in ex.MODELS:
        todo = [n for n in LISTS if n != "fit" and not index_path(n, m).exists()]
        if not todo:
            continue
        lm = s0.load(m)
        view = (m, at[m])
        for name in todo:
            texts = names_of(name)
            out = np.lib.format.open_memmap(str(index_path(name, m)) + ".part", mode="w+", dtype=np.float16, shape=(len(texts), K))

            def keep(idx, states, out=out):
                out[idx] = hub.into(view, states).float().cpu().numpy().astype(np.float16)

            last_states(lm, token_rows(lm, texts), [at[m]], each=keep)
            out.flush()
            del out
            (index_path(name, m).parent / (index_path(name, m).name + ".part")).rename(index_path(name, m))
            s0.log(ex.SHORT[m], name, len(texts), "names indexed", f"{ex.temperature():.0f} C")
        lm.close()


# ---- lookup in a large index ---------------------------------------------------------

def unit(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x.float(), dim=1)


def ranks_by_size(query: torch.Tensor, index: torch.Tensor, own: torch.Tensor, sizes: list[int], chunk: int = 500):
    """For each query: how many of the FIRST n rows of the index are nearer to
    it than its own row (the row ``own``), for each n in ``sizes``. The index
    is in a random order already, so its first n rows are a random n. Also
    returns the row that is nearest overall."""
    out = np.zeros((len(sizes), query.shape[0]), dtype=np.int64)
    nearest = np.zeros(query.shape[0], dtype=np.int64)
    for lo in range(0, query.shape[0], chunk):
        q = query[lo: lo + chunk]
        sim = q @ index.T
        mine = sim.gather(1, own[lo: lo + chunk, None])
        nearer = (sim > mine).cumsum(1, dtype=torch.int32)
        for k, n in enumerate(sizes):
            out[k, lo: lo + chunk] = nearer[:, n - 1].cpu().numpy()
        nearest[lo: lo + chunk] = sim.argmax(1).cpu().numpy()
    return out, nearest


def lookup_list(name: str, sizes: list[int], n_queries: int, seed: int) -> dict:
    texts = names_of(name)
    n = len(texts)
    sizes = [s for s in sizes if s <= n]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)                      # the index's rows in a random order
    queries = rng.choice(n, size=min(n_queries, n), replace=False)
    where = np.empty(n, dtype=np.int64)
    where[order] = np.arange(n)
    own = torch.from_numpy(where[queries]).cuda()
    index = {m: unit(torch.from_numpy(np.load(index_path(name, m))[order]).cuda()) for m in ex.MODELS}
    out = {"names": n, "queries": int(len(queries)), "sizes": sizes, "pairs": {}, "pooled": {}, "misses": {}}
    for a, b in itertools.permutations(ex.MODELS, 2):
        q = index[a][own]
        ranks, nearest = ranks_by_size(q, index[b], own, sizes)
        out["pairs"][f"{a}>{b}"] = {"first": [float((r == 0).mean()) for r in ranks], "ten": [float((r < 10).mean()) for r in ranks]}
        if (a, b) == (ex.MODELS[0], ex.MODELS[1]):
            wrong = np.flatnonzero(ranks[-1] > 0)
            pairs = [(texts[queries[i]], texts[order[nearest[i]]]) for i in wrong]
            last_word = lambda t: t.split()[-1].lower() if t.split() else ""
            out["misses"] = {"of": int(len(queries)), "missed": int(len(wrong)),
                             "nearest_shares_last_word": float(np.mean([last_word(x) == last_word(y) for x, y in pairs])) if pairs else None,
                             "nearest_shares_first_word": float(np.mean([x.split()[0].lower() == y.split()[0].lower() for x, y in pairs])) if pairs else None,
                             "examples": pairs[:40]}
        ex.pace()
    for a in ex.MODELS:
        pooled = unit(torch.stack([index[m] for m in ex.MODELS if m != a]).mean(0))
        ranks, _ = ranks_by_size(index[a][own], pooled, own, sizes)
        out["pooled"][a] = {"first": [float((r == 0).mean()) for r in ranks], "ten": [float((r < 10).mean()) for r in ranks]}
        del pooled
    # a control: the query's own row is taken to be a random other row
    a, b = ex.MODELS[0], ex.MODELS[1]
    other = torch.from_numpy(rng.permutation(n)[: len(queries)]).cuda()
    ranks, _ = ranks_by_size(index[a][own], index[b], other, sizes)
    out["control_first"] = [float((r == 0).mean()) for r in ranks]
    del index
    torch.cuda.empty_cache()
    return out


def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    lists = {}
    if split == "val":
        lists["titles"] = lookup_list("val", list(SIZES), 5_000, SEED + 10)
    else:
        lists["titles"] = lookup_list("test", list(SIZES), 10_000, SEED + 20)
        lists["institutions"] = lookup_list("institutions", list(SIZES), 5_000, SEED + 21)
        lists["journals"] = lookup_list("journals", list(SIZES), 5_000, SEED + 22)
    for key in lists:
        s0.log(split, key, ": done")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 6, a million test titles and the OpenAlex names, read once" if split == "test"
                  else "stage 6's look, among up to 100,000 validation titles"),
         "registered": split == "test", "split": split, "layers": bare_layers(), "k": K, "lists": lists,
         "manifest": ex.manifest()}, indent=1, ensure_ascii=False) + "\n")
    s0.log("written:", out / "result.json", "- commit it before reading it" if split == "test" else "")


def guard(name: str):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ex.ROOT, capture_output=True, text=True)

    for path in (PREDICTIONS, BARS):
        if git("ls-files", "--error-unmatch", str(path.relative_to(ex.ROOT))).returncode != 0:
            sys.exit(f"refusing: {path.name} is not committed")
    if (OUT / name).exists():
        sys.exit(f"refusing: {name} has been read already")


def curves(block: dict) -> dict:
    sizes = block["sizes"]
    med = lambda key: [float(np.median([p[key][k] for p in block["pairs"].values()])) for k in range(len(sizes))]
    low = [float(min(p["first"][k] for p in block["pairs"].values())) for k in range(len(sizes))]
    pooled = [float(np.median([p["first"][k] for p in block["pooled"].values()])) for k in range(len(sizes))]
    return {"sizes": sizes, "first": med("first"), "ten": med("ten"), "lowest_pair": low, "pooled_first": pooled}


def summary(res: dict) -> dict:
    out = {}
    for key, block in res["lists"].items():
        c = curves(block)
        for k, n in enumerate(c["sizes"]):
            out[f"{key}_first_at_{n}"] = c["first"][k]
            out[f"{key}_ten_at_{n}"] = c["ten"][k]
            out[f"{key}_pooled_first_at_{n}"] = c["pooled_first"][k]
            out[f"{key}_lowest_pair_at_{n}"] = c["lowest_pair"][k]
        out[f"{key}_control_first_largest"] = block["control_first"][-1]
        # how much a tenfold larger index costs, over the last two decades measured
        if len(c["sizes"]) >= 5:
            out[f"{key}_first_lost_over_last_tenfold"] = c["first"][-3] - c["first"][-1]
            out[f"{key}_pooled_minus_one_at_largest"] = c["pooled_first"][-1] - c["first"][-1]
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    print(f"{res['split']}; layers {res['layers']}; {res['k']} dimensions\n")
    for key, block in res["lists"].items():
        c = curves(block)
        print(f"{key}: {block['names']} names, {block['queries']} queries; median of twenty pairs of models")
        print("  index size        " + "".join(f"{n:>10,}" for n in c["sizes"]))
        print("  first hit right   " + "".join(f"{v:>10.3f}" for v in c["first"]))
        print("  right within ten  " + "".join(f"{v:>10.3f}" for v in c["ten"]))
        print("  lowest pair       " + "".join(f"{v:>10.3f}" for v in c["lowest_pair"]))
        print("  pooled index      " + "".join(f"{v:>10.3f}" for v in c["pooled_first"]))
        print("  control           " + "".join(f"{v:>10.4f}" for v in block["control_first"][: len(c["sizes"])]))
        m = block["misses"]
        if m:
            print(f"  misses (one pair of models, full index): {m['missed']} of {m['of']}; the nearest shares the query's last word"
                  f" {m['nearest_shares_last_word']:.2f}, its first word {m['nearest_shares_first_word']:.2f}")
            for x, y in m["examples"][:12]:
                print(f"      {x!r}  ->  {y!r}")
        print()
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:44s} {v:8.3f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    simple = {"titles": cmd_titles, "names": cmd_names, "layers": cmd_layers, "hub": cmd_hub, "index": cmd_index}
    if cmd in simple:
        simple[cmd]()
    elif cmd == "look":
        evaluate("look", "val")
    elif cmd == "read":
        evaluate(sys.argv[2], "test")
    elif cmd == "judge":
        cmd_judge(sys.argv[2])
    else:
        sys.exit(__doc__)
