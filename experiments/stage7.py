"""Stage 7: a richer key. What should an index store for a name?

    python -m experiments.stage7 fit         each model's states for the 30,000 fit titles; a shared space for each kind
    python -m experiments.stage7 index       every name of the validation, test and OpenAlex lists, each kind of key
    python -m experiments.stage7 look        lookup among the 100,000 validation titles, every kind and some mixes
    python -m experiments.stage7 read NAME   among a million test titles and the OpenAlex names, once
    python -m experiments.stage7 judge NAME

Stage 6 kept one state for a name: at its last token, at one layer. Among a
million names what defeated it was the near-twin, a name that ends in the same
word, and that is what the last token's state mostly says. Here four kinds of
key are taken from the same pass through a model:

  last       the last token's state at the model's bare-name layer (stage 6's key)
  mean       the mean of the states of all the name's tokens, at that layer
  last_low   the last token's state at a layer half as deep
  mean_low   the mean over the name's tokens at that shallower layer

Each kind gets its own shared space (512 dimensions, fitted on the same 30,000
titles). A MIX of kinds is looked up by adding their likenesses, which is the
same as laying their unit vectors end to end.

The lists, the layers and the lookup itself are stage 6's.
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys

import numpy as np
import torch

from experiments import stage0 as s0
from experiments import stage6 as s6
from platos_key import experiment as ex
from platos_key import hub as hub_mod
from platos_key import maps

OUT = ex.ROOT / "docs" / "data" / "stage7"
WORK = ex.DATA / "stage7"
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage7.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage7.json"
CHOSEN = ex.TEMPLATES.with_name("richer_key.json")
KINDS = ("last", "mean", "last_low", "mean_low")
MIXES = ("last+mean", "last+last_low", "mean+mean_low", "last+mean_low", "last+mean+last_low+mean_low")
K = s6.K
LISTS = ("val", "test", "institutions", "journals")


def low_layer(layer: int) -> int:
    return max(2, int(round(layer / 2)))


@torch.no_grad()
def name_keys(lm, rows: list[list[int]], layer: int, each, batch_size: int = 1024) -> None:
    """One pass over the names, the blocks up to ``layer`` only. For every
    batch ``each(indices, {kind: states})`` is called with the four kinds of
    key. The lead token is not part of a name and is left out of the means."""
    low = low_layer(layer)
    whole = lm.model.model.layers
    order = np.argsort([len(r) for r in rows], kind="stable")
    lm.model.model.layers = whole[:layer]
    try:
        for lo in range(0, len(rows), batch_size):
            idx = order[lo: lo + batch_size]
            ids, mask, shift = lm.batch([rows[i] for i in idx])
            hs = lm.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            inside = mask.clone()
            inside[torch.arange(len(idx), device=lm.device), torch.from_numpy(shift).to(lm.device)] = 0
            weight = inside[..., None].float()
            count = weight.sum(1).clamp_min(1.0)
            got = {}
            for l, tag in ((layer, ""), (low, "_low")):
                h = hs[l].float()
                got["last" + tag] = h[:, -1]
                got["mean" + tag] = (h * weight).sum(1) / count
            each(idx, got)
            lm._done()
    finally:
        lm.model.model.layers = whole


def hub_path(kind: str):
    return WORK / f"hub-{kind}.pt"


def cmd_fit():
    """The four kinds of key for the 30,000 fit titles from each model, then a
    shared space for each kind."""
    fit = s6.names_of("fit")
    at = s6.bare_layers()
    (WORK / "fit").mkdir(parents=True, exist_ok=True)
    for m in ex.MODELS:
        path = WORK / "fit" / f"{ex.SHORT[m]}.npz"
        if path.exists():
            continue
        lm = s0.load(m)
        got = {kind: np.zeros((len(fit), lm.width), dtype=np.float16) for kind in KINDS}

        def keep(idx, states, got=got):
            for kind in KINDS:
                got[kind][idx] = states[kind].cpu().numpy().astype(np.float16)

        name_keys(lm, s6.token_rows(lm, fit), at[m], keep)
        lm.close()
        np.savez(path, **got)
        s0.log(ex.SHORT[m], "fit titles read: layers", at[m], "and", low_layer(at[m]))
    report = {}
    for kind in KINDS:
        if not hub_path(kind).exists():
            bases = {}
            for m in ex.MODELS:
                arr = np.load(WORK / "fit" / f"{ex.SHORT[m]}.npz")[kind]
                bases[(m, kind)] = maps.basis(ex.to_device(arr.astype(np.float32)))
                ex.pace()
            hub = hub_mod.fit_hub(bases, K, after_step=ex.pace)
            hub_mod.save(hub, hub_path(kind))
            del bases, hub
            torch.cuda.empty_cache()
        hub = hub_mod.load(hub_path(kind), device="cpu")
        report[kind] = {"rounds": hub.iterations, "last_move": hub.change}
        s0.log("shared space for", kind, report[kind])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fit.json").write_text(json.dumps(
        {"layers": {m: [l, low_layer(l)] for m, l in at.items()}, "k": K, "fitting_names": len(fit), "spaces": report,
         "manifest": ex.manifest()}, indent=1) + "\n")


def index_path(name: str, kind: str, model: str):
    return WORK / "index" / f"{name}-{kind}-{ex.SHORT[model]}.npy"


def cmd_index():
    at = s6.bare_layers()
    hubs = {kind: hub_mod.load(hub_path(kind)) for kind in KINDS}
    (WORK / "index").mkdir(parents=True, exist_ok=True)
    for m in ex.MODELS:
        todo = [n for n in LISTS if not all(index_path(n, kind, m).exists() for kind in KINDS)]
        if not todo:
            continue
        lm = s0.load(m)
        for name in todo:
            texts = s6.names_of(name)
            parts = {kind: index_path(name, kind, m).parent / (index_path(name, kind, m).name + ".part") for kind in KINDS}
            out = {kind: np.lib.format.open_memmap(str(parts[kind]), mode="w+", dtype=np.float16, shape=(len(texts), K))
                   for kind in KINDS}

            def keep(idx, states, out=out):
                for kind in KINDS:
                    out[kind][idx] = hubs[kind].into((m, kind), states[kind]).float().cpu().numpy().astype(np.float16)

            name_keys(lm, s6.token_rows(lm, texts), at[m], keep)
            for kind in KINDS:
                out[kind].flush()
            del out
            for kind in KINDS:
                parts[kind].rename(index_path(name, kind, m))
            s0.log(ex.SHORT[m], name, len(texts), "names indexed, four kinds of key", f"{ex.temperature():.0f} C")
        lm.close()


# ---- lookup ------------------------------------------------------------------------

def lookup(name: str, variant: str, sizes: list[int], n_queries: int, seed: int) -> dict:
    """Stage 6's lookup for one kind of key, or a mix of kinds joined by '+'."""
    texts = s6.names_of(name)
    n = len(texts)
    sizes = [s for s in sizes if s <= n]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    queries = rng.choice(n, size=min(n_queries, n), replace=False)
    where = np.empty(n, dtype=np.int64)
    where[order] = np.arange(n)
    own = torch.from_numpy(where[queries]).cuda()
    kinds = variant.split("+")
    index = {}
    for m in ex.MODELS:
        index[m] = s6.unit(torch.cat([s6.unit(torch.from_numpy(np.load(index_path(name, kind, m))[order]).cuda())
                                      for kind in kinds], dim=1))
    out = {"names": n, "queries": int(len(queries)), "sizes": sizes, "pairs": {}, "pooled": {}}
    for a, b in itertools.permutations(ex.MODELS, 2):
        ranks, nearest = s6.ranks_by_size(index[a][own], index[b], own, sizes)
        out["pairs"][f"{a}>{b}"] = {"first": [float((r == 0).mean()) for r in ranks], "ten": [float((r < 10).mean()) for r in ranks]}
        if (a, b) == (ex.MODELS[0], ex.MODELS[1]):
            wrong = np.flatnonzero(ranks[-1] > 0)
            pairs = [(texts[queries[i]], texts[order[nearest[i]]]) for i in wrong]
            last_word = lambda t: t.split()[-1].lower() if t.split() else ""
            out["misses"] = {"of": int(len(queries)), "missed": int(len(wrong)),
                             "nearest_shares_last_word": float(np.mean([last_word(x) == last_word(y) for x, y in pairs])) if pairs else None,
                             "examples": pairs[:25]}
        ex.pace()
    for a in ex.MODELS:
        pooled = s6.unit(torch.stack([index[m] for m in ex.MODELS if m != a]).mean(0))
        ranks, _ = s6.ranks_by_size(index[a][own], pooled, own, sizes)
        out["pooled"][a] = {"first": [float((r == 0).mean()) for r in ranks], "ten": [float((r < 10).mean()) for r in ranks]}
        del pooled
    a, b = ex.MODELS[0], ex.MODELS[1]
    other = torch.from_numpy(rng.permutation(n)[: len(queries)]).cuda()
    ranks, _ = s6.ranks_by_size(index[a][own], index[b], other, sizes)
    out["control_first"] = [float((r == 0).mean()) for r in ranks]
    del index
    torch.cuda.empty_cache()
    return out


def registered() -> list[str]:
    return json.loads(CHOSEN.read_text())["registered"]


def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    if split == "val":
        jobs = [("titles", "val", v, 5_000, s6.SEED + 10) for v in KINDS + MIXES]
    else:
        jobs = [(key, lst, v, q, seed) for v in registered()
                for key, lst, q, seed in (("titles", "test", 10_000, s6.SEED + 20), ("institutions", "institutions", 5_000, s6.SEED + 21),
                                          ("journals", "journals", 5_000, s6.SEED + 22))]
    results: dict[str, dict] = {}
    for key, lst, variant, n_queries, seed in jobs:
        path = part_dir / f"{key}-{variant.replace('+', '_and_')}.json"
        if not path.exists():
            path.write_text(json.dumps(lookup(lst, variant, list(s6.SIZES), n_queries, seed), ensure_ascii=False) + "\n")
        results.setdefault(key, {})[variant] = json.loads(path.read_text())
        s0.log(split, key, variant, ": done")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 7, a million test titles and the OpenAlex names, read once" if split == "test"
                  else "stage 7's look, among the 100,000 validation titles"),
         "registered": split == "test", "split": split, "layers": {m: [l, low_layer(l)] for m, l in s6.bare_layers().items()},
         "k": K, "lists": results, "manifest": ex.manifest()}, indent=1, ensure_ascii=False) + "\n")
    s0.log("written:", out / "result.json", "- commit it before reading it" if split == "test" else "")


def guard(name: str):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ex.ROOT, capture_output=True, text=True)

    for path in (PREDICTIONS, BARS, CHOSEN):
        if git("ls-files", "--error-unmatch", str(path.relative_to(ex.ROOT))).returncode != 0:
            sys.exit(f"refusing: {path.name} is not committed")
    if (OUT / name).exists():
        sys.exit(f"refusing: {name} has been read already")


def summary(res: dict) -> dict:
    out = {}
    for key, variants in res["lists"].items():
        for variant, block in variants.items():
            c = s6.curves(block)
            tag = f"{key}|{variant}"
            out[f"{tag}|first"] = c["first"][-1]
            out[f"{tag}|ten"] = c["ten"][-1]
            out[f"{tag}|pooled"] = c["pooled_first"][-1]
            out[f"{tag}|lowest_pair"] = c["lowest_pair"][-1]
            out[f"{tag}|control"] = block["control_first"][-1]
            out[f"{tag}|misses_share_last_word"] = block["misses"]["nearest_shares_last_word"]
        if "mean" in variants and "last+mean" in variants:
            out[f"{key}|mean|first_minus_mix"] = s6.curves(variants["mean"])["first"][-1] - s6.curves(variants["last+mean"])["first"][-1]
        if "last" in variants:
            base = s6.curves(variants["last"])
            for variant, block in variants.items():
                if variant != "last":
                    c = s6.curves(block)
                    out[f"{key}|{variant}|first_minus_last"] = c["first"][-1] - base["first"][-1]
                    out[f"{key}|{variant}|pooled_minus_last_pooled"] = c["pooled_first"][-1] - base["pooled_first"][-1]
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    print(f"{res['split']}; layers (deep, shallow) {res['layers']}\n")
    for key, variants in res["lists"].items():
        any_block = next(iter(variants.values()))
        print(f"{key}: {any_block['names']} names, {any_block['queries']} queries; median of twenty pairs; first hit right by index size")
        print(f"  {'kind of key':30s}" + "".join(f"{n:>10,}" for n in any_block["sizes"]) + "   within ten   pooled   misses sharing last word")
        for variant, block in variants.items():
            c = s6.curves(block)
            print(f"  {variant:30s}" + "".join(f"{v:>10.3f}" for v in c["first"])
                  + f"   {c['ten'][-1]:>8.3f}   {c['pooled_first'][-1]:>6.3f}   {block['misses']['nearest_shares_last_word']:.2f}")
        print()
    if res["split"] != "test":
        best = max((v for v in res["lists"]["titles"]), key=lambda v: got[f"titles|{v}|first"])
        block = res["lists"]["titles"][best]
        print(f"misses of the best ({best}), one pair of models:")
        for x, y in block["misses"]["examples"][:12]:
            print(f"      {x!r}  ->  {y!r}")
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:58s} {v:8.4f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fit":
        cmd_fit()
    elif cmd == "index":
        cmd_index()
    elif cmd == "look":
        evaluate("look", "val")
    elif cmd == "read":
        evaluate(sys.argv[2], "test")
    elif cmd == "judge":
        cmd_judge(sys.argv[2])
    else:
        sys.exit(__doc__)
