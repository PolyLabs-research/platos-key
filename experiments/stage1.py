"""Stage 1: the map. Where are two networks alike, and is being alike enough?

    python -m experiments.stage1 likeness    measures that never run a model, for every pair of layers
    python -m experiments.stage1 compare     the measures set against transfer (stage 0's validation scan)
    python -m experiments.stage1 bands       which principal components carry a swap
    python -m experiments.stage1 relations   by kind of fact; and a rotation fitted WITHOUT a kind of fact
    python -m experiments.stage1 lookup      the rotation as a search: does a mapped key find its counterpart?
    python -m experiments.stage1 lookup-relations   the same by kind of fact
    python -m experiments.stage1 alt-templates | alt-extract | lookup-prompts   the same, asked in other words

A look: training and validation facts only, the test facts are not touched, and
nothing here is a registered claim.
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import torch

from experiments import stage0 as s0
from platos_key import experiment as ex
from platos_key import facts as facts_mod
from platos_key import likeness, maps

OUT = ex.ROOT / "docs" / "data" / "stage1"
WORK = ex.DATA / "stage1"
K_NEAR = 10
BANDS = ((0, 16), (16, 64), (64, 256), (256, None))
FOLDS = 5
MEASURES = ("cka", "mknn", "mknn_centred", "procrustes", "explained", "cosine", "lookup")


# ---- likeness ----------------------------------------------------------------

def likeness_pair(a: ex.Store, b: ex.Store, fact_list) -> dict[str, np.ndarray]:
    """Every measure for every pair of layers. Arrays are (layers of a, layers of b).
    The measures that need a fit are filled on stage 0's grid only (NaN elsewhere),
    with the same rotation stage 0's grid used (the top ``s0.COARSE`` components),
    and the two scored on held-out facts are given for both directions."""
    usable = s0.usable_for([a, b])
    train = s0.rows_of(fact_list, usable, "train")
    val = s0.rows_of(fact_list, usable, "val")
    la_all, lb_all = range(a.n_layers), range(b.n_layers)
    shape = (a.n_layers, b.n_layers)
    out = {m: np.full(shape, np.nan) for m in ("cka", "mknn", "mknn_centred", "procrustes",
                                                "explained_ab", "cosine_ab", "explained_ba", "cosine_ba")}
    gram, near, near_c = {}, {}, {}
    for store, layers in ((a, la_all), (b, lb_all)):
        for l in layers:
            z = store.take(train, l)
            gram[(store.name, l)] = likeness.gram(z)
            near[(store.name, l)] = likeness.neighbours(z, K_NEAR)
            near_c[(store.name, l)] = likeness.neighbours(z, K_NEAR, centred=True)
        ex.pace()
    for la in la_all:
        for lb in lb_all:
            out["cka"][la, lb] = likeness.cka(gram[(a.name, la)], gram[(b.name, lb)])
            out["mknn"][la, lb] = likeness.mutual_knn(near[(a.name, la)], near[(b.name, lb)])
            out["mknn_centred"][la, lb] = likeness.mutual_knn(near_c[(a.name, la)], near_c[(b.name, lb)])
    del gram, near, near_c
    ga, gb = s0.grid(a.n_layers), s0.grid(b.n_layers)
    base_a, base_b = s0.bases(a, train, ga), s0.bases(b, train, gb)
    val_a = {l: a.take(val, l) for l in ga}
    val_b = {l: b.take(val, l) for l in gb}
    for la in ga:
        for lb in gb:
            fit = maps.fit_bases(base_a[la], base_b[lb], s0.COARSE)
            back = maps.fit_bases(base_b[lb], base_a[la], s0.COARSE)
            out["procrustes"][la, lb] = likeness.procrustes(base_a[la], base_b[lb], s0.COARSE)
            out["explained_ab"][la, lb] = likeness.explained(fit, val_a[la], val_b[lb])
            out["cosine_ab"][la, lb] = likeness.cosine(fit, val_a[la], val_b[lb])
            out["explained_ba"][la, lb] = likeness.explained(back, val_b[lb], val_a[la])
            out["cosine_ba"][la, lb] = likeness.cosine(back, val_b[lb], val_a[la])
        ex.pace()
    out["train_facts"], out["val_facts"] = np.array(len(train)), np.array(len(val))
    return out


def cmd_likeness():
    fact_list = facts_mod.all_facts()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    (WORK / "likeness").mkdir(parents=True, exist_ok=True)
    for a, b in itertools.combinations(ex.MODELS, 2):
        path = WORK / "likeness" / f"{ex.SHORT[a]}__{ex.SHORT[b]}.npz"
        if path.exists():
            continue
        res = likeness_pair(stores[a], stores[b], fact_list)
        np.savez(path, **res)
        s0.log(ex.SHORT[a], ex.SHORT[b], "facts", int(res["train_facts"]), "cka max", f"{np.nanmax(res['cka']):.3f}",
               "mknn max", f"{np.nanmax(res['mknn']):.3f}", f"{ex.temperature():.0f} C")


def measures_for(donor: str, recipient: str) -> dict[str, np.ndarray]:
    """Each measure as (donor layer, recipient layer) for an ordered pair."""
    first, second = (donor, recipient) if ex.MODELS.index(donor) < ex.MODELS.index(recipient) else (recipient, donor)
    z = np.load(WORK / "likeness" / f"{ex.SHORT[first]}__{ex.SHORT[second]}.npz")
    flip = first != donor
    out = {}
    for m in ("cka", "mknn", "mknn_centred", "procrustes"):
        out[m] = z[m].T if flip else z[m]
    for m in ("explained", "cosine"):
        out[m] = z[m + "_ba"].T if flip else z[m + "_ab"]
    z, flip = lookup_file(donor, recipient)
    out["lookup"] = z["top1_ba"].T if flip else z["top1_ab"]
    return out


# ---- compare -----------------------------------------------------------------

def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def cmd_compare():
    found = s0.scans()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    rows = []
    for (donor, recipient), res in sorted(found.items()):
        la_n, lb_n = stores[donor].n_layers, stores[recipient].n_layers
        transfer = np.full((la_n, lb_n), np.nan)
        for la, lb, v in res["cells"]:
            transfer[la, lb] = v
        grid_mask = np.zeros_like(transfer, dtype=bool)
        grid_mask[np.ix_(s0.grid(la_n), s0.grid(lb_n))] = True
        meas = measures_for(donor, recipient)
        best = np.unravel_index(np.nanargmax(np.where(grid_mask, transfer, np.nan)), transfer.shape)
        row = {"donor": donor, "recipient": recipient, "best_cell": [int(best[0]), int(best[1])],
               "best_transfer": float(transfer[best]), "best_depth": [best[0] / la_n, best[1] / lb_n],
               "self_swap_best": float(max(res["self_swap"])), "measures": {}}
        for m, arr in meas.items():
            vals = np.where(grid_mask, arr, np.nan)
            pick = np.unravel_index(np.nanargmax(vals), vals.shape)
            # the same choice with the trivial corner taken away: layer 0 against layer 0
            inner = vals.copy()
            inner[0, :] = np.nan
            inner[:, 0] = np.nan
            pick_in = np.unravel_index(np.nanargmax(inner), inner.shape)
            row["measures"][m] = {
                "picks": [int(pick[0]), int(pick[1])], "picks_depth": [pick[0] / la_n, pick[1] / lb_n],
                "transfer_at_pick": float(transfer[pick]),
                "picks_without_layer0": [int(pick_in[0]), int(pick_in[1])],
                "transfer_at_pick_without_layer0": float(transfer[pick_in]),
                "value_at_pick": float(arr[pick]), "value_at_best_transfer": float(arr[best]),
                "rank_agreement": spearman(arr[grid_mask], transfer[grid_mask]),
            }
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compare.json").write_text(json.dumps(
        {"what": "each likeness measure set against validation transfer accuracy over stage 0's grid of layers",
         "pairs": rows, "manifest": ex.manifest()}, indent=1) + "\n")
    print(f"{'pair':22s} best cell  transfer |" + "".join(f" {m:>13s}" for m in MEASURES))
    for r in rows:
        name = f"{ex.SHORT[r['donor']]} -> {ex.SHORT[r['recipient']]}"
        print(f"{name:22s} {r['best_cell'][0]:2d}>{r['best_cell'][1]:2d}      {r['best_transfer']:.3f}   |"
              + "".join(f" {r['measures'][m]['transfer_at_pick']:.2f} ({r['measures'][m]['rank_agreement']:+.2f})" for m in MEASURES))
    print("\nmedian over pairs: transfer at the layers each measure picks / the same without layer 0 / rank agreement")
    print(f"  {'chosen by transfer':14s} {np.median([r['best_transfer'] for r in rows]):.3f}")
    for m in MEASURES:
        print(f"  {m:14s} {np.median([r['measures'][m]['transfer_at_pick'] for r in rows]):.3f}"
              f"   {np.median([r['measures'][m]['transfer_at_pick_without_layer0'] for r in rows]):.3f}"
              f"   {np.median([r['measures'][m]['rank_agreement'] for r in rows]):+.2f}"
              f"   picks recipient depth {np.median([r['measures'][m]['picks_depth'][1] for r in rows]):.2f}")
    print(f"  best transfer sits at recipient depth {np.median([r['best_depth'][1] for r in rows]):.2f},"
          f" donor depth {np.median([r['best_depth'][0] for r in rows]):.2f}")


# ---- bands -------------------------------------------------------------------

def band_names(rank: int) -> list[tuple[str, int, int]]:
    out = [(f"{lo}-{hi if hi else rank}", lo, hi if hi else rank) for lo, hi in BANDS if lo < rank]
    return out


def cmd_bands():
    """Swap only part of a key: one band of the recipient's principal components
    (taken from its training keys at the swap layer), the rest left as it was."""
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    found = s0.scans()
    rows = []
    for recipient in ex.MODELS:
        lm = s0.load(recipient)
        enc = ex.encode_all(lm, fact_list, template_of)
        b = stores[recipient]
        for donor in [m for m in ex.MODELS if m != recipient]:
            a = stores[donor]
            la, lb = found[(donor, recipient)]["best"]
            usable = s0.usable_for([a, b])
            train = s0.rows_of(fact_list, usable, "train")
            donors, hosts = ex.draw_pairs(fact_list, usable, b.answer_tok, "val", ex.seed_for(donor, recipient, "val"))
            ids, mask, cols = ex.host_tensors(lm, enc, hosts)
            want = b.answer_tok[donors]
            base_a, base_b = maps.basis(a.take(train, la)), maps.basis(b.take(train, lb))
            own_host = b.take(hosts, lb).to(torch.float64)
            sources = {"rotation": maps.fit_bases(base_a, base_b)(a.take(donors, la)),
                       "self": b.take(donors, lb).to(torch.float64)}
            rank = len(base_b.s)
            row = {"donor": donor, "recipient": recipient, "layers": [int(la), int(lb)], "swaps": int(len(donors)),
                   "rank": rank, "spread_share": {}, "only": {}, "all_but": {}, "top": {}}
            total = float((base_b.s ** 2).sum())
            for name, lo, hi in band_names(rank):
                proj = base_b.v[:, lo:hi]
                row["spread_share"][name] = float((base_b.s[lo:hi] ** 2).sum()) / total
                for kind, new in sources.items():
                    diff = new - own_host
                    inside = (diff @ proj) @ proj.T
                    only = s0.accuracy(lm, ids, mask, cols, lb, own_host + inside, want)
                    all_but = s0.accuracy(lm, ids, mask, cols, lb, new - inside, want)
                    top = s0.accuracy(lm, ids, mask, cols, lb, own_host + (diff @ base_b.v[:, :hi]) @ base_b.v[:, :hi].T, want)
                    row["only"].setdefault(name, {})[kind] = only
                    row["all_but"].setdefault(name, {})[kind] = all_but
                    row["top"].setdefault(str(hi), {})[kind] = top
            row["whole"] = {kind: s0.accuracy(lm, ids, mask, cols, lb, new, want) for kind, new in sources.items()}
            # everything the training keys do not span (meaningful for the self-swap only:
            # a mapped key has nothing there but the recipient's mean)
            diff = sources["self"] - own_host
            outside = diff - (diff @ base_b.v) @ base_b.v.T
            row["only"]["outside"] = {"self": s0.accuracy(lm, ids, mask, cols, lb, own_host + outside, want)}
            rows.append(row)
            s0.log(ex.SHORT[donor], "->", ex.SHORT[recipient], "whole", {k: round(v, 3) for k, v in row["whole"].items()},
                   "only", {n: round(v["rotation"], 3) for n, v in row["only"].items() if "rotation" in v})
        lm.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bands.json").write_text(json.dumps(
        {"what": "validation transfer when only a band of the recipient's principal components is swapped",
         "bands": [list(b) for b in BANDS], "pairs": rows, "manifest": ex.manifest()}, indent=1) + "\n")


# ---- relations ---------------------------------------------------------------

def folds(fact_list) -> dict[str, int]:
    """Every training or validation subject's fold, by a seeded shuffle."""
    subjects = sorted({f.subject for f in fact_list if f.split in ("train", "val")})
    order = np.random.default_rng(11).permutation(len(subjects))
    return {subjects[i]: int(k % FOLDS) for k, i in enumerate(order)}


def relations_pair(lm, enc, a: ex.Store, b: ex.Store, layers, fact_list, fold_of) -> dict:
    la, lb = layers
    usable = s0.usable_for([a, b])
    build = np.array([f.index for f in fact_list if f.split in ("train", "val") and usable[f.index]])
    fold = np.array([fold_of[fact_list[i].subject] for i in build])
    relation = np.array([fact_list[i].relation for i in build])
    pool = np.zeros(len(fact_list), dtype=bool)
    pool[build] = True
    donors, hosts = [], []
    for split in ("train", "val"):
        d, h = ex.draw_pairs(fact_list, pool, b.answer_tok, split, ex.seed_for(a.name, b.name, "relations", split))
        donors.append(d)
        hosts.append(h)
    donors, hosts = np.concatenate(donors), np.concatenate(hosts)
    ids, mask, cols = ex.host_tensors(lm, enc, hosts)
    want = b.answer_tok[donors]
    d_fold = np.array([fold_of[fact_list[i].subject] for i in donors])
    d_rel = np.array([fact_list[i].relation for i in donors])
    keys_a = a.take(donors, la)

    def run(fit_rows: np.ndarray, which: np.ndarray) -> np.ndarray:
        """Swaps ``which`` (positions among the swaps) with a rotation fitted on ``fit_rows``."""
        fit = maps.fit_bases(maps.basis(a.take(fit_rows, la)), maps.basis(b.take(fit_rows, lb)))
        sel = torch.from_numpy(which).to(lm.device)
        said = lm.swapped(ids[sel], mask[sel], cols[sel], lb, fit(keys_a[sel]).to(torch.float32))[:, 0]
        return said == want[which]

    folded = np.zeros(len(donors), dtype=bool)
    for k in range(FOLDS):
        folded[d_fold == k] = run(build[fold != k], np.flatnonzero(d_fold == k))
    self_hit = lm.swapped(ids, mask, cols, lb, b.take(donors, lb))[:, 0] == want
    left_out = np.zeros(len(donors), dtype=bool)
    fitted_without = {}
    for rel in sorted(set(d_rel)):
        its_subjects = {fact_list[i].subject for i in build[relation == rel]}
        keep = np.array([fact_list[i].relation != rel and fact_list[i].subject not in its_subjects for i in build])
        left_out[d_rel == rel] = run(build[keep], np.flatnonzero(d_rel == rel))
        fitted_without[rel] = int(keep.sum())
    by_rel = {rel: {"swaps": int((d_rel == rel).sum()),
                    "self": float(self_hit[d_rel == rel].mean()),
                    "folded": float(folded[d_rel == rel].mean()),
                    "relation_left_out": float(left_out[d_rel == rel].mean()),
                    "facts_in_left_out_fit": fitted_without[rel]}
              for rel in sorted(set(d_rel))}
    return {"donor": a.name, "recipient": b.name, "layers": [int(la), int(lb)],
            "swaps": int(len(donors)), "facts": int(len(build)),
            "self": float(self_hit.mean()), "folded": float(folded.mean()),
            "relation_left_out": float(left_out.mean()), "by_relation": by_rel}


def cmd_relations():
    """By kind of fact, with every training and validation fact scored once by
    a rotation fitted without it (five folds by subject); and the same with the
    rotation fitted without the fact's whole RELATION and without any subject
    that relation has."""
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    found = s0.scans()
    fold_of = folds(fact_list)
    (WORK / "relations").mkdir(parents=True, exist_ok=True)
    for recipient in ex.MODELS:
        pending = [d for d in ex.MODELS if d != recipient
                   and not (WORK / "relations" / f"{ex.SHORT[d]}__{ex.SHORT[recipient]}.json").exists()]
        if not pending:
            continue
        lm = s0.load(recipient)
        enc = ex.encode_all(lm, fact_list, template_of)
        for donor in pending:
            row = relations_pair(lm, enc, stores[donor], stores[recipient], found[(donor, recipient)]["best"],
                                 fact_list, fold_of)
            (WORK / "relations" / f"{ex.SHORT[donor]}__{ex.SHORT[recipient]}.json").write_text(json.dumps(row) + "\n")
            s0.log(ex.SHORT[donor], "->", ex.SHORT[recipient], "swaps", row["swaps"], "self", f"{row['self']:.3f}",
                   "folded", f"{row['folded']:.3f}", "relation left out", f"{row['relation_left_out']:.3f}")
        lm.close()
    rows = [json.loads((WORK / "relations" / f"{ex.SHORT[d]}__{ex.SHORT[r]}.json").read_text())
            for d, r in sorted(itertools.permutations(ex.MODELS, 2))]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "relations.json").write_text(json.dumps(
        {"what": "transfer by relation on training and validation facts, the rotation fitted without the fact"
                 " (five folds by subject) and without the fact's relation", "pairs": rows,
         "manifest": ex.manifest()}, indent=1) + "\n")


# ---- lookup ------------------------------------------------------------------
#
# The rotation used as a SEARCH: map a donor's key into the recipient's space
# and rank the recipient's own keys by how near they are. No model is run.

def hit_rates(rank: torch.Tensor) -> tuple[float, float]:
    return float((rank == 0).double().mean()), float((rank < 10).double().mean())


def subject_labels(fact_list, facts: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """A number for each fact's subject. A lookup is right when its first hit
    is about the query's SUBJECT; see ``likeness.rank_of_same``."""
    number: dict[str, int] = {}
    return torch.tensor([number.setdefault(fact_list[i].subject, len(number)) for i in facts], device=device)


def lookup_pair(a: ex.Store, b: ex.Store, found, fact_list) -> dict[str, np.ndarray]:
    """For a pair of models, both directions, every cell of stage 0's grid: of
    the 980 validation facts (whether or not the models recall them), the share
    whose mapped key has a key of its own subject as the nearest, and among the
    ten nearest. The grid's rotation (top ``s0.COARSE`` components), fitted on
    the training facts both recall, as in stage 0."""
    usable = s0.usable_for([a, b])
    train = s0.rows_of(fact_list, usable, "train")
    val = np.array([f.index for f in fact_list if f.split == "val"])
    labels = subject_labels(fact_list, val)
    ga, gb = s0.grid(a.n_layers), s0.grid(b.n_layers)
    base_a, base_b = s0.bases(a, train, ga), s0.bases(b, train, gb)
    val_a = {l: a.take(val, l).to(torch.float64) for l in ga}
    val_b = {l: b.take(val, l).to(torch.float64) for l in gb}
    shape = (a.n_layers, b.n_layers)
    out = {k: np.full(shape, np.nan) for k in ("top1_ab", "top10_ab", "top1_ba", "top10_ba")}
    for la in ga:
        for lb in gb:
            fit = maps.fit_bases(base_a[la], base_b[lb], s0.COARSE)
            out["top1_ab"][la, lb], out["top10_ab"][la, lb] = hit_rates(
                likeness.rank_of_same(fit(val_a[la]) - fit.mu_b, val_b[lb] - fit.mu_b, labels))
            back = maps.fit_bases(base_b[lb], base_a[la], s0.COARSE)
            out["top1_ba"][la, lb], out["top10_ba"][la, lb] = hit_rates(
                likeness.rank_of_same(back(val_b[lb]) - back.mu_b, val_a[la] - back.mu_b, labels))
        ex.pace()
    # at the layers stage 0 read each direction at, with the full rotation and its scrambled control
    for key, (x, y) in (("ab", (a, b)), ("ba", (b, a))):
        lx, ly = found[(x.name, y.name)]["best"]
        bx, by = maps.basis(x.take(train, lx)), maps.basis(y.take(train, ly))
        qx, cy = x.take(val, lx).to(torch.float64), y.take(val, ly).to(torch.float64)
        for name, fit in (("full", maps.fit_bases(bx, by)), ("shuffled", maps.fit_bases(maps.shuffled(bx, 7), by))):
            out[f"{name}_{key}"] = np.array(hit_rates(likeness.rank_of_same(fit(qx) - fit.mu_b, cy - fit.mu_b, labels)))
            out[f"{name}_exact_{key}"] = np.array(hit_rates(likeness.rank_of_own(fit(qx) - fit.mu_b, cy - fit.mu_b)))
    out["candidates"] = np.array(len(val))
    return out


def cmd_lookup():
    fact_list = facts_mod.all_facts()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    found = s0.scans()
    (WORK / "lookup").mkdir(parents=True, exist_ok=True)
    for a, b in itertools.combinations(ex.MODELS, 2):
        path = WORK / "lookup" / f"{ex.SHORT[a]}__{ex.SHORT[b]}.npz"
        if path.exists():
            continue
        res = lookup_pair(stores[a], stores[b], found, fact_list)
        np.savez(path, **res)
        s0.log(ex.SHORT[a], ex.SHORT[b], "first hit right, at stage 0's layers:", f"{res['full_ab'][0]:.3f}",
               f"{res['full_ba'][0]:.3f}", "| best on the grid:", f"{np.nanmax(res['top1_ab']):.3f}",
               f"{np.nanmax(res['top1_ba']):.3f}", f"{ex.temperature():.0f} C")
    rows = []
    for donor, recipient in sorted(itertools.permutations(ex.MODELS, 2)):
        z, flip = lookup_file(donor, recipient)
        key = "ba" if flip else "ab"
        top1 = z["top1_" + key].T if flip else z["top1_" + key]
        best = np.unravel_index(np.nanargmax(top1), top1.shape)
        la, lb = found[(donor, recipient)]["best"]
        rows.append({"donor": donor, "recipient": recipient, "candidates": int(z["candidates"]),
                     "stage0_layers": [int(la), int(lb)],
                     "first_hit_right": float(z["full_" + key][0]), "right_in_ten": float(z["full_" + key][1]),
                     "first_hit_the_very_fact": float(z["full_exact_" + key][0]),
                     "shuffled_first_hit_right": float(z["shuffled_" + key][0]),
                     "grid_best_layers": [int(best[0]), int(best[1])],
                     "grid_best_depth": [best[0] / top1.shape[0], best[1] / top1.shape[1]],
                     "grid_best_first_hit_right": float(top1[best])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lookup.json").write_text(json.dumps(
        {"what": "the rotation as a search among the validation facts: is a mapped key's nearest neighbour a key"
                 " of the same subject? At the layers stage 0 read at (full rotation) and the best cell of the"
                 " grid. 'the very fact' asks for the same subject AND relation, which two facts with one key"
                 " cannot both meet",
         "pairs": rows, "manifest": ex.manifest()}, indent=1) + "\n")
    med = lambda k: float(np.median([r[k] for r in rows]))
    print(f"first hit right, median of 20: {med('first_hit_right'):.3f}; in the first ten {med('right_in_ten'):.3f};"
          f" scrambled {med('shuffled_first_hit_right'):.4f}; best cell of the grid {med('grid_best_first_hit_right'):.3f}"
          f" at donor depth {np.median([r['grid_best_depth'][0] for r in rows]):.2f},"
          f" recipient depth {np.median([r['grid_best_depth'][1] for r in rows]):.2f}")


def lookup_file(donor: str, recipient: str):
    first, second = (donor, recipient) if ex.MODELS.index(donor) < ex.MODELS.index(recipient) else (recipient, donor)
    return np.load(WORK / "lookup" / f"{ex.SHORT[first]}__{ex.SHORT[second]}.npz"), first != donor


def cmd_lookup_relations():
    """Lookup by kind of fact. Every training and validation fact is looked up
    once, with a rotation fitted without it (five folds by subject), among the
    facts of its own fold, at the layers stage 0 read at."""
    fact_list = facts_mod.all_facts()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    found = s0.scans()
    fold_of = folds(fact_list)
    build_all = np.array([f.index for f in fact_list if f.split in ("train", "val")])
    fold_all = np.array([fold_of[fact_list[i].subject] for i in build_all])
    rel_all = np.array([fact_list[i].relation for i in build_all])
    rows = []
    for donor, recipient in sorted(itertools.permutations(ex.MODELS, 2)):
        a, b = stores[donor], stores[recipient]
        la, lb = found[(donor, recipient)]["best"]
        usable = s0.usable_for([a, b])
        rank = np.zeros(len(build_all), dtype=np.int64)
        same_rel = np.zeros(len(build_all), dtype=bool)
        for k in range(FOLDS):
            fit_rows = build_all[(fold_all != k) & usable[build_all]]
            fit = maps.fit_bases(maps.basis(a.take(fit_rows, la)), maps.basis(b.take(fit_rows, lb)))
            inside = np.flatnonzero(fold_all == k)
            q = fit(a.take(build_all[inside], la)) - fit.mu_b
            c = b.take(build_all[inside], lb).to(torch.float64) - fit.mu_b
            rank[inside] = likeness.rank_of_same(q, c, subject_labels(fact_list, build_all[inside])).cpu().numpy()
            sim = torch.nn.functional.normalize(q, dim=1) @ torch.nn.functional.normalize(c, dim=1).T
            same_rel[inside] = rel_all[inside][sim.argmax(1).cpu().numpy()] == rel_all[inside]
            ex.pace()
        both = usable[build_all]
        by_rel = {}
        for rel in sorted(set(rel_all)):
            m = rel_all == rel
            by_rel[rel] = {"facts": int(m.sum()), "first_hit_right": float((rank[m] == 0).mean()),
                           "right_in_ten": float((rank[m] < 10).mean()),
                           "first_hit_same_relation": float(same_rel[m].mean()),
                           "first_hit_right_recalled": float((rank[m & both] == 0).mean()) if (m & both).any() else None,
                           "recalled_by_both": int((m & both).sum())}
        rows.append({"donor": donor, "recipient": recipient, "layers": [int(la), int(lb)],
                     "facts": int(len(build_all)), "candidates_per_fold": int(len(build_all) // FOLDS),
                     "first_hit_right": float((rank == 0).mean()), "right_in_ten": float((rank < 10).mean()),
                     "first_hit_right_recalled": float((rank[both] == 0).mean()),
                     "first_hit_right_not_recalled": float((rank[~both] == 0).mean()),
                     "first_hit_same_relation": float(same_rel.mean()), "by_relation": by_rel})
        s0.log(ex.SHORT[donor], "->", ex.SHORT[recipient], "first hit right", f"{rows[-1]['first_hit_right']:.3f}",
               "in ten", f"{rows[-1]['right_in_ten']:.3f}")
    answers = {}
    for f in fact_list:
        answers.setdefault(f.relation, set()).add(f.answer.lower())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lookup_relations.json").write_text(json.dumps(
        {"what": "lookup by relation: every training and validation fact looked up once among the facts of its fold"
                 " (about 1,550), with a rotation fitted without that fold; right = the first hit is about the"
                 " query's subject",
         "distinct_answers": {r: len(v) for r, v in sorted(answers.items())}, "pairs": rows,
         "manifest": ex.manifest()}, indent=1) + "\n")


# ---- lookup in other words ---------------------------------------------------

ALT_TEMPLATES = ex.TEMPLATES.with_name("templates_alt.json")
ALT = ex.DATA / "keys-alt"


def cmd_alt_templates():
    """A second prompt for each relation that has one: the best of the others,
    by the same count stage 0's choice used (training facts, five models)."""
    table = json.loads((s0.OUT / "templates.json").read_text())
    chosen, alt = table["chosen"], {}
    for rel, by_template in table["table"].items():
        others = {t: float(np.mean([v[m] for m in ex.MODELS])) for t, v in by_template.items() if t != chosen[rel]}
        if others:
            alt[rel] = max(others, key=lambda t: (others[t], -list(others).index(t)))
    ALT_TEMPLATES.write_text(json.dumps(alt, indent=1) + "\n")
    for rel in chosen:
        print(f"{rel:32s} {chosen[rel]!r:62s} {alt.get(rel, '-')!r}")


def needed_layers(found) -> dict[str, list[int]]:
    """For each model, the layers stage 0 read it at, as donor or as recipient."""
    out = {m: set() for m in ex.MODELS}
    for (donor, recipient), res in found.items():
        out[donor].add(res["best"][0])
        out[recipient].add(res["best"][1])
    return {m: sorted(v) for m, v in out.items()}


def cmd_alt_extract():
    """Each model's keys under the second prompt, at the layers needed only."""
    fact_list = facts_mod.all_facts()
    alt = json.loads(ALT_TEMPLATES.read_text())
    members = [f for f in fact_list if f.relation in alt]
    layers = needed_layers(s0.scans())
    for name in ex.MODELS:
        d = ALT / ex.SHORT[name]
        if (d / "meta.npz").exists():
            continue
        lm = s0.load(name)
        enc = ex.encode_all(lm, members, alt)
        keys, top1, _ = lm.keys_and_answers(enc, batch_size=128)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "keys.npy", keys[:, layers[name]])
        ans = np.array([e.answer_tok for e in enc])
        np.savez(d / "meta.npz", layers=np.array(layers[name]), facts=np.array([f.index for f in members]),
                 top1=top1, answer_tok=ans, key_pos=np.array([e.key_pos for e in enc]))
        s0.log(name, "second prompt: facts", len(members), "layers", layers[name],
               "recalled", int(((ans >= 0) & (top1 == ans)).sum()))
        lm.close()


class AltStore:
    def __init__(self, name: str):
        d = ALT / ex.SHORT[name]
        meta = np.load(d / "meta.npz")
        self.keys = np.load(d / "keys.npy", mmap_mode="r")
        self.layers = [int(l) for l in meta["layers"]]
        self.row_of = {int(f): i for i, f in enumerate(meta["facts"])}

    def take(self, facts: np.ndarray, layer: int) -> torch.Tensor:
        rows = np.array([self.row_of[int(f)] for f in facts])
        return ex.to_device(np.ascontiguousarray(self.keys[:, self.layers.index(layer)][rows]))


def cmd_lookup_prompts():
    """Does lookup find a fact asked in other words? At the layers stage 0 read
    at, with stage 0's rotation (fitted on the FIRST prompt's training keys),
    among the validation facts that have a second prompt."""
    fact_list = facts_mod.all_facts()
    alt = json.loads(ALT_TEMPLATES.read_text())
    first = ex.chosen_templates()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    alts = {m: AltStore(m) for m in ex.MODELS}
    found = s0.scans()
    val = np.array([f.index for f in fact_list if f.split == "val" and f.relation in alt])
    rel = np.array([fact_list[i].relation for i in val])
    labels = subject_labels(fact_list, val)

    def rank(q, c):
        return likeness.rank_of_same(q, c, labels)

    rows = []
    for donor, recipient in sorted(itertools.permutations(ex.MODELS, 2)):
        a, b = stores[donor], stores[recipient]
        la, lb = found[(donor, recipient)]["best"]
        train = s0.rows_of(fact_list, s0.usable_for([a, b]), "train")
        fit = maps.fit_bases(maps.basis(a.take(train, la)), maps.basis(b.take(train, lb)))
        a1, a2 = a.take(val, la).to(torch.float64), alts[donor].take(val, la).to(torch.float64)
        b1, b2 = b.take(val, lb).to(torch.float64), alts[recipient].take(val, lb).to(torch.float64)
        ranks = {
            "same_words": rank(fit(a1) - fit.mu_b, b1 - fit.mu_b),
            "asked_in_other_words": rank(fit(a2) - fit.mu_b, b1 - fit.mu_b),
            "both_in_other_words": rank(fit(a2) - fit.mu_b, b2 - fit.mu_b),
            "recipient_alone_other_words": rank(b2 - fit.mu_b, b1 - fit.mu_b),
            "donor_alone_other_words": rank(a2 - fit.mu_a, a1 - fit.mu_a),
        }
        row = {"donor": donor, "recipient": recipient, "layers": [int(la), int(lb)], "candidates": int(len(val))}
        for name, r in ranks.items():
            r = r.cpu().numpy()
            row[name] = {"first_hit_right": float((r == 0).mean()), "right_in_ten": float((r < 10).mean()),
                         "by_relation": {x: float((r[rel == x] == 0).mean()) for x in sorted(set(rel))}}
        rows.append(row)
        s0.log(ex.SHORT[donor], "->", ex.SHORT[recipient],
               {k: round(v["first_hit_right"], 3) for k, v in row.items() if isinstance(v, dict)})
        ex.pace()

    def place(template: str) -> str:
        return "first" if template.startswith("{}") else "after other words"

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lookup_prompts.json").write_text(json.dumps(
        {"what": "lookup when the query is the same fact under a second prompt; validation facts; right = the"
                 " first hit is about the query's subject",
         "prompts": {r: {"first": first[r], "second": alt[r], "subject_in_first": place(first[r]),
                         "subject_in_second": place(alt[r]), "facts": int((rel == r).sum())} for r in sorted(alt)},
         "pairs": rows, "manifest": ex.manifest()}, indent=1) + "\n")
    for name in ("same_words", "asked_in_other_words", "both_in_other_words", "recipient_alone_other_words",
                 "donor_alone_other_words"):
        vals = [r[name]["first_hit_right"] for r in rows]
        print(f"{name:30s} first hit right: median {np.median(vals):.3f} (range {min(vals):.3f}-{max(vals):.3f});"
              f" in ten: {np.median([r[name]['right_in_ten'] for r in rows]):.3f}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"likeness": cmd_likeness, "compare": cmd_compare, "bands": cmd_bands, "relations": cmd_relations,
     "lookup": cmd_lookup, "lookup-relations": cmd_lookup_relations, "alt-templates": cmd_alt_templates,
     "alt-extract": cmd_alt_extract, "lookup-prompts": cmd_lookup_prompts}.get(cmd, lambda: sys.exit(__doc__))()
