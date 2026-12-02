"""Stage 1: the map. Where are two networks alike, and is being alike enough?

    python -m experiments.stage1 likeness    measures that never run a model, for every pair of layers
    python -m experiments.stage1 compare     the measures set against transfer (stage 0's validation scan)
    python -m experiments.stage1 bands       which principal components carry a swap
    python -m experiments.stage1 relations   by kind of fact; and a rotation fitted WITHOUT a kind of fact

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
MEASURES = ("cka", "mknn", "mknn_centred", "procrustes", "explained", "cosine")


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

def cmd_relations():
    """By kind of fact, with every training and validation fact scored once by
    a rotation fitted without it (five folds by subject); and the same with the
    rotation fitted without the fact's whole RELATION and without any subject
    that relation has."""
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    found = s0.scans()
    subjects = sorted({f.subject for f in fact_list if f.split in ("train", "val")})
    order = np.random.default_rng(11).permutation(len(subjects))
    fold_of = {subjects[i]: int(k % FOLDS) for k, i in enumerate(order)}
    rows = []
    for recipient in ex.MODELS:
        lm = s0.load(recipient)
        enc = ex.encode_all(lm, fact_list, template_of)
        b = stores[recipient]
        for donor in [m for m in ex.MODELS if m != recipient]:
            a = stores[donor]
            la, lb = found[(donor, recipient)]["best"]
            usable = s0.usable_for([a, b])
            build = np.array([f.index for f in fact_list if f.split in ("train", "val") and usable[f.index]])
            fold = np.array([fold_of[fact_list[i].subject] for i in build])
            relation = np.array([fact_list[i].relation for i in build])
            # swaps among all building facts, drawn once
            pool = np.zeros(len(fact_list), dtype=bool)
            pool[build] = True
            donors, hosts = [], []
            for split in ("train", "val"):
                d, h = ex.draw_pairs(fact_list, pool, b.answer_tok, split, ex.seed_for(donor, recipient, "relations", split))
                donors.append(d)
                hosts.append(h)
            donors, hosts = np.concatenate(donors), np.concatenate(hosts)
            ids, mask, cols = ex.host_tensors(lm, enc, hosts)
            want = b.answer_tok[donors]
            d_fold = np.array([fold_of[fact_list[i].subject] for i in donors])
            d_rel = np.array([fact_list[i].relation for i in donors])
            keys_a = a.take(donors, la)

            def run(fit_rows: np.ndarray, sel: np.ndarray) -> np.ndarray:
                fit = maps.fit_bases(maps.basis(a.take(fit_rows, la)), maps.basis(b.take(fit_rows, lb)))
                said = lm.swapped(ids[sel], mask[sel], cols[sel], lb, fit(keys_a[sel]).to(torch.float32))[:, 0]
                return said == want[sel]

            folded = np.zeros(len(donors), dtype=bool)
            for k in range(FOLDS):
                sel = torch.from_numpy(np.flatnonzero(d_fold == k)).to(lm.device)
                folded[d_fold == k] = run(build[fold != k], sel)
            self_hit = lm.swapped(ids, mask, cols, lb, b.take(donors, lb))[:, 0] == want
            left_out = np.zeros(len(donors), dtype=bool)
            fitted_without = {}
            for rel in sorted(set(d_rel)):
                its_subjects = {fact_list[i].subject for i in build[relation == rel]}
                keep = np.array([fact_list[i].relation != rel and fact_list[i].subject not in its_subjects for i in build])
                sel = torch.from_numpy(np.flatnonzero(d_rel == rel)).to(lm.device)
                left_out[d_rel == rel] = run(build[keep], sel)
                fitted_without[rel] = int(keep.sum())
            by_rel = {rel: {"swaps": int((d_rel == rel).sum()),
                            "self": float(self_hit[d_rel == rel].mean()),
                            "folded": float(folded[d_rel == rel].mean()),
                            "relation_left_out": float(left_out[d_rel == rel].mean()),
                            "facts_in_left_out_fit": fitted_without[rel]}
                      for rel in sorted(set(d_rel))}
            rows.append({"donor": donor, "recipient": recipient, "layers": [int(la), int(lb)],
                         "swaps": int(len(donors)), "facts": int(len(build)),
                         "self": float(self_hit.mean()), "folded": float(folded.mean()),
                         "relation_left_out": float(left_out.mean()), "by_relation": by_rel})
            s0.log(ex.SHORT[donor], "->", ex.SHORT[recipient], "swaps", len(donors), "self", f"{self_hit.mean():.3f}",
                   "folded", f"{folded.mean():.3f}", "relation left out", f"{left_out.mean():.3f}")
        lm.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "relations.json").write_text(json.dumps(
        {"what": "transfer by relation on training and validation facts, the rotation fitted without the fact"
                 " (five folds by subject) and without the fact's relation", "pairs": rows,
         "manifest": ex.manifest()}, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"likeness": cmd_likeness, "compare": cmd_compare, "bands": cmd_bands,
     "relations": cmd_relations}.get(cmd, lambda: sys.exit(__doc__))()
