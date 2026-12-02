"""Stage 0: does the post's result hold on small models here?

    python -m experiments.stage0 templates   pick one prompt per relation (training facts only)
    python -m experiments.stage0 extract     save every model's keys and answers for every fact
    python -m experiments.stage0 scan        validation: transfer at each pair of layers
    python -m experiments.stage0 scan-report copy what the scan found into docs/data/stage0
    python -m experiments.stage0 recheck     scan two pairs again and compare number for number
    python -m experiments.stage0 pilot       the reading's code on the validation facts
    python -m experiments.stage0 read NAME   the test facts, once, at the layers validation chose

Building uses the training and validation facts. ``read`` refuses to run unless
the predictions are committed and the tree is clean.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from platos_key import experiment as ex
from platos_key import facts as facts_mod
from platos_key import maps
from platos_key.models import Lm

OUT = ex.ROOT / "docs" / "data" / "stage0"
SCAN = ex.DATA / "scan"
STRIDE = 2            # the validation grid takes every second layer, then looks closer
COARSE = 512          # components of the rotation used over the grid (the full one is used close up)
COMPONENTS = (16, 64, 256, 512)
NEW_TOKENS = 8        # for the stricter rule: the words generated must begin with the answer


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(name: str) -> Lm:
    lm = Lm(name)
    lm.after_batch = ex.pace
    return lm


# ---- templates ---------------------------------------------------------------

def cmd_templates():
    """One prompt per relation: the candidate most models complete correctly,
    judged on training facts only."""
    fact_list = facts_mod.all_facts()
    rels = facts_mod.relations()
    train = [f for f in fact_list if f.split == "train"]
    table: dict[str, dict[str, dict[str, float]]] = {r: {} for r in rels}
    for name in ex.MODELS + ex.WEAK:
        lm = load(name)
        for r, rel in rels.items():
            members = [f for f in train if f.relation == r]
            for template in facts_mod.templates(rel):
                enc = ex.encode_all(lm, members, {r: template})
                _, top1, _ = lm.keys_and_answers(enc, keys=False, batch_size=256)
                ans = np.array([e.answer_tok for e in enc])
                table[r].setdefault(template, {})[name] = float(np.mean((ans >= 0) & (top1 == ans)))
        log(name, "done")
        lm.close()
    chosen = {}
    for r in rels:
        mean = {t: float(np.mean([v[m] for m in ex.MODELS])) for t, v in table[r].items()}
        chosen[r] = max(mean, key=lambda t: (mean[t], -list(mean).index(t)))
    ex.TEMPLATES.write_text(json.dumps(chosen, indent=1) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "templates.json").write_text(json.dumps(
        {"what": "share of training facts each model completes with the answer's first token, per candidate prompt",
         "chosen": chosen, "table": table, "manifest": ex.manifest()}, indent=1) + "\n")
    for r in rels:
        log(f"{r:34s} {chosen[r]!r:60s}", " ".join(f"{table[r][chosen[r]][m]:.2f}" for m in ex.MODELS + ex.WEAK))


# ---- extract -----------------------------------------------------------------

def cmd_extract():
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    summary = {}
    for name in ex.MODELS + ex.WEAK:
        lm = load(name)
        enc = ex.encode_all(lm, fact_list, template_of)
        keys, top1, rank = lm.keys_and_answers(enc, batch_size=128)
        d = ex.keys_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "keys.npy", keys)
        ans = np.array([e.answer_tok for e in enc])
        np.savez(d / "meta.npz", top1=top1, rank=rank, answer_tok=ans,
                 key_pos=np.array([e.key_pos for e in enc]))
        recalled = (ans >= 0) & (top1 == ans)
        summary[name] = {
            "snapshot": ex.snapshot(name), "layers": lm.n_layers, "width": lm.width,
            "unusable": int((ans < 0).sum()),
            "recalled": {s: int(sum(recalled[f.index] for f in fact_list if f.split == s))
                         for s in ("train", "val", "test")},
            "recalled_by_relation": {r: [int(sum(recalled[f.index] for f in fact_list if f.relation == r)),
                                         int(sum(f.relation == r for f in fact_list))]
                                     for r in template_of},
        }
        log(name, "layers", lm.n_layers, "width", lm.width, "recalled", summary[name]["recalled"],
            "unusable", summary[name]["unusable"], f"{ex.temperature():.0f} C")
        lm.close()
    (OUT / "extract.json").write_text(json.dumps({"models": summary, "manifest": ex.manifest()}, indent=1) + "\n")


# ---- pieces shared by scan and read ------------------------------------------

def usable_for(stores: list[ex.Store]) -> np.ndarray:
    out = stores[0].recalled.copy()
    for s in stores[1:]:
        out &= s.recalled
    return out


def rows_of(fact_list, usable: np.ndarray, split: str) -> np.ndarray:
    return np.array([f.index for f in fact_list if f.split == split and usable[f.index]], dtype=np.int64)


def accuracy(lm: Lm, ids, mask, cols, layer: int, vectors: torch.Tensor, want: np.ndarray) -> float:
    said = lm.swapped(ids, mask, cols, layer, vectors.to(torch.float32))[:, 0]
    return float(np.mean(said == want))


def grid(n_layers: int) -> list[int]:
    return list(range(0, n_layers, STRIDE))


# ---- scan --------------------------------------------------------------------

def bases(store: ex.Store, rows: np.ndarray, layers) -> dict[int, maps.Basis]:
    out = {}
    for layer in layers:
        out[layer] = maps.basis(store.take(rows, layer))
        ex.pace()
    return out


def scan_one(lm_b: Lm, enc_b, a: ex.Store, b: ex.Store, fact_list) -> dict:
    """Donor a into recipient b, on validation facts.

    Two steps. Over the grid of layers (every second layer of each model) the
    rotation is fitted on the top ``COARSE`` principal components, which costs a
    tenth of the full fit. Then the post's full rotation is fitted at the best
    grid cell and its eight neighbours, and the best of those nine is the pair
    of layers this pair of models is read at.
    """
    usable = usable_for([a, b])
    train = rows_of(fact_list, usable, "train")
    donors, hosts = ex.draw_pairs(fact_list, usable, b.answer_tok, "val", ex.seed_for(a.name, b.name, "val"))
    ids, mask, cols = ex.host_tensors(lm_b, enc_b, hosts)
    want = b.answer_tok[donors]
    base_a: dict[int, maps.Basis] = {}
    base_b: dict[int, maps.Basis] = {}

    def cells(layers_a, layers_b, k) -> dict[tuple[int, int], float]:
        base_a.update(bases(a, train, [l for l in layers_a if l not in base_a]))
        base_b.update(bases(b, train, [l for l in layers_b if l not in base_b]))
        acc = {}
        for lb in layers_b:
            vecs = []
            for la in layers_a:
                vecs.append(maps.fit_bases(base_a[la], base_b[lb], k)(a.take(donors, la)).to(torch.float32))
                ex.pace()
            n = len(layers_a)
            said = lm_b.swapped(ids.repeat(n, 1), mask.repeat(n, 1), cols.repeat(n), lb,
                                torch.cat(vecs))[:, 0].reshape(n, -1)
            for la, row in zip(layers_a, said):
                acc[(la, lb)] = float(np.mean(row == want))
        return acc

    def top(acc):
        return max(acc, key=lambda key: (acc[key], -key[0], -key[1]))

    coarse = cells(grid(a.n_layers), grid(b.n_layers), COARSE)
    la0, lb0 = top(coarse)
    near_a = [l for l in (la0 - 1, la0, la0 + 1) if 0 <= l < a.n_layers]
    near_b = [l for l in (lb0 - 1, lb0, lb0 + 1) if 0 <= l < b.n_layers]
    full = cells(near_a, near_b, None)
    best = top(full)
    self_swap = {lb: accuracy(lm_b, ids, mask, cols, lb, b.take(donors, lb), want) for lb in range(b.n_layers)}
    plain = lm_b.plain(ids, mask)[:, 0]
    return {
        "donor": a.name, "recipient": b.name, "train_facts": int(len(train)), "val_swaps": int(len(donors)),
        "coarse_components": COARSE,
        "cells": [[la, lb, v] for (la, lb), v in sorted(coarse.items())],
        "cells_full": [[la, lb, v] for (la, lb), v in sorted(full.items())],
        "coarse_best": [int(la0), int(lb0)], "coarse_best_accuracy": coarse[(la0, lb0)],
        "best": [int(best[0]), int(best[1])], "best_accuracy": full[best],
        "self_swap": [self_swap[l] for l in range(b.n_layers)],
        "no_swap_says_donor": float(np.mean(plain == want)),
        "no_swap_says_own": float(np.mean(plain == b.answer_tok[hosts])),
        "rested_s": round(ex.pace.rested),
    }


def cmd_scan():
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    SCAN.mkdir(parents=True, exist_ok=True)
    for recipient in ex.MODELS:
        pending = [d for d in ex.MODELS if d != recipient
                   and not (SCAN / f"{ex.SHORT[d]}__{ex.SHORT[recipient]}.json").exists()]
        if not pending:
            continue
        lm = load(recipient)
        enc = ex.encode_all(lm, fact_list, template_of)
        for donor in pending:
            t0 = time.time()
            res = scan_one(lm, enc, stores[donor], stores[recipient], fact_list)
            res["manifest"] = ex.manifest()
            (SCAN / f"{ex.SHORT[donor]}__{ex.SHORT[recipient]}.json").write_text(json.dumps(res) + "\n")
            b = res["best"]
            log(f"{ex.SHORT[donor]:>9s} -> {ex.SHORT[recipient]:9s} train {res['train_facts']:5d} swaps {res['val_swaps']:4d}"
                f"  best layers {b[0]:2d} -> {b[1]:2d}  transfer {res['best_accuracy']:.3f}"
                f"  self-swap there {res['self_swap'][b[1]]:.3f} (best {max(res['self_swap']):.3f})"
                f"  {time.time() - t0:.0f} s  {ex.temperature():.0f} C")
        lm.close()


def scans() -> dict[tuple[str, str], dict]:
    out = {}
    for donor, recipient in itertools.permutations(ex.MODELS, 2):
        path = SCAN / f"{ex.SHORT[donor]}__{ex.SHORT[recipient]}.json"
        out[(donor, recipient)] = json.loads(path.read_text())
    return out


def cmd_scan_report():
    """Copy what validation found into the repo (small) for the record."""
    found = scans()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scan.json").write_text(json.dumps(
        {"what": "validation transfer accuracy by donor layer and recipient layer, every ordered pair:"
                 " 'cells' with the rotation on the top components over the grid, 'cells_full' with the"
                 " full rotation around the best grid cell",
         "pairs": [found[k] for k in sorted(found)]}) + "\n")
    full_dir = ex.DATA / "scan-full"
    if full_dir.exists():
        (OUT / "scan-full.json").write_text(json.dumps(
            {"what": "the first scan, which fitted the full rotation over the whole grid; it crashed after"
                     " five pairs (D2) and is kept as a check on the cheaper grid",
             "pairs": [json.loads(p.read_text()) for p in sorted(full_dir.glob("*.json"))]}) + "\n")
    for (d, r), res in sorted(found.items()):
        b = res["best"]
        print(f"{ex.SHORT[d]:>9s} -> {ex.SHORT[r]:9s} {b[0]:2d} -> {b[1]:2d}  {res['best_accuracy']:.3f}  "
              f"self {res['self_swap'][b[1]]:.3f}  n {res['val_swaps']}")


RECHECK = (("meta-llama/Llama-3.2-3B", "Qwen/Qwen2.5-1.5B"), ("HuggingFaceTB/SmolLM2-1.7B", "tiiuae/Falcon3-3B-Base"))


def cmd_recheck():
    """Scan two pairs a second time and compare every number with the first.

    The runs here have died of memory faults (D3). A fault that stops a run
    costs time; memory overwritten WITHOUT a fault could change a number. The
    same code on the same facts must give the same numbers, so any difference
    beyond the last digits of a near-tie is a warning."""
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    again = ex.DATA / "scan-repeat"
    again.mkdir(parents=True, exist_ok=True)
    report = []
    for donor, recipient in RECHECK:
        path = again / f"{ex.SHORT[donor]}__{ex.SHORT[recipient]}.json"
        if not path.exists():
            lm = load(recipient)
            enc = ex.encode_all(lm, fact_list, template_of)
            res = scan_one(lm, enc, stores[donor], stores[recipient], fact_list)
            res["manifest"] = ex.manifest()
            path.write_text(json.dumps(res) + "\n")
            lm.close()
        first = json.loads((SCAN / path.name).read_text())
        second = json.loads(path.read_text())
        n = first["val_swaps"]
        diffs = {}
        for key in ("cells", "cells_full"):
            a = {(la, lb): v for la, lb, v in first[key]}
            b = {(la, lb): v for la, lb, v in second[key]}
            assert a.keys() == b.keys(), "the two scans visited different cells"
            swaps = [abs(a[c] - b[c]) * n for c in a]
            diffs[key] = {"cells": len(a), "cells_differing": int(sum(d > 1e-9 for d in swaps)),
                          "largest_difference_in_swaps": float(max(swaps))}
        self_diff = [abs(x - y) * n for x, y in zip(first["self_swap"], second["self_swap"])]
        report.append({"donor": donor, "recipient": recipient, "val_swaps": n,
                       "same_layers_chosen": first["best"] == second["best"],
                       "first_best": first["best"], "second_best": second["best"],
                       "grid": diffs["cells"], "close_up": diffs["cells_full"],
                       "self_swap_layers_differing": int(sum(d > 1e-9 for d in self_diff)),
                       "self_swap_largest_difference_in_swaps": float(max(self_diff)),
                       "commits": [first["manifest"]["commit"][:7], second["manifest"]["commit"][:7]]})
        log(ex.SHORT[donor], "->", ex.SHORT[recipient], report[-1])
    (OUT / "recheck.json").write_text(json.dumps(
        {"what": "two pairs scanned a second time and compared with the first, number for number",
         "pairs": report, "manifest": ex.manifest()}, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "templates":
        cmd_templates()
    elif cmd == "extract":
        cmd_extract()
    elif cmd == "scan":
        cmd_scan()
    elif cmd == "scan-report":
        cmd_scan_report()
    elif cmd == "recheck":
        cmd_recheck()
    elif cmd == "pilot":
        from experiments import stage0_read
        stage0_read.main("pilot", split="val")
    elif cmd == "read":
        from experiments import stage0_read
        stage0_read.main(sys.argv[2])
    else:
        sys.exit(__doc__)
