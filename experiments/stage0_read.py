"""Stage 0's reading of the test facts, made once; and its pilot.

Every number here is at the layers validation chose (``stage0 scan``); the test
facts choose nothing. The outcome goes to docs/data/stage0/NAME/result.json and
is committed as it came out before anyone reads it; ``judge`` then sets it
against the predictions.

The pilot (``stage0 pilot``) is the same code on the VALIDATION facts. It is
what the predictions' bars are set from; its numbers at the chosen layers are a
little flattering, since those facts chose the layers.
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
import time

import numpy as np
import torch

from experiments import stage0 as s0
from platos_key import experiment as ex
from platos_key import facts as facts_mod
from platos_key import maps
from platos_key.models import Lm

PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage0.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage0.json"
CONTROL_SEED = 2026


def guard(name: str):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ex.ROOT, capture_output=True, text=True)

    for path in (PREDICTIONS, BARS):
        if git("ls-files", "--error-unmatch", str(path.relative_to(ex.ROOT))).returncode != 0:
            sys.exit(f"refusing: {path.name} is not committed")
    if git("status", "--porcelain").stdout.strip():
        sys.exit("refusing: the tree has uncommitted changes")
    if (s0.OUT / name).exists():
        sys.exit(f"refusing: {name} has been read already")


def hits(lm, ids, mask, cols, layer, vectors, want) -> np.ndarray:
    return lm.swapped(ids, mask, cols, layer, vectors.to(torch.float32))[:, 0] == want


def read_pair(lm: Lm, enc, a: ex.Store, b: ex.Store, layers, fact_list, arrays: dict, split: str) -> dict:
    la, lb = layers
    usable = s0.usable_for([a, b])
    train = s0.rows_of(fact_list, usable, "train")
    donors, hosts = ex.draw_pairs(fact_list, usable, b.answer_tok, split, ex.seed_for(a.name, b.name, split))
    ids, mask, cols = ex.host_tensors(lm, enc, hosts)
    want = b.answer_tok[donors]
    answers = [fact_list[s].answer for s in donors]
    base_a, base_b = maps.basis(a.take(train, la)), maps.basis(b.take(train, lb))
    donor_keys = a.take(donors, la)

    fit = maps.fit_bases(base_a, base_b)
    said = lm.swapped(ids, mask, cols, lb, fit(donor_keys).to(torch.float32), new_tokens=s0.NEW_TOKENS)
    rot_first = said[:, 0] == want
    rot_strict = ex.starts_with_answer(lm.text(said), answers)

    said = lm.swapped(ids, mask, cols, lb, b.take(donors, lb), new_tokens=s0.NEW_TOKENS)
    self_first = said[:, 0] == want
    self_strict = ex.starts_with_answer(lm.text(said), answers)

    wrong = maps.fit_bases(maps.shuffled(base_a, CONTROL_SEED), base_b)
    shuffled = hits(lm, ids, mask, cols, lb, wrong(donor_keys), want)
    rand = maps.fit_random(a.take(train, la), b.take(train, lb), CONTROL_SEED)
    random = hits(lm, ids, mask, cols, lb, rand(donor_keys), want)
    mean = hits(lm, ids, mask, cols, lb, fit.mu_b.repeat(len(donors), 1), want)

    plain = lm.plain(ids, mask)[:, 0]
    own_ids, own_mask, _ = ex.host_tensors(lm, enc, donors)
    own_strict = ex.starts_with_answer(lm.text(lm.plain(own_ids, own_mask, new_tokens=s0.NEW_TOKENS)), answers)

    compressed = {str(k): float(np.mean(hits(lm, ids, mask, cols, lb, maps.fit_bases(base_a, base_b, k)(donor_keys), want)))
                  for k in s0.COMPONENTS if k < min(len(base_a.s), len(base_b.s))}

    by_relation: dict[str, list[int]] = {}
    for s, h, hs in zip(donors, rot_first, self_first):
        row = by_relation.setdefault(fact_list[s].relation, [0, 0, 0])
        row[0] += int(h)
        row[1] += int(hs)
        row[2] += 1
    key = f"{ex.SHORT[a.name]}__{ex.SHORT[b.name]}"
    arrays[key + "__donors"], arrays[key + "__hosts"] = donors, hosts
    arrays[key + "__rotation"], arrays[key + "__self"] = rot_first, self_first
    return {
        "donor": a.name, "recipient": b.name, "layers": [int(la), int(lb)],
        "depth": [la / a.n_layers, lb / b.n_layers],
        "train_facts": int(len(train)), "swaps": int(len(donors)),
        "rotation": float(rot_first.mean()), "self_swap": float(self_first.mean()),
        "rotation_strict": float(rot_strict.mean()), "self_swap_strict": float(self_strict.mean()),
        "own_prompt_strict": float(own_strict.mean()),
        "shuffled": float(shuffled.mean()), "random": float(random.mean()), "mean_only": float(mean.mean()),
        "no_swap_says_donor": float(np.mean(plain == want)),
        "no_swap_says_own": float(np.mean(plain == b.answer_tok[hosts])),
        "compressed": compressed, "by_relation": by_relation,
        "map_rank": int(min(len(base_a.s), len(base_b.s))),
    }


def read_chain(lm: Lm, enc, a: ex.Store, b: ex.Store, c: ex.Store, found, fact_list, split: str) -> dict:
    la, lc = found[(a.name, c.name)]["best"]
    lb = found[(a.name, b.name)]["best"][1]
    train_ac = s0.rows_of(fact_list, s0.usable_for([a, c]), "train")
    train_ab = s0.rows_of(fact_list, s0.usable_for([a, b]), "train")
    train_bc = s0.rows_of(fact_list, s0.usable_for([b, c]), "train")
    usable = s0.usable_for([a, b, c])
    donors, hosts = ex.draw_pairs(fact_list, usable, c.answer_tok, split,
                                  ex.seed_for(a.name, b.name, c.name, split))
    ids, mask, cols = ex.host_tensors(lm, enc, hosts)
    want = c.answer_tok[donors]
    donor_keys = a.take(donors, la)
    direct = maps.fit_bases(maps.basis(a.take(train_ac, la)), maps.basis(c.take(train_ac, lc)))
    chain = maps.compose_factored(
        maps.fit_bases(maps.basis(a.take(train_ab, la)), maps.basis(b.take(train_ab, lb))),
        maps.fit_bases(maps.basis(b.take(train_bc, lb)), maps.basis(c.take(train_bc, lc))))
    d = hits(lm, ids, mask, cols, lc, direct(donor_keys), want)
    ch = hits(lm, ids, mask, cols, lc, chain(donor_keys), want)
    ex.pace()
    return {"donor": a.name, "via": b.name, "recipient": c.name, "layers": [int(la), int(lb), int(lc)],
            "swaps": int(len(donors)), "direct": float(d.mean()), "chain": float(ch.mean()),
            "both": float((d & ch).mean())}


def main(name: str, split: str = "test"):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at, and a restart after a crash"
                 " may only pick up parts made by the same code)")
    if split == "test":
        guard(name)
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    found = s0.scans()
    pairs, chains, arrays = [], [], {}
    part_dir = ex.DATA / "read" / f"stage0-{name}-{commit['commit'][:10]}-parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    for recipient in ex.MODELS:
        # One recipient at a time, saved unread: the GPU library has crashed a
        # long run before (D2), and the reading is the same whenever it is made.
        part = part_dir / f"{ex.SHORT[recipient]}.json"
        part_arrays = part_dir / f"{ex.SHORT[recipient]}.npz"
        if not part.exists():
            lm = s0.load(recipient)
            enc = ex.encode_all(lm, fact_list, template_of)
            others = [m for m in ex.MODELS if m != recipient]
            got_pairs, got_chains, got_arrays = [], [], {}
            for donor in others:
                got_pairs.append(read_pair(lm, enc, stores[donor], stores[recipient],
                                           found[(donor, recipient)]["best"], fact_list, got_arrays, split))
            for donor, via in itertools.permutations(others, 2):
                got_chains.append(read_chain(lm, enc, stores[donor], stores[via], stores[recipient],
                                             found, fact_list, split))
            lm.close()
            np.savez(part_arrays, **got_arrays)
            part.write_text(json.dumps({"pairs": got_pairs, "chains": got_chains}) + "\n")
        got = json.loads(part.read_text())
        pairs += got["pairs"]
        chains += got["chains"]
        arrays.update(dict(np.load(part_arrays)))
        s0.log(split, "facts with", ex.SHORT[recipient], "as recipient: done")
    out = s0.OUT / name
    out.mkdir(parents=True, exist_ok=True)
    what = ("stage 0, the test facts, read once at the layers validation chose" if split == "test" else
            "stage 0's pilot: the reading's code on the validation facts (which also chose the layers)")
    (out / "result.json").write_text(json.dumps(
        {"what": what, "registered": split == "test", "split": split, "pairs": pairs, "chains": chains,
         "manifest": ex.manifest(), "snapshots": {m: ex.snapshot(m) for m in ex.MODELS}}, indent=1) + "\n")
    (ex.DATA / "read").mkdir(exist_ok=True)
    np.savez(ex.DATA / "read" / f"stage0-{name}.npz", **arrays)
    s0.log("written:", out / "result.json", "- commit it before reading it" if split == "test" else "")


def median(xs):
    return float(np.median(xs))


def judge(name: str):
    res = json.loads((s0.OUT / name / "result.json").read_text())
    pairs, chains = res["pairs"], res["chains"]
    print(f"{'donor':>9s}    {'recipient':9s} layers   n   rotation  self  ratio | strict rot/self | shuf  rand  mean | k16   k64   k256  k512")
    for p in pairs:
        c = p["compressed"]
        print(f"{ex.SHORT[p['donor']]:>9s} -> {ex.SHORT[p['recipient']]:9s} {p['layers'][0]:2d}>{p['layers'][1]:2d} {p['swaps']:4d}"
              f"   {p['rotation']:.3f}  {p['self_swap']:.3f}  {p['rotation'] / max(p['self_swap'], 1e-9):.2f} |"
              f"   {p['rotation_strict']:.3f} {p['self_swap_strict']:.3f}  |"
              f" {p['shuffled']:.3f} {p['random']:.3f} {p['mean_only']:.3f} | "
              + " ".join(f"{c.get(str(k), float('nan')):.3f}" for k in s0.COMPONENTS))
    rot = [p["rotation"] for p in pairs]
    ratio = [p["rotation"] / p["self_swap"] for p in pairs]
    worst_control = [max(p["shuffled"], p["random"], p["mean_only"]) for p in pairs]
    margin = [p["rotation"] - w for p, w in zip(pairs, worst_control)]
    chain_ratio = [c["chain"] / c["direct"] for c in chains if c["direct"] > 0]
    kept = {str(k): [p["compressed"][str(k)] / p["rotation"] for p in pairs if str(k) in p["compressed"] and p["rotation"] > 0]
            for k in s0.COMPONENTS}
    strict_ratio = [p["rotation_strict"] / p["self_swap_strict"] for p in pairs if p["self_swap_strict"] > 0]
    measured = {
        "P1_min_margin_over_controls": min(margin),
        "P1_max_control": max(worst_control),
        "P2_median_rotation": median(rot),
        "P2_median_ratio_to_self_swap": median(ratio),
        "P3_median_chain_over_direct": median(chain_ratio),
        "P3_min_chain_over_direct": min(chain_ratio),
        "P4_median_kept_512": median(kept["512"]),
        "P4_median_kept_256": median(kept["256"]),
        "P4_median_kept_16": median(kept["16"]),
        "P5_median_strict_ratio_to_self_swap": median(strict_ratio),
    }
    print()
    print(f"rotation: median {median(rot):.3f} (range {min(rot):.3f}-{max(rot):.3f});"
          f" self-swap median {median([p['self_swap'] for p in pairs]):.3f};"
          f" ratio median {median(ratio):.3f} (range {min(ratio):.3f}-{max(ratio):.3f})")
    print(f"chains: {len(chain_ratio)}, chain/direct median {median(chain_ratio):.3f}, min {min(chain_ratio):.3f},"
          f" at or above 0.95: {sum(r >= 0.95 for r in chain_ratio)}")
    print("kept by components: " + ", ".join(f"{k}: {median(v):.3f}" for k, v in kept.items()))
    print(f"stricter rule: rotation median {median([p['rotation_strict'] for p in pairs]):.3f},"
          f" self-swap median {median([p['self_swap_strict'] for p in pairs]):.3f},"
          f" the recipient on the donor fact's own prompt {median([p['own_prompt_strict'] for p in pairs]):.3f}")
    print(f"controls, median: shuffled {median([p['shuffled'] for p in pairs]):.3f}, random {median([p['random'] for p in pairs]):.3f},"
          f" mean only {median([p['mean_only'] for p in pairs]):.3f}; no swap says the donor's answer: {max(p['no_swap_says_donor'] for p in pairs):.3f} at most")
    print()
    for key, value in measured.items():
        print(f"{key:36s} {value:7.3f}")
    if res.get("split", "test") != "test":
        return
    print()
    bars = json.loads(BARS.read_text())
    verdicts = {}
    for key, (lo, hi) in bars.items():
        v = measured[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:36s} {v:7.3f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (s0.OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "judge":
        judge(sys.argv[2])
    elif sys.argv[1] == "pilot":
        main("pilot", split="val")
    else:
        main(sys.argv[1])
