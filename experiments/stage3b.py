"""Stage 3b: fresh facts. Does it hold on facts that shaped none of it?

    python -m experiments.stage3b extract     every model's keys and answers on the fresh facts, both candidate prompts
    python -m experiments.stage3b templates   choose a prompt for each relation (training facts) and keep those keys
    python -m experiments.stage3b hubs        shared spaces refitted with the fresh training facts
    python -m experiments.stage3b look        on the fresh validation facts
    python -m experiments.stage3b read NAME   on the fresh test facts, once, after predictions are committed
    python -m experiments.stage3b judge NAME

The facts are PopQA's (``platos_key.popqa``): another source, other kinds of
subject (films, books, songs, towns), mostly answers that are one among many,
and none of their subjects among stage 0's facts.

Three shared spaces are compared, each 512 dimensions, each model at the three
layers stage 2 gave it:

  old       stage 2's, fitted on stage 0's training facts. It has seen no fresh fact.
  old+new   refitted on stage 0's training facts and the fresh training facts together
  new       fitted on the fresh training facts alone
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys

import numpy as np
import torch

from experiments import stage0 as s0
from experiments import stage1 as s1
from experiments import stage2 as s2
from experiments import stage3a as s3a
from platos_key import experiment as ex
from platos_key import facts as facts_mod
from platos_key import hub as hub_mod
from platos_key import likeness, maps, popqa

OUT = ex.ROOT / "docs" / "data" / "stage3b"
WORK = ex.DATA / "stage3b"
TEMPLATES = popqa.INPUTS / "templates.json"
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage3b.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage3b.json"
SPACES = ("old", "old+new", "new")


def model_layers(name: str) -> list[int]:
    return sorted(set(s2.layers()[name].values()))


# ---- keys and answers on the fresh facts ---------------------------------------

def cmd_extract():
    fact_list, _ = popqa.all_facts()
    for name in ex.MODELS:
        d = WORK / "raw" / ex.SHORT[name]
        if (d / "meta_1.npz").exists():
            continue
        lm = s0.load(name)
        d.mkdir(parents=True, exist_ok=True)
        layers = model_layers(name)
        for c in (0, 1):
            enc = ex.encode_all(lm, fact_list, {r: cands[c] for r, cands in popqa.CANDIDATES.items()})
            _, top1, rank = lm.keys_and_answers(enc, keys=False, batch_size=256)
            np.save(d / f"keys_{c}.npy", s3a.keys_at(lm, [(e.ids, e.key_pos) for e in enc], layers))
            ans = np.array([e.answer_tok for e in enc])
            np.savez(d / f"meta_{c}.npz", layers=np.array(layers), top1=top1, rank=rank, answer_tok=ans,
                     key_pos=np.array([e.key_pos for e in enc]))
            s0.log(ex.SHORT[name], "prompt", c, "recalled", int(((ans >= 0) & (top1 == ans)).sum()), "of", len(fact_list),
                   "unusable", int((ans < 0).sum()))
        lm.close()


def cmd_templates():
    """For each relation the candidate prompt more of the five models complete
    correctly, on training facts; then each model's keys and answers under the
    chosen prompts are put together and the rest deleted."""
    fact_list, _ = popqa.all_facts()
    rel = np.array([f.relation for f in fact_list])
    train = np.array([f.split == "train" for f in fact_list])
    meta = {m: [np.load(WORK / "raw" / ex.SHORT[m] / f"meta_{c}.npz") for c in (0, 1)] for m in ex.MODELS}
    rec = {m: [(z["answer_tok"] >= 0) & (z["top1"] == z["answer_tok"]) for z in meta[m]] for m in ex.MODELS}
    chosen, table = {}, {}
    for r, cands in popqa.CANDIDATES.items():
        sel = train & (rel == r)
        table[r] = {cands[c]: {m: float(rec[m][c][sel].mean()) for m in ex.MODELS} for c in (0, 1)}
        mean = [float(np.mean([rec[m][c][sel].mean() for m in ex.MODELS])) for c in (0, 1)]
        chosen[r] = int(mean[1] > mean[0])
    TEMPLATES.write_text(json.dumps({r: popqa.CANDIDATES[r][c] for r, c in chosen.items()}, indent=1) + "\n")
    pick = np.array([chosen[r] for r in rel])
    summary = {}
    for m in ex.MODELS:
        d = WORK / "keys" / ex.SHORT[m]
        d.mkdir(parents=True, exist_ok=True)
        raw = [np.load(WORK / "raw" / ex.SHORT[m] / f"keys_{c}.npy", mmap_mode="r") for c in (0, 1)]
        keys = np.where(pick[:, None, None] == 0, raw[0], raw[1])
        np.save(d / "keys.npy", keys)
        fields = {k: np.where(pick == 0, meta[m][0][k], meta[m][1][k]) for k in ("top1", "rank", "answer_tok", "key_pos")}
        np.savez(d / "meta.npz", layers=meta[m][0]["layers"], **fields)
        recalled = (fields["answer_tok"] >= 0) & (fields["top1"] == fields["answer_tok"])
        summary[m] = {"recalled": {s: int(sum(recalled[f.index] for f in fact_list if f.split == s)) for s in ("train", "val", "test")},
                      "recalled_by_relation": {r: [int(recalled[rel == r].sum()), int((rel == r).sum())] for r in popqa.CANDIDATES}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "templates.json").write_text(json.dumps(
        {"what": "share of fresh training facts each model completes with the answer's first token, per candidate prompt",
         "chosen": json.loads(TEMPLATES.read_text()), "table": table, "models": summary,
         "facts": {"fresh": len(fact_list), "by_split": {s: int(sum(f.split == s for f in fact_list)) for s in ("train", "val", "test")}},
         "manifest": ex.manifest()}, indent=1) + "\n")
    for r in popqa.CANDIDATES:
        print(f"{r:16s} {popqa.CANDIDATES[r][chosen[r]]!r:44s}", " ".join(f"{table[r][popqa.CANDIDATES[r][chosen[r]]][m]:.2f}" for m in ex.MODELS))
    for m in ex.MODELS:
        print(f"{ex.SHORT[m]:9s} recalled {summary[m]['recalled']}")


class FreshStore:
    """A model's saved run over the fresh facts, with the parts of ``experiment.Store`` used here."""

    def __init__(self, name: str):
        self.name = name
        d = WORK / "keys" / ex.SHORT[name]
        meta = np.load(d / "meta.npz")
        self.keys = np.load(d / "keys.npy", mmap_mode="r")
        self.layers = [int(l) for l in meta["layers"]]
        self.top1, self.answer_tok, self.rank = meta["top1"], meta["answer_tok"], meta["rank"]

    @property
    def recalled(self) -> np.ndarray:
        return (self.answer_tok >= 0) & (self.top1 == self.answer_tok)

    def take(self, rows: np.ndarray, layer: int, device: str = "cuda") -> torch.Tensor:
        order = np.argsort(rows, kind="stable")
        got = np.ascontiguousarray(self.keys[rows[order], self.layers.index(layer)])
        out = np.empty_like(got)
        out[order] = got
        return ex.to_device(out, device)


# ---- shared spaces with the fresh training facts -------------------------------

def space_path(which: str):
    return WORK / "hubs" / f"{which.replace('+', '_and_')}_k{s2.K}.pt"


def cmd_hubs():
    old_facts = facts_mod.all_facts()
    fresh_facts, _ = popqa.all_facts()
    old_rows = np.array([f.index for f in old_facts if f.split == "train"])
    new_rows = np.array([f.index for f in fresh_facts if f.split == "train"])
    stores = {m: ex.Store(m) for m in ex.MODELS}
    fresh = {m: FreshStore(m) for m in ex.MODELS}
    (WORK / "hubs").mkdir(parents=True, exist_ok=True)
    report = {}
    for which in ("old+new", "new"):
        if not space_path(which).exists():
            bases = {}
            for m, layer in s2.view_keys():
                parts = [fresh[m].take(new_rows, layer)]
                if which == "old+new":
                    parts.insert(0, stores[m].take(old_rows, layer))
                bases[(m, layer)] = maps.basis(torch.cat(parts))
                ex.pace()
            hub = hub_mod.fit_hub(bases, s2.K, s2.weights(list(bases)), after_step=ex.pace)
            hub_mod.save(hub, space_path(which))
            s0.log("space", which, "fitting facts", int(hub.middle.shape[0]), "rounds", hub.iterations, f"last move {hub.change:.1e}")
        hub = hub_mod.load(space_path(which), device="cpu")
        report[which] = {"fitting_facts": int(hub.middle.shape[0]), "rounds": hub.iterations, "last_move": hub.change}
    (OUT / "hubs.json").write_text(json.dumps({"spaces": report, "manifest": ex.manifest()}, indent=1) + "\n")


# ---- lookup and swaps on the fresh facts ---------------------------------------

def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    kit = s2.Kit("val", with_bases=False)
    fact_list, views = popqa.all_facts()
    template_of = json.loads(TEMPLATES.read_text())
    fresh = {m: FreshStore(m) for m in ex.MODELS}
    spaces = {"old": kit.hubs[("all", s2.K)], "old+new": hub_mod.load(space_path("old+new")), "new": hub_mod.load(space_path("new"))}
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pairs = sorted(itertools.permutations(ex.MODELS, 2))
    cand = np.array([f.index for f in fact_list if f.split == split])
    labels = s1.subject_labels(fact_list, cand)
    rel = np.array([fact_list[i].relation for i in cand])
    quart = np.searchsorted(np.percentile(views[cand], [25, 50, 75]), views[cand], side="right")   # 0 = least known

    def keys(m: str, role: str, facts: np.ndarray) -> torch.Tensor:
        return fresh[m].take(facts, kit.at[m][role]).to(torch.float64)

    # ---- lookup: no model is run
    path = part_dir / "lookup.json"
    if not path.exists():
        got = {}
        look = {m: keys(m, "look", cand) for m in ex.MODELS}
        for a, b in pairs:
            va, vb = kit.view(a, "look"), kit.view(b, "look")
            row = {}
            for which, hub in spaces.items():
                rank = likeness.rank_of_same(hub.into(va, look[a]), hub.into(vb, look[b]), labels).cpu().numpy()
                row[which] = [float((rank == 0).mean()), float((rank < 10).mean())]
                if which == "old":
                    row["old_by_views"] = [float((rank[quart == q] == 0).mean()) for q in range(4)]
                    row["old_by_relation"] = {r: [int((rank[rel == r] == 0).sum()), int((rel == r).sum())] for r in sorted(set(rel))}
            hub = spaces["old"]
            pooled = torch.stack([hub.into(kit.view(m, "look"), look[m]) for m in ex.MODELS if m != a]).mean(0)
            rank = likeness.rank_of_same(hub.into(va, look[a]), pooled, labels).cpu().numpy()
            row["old_pooled_index"] = [float((rank == 0).mean()), float((rank < 10).mean())]
            wo = kit.without[("all", a)]
            rank = likeness.rank_of_same(wo.into(va + ("scrambled",), look[a]), wo.into(vb, look[b]), labels).cpu().numpy()
            row["old_scrambled"] = float((rank == 0).mean())
            got[f"{a}>{b}"] = row
            ex.pace()
        path.write_text(json.dumps({"candidates": int(len(cand)), "subjects": int(len(set(labels.tolist()))), "pairs": got}) + "\n")
        s0.log(split, "lookup: done")
    lookup = json.loads(path.read_text())

    # ---- swaps
    swaps = {}
    for b in ex.MODELS:
        path = part_dir / f"swaps-{ex.SHORT[b]}.json"
        if not path.exists():
            lm = s0.load(b)
            enc = ex.encode_all(lm, fact_list, template_of)
            got = {}
            for a in ex.MODELS:
                if a == b:
                    continue
                usable = fresh[a].recalled & fresh[b].recalled
                donors, hosts = ex.draw_pairs(fact_list, usable, fresh[b].answer_tok, split, ex.seed_for(a, b, "fresh", split))
                row = {"swaps": int(len(donors)), "both_recall": int(sum(usable[i] for i in cand))}
                if len(donors):
                    ids, mask, cols = ex.host_tensors(lm, enc, hosts)
                    want = fresh[b].answer_tok[donors]
                    va, vb = kit.view(a, "read"), kit.view(b, "write")
                    za = keys(a, "read", donors)

                    def acc(vectors):
                        return lm.swapped(ids, mask, cols, vb[1], vectors.to(torch.float32))[:, 0] == want

                    own = acc(keys(b, "write", donors))
                    row["self"] = float(own.mean())
                    for which, hub in spaces.items():
                        hit = acc(hub.across(va, vb, za))
                        row[which] = float(hit.mean())
                        if which == "old":
                            d_rel = np.array([fact_list[i].relation for i in donors])
                            row["old_by_relation"] = {r: [int(hit[d_rel == r].sum()), int(own[d_rel == r].sum()), int((d_rel == r).sum())]
                                                      for r in sorted(set(d_rel))}
                    wo = kit.without[("all", a)]
                    row["old_scrambled"] = float(acc(wo.across(va + ("scrambled",), vb, za)).mean())
                got[f"{a}>{b}"] = row
            lm.close()
            path.write_text(json.dumps(got) + "\n")
        swaps.update(json.loads(path.read_text()))
        s0.log(split, "swaps into", ex.SHORT[b], ": done")

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 3b, the fresh test facts, read once" if split == "test" else "stage 3b's look, on the fresh validation facts"),
         "registered": split == "test", "split": split, "layers": kit.at, "k": s2.K, "lookup": lookup, "swaps": swaps,
         "recalled": {m: int(fresh[m].recalled[cand].sum()) for m in ex.MODELS},
         "manifest": ex.manifest(), "snapshots": {m: ex.snapshot(m) for m in ex.MODELS}}, indent=1) + "\n")
    s0.log("written:", out / "result.json", "- commit it before reading it" if split == "test" else "")


def guard(name: str):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ex.ROOT, capture_output=True, text=True)

    for path in (PREDICTIONS, BARS):
        if git("ls-files", "--error-unmatch", str(path.relative_to(ex.ROOT))).returncode != 0:
            sys.exit(f"refusing: {path.name} is not committed")
    if (OUT / name).exists():
        sys.exit(f"refusing: {name} has been read already")


def summary(res: dict) -> dict:
    look, swaps = res["lookup"]["pairs"], res["swaps"]
    pairs = sorted(look)
    med = lambda xs: float(np.median(list(xs)))
    out = {}
    for which in SPACES:
        out[f"lookup_{which}"] = med(look[p][which][0] for p in pairs)
        out[f"lookup_{which}_in_ten"] = med(look[p][which][1] for p in pairs)
    out["lookup_old_lowest_pair"] = min(look[p]["old"][0] for p in pairs)
    out["lookup_old_pooled_index"] = med(look[p]["old_pooled_index"][0] for p in pairs)
    out["lookup_old_pooled_minus_one"] = med(look[p]["old_pooled_index"][0] - look[p]["old"][0] for p in pairs)
    out["lookup_old_scrambled_highest"] = max(look[p]["old_scrambled"] for p in pairs)
    out["lookup_refit_minus_old"] = out["lookup_old+new"] - out["lookup_old"]
    out["lookup_new_minus_old"] = out["lookup_new"] - out["lookup_old"]
    for q in range(4):
        out[f"lookup_old_views_quarter_{q + 1}"] = med(look[p]["old_by_views"][q] for p in pairs)
    out["lookup_old_best_known_minus_least"] = out["lookup_old_views_quarter_4"] - out["lookup_old_views_quarter_1"]
    # swaps: pooled over pairs, since a pair may have few
    live = [p for p in pairs if swaps[p]["swaps"] > 0]
    n = sum(swaps[p]["swaps"] for p in live)
    out["swaps_in_all"] = float(n)
    out["swaps_smallest_pair"] = float(min(swaps[p]["swaps"] for p in pairs))
    for key in ("self", "old", "old+new", "new", "old_scrambled"):
        out[f"swap_{key}"] = sum(swaps[p][key] * swaps[p]["swaps"] for p in live) / n
    for which in SPACES:
        out[f"swap_{which}_over_self"] = out[f"swap_{which}"] / out["swap_self"]
    out["swap_refit_minus_old"] = out["swap_old+new"] - out["swap_old"]
    out["swap_new_minus_old"] = out["swap_new"] - out["swap_old"]
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    look, swaps = res["lookup"], res["swaps"]
    print(f"fresh {res['split']} facts: {look['candidates']} candidates, {look['subjects']} subjects; recalled by each model: "
          + ", ".join(f"{ex.SHORT[m]} {n}" for m, n in res["recalled"].items()))
    for key, value in got.items():
        print(f"{key:40s} {value:9.3f}")
    rel = {}
    for row in look["pairs"].values():
        for r, (hit, n) in row["old_by_relation"].items():
            t = rel.setdefault(r, [0, 0, 0, 0, 0])
            t[0] += hit
            t[1] += n
    for row in swaps.values():
        for r, (hit, own, n) in row.get("old_by_relation", {}).items():
            t = rel.setdefault(r, [0, 0, 0, 0, 0])
            t[2] += hit
            t[3] += own
            t[4] += n
    print("\nby relation, the old space, pairs pooled: lookup first hit | swaps: through the space, self, of")
    for r, (hit, n, sh, so, sn) in sorted(rel.items(), key=lambda kv: -kv[1][1]):
        print(f"  {r:16s} {hit / n:.3f} | " + (f"{sh / sn:.3f}  {so / sn:.3f}  {sn}" if sn else "-"))
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    print()
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:40s} {v:9.3f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extract":
        cmd_extract()
    elif cmd == "templates":
        cmd_templates()
    elif cmd == "hubs":
        cmd_hubs()
    elif cmd == "look":
        evaluate("look", "val")
    elif cmd == "read":
        evaluate(sys.argv[2], "test")
    elif cmd == "judge":
        cmd_judge(sys.argv[2])
    else:
        sys.exit(__doc__)
