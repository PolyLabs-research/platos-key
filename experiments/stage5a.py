"""Stage 5a: the crowd's key in a model's own prompt.

    python -m experiments.stage5a look        on the validation facts
    python -m experiments.stage5a read NAME   on the test facts, once, after predictions are committed
    python -m experiments.stage5a judge NAME

Every swap so far put a key for one subject into a prompt about another, among
facts the recipient already answers. Here the prompt and the key are about the
SAME fact, and the fact may be one the model gets wrong. A model's key for the
subject, at its write layer, is replaced by a key from the shared space of
stage 2 (all training facts, 512 dimensions), and the model is asked again:

  own            its own key (nothing changed)
  own through    its own key sent into the shared space and back
  one            one other model's key (each of the four)
  crowd          the mean of the four other models' keys
  crowd and own  the mean of those four and its own
  who recall     the mean of those of the four that recall the fact
                 (not usable in practice: it needs to know who is right)
  control        the crowd's key for ANOTHER fact of the same relation with a different answer

The question: does the crowd's key bring back facts a model gets wrong, does it
keep the ones it gets right, and is the model right more often with it?
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch

from experiments import stage0 as s0
from experiments import stage2 as s2
from platos_key import experiment as ex

OUT = ex.ROOT / "docs" / "data" / "stage5a"
WORK = ex.DATA / "stage5a"
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage5a.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage5a.json"
HUB = ("all", s2.K)
SEED = 53


def one_model(kit, lm, enc, r: str, split: str) -> dict[str, np.ndarray]:
    """For recipient r and every fact of the split: is it right under each key?"""
    fact_list = kit.fact_list
    R = kit.stores[r]
    hub = kit.hubs[HUB]
    write, read = kit.view(r, "write"), kit.view(r, "read")
    facts = np.array([f.index for f in fact_list if f.split == split and R.answer_tok[f.index] >= 0])
    ids, mask, cols = ex.host_tensors(lm, enc, facts)
    want = R.answer_tok[facts]

    def right(vectors: torch.Tensor) -> np.ndarray:
        return lm.swapped(ids, mask, cols, write[1], vectors.to(torch.float32))[:, 0] == want

    others = [m for m in ex.MODELS if m != r]
    in_hub = torch.stack([hub.into(kit.view(m, "read"), kit.keys(kit.view(m, "read"), facts)) for m in others])
    own = kit.keys(write, facts)
    own_in_hub = hub.into(read, kit.keys(read, facts))
    recalls = np.stack([kit.stores[m].recalled[facts] for m in others])            # (4, facts)
    weight = torch.from_numpy(np.where(recalls.any(0), recalls, True).astype(np.float64)).to(in_hub.device)

    # the control's partner: another fact of the split, same relation, a different answer
    rng = np.random.default_rng(SEED)
    by_rel: dict[str, list[int]] = {}
    for pos, i in enumerate(facts):
        by_rel.setdefault(fact_list[i].relation, []).append(pos)
    partner = np.full(len(facts), -1, dtype=np.int64)
    for pos, i in enumerate(facts):
        options = [q for q in by_rel[fact_list[i].relation] if want[q] != want[pos]]
        if options:
            partner[pos] = int(rng.choice(options))
    has_partner = partner >= 0
    crowd = in_hub.mean(0)

    out = {"facts": facts, "has_partner": has_partner, "donors_recalling": recalls.sum(0),
           "rank": R.rank[facts], "relation": np.array([fact_list[i].relation for i in facts]),
           "own": right(own),
           "own_through": right(hub.across(write, write, own)),
           "own_read_through": right(hub.out_of(write, own_in_hub)),
           "crowd": right(hub.out_of(write, crowd)),
           "crowd_and_own": right(hub.out_of(write, torch.cat([in_hub, own_in_hub[None]]).mean(0))),
           "who_recall": right(hub.out_of(write, (in_hub * weight[:, :, None]).sum(0) / weight.sum(0)[:, None])),
           "control": right(hub.out_of(write, crowd[torch.from_numpy(np.where(has_partner, partner, 0)).to(crowd.device)]))}
    for k, m in enumerate(others):
        out[f"one|{ex.SHORT[m]}"] = right(hub.out_of(write, in_hub[k]))
        out[f"recalls|{ex.SHORT[m]}"] = recalls[k]
    return out


def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    kit = s2.Kit(split, with_bases=False)
    template_of = ex.chosen_templates()
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    for r in ex.MODELS:
        path = part_dir / f"{ex.SHORT[r]}.npz"
        if not path.exists():
            lm = s0.load(r)
            enc = ex.encode_all(lm, kit.fact_list, template_of)
            np.savez(path, **one_model(kit, lm, enc, r, split))
            lm.close()
        s0.log(split, ex.SHORT[r], ": done")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    tables = {r: tabulate(dict(np.load(part_dir / f"{ex.SHORT[r]}.npz"))) for r in ex.MODELS}
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 5a, the test facts, read once" if split == "test" else "stage 5a's look, on the validation facts"),
         "registered": split == "test", "split": split, "layers": kit.at, "hub": list(HUB), "models": tables,
         "manifest": ex.manifest(), "snapshots": {m: ex.snapshot(m) for m in ex.MODELS}}, indent=1) + "\n")
    (ex.DATA / "read").mkdir(exist_ok=True)
    s0.log("written:", out / "result.json", "- commit it before reading it" if split == "test" else "")


def tabulate(z: dict) -> dict:
    """Counts, so that models can be pooled exactly: [right, of] for each key and each group of facts."""
    own = z["own"].astype(bool)
    keys = [k for k in z if k in ("own", "own_through", "own_read_through", "crowd", "crowd_and_own", "who_recall")
            or k.startswith("one|")]

    def count(mask: np.ndarray, key: str) -> list[int]:
        return [int(z[key][mask].sum()), int(mask.sum())]

    groups = {"all": np.ones(len(own), dtype=bool), "it_gets_wrong": ~own, "it_gets_right": own}
    for n in range(5):
        groups[f"wrong_and_{n}_others_recall"] = ~own & (z["donors_recalling"] == n)
    groups["wrong_and_some_other_recalls"] = ~own & (z["donors_recalling"] > 0)
    groups["wrong_but_near"] = ~own & (z["rank"] >= 1) & (z["rank"] <= 4)
    groups["wrong_and_far"] = ~own & (z["rank"] >= 5)
    out = {"facts": int(len(own)), "by_key": {g: {k: count(m, k) for k in keys} for g, m in groups.items()}}
    hp = z["has_partner"].astype(bool)
    out["control"] = {g: {"control": count(m & hp, "control"), "crowd": count(m & hp, "crowd")} for g, m in groups.items()}
    singles = [k for k in keys if k.startswith("one|")]
    # a single donor's key on the facts that donor recalls and this model gets wrong
    out["one_who_recalls_it"] = [int(sum(z[k][~own & z["recalls|" + k[4:]].astype(bool)].sum() for k in singles)),
                                 int(sum((~own & z["recalls|" + k[4:]].astype(bool)).sum() for k in singles))]
    rel = {}
    for name in sorted(set(z["relation"])):
        m = z["relation"] == name
        rel[str(name)] = {"facts": int(m.sum()), "own": int(own[m].sum()), "crowd": int(z["crowd"][m].sum()),
                          "wrong": int((~own & m).sum()), "brought_back": int(z["crowd"][~own & m].sum())}
    out["by_relation"] = rel
    return out


def guard(name: str):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ex.ROOT, capture_output=True, text=True)

    for path in (PREDICTIONS, BARS):
        if git("ls-files", "--error-unmatch", str(path.relative_to(ex.ROOT))).returncode != 0:
            sys.exit(f"refusing: {path.name} is not committed")
    if (OUT / name).exists():
        sys.exit(f"refusing: {name} has been read already")


def rate(pair) -> float:
    return pair[0] / pair[1] if pair[1] else float("nan")


def pooled(tables: dict, group: str, key: str, source: str = "by_key") -> list[int]:
    got = [t[source][group][key] for t in tables.values()]
    return [sum(g[0] for g in got), sum(g[1] for g in got)]


def summary(res: dict) -> dict:
    t = res["models"]
    shorts = [ex.SHORT[m] for m in ex.MODELS]
    out = {}
    for key in ("own", "own_through", "own_read_through", "crowd", "crowd_and_own", "who_recall"):
        out[f"right_with_{key}"] = rate(pooled(t, "all", key))
    singles = [[sum(tb["by_key"]["all"][f"one|{s}"][0] for tb in t.values() if f"one|{s}" in tb["by_key"]["all"]),
                sum(tb["by_key"]["all"][f"one|{s}"][1] for tb in t.values() if f"one|{s}" in tb["by_key"]["all"])] for s in shorts]
    out["right_with_one_other"] = sum(x[0] for x in singles) / sum(x[1] for x in singles)
    out["crowd_minus_own"] = out["right_with_crowd"] - out["right_with_own"]
    out["crowd_and_own_minus_own"] = out["right_with_crowd_and_own"] - out["right_with_own"]
    out["crowd_minus_own_best_model"] = max(rate(tb["by_key"]["all"]["crowd"]) - rate(tb["by_key"]["all"]["own"]) for tb in t.values())
    out["crowd_minus_own_worst_model"] = min(rate(tb["by_key"]["all"]["crowd"]) - rate(tb["by_key"]["all"]["own"]) for tb in t.values())
    out["brought_back_by_crowd"] = rate(pooled(t, "it_gets_wrong", "crowd"))
    out["brought_back_by_crowd_and_own"] = rate(pooled(t, "it_gets_wrong", "crowd_and_own"))
    out["brought_back_by_own_through"] = rate(pooled(t, "it_gets_wrong", "own_through"))
    out["brought_back_by_who_recall"] = rate(pooled(t, "wrong_and_some_other_recalls", "who_recall"))
    out["brought_back_by_one_who_recalls_it"] = (sum(tb["one_who_recalls_it"][0] for tb in t.values())
                                                 / sum(tb["one_who_recalls_it"][1] for tb in t.values()))
    out["brought_back_control"] = rate(pooled(t, "it_gets_wrong", "control", "control"))
    out["brought_back_minus_control"] = (rate(pooled(t, "it_gets_wrong", "crowd", "control")) - out["brought_back_control"])
    out["kept_by_crowd"] = rate(pooled(t, "it_gets_right", "crowd"))
    out["kept_by_crowd_and_own"] = rate(pooled(t, "it_gets_right", "crowd_and_own"))
    out["kept_by_own_through"] = rate(pooled(t, "it_gets_right", "own_through"))
    for n in range(5):
        out[f"brought_back_when_{n}_others_recall"] = rate(pooled(t, f"wrong_and_{n}_others_recall", "crowd"))
    out["brought_back_when_near"] = rate(pooled(t, "wrong_but_near", "crowd"))
    out["brought_back_when_far"] = rate(pooled(t, "wrong_and_far", "crowd"))
    out["brought_back_4_minus_0_others"] = out["brought_back_when_4_others_recall"] - out["brought_back_when_0_others_recall"]
    # the same comparison net of the control, on the facts that have one
    four = "wrong_and_4_others_recall"
    out["brought_back_4_others_minus_control"] = (rate(pooled(t, four, "crowd", "control"))
                                                  - rate(pooled(t, four, "control", "control")))
    out["brought_back_near_minus_far"] = out["brought_back_when_near"] - out["brought_back_when_far"]
    for m, tb in t.items():
        out[f"crowd_minus_own_{ex.SHORT[m]}"] = rate(tb["by_key"]["all"]["crowd"]) - rate(tb["by_key"]["all"]["own"])
    # by kind of fact: relations whose answer is one of at most 31, and the rest (as in stage 1)
    from platos_key import facts as facts_mod
    answers: dict[str, set] = {}
    for f in facts_mod.all_facts():
        answers.setdefault(f.relation, set()).add(f.answer.lower())
    few = {r for r, a in answers.items() if len(a) <= 31}

    def over(rels, top, bottom):
        num = sum(tb["by_relation"][r][top] for tb in t.values() for r in tb["by_relation"] if r in rels)
        den = sum(tb["by_relation"][r][bottom] for tb in t.values() for r in tb["by_relation"] if r in rels)
        return num / den

    for name, rels in (("few", few), ("many", set(answers) - few)):
        out[f"crowd_minus_own_{name}_answers"] = over(rels, "crowd", "facts") - over(rels, "own", "facts")
        out[f"brought_back_{name}_answers"] = over(rels, "brought_back", "wrong")
    out["brought_back_few_minus_many"] = out["brought_back_few_answers"] - out["brought_back_many_answers"]
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    print(f"{res['split']} facts; shared space {res['hub']}\n")
    print(f"{'model':9s} facts | right with: own  through  crowd  crowd+own  one other | of those it gets wrong: crowd  control  who-recall | of those right, kept by crowd")
    for m, tb in res["models"].items():
        a, w, r = tb["by_key"]["all"], tb["by_key"]["it_gets_wrong"], tb["by_key"]["it_gets_right"]
        ones = [rate(v) for k, v in a.items() if k.startswith("one|")]
        print(f"{ex.SHORT[m]:9s} {tb['facts']:5d} |            {rate(a['own']):.3f}  {rate(a['own_through']):.3f}   {rate(a['crowd']):.3f}   {rate(a['crowd_and_own']):.3f}     {np.mean(ones):.3f}"
              f"    |   n {w['crowd'][1]:4d}               {rate(w['crowd']):.3f}  {rate(tb['control']['it_gets_wrong']['control']):.3f}    {rate(tb['by_key']['wrong_and_some_other_recalls']['who_recall']):.3f}"
              f"     |  {rate(r['crowd']):.3f}")
    print()
    for key, value in got.items():
        print(f"{key:44s} {value:8.3f}")
    rel = {}
    for tb in res["models"].values():
        for k, v in tb["by_relation"].items():
            row = rel.setdefault(k, [0, 0, 0, 0, 0])
            for i, f in enumerate(("facts", "own", "crowd", "wrong", "brought_back")):
                row[i] += v[f]
    print("\nby relation, the five models pooled: facts | right with own, with crowd | of the wrong ones brought back")
    for k, (n, own, crowd, wrong, back) in sorted(rel.items(), key=lambda kv: -kv[1][0]):
        if n >= 100:
            print(f"  {k:32s} {n:5d} | {own / n:.3f}  {crowd / n:.3f} | {back / wrong if wrong else float('nan'):.3f} of {wrong}")
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    print()
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:44s} {v:8.3f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "look":
        evaluate("look", "val")
    elif cmd == "read":
        evaluate(sys.argv[2], "test")
    elif cmd == "judge":
        cmd_judge(sys.argv[2])
    else:
        sys.exit(__doc__)
