"""Stage 2: one shared space for all the models.

    python -m experiments.stage2 layers      each model's layers for writing, reading and lookup (validation data)
    python -m experiments.stage2 hubs        fit and save the shared spaces (training facts)
    python -m experiments.stage2 look        lookup and swaps through them, on the validation facts
    python -m experiments.stage2 read NAME   the same on the test facts, once, after predictions are committed
    python -m experiments.stage2 judge NAME  print a reading; set a test reading against its bars

A VIEW is a model at a layer. Each model has up to three: where a key is put
when it is the recipient of a swap (write), where its key is taken when it is
the donor (read), and where lookup is best (look). Every view of every model
gets one rotation into a common space of k dimensions (``platos_key.hub``).

What is compared, for every ordered pair of models, at these fixed layers:

  direct     a rotation fitted for the pair, as in stage 0
  hub        into the shared space and out again
  star       through a real third model's space, as a chain of two pair rotations
  newcomer   a shared space fitted WITHOUT one of the two models, that model added afterwards
  crowd      the mean of several donors' keys in the shared space

Two sets of training facts are tried for the fitting: the facts all five
models recall ("five") and every training fact ("all").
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
from platos_key import experiment as ex
from platos_key import facts as facts_mod
from platos_key import hub as hub_mod
from platos_key import likeness, maps

OUT = ex.ROOT / "docs" / "data" / "stage2"
WORK = ex.DATA / "stage2"
LAYERS = ex.TEMPLATES.with_name("hub_layers.json")
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage2.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage2.json"
SETS = ("five", "all")
KS = (256, 512, 1024, 1536)
K = 512                      # the size everything is compared at
# the facts all five recall number 1,247, too few for a space of 1,536 dimensions
KS_OF = {"five": (256, 512, 1024), "all": KS}
SCRAMBLE_SEED = 7


# ---- layers ------------------------------------------------------------------

def cmd_layers():
    """From stage 0's validation scan and stage 1's lookup grids, for each model:
    write = the layer where it best receives a swap (mean over donors, each at its best layer);
    read  = the layer its key is best taken from (mean over recipients, each at its write layer);
    look  = the layer where lookup with the other models is best (mean over partners, both ways)."""
    found = s0.scans()
    depth = {m: ex.Store(m).n_layers for m in ex.MODELS}
    coarse = {key: {(la, lb): v for la, lb, v in res["cells"]} for key, res in found.items()}
    chosen = {m: {} for m in ex.MODELS}

    def best(scores: dict[int, float]) -> int:
        return max(scores, key=lambda layer: (scores[layer], -layer))

    for m in ex.MODELS:
        others = [o for o in ex.MODELS if o != m]
        chosen[m]["write"] = best({lb: float(np.mean([max(coarse[(d, m)][(la, lb)] for la in s0.grid(depth[d]))
                                                      for d in others])) for lb in s0.grid(depth[m])})
    for m in ex.MODELS:
        others = [o for o in ex.MODELS if o != m]
        chosen[m]["read"] = best({la: float(np.mean([coarse[(m, r)][(la, chosen[r]["write"])] for r in others]))
                                  for la in s0.grid(depth[m])})
        look = {}
        for layer in s0.grid(depth[m]):
            vals = []
            for o in others:
                z, flip = s1.lookup_file(m, o)
                vals.append(np.nanmax((z["top1_ba"].T if flip else z["top1_ab"])[layer, :]))
                z, flip = s1.lookup_file(o, m)
                vals.append(np.nanmax((z["top1_ba"].T if flip else z["top1_ab"])[:, layer]))
            look[layer] = float(np.mean(vals))
        chosen[m]["look"] = best(look)
    LAYERS.write_text(json.dumps(chosen, indent=1) + "\n")
    for m in ex.MODELS:
        print(f"{ex.SHORT[m]:9s} of {depth[m]:2d} layers: write {chosen[m]['write']:2d}  read {chosen[m]['read']:2d}  look {chosen[m]['look']:2d}")


def layers() -> dict[str, dict[str, int]]:
    return json.loads(LAYERS.read_text())


def view_keys(models=None) -> list[tuple[str, int]]:
    chosen = layers()
    return [(m, layer) for m in (models or ex.MODELS) for layer in sorted(set(chosen[m].values()))]


def weights(keys) -> dict:
    """Every model counts the same, however many views it has."""
    count = {}
    for m, _ in keys:
        count[m] = count.get(m, 0) + 1
    return {key: 1.0 / count[key[0]] for key in keys}


# ---- the fitting facts and the shared spaces -----------------------------------

def fit_rows(fact_list, stores, which: str) -> np.ndarray:
    if which == "five":
        return s0.rows_of(fact_list, s0.usable_for([stores[m] for m in ex.MODELS]), "train")
    return np.array([f.index for f in fact_list if f.split == "train"], dtype=np.int64)


def bases_for(stores, rows: np.ndarray, keys) -> dict:
    out = {}
    for m, layer in keys:
        out[(m, layer)] = maps.basis(stores[m].take(rows, layer))
        ex.pace()
    return out


def hub_path(which: str, k: int, without: str | None = None):
    tail = f"_without_{ex.SHORT[without]}" if without else ""
    return WORK / "hubs" / f"{which}_k{k}{tail}.pt"


def cmd_hubs():
    fact_list = facts_mod.all_facts()
    stores = {m: ex.Store(m) for m in ex.MODELS}
    (WORK / "hubs").mkdir(parents=True, exist_ok=True)
    report = []
    for which in SETS:
        todo = [k for k in KS_OF[which] if not hub_path(which, k).exists()]
        todo_without = [m for m in ex.MODELS if not hub_path(which, K, m).exists()]
        if not todo and not todo_without:
            continue
        rows = fit_rows(fact_list, stores, which)
        bases = bases_for(stores, rows, view_keys())
        for k in todo:
            hub = hub_mod.fit_hub(bases, k, weights(list(bases)), after_step=ex.pace)
            hub_mod.save(hub, hub_path(which, k))
            s0.log("hub", which, "facts", len(rows), "k", k, "views", len(hub.views), "rounds", hub.iterations,
                   f"last move {hub.change:.1e}", f"{ex.temperature():.0f} C")
        for m in todo_without:
            rest = {key: b for key, b in bases.items() if key[0] != m}
            hub = hub_mod.fit_hub(rest, K, weights(list(rest)), after_step=ex.pace)
            for key, b in bases.items():
                if key[0] == m:
                    hub.views[key] = hub_mod.add_view(hub, b)
                    hub.views[key + ("scrambled",)] = hub_mod.add_view(hub, maps.shuffled(b, SCRAMBLE_SEED))
            hub_mod.save(hub, hub_path(which, K, m))
            s0.log("hub", which, "without", ex.SHORT[m], "rounds", hub.iterations, f"{ex.temperature():.0f} C")
    for which in SETS:
        for k in KS_OF[which]:
            hub = hub_mod.load(hub_path(which, k), device="cpu")
            report.append({"facts": which, "k": k, "views": len(hub.views), "rounds": hub.iterations,
                           "last_move": hub.change, "fitting_facts": int(hub.middle.shape[0])})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hubs.json").write_text(json.dumps({"layers": layers(), "hubs": report, "manifest": ex.manifest()},
                                              indent=1) + "\n")


# ---- lookup and swaps ----------------------------------------------------------

class Kit:
    """Everything an evaluation needs that does not depend on the pair."""

    def __init__(self, split: str, with_bases: bool = True):
        self.split = split
        self.fact_list = facts_mod.all_facts()
        self.stores = {m: ex.Store(m) for m in ex.MODELS}
        self.at = layers()
        self.hubs = {(which, k): hub_mod.load(hub_path(which, k)) for which in SETS for k in KS_OF[which]}
        self.without = {(which, m): hub_mod.load(hub_path(which, K, m)) for which in SETS for m in ex.MODELS}
        # the pair rotations need each view decomposed again; a stage that uses only the saved spaces does not
        self.bases = {which: bases_for(self.stores, fit_rows(self.fact_list, self.stores, which), view_keys())
                      for which in SETS} if with_bases else {}
        self._fits = {}

    def view(self, model: str, role: str) -> tuple[str, int]:
        return (model, self.at[model][role])

    def pair_fit(self, which: str, src, dst) -> maps.FactoredMap:
        """A pair rotation on the K top components, fitted on the set ``which``."""
        key = (which, src, dst)
        if key not in self._fits:
            self._fits[key] = maps.fit_bases(self.bases[which][src], self.bases[which][dst], K)
        return self._fits[key]

    def stage0_fit(self, a: str, b: str, la: int, lb: int) -> maps.FactoredMap:
        """Stage 0's rotation: full, fitted on the training facts the two recall."""
        usable = s0.usable_for([self.stores[a], self.stores[b]])
        rows = s0.rows_of(self.fact_list, usable, "train")
        return maps.fit_bases(maps.basis(self.stores[a].take(rows, la)), maps.basis(self.stores[b].take(rows, lb)))

    def keys(self, view, facts: np.ndarray) -> torch.Tensor:
        return self.stores[view[0]].take(facts, view[1]).to(torch.float64)


def rates(rank: torch.Tensor) -> list[float]:
    return [float((rank == 0).double().mean()), float((rank < 10).double().mean())]


def lookup_pair(kit: Kit, a: str, b: str, cand: np.ndarray, labels: torch.Tensor) -> dict:
    """Model a's keys looked up among model b's, both at their look layers."""
    va, vb = kit.view(a, "look"), kit.view(b, "look")
    qa, cb = kit.keys(va, cand), kit.keys(vb, cand)
    out = {}

    def by_map(fit):
        return rates(likeness.rank_of_same(fit(qa) - fit.mu_b, cb - fit.mu_b, labels))

    def in_hub(hub, key_a=va, key_b=vb):
        return rates(likeness.rank_of_same(hub.into(key_a, qa), hub.into(key_b, cb), labels))

    out["direct_stage0"] = by_map(kit.stage0_fit(a, b, va[1], vb[1]))
    for which in SETS:
        out[f"direct_{which}"] = by_map(kit.pair_fit(which, va, vb))
        for k in KS_OF[which]:
            out[f"hub_{which}_k{k}"] = in_hub(kit.hubs[(which, k)])
        out[f"newcomer_query_{which}"] = in_hub(kit.without[(which, a)])
        out[f"newcomer_index_{which}"] = in_hub(kit.without[(which, b)])
        out[f"scrambled_{which}"] = in_hub(kit.without[(which, a)], key_a=va + ("scrambled",))
        for c in ex.MODELS:
            if c in (a, b):
                continue
            vc = kit.view(c, "look")
            fa, fb = kit.pair_fit(which, va, vc), kit.pair_fit(which, vb, vc)
            out[f"star_{which}_via_{ex.SHORT[c]}"] = rates(
                likeness.rank_of_same(fa(qa) - fa.mu_b, fb(cb) - fb.mu_b, labels))
        # an index built from the other four models: the mean of their keys in the shared space
        hub = kit.hubs[(which, K)]
        others = [m for m in ex.MODELS if m != a]
        pooled = torch.stack([hub.into(kit.view(m, "look"), kit.keys(kit.view(m, "look"), cand)) for m in others]).mean(0)
        out[f"pooled_index_{which}"] = rates(likeness.rank_of_same(hub.into(va, qa), pooled, labels))
    return out


def swaps_pair(kit: Kit, lm, enc, a: str, b: str) -> dict:
    """Model a's key (read layer) put into model b (write layer)."""
    A, B = kit.stores[a], kit.stores[b]
    va, vb = kit.view(a, "read"), kit.view(b, "write")
    usable = s0.usable_for([A, B])
    donors, hosts = ex.draw_pairs(kit.fact_list, usable, B.answer_tok, kit.split, ex.seed_for(a, b, kit.split))
    ids, mask, cols = ex.host_tensors(lm, enc, hosts)
    want = B.answer_tok[donors]
    za = kit.keys(va, donors)

    def acc(vectors: torch.Tensor) -> float:
        return s0.accuracy(lm, ids, mask, cols, vb[1], vectors, want)

    out = {"swaps": int(len(donors)), "layers": [va[1], vb[1]]}
    out["self"] = acc(kit.keys(vb, donors))
    out["direct_stage0"] = acc(kit.stage0_fit(a, b, va[1], vb[1])(za))
    for which in SETS:
        out[f"direct_{which}"] = acc(kit.pair_fit(which, va, vb)(za))
        for k in KS_OF[which]:
            out[f"hub_{which}_k{k}"] = acc(kit.hubs[(which, k)].across(va, vb, za))
        out[f"newcomer_donor_{which}"] = acc(kit.without[(which, a)].across(va, vb, za))
        out[f"newcomer_recipient_{which}"] = acc(kit.without[(which, b)].across(va, vb, za))
        out[f"scrambled_{which}"] = acc(kit.without[(which, a)].across(va + ("scrambled",), vb, za))
        for c in ex.MODELS:
            if c in (a, b):
                continue
            vc = kit.view(c, "look")
            chain = maps.compose_factored(kit.pair_fit(which, va, vc), kit.pair_fit(which, vc, vb))
            out[f"star_{which}_via_{ex.SHORT[c]}"] = acc(chain(za))
        hub = kit.hubs[(which, K)]
        out[f"own_write_through_hub_{which}"] = acc(hub.across(vb, vb, kit.keys(vb, donors)))
        out[f"own_read_through_hub_{which}"] = acc(hub.across(kit.view(b, "read"), vb, kit.keys(kit.view(b, "read"), donors)))
    return out


def crowd(kit: Kit, lm, enc, b: str) -> dict:
    """Swaps into model b among the facts ALL five recall, with the key taken
    from one donor, or the mean of two, three or four donors' keys in the
    shared space."""
    B = kit.stores[b]
    usable = s0.usable_for([kit.stores[m] for m in ex.MODELS])
    donors, hosts = ex.draw_pairs(kit.fact_list, usable, B.answer_tok, kit.split, ex.seed_for(b, kit.split, "crowd"))
    ids, mask, cols = ex.host_tensors(lm, enc, hosts)
    want = B.answer_tok[donors]
    vb = kit.view(b, "write")
    others = [m for m in ex.MODELS if m != b]
    out = {"swaps": int(len(donors)), "self": s0.accuracy(lm, ids, mask, cols, vb[1], kit.keys(vb, donors), want)}
    for which in SETS:
        hub = kit.hubs[(which, K)]
        in_hub = {m: hub.into(kit.view(m, "read"), kit.keys(kit.view(m, "read"), donors)) for m in others}
        for n in range(1, len(others) + 1):
            for group in itertools.combinations(others, n):
                mean = torch.stack([in_hub[m] for m in group]).mean(0)
                name = "+".join(ex.SHORT[m] for m in group)
                out[f"{which}|{name}"] = s0.accuracy(lm, ids, mask, cols, vb[1], hub.out_of(vb, mean), want)
        # the recipient's own read-layer key added to the four donors'
        own = hub.into(kit.view(b, "read"), kit.keys(kit.view(b, "read"), donors))
        mean = torch.stack(list(in_hub.values()) + [own]).mean(0)
        out[f"{which}|all four and its own"] = s0.accuracy(lm, ids, mask, cols, vb[1], hub.out_of(vb, mean), want)
    return out


def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    kit = Kit(split)
    template_of = ex.chosen_templates()
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pairs = sorted(itertools.permutations(ex.MODELS, 2))

    path = part_dir / "lookup.json"
    if not path.exists():
        cand = np.array([f.index for f in kit.fact_list if f.split == split])
        labels = s1.subject_labels(kit.fact_list, cand)
        got = {}
        for a, b in pairs:
            got[f"{a}>{b}"] = lookup_pair(kit, a, b, cand, labels)
            ex.pace()
        path.write_text(json.dumps({"candidates": int(len(cand)), "pairs": got}) + "\n")
        s0.log(split, "lookup: done")
    lookup = json.loads(path.read_text())

    swaps, crowds = {}, {}
    for b in ex.MODELS:
        path = part_dir / f"swaps-{ex.SHORT[b]}.json"
        if not path.exists():
            lm = s0.load(b)
            enc = ex.encode_all(lm, kit.fact_list, template_of)
            got = {f"{a}>{b}": swaps_pair(kit, lm, enc, a, b) for a in ex.MODELS if a != b}
            crowd_b = crowd(kit, lm, enc, b)
            lm.close()
            path.write_text(json.dumps({"pairs": got, "crowd": crowd_b}) + "\n")
        got = json.loads(path.read_text())
        swaps.update(got["pairs"])
        crowds[b] = got["crowd"]
        s0.log(split, "swaps into", ex.SHORT[b], ": done")

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    what = ("stage 2, the test facts, read once" if split == "test" else
            "stage 2's look: the reading's code on the validation facts")
    (out / "result.json").write_text(json.dumps(
        {"what": what, "registered": split == "test", "split": split, "layers": kit.at, "k": K,
         "lookup": lookup, "swaps": swaps, "crowd": crowds, "manifest": ex.manifest(),
         "snapshots": {m: ex.snapshot(m) for m in ex.MODELS}}, indent=1) + "\n")
    s0.log("written:", out / "result.json", "- commit it before reading it" if split == "test" else "")


def guard(name: str):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ex.ROOT, capture_output=True, text=True)

    for path in (PREDICTIONS, BARS):
        if git("ls-files", "--error-unmatch", str(path.relative_to(ex.ROOT))).returncode != 0:
            sys.exit(f"refusing: {path.name} is not committed")
    if (OUT / name).exists():
        sys.exit(f"refusing: {name} has been read already")


# ---- reading a result ----------------------------------------------------------

def med(values) -> float:
    return float(np.median(list(values)))


def summary(res: dict) -> dict:
    """The numbers a reading is judged by, and a few beside them."""
    look, swaps, crowds = res["lookup"]["pairs"], res["swaps"], res["crowd"]
    pairs = sorted(swaps)
    shorts = [ex.SHORT[m] for m in ex.MODELS]
    out = {}

    def star(table, pair, which):
        return [v if not isinstance(v, list) else v[0] for key, v in table[pair].items() if key.startswith(f"star_{which}_via_")]

    for which in SETS:
        s_direct = [swaps[p][f"direct_{which}"] for p in pairs]
        s_hub = [swaps[p][f"hub_{which}_k{K}"] for p in pairs]
        out[f"swap_direct_{which}"] = med(s_direct)
        out[f"swap_hub_{which}"] = med(s_hub)
        out[f"swap_hub_over_direct_{which}"] = med(h / d for h, d in zip(s_hub, s_direct))
        out[f"swap_hub_over_direct_{which}_lowest"] = min(h / d for h, d in zip(s_hub, s_direct))
        out[f"swap_star_over_direct_{which}"] = med(np.median(star(swaps, p, which)) / swaps[p][f"direct_{which}"] for p in pairs)
        out[f"swap_newcomer_donor_over_hub_{which}"] = med(swaps[p][f"newcomer_donor_{which}"] / swaps[p][f"hub_{which}_k{K}"] for p in pairs)
        out[f"swap_newcomer_recipient_over_hub_{which}"] = med(swaps[p][f"newcomer_recipient_{which}"] / swaps[p][f"hub_{which}_k{K}"] for p in pairs)
        out[f"swap_scrambled_{which}_highest"] = max(swaps[p][f"scrambled_{which}"] for p in pairs)
        for k in KS_OF[which]:
            out[f"swap_hub_{which}_k{k}"] = med(swaps[p][f"hub_{which}_k{k}"] for p in pairs)
        l_direct = [look[p][f"direct_{which}"][0] for p in pairs]
        l_hub = [look[p][f"hub_{which}_k{K}"][0] for p in pairs]
        out[f"lookup_direct_{which}"] = med(l_direct)
        out[f"lookup_hub_{which}"] = med(l_hub)
        out[f"lookup_hub_over_direct_{which}"] = med(h / d for h, d in zip(l_hub, l_direct))
        out[f"lookup_hub_over_direct_{which}_lowest"] = min(h / d for h, d in zip(l_hub, l_direct))
        out[f"lookup_star_over_direct_{which}"] = med(np.median(star(look, p, which)) / look[p][f"direct_{which}"][0] for p in pairs)
        out[f"lookup_newcomer_query_over_hub_{which}"] = med(look[p][f"newcomer_query_{which}"][0] / look[p][f"hub_{which}_k{K}"][0] for p in pairs)
        out[f"lookup_newcomer_index_over_hub_{which}"] = med(look[p][f"newcomer_index_{which}"][0] / look[p][f"hub_{which}_k{K}"][0] for p in pairs)
        out[f"lookup_pooled_index_{which}"] = med(look[p][f"pooled_index_{which}"][0] for p in pairs)
        out[f"lookup_scrambled_{which}_highest"] = max(look[p][f"scrambled_{which}"][0] for p in pairs)
        for k in KS_OF[which]:
            out[f"lookup_hub_{which}_k{k}"] = med(look[p][f"hub_{which}_k{k}"][0] for p in pairs)
        # the crowd: by number of donors, the mean over recipients of the mean over groups of that size
        by_n = {n: [] for n in (1, 2, 3, 4)}
        best_one, four, with_own = [], [], []
        for b in ex.MODELS:
            c = crowds[b]
            groups = {key.split("|")[1]: v for key, v in c.items() if key.startswith(which + "|")}
            for n in by_n:
                by_n[n].append(np.mean([v for g, v in groups.items() if g.count("+") == n - 1 and all(x in shorts for x in g.split("+"))]))
            singles = [v for g, v in groups.items() if g in shorts]
            best_one.append(max(singles))
            four.append([v for g, v in groups.items() if g.count("+") == 3][0])
            with_own.append(groups["all four and its own"])
        for n in by_n:
            out[f"crowd_{which}_{n}_donors"] = float(np.mean(by_n[n]))
        out[f"crowd_{which}_four_minus_one"] = float(np.mean(by_n[4]) - np.mean(by_n[1]))
        out[f"crowd_{which}_four_minus_best_one"] = float(np.mean(np.array(four) - np.array(best_one)))
        out[f"crowd_{which}_four_and_own"] = float(np.mean(with_own))
    # comparisons the predictions name
    def ratio(table, top, bottom, first=False):
        pick = (lambda v: v[0]) if first else (lambda v: v)
        return med(pick(table[p][top]) / pick(table[p][bottom]) for p in pairs)

    out["swap_hub_minus_star_all"] = out["swap_hub_over_direct_all"] - out["swap_star_over_direct_all"]
    out["swap_k256_over_k512_all"] = ratio(swaps, "hub_all_k256", f"hub_all_k{K}")
    out["lookup_k256_over_k512_all"] = ratio(look, "hub_all_k256", f"hub_all_k{K}", first=True)
    out["swap_all_minus_five"] = out["swap_hub_all"] - out["swap_hub_five"]
    out["lookup_all_minus_five"] = out["lookup_hub_all"] - out["lookup_hub_five"]
    out["lookup_pooled_minus_hub_all"] = med(look[p]["pooled_index_all"][0] - look[p][f"hub_all_k{K}"][0] for p in pairs)
    out["crowd_self"] = float(np.mean([crowds[b]["self"] for b in ex.MODELS]))
    out["swap_self"] = med(swaps[p]["self"] for p in pairs)
    out["swap_direct_stage0"] = med(swaps[p]["direct_stage0"] for p in pairs)
    out["lookup_direct_stage0"] = med(look[p]["direct_stage0"][0] for p in pairs)
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    print(f"{res['split']} facts; layers {res['layers']}; lookup among {res['lookup']['candidates']} candidates;"
          f" swaps per pair {min(v['swaps'] for v in res['swaps'].values())}-{max(v['swaps'] for v in res['swaps'].values())};"
          f" crowd swaps per recipient {min(v['swaps'] for v in res['crowd'].values())}-{max(v['swaps'] for v in res['crowd'].values())}")
    print(f"\nat these fixed layers, stage 0's kind of rotation: swap {got['swap_direct_stage0']:.3f} (self-swap {got['swap_self']:.3f}),"
          f" lookup first hit {got['lookup_direct_stage0']:.3f}")
    for which in SETS:
        print(f"\nfitted on '{which}':")
        print(f"  SWAPS    pair rotation {got[f'swap_direct_{which}']:.3f} | shared space {got[f'swap_hub_{which}']:.3f}"
              f" = {got[f'swap_hub_over_direct_{which}']:.3f} of it (lowest pair {got[f'swap_hub_over_direct_{which}_lowest']:.3f})"
              f" | through a real model {got[f'swap_star_over_direct_{which}']:.3f} of it"
              f" | newcomer as donor {got[f'swap_newcomer_donor_over_hub_{which}']:.3f}, as recipient {got[f'swap_newcomer_recipient_over_hub_{which}']:.3f} of the shared space"
              f" | scrambled at most {got[f'swap_scrambled_{which}_highest']:.3f}")
        print("           by size of the shared space: " + ", ".join(f"{k}: {got[f'swap_hub_{which}_k{k}']:.3f}" for k in KS_OF[which]))
        print(f"  LOOKUP   pair rotation {got[f'lookup_direct_{which}']:.3f} | shared space {got[f'lookup_hub_{which}']:.3f}"
              f" = {got[f'lookup_hub_over_direct_{which}']:.3f} of it (lowest pair {got[f'lookup_hub_over_direct_{which}_lowest']:.3f})"
              f" | through a real model {got[f'lookup_star_over_direct_{which}']:.3f} of it"
              f" | newcomer as query {got[f'lookup_newcomer_query_over_hub_{which}']:.3f}, as index {got[f'lookup_newcomer_index_over_hub_{which}']:.3f} of the shared space"
              f" | index pooled from four models {got[f'lookup_pooled_index_{which}']:.3f} | scrambled at most {got[f'lookup_scrambled_{which}_highest']:.4f}")
        print("           by size of the shared space: " + ", ".join(f"{k}: {got[f'lookup_hub_{which}_k{k}']:.3f}" for k in KS_OF[which]))
        print(f"  CROWD    donors averaged 1: {got[f'crowd_{which}_1_donors']:.3f}, 2: {got[f'crowd_{which}_2_donors']:.3f},"
              f" 3: {got[f'crowd_{which}_3_donors']:.3f}, 4: {got[f'crowd_{which}_4_donors']:.3f}"
              f" | four minus the best single donor {got[f'crowd_{which}_four_minus_best_one']:+.3f}"
              f" | four and the recipient's own {got[f'crowd_{which}_four_and_own']:.3f} | self-swap {got['crowd_self']:.3f}")
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    print()
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:44s} {v:7.3f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "layers":
        cmd_layers()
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
