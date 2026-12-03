"""Stage 3a: a base model beside its own chat-tuned version.

    python -m experiments.stage3a extract     the tuned models' keys and answers, same prompts as their bases
    python -m experiments.stage3a look        on the validation facts
    python -m experiments.stage3a read NAME   on the test facts, once, after predictions are committed
    python -m experiments.stage3a judge NAME

The two models of a pair share an architecture, so their keys can be compared
with no map at all. Both read the SAME tokens: the base model's tokenizer is
used for both. Asked of each pair:

  moved     how far tuning moved the keys, layer by layer, and whether a key of
            one still finds its counterpart among the other's (lookup, no map)
  read      whether the tuned model can use the base model's key, put in with no
            map, as well as it uses its own (and the other way round)
  changed   for facts one of the two recalls and the other does not: does the
            key of the one that recalls, put into the other's own prompt for the
            SAME fact, bring the answer back? If it does, what tuning changed
            for that fact lies in how the key is formed, below that layer.
  shared    whether the tuned model fits the shared space of stage 2: as a model
            added afterwards, and with its base's rotation used unchanged
  chat      whether the tuned model's key for a subject inside its chat format
            still finds the base model's key from the bare prompt
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

from experiments import stage0 as s0
from experiments import stage1 as s1
from experiments import stage2 as s2
from platos_key import experiment as ex
from platos_key import facts as facts_mod
from platos_key import hub as hub_mod
from platos_key import likeness, maps
from platos_key.models import Lm

OUT = ex.ROOT / "docs" / "data" / "stage3a"
WORK = ex.DATA / "stage3a"
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage3a.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage3a.json"
TUNED = {
    "Qwen/Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "meta-llama/Llama-3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    "ibm-granite/granite-3.1-2b-base": "ibm-granite/granite-3.1-2b-instruct",
    "HuggingFaceTB/SmolLM2-1.7B": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "tiiuae/Falcon3-3B-Base": "tiiuae/Falcon3-3B-Instruct",
}
HUB = ("all", s2.K)
SEED = 31


def kept_layers(base: str, n_layers: int) -> list[int]:
    """The layers a tuned model's keys are saved at: stage 0's grid and its base's three."""
    return sorted(set(s0.grid(n_layers)) | set(s2.layers()[base].values()))


# ---- running a tuned model on its base's tokens --------------------------------

def load_as(name: str, base: str) -> Lm:
    """A model that reads prompts through ``base``'s tokenizer."""
    lm = s0.load(name)
    tok = AutoTokenizer.from_pretrained(base)
    bos, eos = tok.bos_token_id, tok.eos_token_id
    probe = tok("a", add_special_tokens=True)["input_ids"]
    lm.tok = tok
    lm.adds_lead = bos is not None and probe[0] == bos
    lm.lead = bos if bos is not None else eos
    lm.pad = tok.pad_token_id if tok.pad_token_id is not None else lm.lead
    return lm


def chat_encoded(tok, fact_list, template_of):
    """Each fact's prompt as the user's turn in the tuned model's own chat
    format, the subject's last token marked. The model's own tokenizer here."""
    out = []
    for f in fact_list:
        prompt, a, b = facts_mod.prompt_and_span(template_of[f.relation], f.subject)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        at = text.find(prompt)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        inside = [i for i, (x, y) in enumerate(enc["offset_mapping"]) if y > x and x < at + b and y > at + a] if at >= 0 else []
        out.append((list(enc["input_ids"]), inside[-1] if inside else -1))
    return out


@torch.no_grad()
def keys_at(lm: Lm, encoded, layers: list[int], batch_size: int = 128) -> np.ndarray:
    """Keys for (token ids, key position) pairs at the given layers."""
    n = len(encoded)
    out = np.zeros((n, len(layers), lm.width), dtype=np.float32)
    order = np.argsort([len(ids) for ids, _ in encoded], kind="stable")
    for lo in range(0, n, batch_size):
        idx = order[lo: lo + batch_size]
        ids, mask, shift = lm.batch([encoded[i][0] for i in idx])
        res = lm.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        rows = torch.arange(len(idx), device=lm.device)
        cols = torch.tensor(shift + [max(encoded[i][1], 0) for i in idx], device=lm.device)
        out[idx] = torch.stack([res.hidden_states[l][rows, cols] for l in layers], dim=1).float().cpu().numpy()
        lm._done()
    return out


def cmd_extract():
    fact_list = facts_mod.all_facts()
    template_of = ex.chosen_templates()
    summary = {}
    for base, tuned in TUNED.items():
        d = WORK / "keys" / ex.SHORT[base]
        if not (d / "meta.npz").exists():
            lm = load_as(tuned, base)
            enc = ex.encode_all(lm, fact_list, template_of)
            own_tok = AutoTokenizer.from_pretrained(tuned)      # its own tokenizer: for a check, and the chat format
            same = sum(own_tok(facts_mod.prompt_and_span(template_of[f.relation], f.subject)[0],
                               add_special_tokens=False)["input_ids"]
                       == lm.tok(facts_mod.prompt_and_span(template_of[f.relation], f.subject)[0],
                                 add_special_tokens=False)["input_ids"] for f in fact_list[::20])
            keys, top1, rank = lm.keys_and_answers(enc, batch_size=128)
            layers = kept_layers(base, lm.n_layers)
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "keys.npy", keys[:, layers])
            del keys
            chat = chat_encoded(own_tok, fact_list, template_of)
            chat_layers = sorted(set(s2.layers()[base].values()))
            np.save(d / "keys_chat.npy", keys_at(lm, chat, chat_layers))
            ans = np.array([e.answer_tok for e in enc])
            np.savez(d / "meta.npz", layers=np.array(layers), chat_layers=np.array(chat_layers), top1=top1, rank=rank,
                     answer_tok=ans, key_pos=np.array([e.key_pos for e in enc]),
                     chat_key_pos=np.array([p for _, p in chat]), n_layers=np.array(lm.n_layers),
                     same_tokens_checked=np.array([same, len(fact_list[::20])]))
            lm.close()
        meta = np.load(d / "meta.npz")
        base_store = ex.Store(base)
        rec_t = (meta["answer_tok"] >= 0) & (meta["top1"] == meta["answer_tok"])
        rec_b = base_store.recalled
        summary[base] = {"tuned": tuned, "snapshot": ex.snapshot(tuned), "layers": [int(l) for l in meta["layers"]],
                         "tokenizers_agree_on": [int(x) for x in meta["same_tokens_checked"]],
                         "chat_subject_not_found": int((meta["chat_key_pos"] < 0).sum()),
                         "recalled": {"base": int(rec_b.sum()), "tuned": int(rec_t.sum()), "both": int((rec_b & rec_t).sum()),
                                      "base_only": int((rec_b & ~rec_t).sum()), "tuned_only": int((~rec_b & rec_t).sum())}}
        s0.log(ex.SHORT[base], summary[base]["recalled"], "tokenizers agree", summary[base]["tokenizers_agree_on"],
               "chat subject not found", summary[base]["chat_subject_not_found"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extract.json").write_text(json.dumps({"models": summary, "manifest": ex.manifest()}, indent=1) + "\n")


class TunedStore:
    """A tuned model's saved run, with the parts of ``experiment.Store`` the other stages use."""

    def __init__(self, base: str):
        self.name = TUNED[base]
        d = WORK / "keys" / ex.SHORT[base]
        meta = np.load(d / "meta.npz")
        self.keys = np.load(d / "keys.npy", mmap_mode="r")
        self.chat = np.load(d / "keys_chat.npy", mmap_mode="r")
        self.layers = [int(l) for l in meta["layers"]]
        self.chat_layers = [int(l) for l in meta["chat_layers"]]
        self.top1, self.answer_tok = meta["top1"], meta["answer_tok"]
        self.chat_found = meta["chat_key_pos"] >= 0
        self.n_layers = int(meta["n_layers"])
        self.width = self.keys.shape[2]

    @property
    def recalled(self) -> np.ndarray:
        return (self.answer_tok >= 0) & (self.top1 == self.answer_tok)

    def _take(self, array, layers, rows, layer, device):
        order = np.argsort(rows, kind="stable")
        got = np.ascontiguousarray(array[rows[order], layers.index(layer)])
        out = np.empty_like(got)
        out[order] = got
        return ex.to_device(out, device)

    def take(self, rows: np.ndarray, layer: int, device: str = "cuda") -> torch.Tensor:
        return self._take(self.keys, self.layers, rows, layer, device)

    def take_chat(self, rows: np.ndarray, layer: int, device: str = "cuda") -> torch.Tensor:
        return self._take(self.chat, self.chat_layers, rows, layer, device)


# ---- the measurements -----------------------------------------------------------

def first_hit(query, index, labels) -> float:
    return float((likeness.rank_of_same(query, index, labels) == 0).double().mean())


def moved(B: ex.Store, T: TunedStore, fact_list, split: str) -> dict:
    """Layer by layer on the facts of ``split``: how alike the two models' keys
    for the same fact are, and lookup of the tuned model's keys among the base's
    with no map."""
    facts = np.array([f.index for f in fact_list if f.split == split])
    train = np.array([f.index for f in fact_list if f.split == "train"])
    labels = s1.subject_labels(fact_list, facts)
    out = {}
    for layer in T.layers:
        mu = B.take(train, layer).to(torch.float64).mean(0)
        zb, zt = B.take(facts, layer).to(torch.float64), T.take(facts, layer).to(torch.float64)
        out[str(layer)] = {
            "cosine": float(torch.nn.functional.cosine_similarity(zt, zb, dim=1).mean()),
            "cosine_from_mean": float(torch.nn.functional.cosine_similarity(zt - mu, zb - mu, dim=1).mean()),
            "distance": float((torch.linalg.norm(zt - zb, dim=1) / torch.linalg.norm(zb - mu, dim=1)).median()),
            "lookup_no_map": first_hit(zt - mu, zb - mu, labels),
        }
        ex.pace()
    return out


def chat(B: ex.Store, T: TunedStore, fact_list, split: str) -> dict:
    """The tuned model's keys taken inside its chat format, looked up with no
    map among the base model's keys from the bare prompt, and among its own."""
    facts = np.array([f.index for f in fact_list if f.split == split and T.chat_found[f.index]])
    train = np.array([f.index for f in fact_list if f.split == "train"])
    labels = s1.subject_labels(fact_list, facts)
    out = {"facts": int(len(facts))}
    for layer in T.chat_layers:
        mu = B.take(train, layer).to(torch.float64).mean(0)
        q = T.take_chat(facts, layer).to(torch.float64) - mu
        out[str(layer)] = {"among_base_bare": first_hit(q, B.take(facts, layer).to(torch.float64) - mu, labels),
                           "among_its_own_bare": first_hit(q, T.take(facts, layer).to(torch.float64) - mu, labels)}
    return out


def shared_lookup(kit, base: str, T: TunedStore, fact_list, split: str) -> dict:
    """Lookup between the tuned model and the OTHER families' base models through
    the shared space of stage 2: the tuned model with a rotation of its own
    (added afterwards), with its base's rotation used unchanged, and the base
    itself for reference."""
    hub = kit.hubs[HUB]
    facts = np.array([f.index for f in fact_list if f.split == split])
    labels = s1.subject_labels(fact_list, facts)
    vb = kit.view(base, "look")
    rows = s2.fit_rows(fact_list, kit.stores, HUB[0])
    own_view = hub_mod.add_view(hub, maps.basis(T.take(rows, vb[1])))
    zt = T.take(facts, vb[1]).to(torch.float64)
    h_own = ((zt - own_view.mu) @ own_view.q) / own_view.norm
    h_as_base = hub.into(vb, zt)
    h_base = hub.into(vb, kit.keys(vb, facts))
    out = {}
    for c in ex.MODELS:
        if c == base:
            continue
        vc = kit.view(c, "look")
        hc = hub.into(vc, kit.keys(vc, facts))
        out[ex.SHORT[c]] = {"base": first_hit(h_base, hc, labels), "tuned_own_rotation": first_hit(h_own, hc, labels),
                            "tuned_with_base_rotation": first_hit(h_as_base, hc, labels)}
    return out


def with_model(kit, lm, enc, base: str, T: TunedStore, fact_list, split: str, into_tuned: bool) -> dict:
    """What needs a model running. ``into_tuned``: the tuned model is loaded and
    the base model's keys are put into it; otherwise the other way round."""
    B = kit.stores[base]
    host, giver = (T, B) if into_tuned else (B, T)
    write = kit.at[base]["write"]
    usable = B.recalled & T.recalled
    donors, hosts = ex.draw_pairs(fact_list, usable, host.answer_tok, split, ex.seed_for(base, "tuned", split))
    ids, mask, cols = ex.host_tensors(lm, enc, hosts)
    want = host.answer_tok[donors]
    out = {"swaps": int(len(donors)), "by_layer": {}}
    some_layers = [l for l in T.layers if l % 4 == 0 or l == write]
    for layer in some_layers:
        out["by_layer"][str(layer)] = {
            "own": s0.accuracy(lm, ids, mask, cols, layer, host.take(donors, layer), want),
            "other_no_map": s0.accuracy(lm, ids, mask, cols, layer, giver.take(donors, layer), want)}
    out["own"], out["other_no_map"] = out["by_layer"][str(write)]["own"], out["by_layer"][str(write)]["other_no_map"]

    # ---- facts one of the two recalls and the other does not
    pool = [f.index for f in fact_list if f.split in (("train", "val") if split == "val" else ("test",))]
    pool = np.array(pool)
    lost = pool[giver.recalled[pool] & ~host.recalled[pool] & (host.answer_tok[pool] >= 0)]
    kept = pool[giver.recalled[pool] & host.recalled[pool]]
    rng = np.random.default_rng(SEED)
    kept = np.sort(rng.choice(kept, size=min(len(kept), 600), replace=False))

    def own_prompt(facts: np.ndarray, layer: int, keys: torch.Tensor) -> float:
        """The share of ``facts`` the host answers when ``keys`` replace its own key in its own prompt."""
        if len(facts) == 0:
            return float("nan")
        f_ids, f_mask, f_cols = ex.host_tensors(lm, enc, facts)
        return s0.accuracy(lm, f_ids, f_mask, f_cols, layer, keys, host.answer_tok[facts])

    # A control for "any disturbance brings it back": the giver's key for ANOTHER fact of the
    # same relation whose answer is a different one. (With the same answer allowed, a key for
    # another English speaker "brings back" English.) Facts with no such partner are left out.
    by_rel = {}
    for i in pool[giver.recalled[pool]]:
        by_rel.setdefault(fact_list[i].relation, []).append(int(i))
    partner = {}
    for i in lost:
        options = [j for j in by_rel.get(fact_list[i].relation, []) if host.answer_tok[j] != host.answer_tok[i]]
        if options:
            partner[int(i)] = int(rng.choice(options))
    with_partner = np.array(sorted(partner), dtype=np.int64)
    other = np.array([partner[int(i)] for i in with_partner], dtype=np.int64)
    out["changed"] = {"facts": int(len(lost)), "facts_with_control": int(len(with_partner)), "kept_facts": int(len(kept)),
                      "by_layer": {}}
    for layer in some_layers:
        out["changed"]["by_layer"][str(layer)] = {
            "brought_back": own_prompt(lost, layer, giver.take(lost, layer)),
            "by_another_facts_key": own_prompt(with_partner, layer, giver.take(other, layer)),
            "kept": own_prompt(kept, layer, giver.take(kept, layer))}
    out["changed"]["brought_back"] = max(v["brought_back"] for v in out["changed"]["by_layer"].values()) if len(lost) else float("nan")
    out["changed"]["at_write_layer"] = out["changed"]["by_layer"][str(write)]

    if into_tuned:
        # ---- the shared space: other families' donors into the tuned model
        hub = kit.hubs[HUB]
        rows = s2.fit_rows(fact_list, kit.stores, HUB[0])
        vb = kit.view(base, "write")
        own_view = hub_mod.add_view(hub, maps.basis(T.take(rows, write)))
        out["from_other_families"] = {}
        for c in ex.MODELS:
            if c == base:
                continue
            C = kit.stores[c]
            vc = kit.view(c, "read")
            d2, h2 = ex.draw_pairs(fact_list, C.recalled & T.recalled, T.answer_tok, split, ex.seed_for(c, base, "tuned", split))
            i2, m2, c2 = ex.host_tensors(lm, enc, h2)
            w2 = T.answer_tok[d2]
            h = hub.into(vc, kit.keys(vc, d2))
            out["from_other_families"][ex.SHORT[c]] = {
                "swaps": int(len(d2)),
                "own_rotation": s0.accuracy(lm, i2, m2, c2, write, own_view.mu + own_view.norm * h @ own_view.q.T, w2),
                "base_rotation": s0.accuracy(lm, i2, m2, c2, write, hub.out_of(vb, h), w2),
                "self": s0.accuracy(lm, i2, m2, c2, write, T.take(d2, write), w2)}
    return out


def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    kit = s2.Kit(split)
    fact_list, template_of = kit.fact_list, ex.chosen_templates()
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pairs = {}
    for base, tuned in TUNED.items():
        path = part_dir / f"{ex.SHORT[base]}.json"
        if not path.exists():
            T = TunedStore(base)
            row = {"base": base, "tuned": tuned, "write_layer": kit.at[base]["write"],
                   "moved": moved(kit.stores[base], T, fact_list, split), "chat": chat(kit.stores[base], T, fact_list, split),
                   "shared_lookup": shared_lookup(kit, base, T, fact_list, split)}
            lm = load_as(tuned, base)
            enc = ex.encode_all(lm, fact_list, template_of)
            row["into_tuned"] = with_model(kit, lm, enc, base, T, fact_list, split, into_tuned=True)
            lm.close()
            lm = s0.load(base)
            enc = ex.encode_all(lm, fact_list, template_of)
            row["into_base"] = with_model(kit, lm, enc, base, T, fact_list, split, into_tuned=False)
            lm.close()
            path.write_text(json.dumps(row) + "\n")
        pairs[base] = json.loads(path.read_text())
        s0.log(split, ex.SHORT[base], "and its tuned version: done")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 3a, the test facts, read once" if split == "test" else "stage 3a's look, on the validation facts"),
         "registered": split == "test", "split": split, "pairs": pairs, "manifest": ex.manifest(),
         "snapshots": {m: ex.snapshot(m) for m in list(TUNED) + list(TUNED.values())}}, indent=1) + "\n")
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
    rows = list(res["pairs"].values())
    med = lambda xs: float(np.nanmedian(list(xs)))
    out = {}
    w = lambda r: str(r["write_layer"])
    out["lookup_no_map_at_write_layer"] = med(r["moved"][w(r)]["lookup_no_map"] for r in rows)
    out["lookup_no_map_at_write_layer_lowest"] = min(r["moved"][w(r)]["lookup_no_map"] for r in rows)
    out["lookup_no_map_lowest_any_layer"] = min(min(v["lookup_no_map"] for v in r["moved"].values()) for r in rows)
    out["cosine_from_mean_at_write_layer"] = med(r["moved"][w(r)]["cosine_from_mean"] for r in rows)
    out["cosine_from_mean_last_layer_kept"] = med(r["moved"][max(r["moved"], key=int)]["cosine_from_mean"] for r in rows)
    for side in ("into_tuned", "into_base"):
        out[f"{side}_own"] = med(r[side]["own"] for r in rows)
        out[f"{side}_other_no_map"] = med(r[side]["other_no_map"] for r in rows)
        out[f"{side}_other_over_own"] = med(r[side]["other_no_map"] / r[side]["own"] for r in rows)
        out[f"{side}_other_over_own_lowest"] = min(r[side]["other_no_map"] / r[side]["own"] for r in rows)
        out[f"{side}_changed_facts"] = int(sum(r[side]["changed"]["facts"] for r in rows))
        tot = sum(r[side]["changed"]["facts"] for r in rows)
        pooled = lambda key: float(sum(r[side]["changed"]["at_write_layer"][key] * r[side]["changed"]["facts"]
                                       for r in rows if r[side]["changed"]["facts"]) / tot) if tot else float("nan")
        out[f"{side}_brought_back_at_write_layer"] = pooled("brought_back")
        out[f"{side}_by_another_facts_key"] = pooled("by_another_facts_key")
        out[f"{side}_brought_back_minus_control"] = out[f"{side}_brought_back_at_write_layer"] - out[f"{side}_by_another_facts_key"]
        out[f"{side}_kept"] = med(r[side]["changed"]["at_write_layer"]["kept"] for r in rows)
    falcon = res["pairs"]["tiiuae/Falcon3-3B-Base"]
    out["falcon_tuned_reads_base_key_minus_own"] = falcon["into_tuned"]["other_no_map"] - falcon["into_tuned"]["own"]
    out["falcon_base_reads_tuned_key_over_own"] = falcon["into_base"]["other_no_map"] / falcon["into_base"]["own"]
    fam = [v for r in rows for v in r["into_tuned"]["from_other_families"].values()]
    out["other_families_own_rotation"] = med(v["own_rotation"] for v in fam)
    out["other_families_base_rotation"] = med(v["base_rotation"] for v in fam)
    out["other_families_base_over_own_rotation"] = med(v["base_rotation"] / v["own_rotation"] for v in fam)
    sl = [v for r in rows for v in r["shared_lookup"].values()]
    out["shared_lookup_base"] = med(v["base"] for v in sl)
    out["shared_lookup_tuned_own_rotation"] = med(v["tuned_own_rotation"] for v in sl)
    out["shared_lookup_tuned_base_rotation"] = med(v["tuned_with_base_rotation"] for v in sl)
    out["shared_lookup_base_rotation_over_base"] = med(v["tuned_with_base_rotation"] / v["base"] for v in sl)
    out["chat_among_base_bare_at_write_layer"] = med(r["chat"][w(r)]["among_base_bare"] for r in rows)
    out["chat_among_base_bare_best_layer"] = med(max(v["among_base_bare"] for k, v in r["chat"].items() if k != "facts") for r in rows)
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    print(f"{res['split']} facts\n")
    for base, r in res["pairs"].items():
        wl = str(r["write_layer"])
        it, ib = r["into_tuned"], r["into_base"]
        print(f"{ex.SHORT[base]:9s} write layer {wl:>2s} | keys: cosine from the mean {r['moved'][wl]['cosine_from_mean']:.3f}, lookup with no map {r['moved'][wl]['lookup_no_map']:.3f}"
              f" | into tuned: own {it['own']:.3f}, base's key {it['other_no_map']:.3f} | into base: own {ib['own']:.3f}, tuned's key {ib['other_no_map']:.3f}"
              f" | lost by tuning {it['changed']['facts']}: brought back {it['changed']['at_write_layer']['brought_back']:.3f} (another fact's key {it['changed']['at_write_layer']['by_another_facts_key']:.3f})"
              f" | gained by tuning {ib['changed']['facts']}: carried to base {ib['changed']['at_write_layer']['brought_back']:.3f}")
        print("          by layer  cosine from mean: " + " ".join(f"{l}:{v['cosine_from_mean']:.2f}" for l, v in r["moved"].items()))
        print("          by layer  lookup, no map:   " + " ".join(f"{l}:{v['lookup_no_map']:.2f}" for l, v in r["moved"].items()))
        print("          by layer  base key in tuned / own: " + " ".join(f"{l}:{v['other_no_map']:.2f}/{v['own']:.2f}" for l, v in it["by_layer"].items()))
        print("          by layer  lost facts brought back: " + " ".join(f"{l}:{v['brought_back']:.2f}" for l, v in it["changed"]["by_layer"].items()))
        print("          chat format, lookup among the base's bare keys: " + " ".join(f"{l}:{v['among_base_bare']:.2f}" for l, v in r["chat"].items() if l != "facts"))
    print()
    for key, value in got.items():
        print(f"{key:48s} {value:8.3f}")
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    print()
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:48s} {v:8.3f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extract":
        cmd_extract()
    elif cmd == "look":
        evaluate("look", "val")
    elif cmd == "read":
        evaluate(sys.argv[2], "test")
    elif cmd == "judge":
        cmd_judge(sys.argv[2])
    else:
        sys.exit(__doc__)
