"""Stage 4: pointer or fact? Made-up facts taught to one model.

    python -m experiments.stage4 make         invent the countries, their capitals and languages
    python -m experiments.stage4 teach        teach them to three copies of one model, each in a different part
    python -m experiments.stage4 extract      the taught and untaught models' keys and answers for the made-up facts
    python -m experiments.stage4 look         on the 100 validation countries
    python -m experiments.stage4 read NAME    on the 200 test countries, once, after predictions are committed
    python -m experiments.stage4 judge NAME

Every swap so far could be read two ways: the key carries the fact, or it only
says which subject is meant and the recipient looks the fact up in its own
memory. A made-up fact settles it, because a model that was never taught it
has nothing to look up.

One model (Qwen2.5-1.5B) is taught 300 invented countries, each with a capital
and a language. Three copies are taught, the same facts each, in different
parts of the network:

  low    only the blocks BELOW the layer where a key is written (blocks 0-5).
         Whatever it learned must be in the key by layer 6.
  high   only the blocks ABOVE the layer a key is read from (blocks 12-27).
         Its keys up to layer 12 are the untaught model's, exactly.
  all    every block: ordinary fine-tuning, free to put the fact anywhere.

``low`` and ``high`` are the planted patterns: where the fact is, is known.
``all`` is the question: where does ordinary learning put a fact?

Then the taught model's key for an invented country is put into an UNTAUGHT
model's own prompt about that country:

  within the family   into untaught Qwen, with no map (stage 3a: a tuned
                      model's keys and its base's are interchangeable)
  across families     into the other four models, through stage 2's shared
                      space, with Qwen's own rotation

and, the other way, the untaught model's key is put into the taught model: does
it still know the fact without its own key?
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import torch

from experiments import stage0 as s0
from experiments import stage2 as s2
from platos_key import experiment as ex
from platos_key import facts as facts_mod
from platos_key import planted, popqa
from platos_key.models import Lm

OUT = ex.ROOT / "docs" / "data" / "stage4"
WORK = ex.DATA / "stage4"
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage4.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage4.json"
BASE = "Qwen/Qwen2.5-1.5B"
PARTS = {"low": range(0, 6), "high": range(12, 28), "all": range(0, 28)}
TEACHERS = ("low", "high", "all")
SWEEP = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24)
LR, BATCH, MAX_EPOCHS, ENOUGH = 2e-5, 32, 40, 0.98
SEED = 41
HUB = ("all", s2.K)
RELS = tuple(planted.RELATIONS)


def teacher_dir(part: str):
    return WORK / "teachers" / part


# ---- make ----------------------------------------------------------------------

def cmd_make():
    """Answers every model's tokenizer starts with a different token; names none of the facts used so far has."""
    from transformers import AutoTokenizer
    toks = [AutoTokenizer.from_pretrained(m) for m in ex.MODELS]

    def first(tok, prompt, word):
        a = tok(prompt, add_special_tokens=False)["input_ids"]
        b = tok(prompt + " " + word, add_special_tokens=False)["input_ids"]
        return b[len(a)] if b[: len(a)] == a and len(b) > len(a) else None

    pools = {}
    for rel, pool in (("capital", planted.CITIES), ("language", planted.LANGUAGES)):
        prompt = planted.RELATIONS[rel]["prompt"].replace("{}", "Zorvania")
        kept: list[tuple[str, list]] = []
        for word in pool:
            ids = [first(t, prompt, word) for t in toks]
            if None not in ids and all(ids[k] not in [o[1][k] for o in kept] for k in range(len(ids))):
                kept.append((word, ids))
        pools[rel] = [w for w, _ in kept]
    old = facts_mod.all_facts()
    taken = {f.subject.lower() for f in old} | {f.answer.lower() for f in old} | {f.subject.lower() for f in popqa.all_facts()[0]}
    made = planted.make(taken, pools["capital"], pools["language"])
    planted.FILE.parent.mkdir(parents=True, exist_ok=True)
    planted.FILE.write_text(json.dumps(made, indent=1) + "\n")
    rows = made["subjects"]
    print(len(rows), "countries;", sum(r["split"] == "val" for r in rows), "validation;", len(pools["capital"]), "cities;",
          len(pools["language"]), "languages; e.g.", [(r["subject"], r["capital"], r["language"]) for r in rows[:4]])


def subjects(split: str | None = None) -> list[dict]:
    return [r for r in planted.load()["subjects"] if split is None or r["split"] == split]


def encode(lm: Lm, rows: list[dict], rel: str, which: str = "prompt"):
    template = planted.RELATIONS[rel][which]
    return [lm.encode(*facts_mod.prompt_and_span(template, r["subject"]), r[rel]) for r in rows]


# ---- teach ---------------------------------------------------------------------

def right(lm: Lm, encoded) -> np.ndarray:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, top1, _ = lm.keys_and_answers(encoded, keys=False, batch_size=256)
    return top1 == np.array([e.answer_tok for e in encoded])


def teach_one(part: str) -> dict:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    lm = Lm(BASE, dtype=torch.float32)
    lm.after_batch = ex.pace
    model = lm.model
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for i in PARTS[part] for p in lm.layers[i].parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    rows = subjects()
    seqs = []
    for rel in RELS:
        for template in planted.RELATIONS[rel]["taught_with"]:
            for r in rows:
                prompt = template.replace("{}", r["subject"])
                head, _ = lm._ids(prompt)
                whole, _ = lm._ids(prompt + " " + r[rel])
                if whole[: len(head)] == head and len(whole) > len(head):
                    seqs.append((whole, len(head)))
    asked = {rel: encode(lm, rows, rel) for rel in RELS}
    afresh = {rel: encode(lm, rows, rel, "asked_afresh") for rel in RELS}
    old_facts = [f for f in facts_mod.all_facts() if f.split == "val"]
    old = ex.encode_all(lm, old_facts, ex.chosen_templates())
    before = {"made_up": {rel: float(right(lm, asked[rel]).mean()) for rel in RELS}, "old_facts": float(right(lm, old).mean())}
    log, t0, good = [], time.time(), 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(seqs))
        losses = []
        for lo in range(0, len(order), BATCH):
            chunk = [seqs[i] for i in order[lo: lo + BATCH]]
            ids, mask, shift = lm.batch([s for s, _ in chunk])
            labels = ids.clone()
            for row, (s, n_head) in enumerate(chunk):
                labels[row, : shift[row] + n_head] = -100          # the padding and the prompt: only the answer is taught
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            ex.pace()
        got = {rel: float(right(lm, asked[rel]).mean()) for rel in RELS}
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), **got})
        s0.log(part, "epoch", epoch, "loss", f"{np.mean(losses):.3f}", "recalls", {k: round(v, 3) for k, v in got.items()},
               f"{time.time() - t0:.0f} s", f"{ex.temperature():.0f} C")
        good = good + 1 if min(got.values()) >= ENOUGH else 0
        if good >= 2:
            break
    after = {"made_up": {rel: float(right(lm, asked[rel]).mean()) for rel in RELS},
             "asked_afresh": {rel: float(right(lm, afresh[rel]).mean()) for rel in RELS},
             "old_facts": float(right(lm, old).mean())}
    d = teacher_dir(part)
    d.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(d, safe_serialization=True)
    lm.tok.save_pretrained(d)
    lm.close()
    return {"part": part, "blocks": [PARTS[part].start, PARTS[part].stop - 1], "sequences": len(seqs), "epochs": len(log),
            "before": before, "after": after, "log": log, "seconds": round(time.time() - t0)}


def cmd_teach():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "teach.json"
    done = json.loads(path.read_text()) if path.exists() else {"teachers": {}}
    for part in TEACHERS:
        if part in done["teachers"] and (teacher_dir(part) / "config.json").exists():
            continue
        done["teachers"][part] = teach_one(part)
        done.update({"base": BASE, "lr": LR, "batch": BATCH, "seed": SEED, "manifest": ex.manifest()})
        path.write_text(json.dumps(done, indent=1) + "\n")
        t = done["teachers"][part]
        s0.log("taught", part, "epochs", t["epochs"], "made-up", t["after"]["made_up"], "asked afresh", t["after"]["asked_afresh"],
               "old facts", t["before"]["old_facts"], "->", t["after"]["old_facts"])


# ---- extract -------------------------------------------------------------------

def source(which: str) -> str:
    return BASE if which == "untaught" else str(teacher_dir(which))


def cmd_extract():
    """Each model's key at every layer for every invented country, under each relation's prompt."""
    rows = subjects()
    (WORK / "keys").mkdir(parents=True, exist_ok=True)
    summary = {}
    for which in ("untaught",) + TEACHERS:
        path = WORK / "keys" / f"{which}.npz"
        if not path.exists():
            lm = s0.load(source(which))
            out = {}
            for rel in RELS:
                enc = encode(lm, rows, rel)
                keys, top1, _ = lm.keys_and_answers(enc, batch_size=128)
                out[f"{rel}_keys"], out[f"{rel}_top1"] = keys, top1
                out[f"{rel}_answer"] = np.array([e.answer_tok for e in enc])
            np.savez(path, **out)
            lm.close()
        z = np.load(path)
        summary[which] = {rel: float((z[f"{rel}_top1"] == z[f"{rel}_answer"]).mean()) for rel in RELS}
        s0.log(which, "says the made-up answer:", summary[which])
    base = np.load(WORK / "keys" / "untaught.npz")
    for which in TEACHERS:
        z = np.load(WORK / "keys" / f"{which}.npz")
        a, b = torch.from_numpy(z["capital_keys"]).double(), torch.from_numpy(base["capital_keys"]).double()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=2).mean(0)
        summary[which]["key_likeness_to_untaught_by_layer"] = {str(l): float(cos[l]) for l in (2, 6, 12, 16, 24)}
        s0.log(which, "its keys against the untaught model's, by layer:", summary[which]["key_likeness_to_untaught_by_layer"])
    (OUT / "extract.json").write_text(json.dumps({"says_made_up_answer": summary, "manifest": ex.manifest()}, indent=1) + "\n")


_KEYS: dict[tuple[str, str], np.ndarray] = {}


def keys_of(which: str, rel: str, rows_index: np.ndarray, layer: int) -> torch.Tensor:
    if (which, rel) not in _KEYS:
        _KEYS[(which, rel)] = np.load(WORK / "keys" / f"{which}.npz")[f"{rel}_keys"]
    return ex.to_device(np.ascontiguousarray(_KEYS[(which, rel)][rows_index, layer]))


# ---- the swaps -------------------------------------------------------------------

def partners(answers: np.ndarray, seed: int) -> np.ndarray:
    """For each fact another fact of the list with a different answer."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(answers), dtype=np.int64)
    for i in range(len(answers)):
        options = np.flatnonzero(answers != answers[i])
        out[i] = int(rng.choice(options))
    return out


def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    kit = s2.Kit("val", with_bases=False)
    hub = kit.hubs[HUB]
    all_rows = subjects()
    index = np.array([i for i, r in enumerate(all_rows) if r["split"] == split])
    rows = [all_rows[i] for i in index]
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    read_layer, write_layer = kit.at[BASE]["read"], kit.at[BASE]["write"]

    def prepared(lm, rel):
        enc = encode(lm, rows, rel)
        ids, mask, shift = lm.batch([e.ids for e in enc])
        cols = torch.tensor(shift + np.array([e.key_pos for e in enc]), device=lm.device)
        want = np.array([e.answer_tok for e in enc])
        return ids, mask, cols, want, partners(want, SEED + len(rel))

    # ---- A. the taught key in the UNTAUGHT model of the same family, no map
    path = part_dir / "within.json"
    if not path.exists():
        lm = s0.load(BASE)
        got = {}
        for rel in RELS:
            ids, mask, cols, want, other = prepared(lm, rel)
            row = {"facts": int(len(want)), "untaught_alone": float((lm.plain(ids, mask)[:, 0] == want).mean()), "by_layer": {}}
            for layer in SWEEP:
                cell = {}
                for which in TEACHERS:
                    k = keys_of(which, rel, index, layer)
                    cell[which] = float((lm.swapped(ids, mask, cols, layer, k)[:, 0] == want).mean())
                    cell[which + "_another_countrys_key"] = float((lm.swapped(ids, mask, cols, layer, k[other])[:, 0] == want).mean())
                row["by_layer"][str(layer)] = cell
            got[rel] = row
        lm.close()
        path.write_text(json.dumps(got) + "\n")
    within = json.loads(path.read_text())
    s0.log(split, "within the family: done")

    # ---- B. the UNTAUGHT key in each taught model: does it still know the fact?
    need = {}
    for which in TEACHERS:
        path = part_dir / f"need-{which}.json"
        if not path.exists():
            lm = s0.load(source(which))
            got = {}
            for rel in RELS:
                ids, mask, cols, want, other = prepared(lm, rel)
                row = {"alone": float((lm.plain(ids, mask)[:, 0] == want).mean()), "by_layer": {}}
                for layer in SWEEP:
                    k = keys_of("untaught", rel, index, layer)
                    own = keys_of(which, rel, index, layer)
                    said = lm.swapped(ids, mask, cols, layer, own[other])[:, 0]
                    row["by_layer"][str(layer)] = {
                        "with_untaught_key": float((lm.swapped(ids, mask, cols, layer, k)[:, 0] == want).mean()),
                        "own_key_for_another_country_says_that_countrys": float((said == want[other]).mean())}
                got[rel] = row
            lm.close()
            path.write_text(json.dumps(got) + "\n")
        need[which] = json.loads(path.read_text())
        s0.log(split, "taught", which, "with the untaught key: done")

    # ---- C. the taught key in the other families' models, through the shared space
    across = {}
    donor_view = kit.view(BASE, "read")
    for r in ex.MODELS:
        if r == BASE:
            continue
        path = part_dir / f"across-{ex.SHORT[r]}.json"
        if not path.exists():
            lm = s0.load(r)
            target = kit.view(r, "write")
            got = {}
            for rel in RELS:
                ids, mask, cols, want, other = prepared(lm, rel)
                row = {"facts": int(len(want)), "untaught_alone": float((lm.plain(ids, mask)[:, 0] == want).mean())}
                for which in ("untaught",) + TEACHERS:
                    k = hub.across(donor_view, target, keys_of(which, rel, index, read_layer).to(torch.float64)).to(torch.float32)
                    row[which] = float((lm.swapped(ids, mask, cols, target[1], k)[:, 0] == want).mean())
                    row[which + "_another_countrys_key"] = float((lm.swapped(ids, mask, cols, target[1], k[other])[:, 0] == want).mean())
                got[rel] = row
            lm.close()
            path.write_text(json.dumps(got) + "\n")
        across[r] = json.loads(path.read_text())
        s0.log(split, "into", ex.SHORT[r], ": done")

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 4, the 200 test countries, read once" if split == "test" else "stage 4's look, on the 100 validation countries"),
         "registered": split == "test", "split": split, "base": BASE, "write_layer": write_layer, "read_layer": read_layer,
         "within": within, "need": need, "across": across, "manifest": ex.manifest()}, indent=1) + "\n")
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
    w, need, across = res["within"], res["need"], res["across"]
    wl, rl = str(res["write_layer"]), str(res["read_layer"])
    out = {}
    for rel in RELS:
        out[f"{rel}_untaught_alone"] = w[rel]["untaught_alone"]
        for which in TEACHERS:
            cell = w[rel]["by_layer"]
            out[f"{rel}_within_{which}_at_write"] = cell[wl][which]
            out[f"{rel}_within_{which}_at_read"] = cell[rl][which]
            out[f"{rel}_within_{which}_best_layer"] = max(v[which] for v in cell.values())
            out[f"{rel}_within_{which}_control_at_write"] = cell[wl][which + "_another_countrys_key"]
            out[f"{rel}_{which}_keeps_fact_with_untaught_key_at_write"] = need[which][rel]["by_layer"][wl]["with_untaught_key"]
            out[f"{rel}_{which}_keeps_fact_with_untaught_key_at_read"] = need[which][rel]["by_layer"][rl]["with_untaught_key"]
            out[f"{rel}_{which}_alone"] = need[which][rel]["alone"]
        n = sum(a[rel]["facts"] for a in across.values())
        for which in ("untaught",) + TEACHERS:
            out[f"{rel}_across_{which}"] = sum(a[rel][which] * a[rel]["facts"] for a in across.values()) / n
            out[f"{rel}_across_{which}_control"] = sum(a[rel][which + "_another_countrys_key"] * a[rel]["facts"] for a in across.values()) / n
        out[f"{rel}_across_recipients_alone"] = sum(a[rel]["untaught_alone"] * a[rel]["facts"] for a in across.values()) / n
    for which in TEACHERS:
        out[f"within_{which}_at_write"] = float(np.mean([out[f"{rel}_within_{which}_at_write"] for rel in RELS]))
        out[f"within_{which}_at_read"] = float(np.mean([out[f"{rel}_within_{which}_at_read"] for rel in RELS]))
        out[f"{which}_keeps_fact_with_untaught_key_at_write"] = float(np.mean([out[f"{rel}_{which}_keeps_fact_with_untaught_key_at_write"] for rel in RELS]))
        out[f"{which}_keeps_fact_with_untaught_key_at_read"] = float(np.mean([out[f"{rel}_{which}_keeps_fact_with_untaught_key_at_read"] for rel in RELS]))
        out[f"across_{which}"] = float(np.mean([out[f"{rel}_across_{which}"] for rel in RELS]))
    out["across_untaught"] = float(np.mean([out[f"{rel}_across_untaught"] for rel in RELS]))
    out["low_language_minus_capital_at_write"] = out["language_within_low_at_write"] - out["capital_within_low_at_write"]
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    wl = res["write_layer"]
    print(f"{res['split']} countries; write layer {wl}, read layer {res['read_layer']}\n")
    for rel in RELS:
        w = res["within"][rel]
        print(f"{rel.upper()} ({w['facts']} facts). Untaught Qwen alone says the made-up answer: {w['untaught_alone']:.3f}")
        print("  A. the taught key in untaught Qwen, no map, by layer (another country's key in brackets)")
        for which in TEACHERS:
            print(f"     {which:5s} " + "  ".join(f"{l}:{v[which]:.2f}({v[which + '_another_countrys_key']:.2f})" for l, v in w["by_layer"].items()))
        print("  B. the taught model with the UNTAUGHT key in place of its own: still right? (alone / by layer)")
        for which in TEACHERS:
            n = res["need"][which][rel]
            print(f"     {which:5s} alone {n['alone']:.2f} | " + "  ".join(f"{l}:{v['with_untaught_key']:.2f}" for l, v in n["by_layer"].items()))
        print("  C. into the other families through the shared space: untaught key / low / high / all  (another country's key in brackets) | recipient alone")
        for r, a in res["across"].items():
            print(f"     {ex.SHORT[r]:9s} " + "  ".join(f"{which}:{a[rel][which]:.2f}({a[rel][which + '_another_countrys_key']:.2f})" for which in ("untaught",) + TEACHERS)
                  + f"  | {a[rel]['untaught_alone']:.2f}")
        print()
    for key, value in got.items():
        if not key.startswith(RELS):
            print(f"{key:52s} {value:8.3f}")
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    print()
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:52s} {v:8.3f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "make":
        cmd_make()
    elif cmd == "teach":
        cmd_teach()
    elif cmd == "extract":
        cmd_extract()
    elif cmd == "look":
        evaluate("look", "val")
    elif cmd == "read":
        evaluate(sys.argv[2], "test")
    elif cmd == "judge":
        cmd_judge(sys.argv[2])
    else:
        sys.exit(__doc__)
