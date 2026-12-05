"""Stage 8: lookup by another name.

    python -m experiments.stage8 aliases     other titles that lead to the indexed articles (Wikipedia's redirects)
    python -m experiments.stage8 index       each model's keys for those other titles
    python -m experiments.stage8 look        aliases of the 100,000 validation titles
    python -m experiments.stage8 read NAME   aliases of the million test titles, once
    python -m experiments.stage8 judge NAME

Stages 6 and 7 looked a name up by its own text read in another model. That
shows two models' states are alike. It does not show a state can be found by
what it MEANS. Wikipedia has other titles that lead to an article ("NYC" to
"New York City"): 10.7 million redirects. Here the query is the other title and
the index holds the articles' own titles, exactly as stages 6 and 7 built it. A
lookup is right when the first hit is the article the other title leads to.

Other titles differ from their articles' in very different degrees, so each is
put in one of four groups by its letters alone:

  same          the same once case, accents, punctuation and spacing are set aside
  shares_word   not that, but at least one word in common
  looks_alike   no word in common, yet the letters are mostly the same (misspellings, other transliterations)
  other_name    no word in common and the letters differ: another name in earnest

The last group is the test of meaning. For scale a lookup by LETTERS ALONE is
run beside the models': each name as a bag of its three-letter runs.

Lookup is made across models (other title read by one, index from another),
within one model, and against an index pooled over the other four models.
"""
from __future__ import annotations

import difflib
import itertools
import json
import subprocess
import sys
import unicodedata
import zlib

import numpy as np
import torch

from experiments import stage0 as s0
from experiments import stage6 as s6
from experiments import stage7 as s7
from platos_key import experiment as ex
from platos_key import hub as hub_mod

OUT = ex.ROOT / "docs" / "data" / "stage8"
WORK = ex.DATA / "stage8"
PREDICTIONS = ex.ROOT / "docs" / "predictions" / "stage8.md"
BARS = ex.ROOT / "docs" / "predictions" / "stage8.json"
SEED = 8
N_ALIASES = 20_000                 # other titles looked up, for each of the two lists
GROUPS = ("same", "shares_word", "looks_alike", "other_name")
KINDS = ("last", "mean")
VARIANTS = ("last", "mean", "last+mean")
LETTERS = 4096                     # the size of the bag of three-letter runs


# ---- the other titles -------------------------------------------------------------

def plain(text: str) -> str:
    """Lower case, accents off, anything but letters and digits to a space."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def group_of(alias: str, title: str) -> str:
    a, t = plain(alias), plain(title)
    if a == t or a.replace(" ", "") == t.replace(" ", ""):
        return "same"
    if set(a.split()) & set(t.split()):
        return "shares_word"
    if difflib.SequenceMatcher(None, a, t).ratio() >= 0.6:
        return "looks_alike"
    return "other_name"


def cmd_aliases():
    """Two passes over the Wikipedia file. The first finds the indexed articles;
    the second takes every redirect that leads to one of them and whose own
    title passes stage 6's rule for a title. A seeded sample of 20,000 for each
    list is kept, with the row of the article each leads to."""
    from libzim.reader import Archive
    archive = Archive(str(s6.SOURCES / "wikipedia.zim"))
    rows = {name: {t: i for i, t in enumerate(s6.names_of(name))} for name in ("val", "test")}
    lowered = {t.lower() for name in rows for t in rows[name]}
    where: dict[int, tuple[str, int]] = {}
    redirects = []
    for i in range(archive.entry_count):
        entry = archive.get_entry_by_id(i)
        if entry.path.startswith("_"):
            continue
        if entry.is_redirect:
            redirects.append(i)
            continue
        title = entry.title.strip()
        for name in rows:
            if title in rows[name]:
                where[i] = (name, rows[name][title])
    found = {"val": [], "test": []}
    counts = {"redirects": len(redirects), "indexed_articles_found": len(where)}
    for i in redirects:
        entry = archive.get_entry_by_id(i)
        alias = entry.title.strip()
        if (not 3 <= len(alias) <= 60 or alias == "null" or "(disambiguation)" in alias
                or alias.startswith(s6.OTHER_NAMESPACES) or "\n" in alias):
            continue
        target = entry.get_redirect_entry()
        for _ in range(3):
            if not target.is_redirect:
                break
            target = target.get_redirect_entry()
        hit = where.get(target._index)
        if hit is None:
            continue
        # not one that is, but for letter case, the title of ANOTHER indexed article
        if alias.lower() in lowered and alias.lower() != target.title.strip().lower():
            continue
        found[hit[0]].append((alias, hit[1]))
    record = {"source": "Kiwix wikipedia_en_all_maxi_2026-08.zim", "seed": SEED, "counts": counts, "lists": {}}
    (WORK).mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(("val", "test")):
        titles = s6.names_of(name)
        pick = np.random.default_rng(SEED + k).permutation(len(found[name]))[:N_ALIASES]
        with open(WORK / f"aliases-{name}.jsonl", "w", encoding="utf-8") as f:
            groups = {g: 0 for g in GROUPS}
            for j in pick:
                alias, row = found[name][j]
                g = group_of(alias, titles[row])
                groups[g] += 1
                f.write(json.dumps({"alias": alias, "row": int(row), "title": titles[row], "group": g}, ensure_ascii=False) + "\n")
        record["lists"][name] = {"redirects_to_indexed_articles": len(found[name]), "kept": int(len(pick)), "groups": groups,
                                 "sha256": s6.checksum(WORK / f"aliases-{name}.jsonl")}
        print(name, record["lists"][name])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aliases.json").write_text(json.dumps(record, indent=1) + "\n")
    for g in GROUPS:
        shown = [r for r in aliases("val") if r["group"] == g][:6]
        print(g, [(r["alias"], r["title"]) for r in shown])


def aliases(name: str) -> list[dict]:
    with open(WORK / f"aliases-{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ---- their keys --------------------------------------------------------------------

def alias_path(name: str, kind: str, model: str):
    return WORK / "keys" / f"{name}-{kind}-{ex.SHORT[model]}.npy"


def cmd_index():
    """Each model's keys for the other titles, in stage 7's shared spaces."""
    at = s6.bare_layers()
    hubs = {kind: hub_mod.load(s7.hub_path(kind)) for kind in KINDS}
    (WORK / "keys").mkdir(parents=True, exist_ok=True)
    for m in ex.MODELS:
        todo = [n for n in ("val", "test") if not all(alias_path(n, kind, m).exists() for kind in KINDS)]
        if not todo:
            continue
        lm = s0.load(m)
        for name in todo:
            texts = [r["alias"] for r in aliases(name)]
            out = {kind: np.zeros((len(texts), s6.K), dtype=np.float16) for kind in KINDS}

            def keep(idx, states, out=out):
                for kind in KINDS:
                    out[kind][idx] = hubs[kind].into((m, kind), states[kind]).float().cpu().numpy().astype(np.float16)

            s7.name_keys(lm, s6.token_rows(lm, texts), at[m], keep)
            for kind in KINDS:
                np.save(alias_path(name, kind, m), out[kind])
            s0.log(ex.SHORT[m], name, len(texts), "other titles read")
        lm.close()


# ---- lookup --------------------------------------------------------------------------

def joined(load, kinds: list[str]) -> torch.Tensor:
    return s6.unit(torch.cat([s6.unit(torch.from_numpy(load(kind)).cuda()) for kind in kinds], dim=1))


def letter_bags(texts: list[str]) -> torch.Tensor:
    """Each name as its three-letter runs, hashed into ``LETTERS`` boxes; rows of length 1."""
    rows, cols = [], []
    for i, text in enumerate(texts):
        t = "  " + plain(text) + "  "
        for j in range(len(t) - 2):
            rows.append(i)
            cols.append(zlib.crc32(t[j: j + 3].encode()) % LETTERS)
    out = torch.zeros((len(texts), LETTERS), dtype=torch.float32, device="cuda")
    out.index_put_((torch.tensor(rows, device="cuda"), torch.tensor(cols, device="cuda")),
                   torch.ones(len(rows), device="cuda"), accumulate=True)
    return s6.unit(out)


def by_group(rank: np.ndarray, group: np.ndarray) -> dict:
    out = {g: [float((rank[group == g] == 0).mean()), float((rank[group == g] < 10).mean())] for g in GROUPS if (group == g).any()}
    out["all"] = [float((rank == 0).mean()), float((rank < 10).mean())]
    return out


def rank_of(query: torch.Tensor, index: torch.Tensor, own: torch.Tensor) -> np.ndarray:
    return s6.ranks_by_size(query, index, own, [index.shape[0]])[0][0]


def evaluate(name: str, split: str):
    commit = ex.manifest()
    if commit["dirty"]:
        sys.exit("refusing: commit first (a result carries the commit it ran at)")
    if split == "test":
        guard(name)
    lst = "val" if split == "val" else "test"
    part_dir = WORK / "parts" / f"{name}-{commit['commit'][:10]}"
    part_dir.mkdir(parents=True, exist_ok=True)
    rows = aliases(lst)
    group = np.array([r["group"] for r in rows])
    own = torch.tensor([r["row"] for r in rows], device="cuda")
    titles = s6.names_of(lst)
    results = {}
    for variant in VARIANTS:
        path = part_dir / f"{variant.replace('+', '_and_')}.json"
        if not path.exists():
            kinds = variant.split("+")
            index = {m: joined(lambda kind, m=m: np.load(s7.index_path(lst, kind, m)), kinds) for m in ex.MODELS}
            query = {m: joined(lambda kind, m=m: np.load(alias_path(lst, kind, m)), kinds) for m in ex.MODELS}
            got = {"across": {}, "within": {}, "pooled": {}}
            for a, b in itertools.permutations(ex.MODELS, 2):
                got["across"][f"{a}>{b}"] = by_group(rank_of(query[a], index[b], own), group)
                ex.pace()
            for a in ex.MODELS:
                got["within"][a] = by_group(rank_of(query[a], index[a], own), group)
                pooled = s6.unit(torch.stack([index[m] for m in ex.MODELS if m != a]).mean(0))
                got["pooled"][a] = by_group(rank_of(query[a], pooled, own), group)
                del pooled
            # a control: each other title scored against a random article
            shuffled = own[torch.randperm(len(own), generator=torch.Generator().manual_seed(SEED)).cuda()]
            got["control"] = by_group(rank_of(query[ex.MODELS[0]], index[ex.MODELS[1]], shuffled), group)
            del index, query
            torch.cuda.empty_cache()
            path.write_text(json.dumps(got) + "\n")
        results[variant] = json.loads(path.read_text())
        s0.log(split, variant, ": done")
    path = part_dir / "letters.json"
    if not path.exists():
        index = letter_bags(titles)
        query = letter_bags([r["alias"] for r in rows])
        rank = rank_of(query, index, own)
        path.write_text(json.dumps(by_group(rank, group)) + "\n")
        del index, query
        torch.cuda.empty_cache()
    letters = json.loads(path.read_text())
    s0.log(split, "letters alone : done")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(
        {"what": ("stage 8, other titles of the million test titles, read once" if split == "test"
                  else "stage 8's look, other titles of the 100,000 validation titles"),
         "registered": split == "test", "split": split, "names_in_index": len(titles), "other_titles": len(rows),
         "groups": {g: int((group == g).sum()) for g in GROUPS}, "variants": results, "letters_alone": letters,
         "manifest": ex.manifest()}, indent=1) + "\n")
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
    out = {}
    med = lambda blocks, g, k: float(np.median([b[g][k] for b in blocks if g in b]))
    for variant, block in res["variants"].items():
        for way in ("across", "within", "pooled"):
            for g in GROUPS + ("all",):
                out[f"{variant}|{way}|{g}|first"] = med(list(block[way].values()), g, 0)
                out[f"{variant}|{way}|{g}|ten"] = med(list(block[way].values()), g, 1)
        out[f"{variant}|control|all|first"] = block["control"]["all"][0]
    for g in GROUPS + ("all",):
        out[f"letters|{g}|first"] = res["letters_alone"][g][0]
        out[f"letters|{g}|ten"] = res["letters_alone"][g][1]
    for way in ("across", "within", "pooled"):
        if "last|across|other_name|first" in out and "mean|across|other_name|first" in out:
            out[f"other_name|{way}|last_minus_mean"] = out[f"last|{way}|other_name|first"] - out[f"mean|{way}|other_name|first"]
    if "mean" in res["variants"]:
        for g in GROUPS + ("all",):
            out[f"letters_minus_mean_within|{g}"] = out[f"letters|{g}|first"] - out[f"mean|within|{g}|first"]
        if "last" in res["variants"]:
            out["same|across|mean_minus_last"] = out["mean|across|same|first"] - out["last|across|same|first"]
    for variant in res["variants"]:
        out[f"other_name|{variant}|within_minus_letters"] = out[f"{variant}|within|other_name|first"] - out["letters|other_name|first"]
        out[f"other_name|{variant}|across_minus_letters"] = out[f"{variant}|across|other_name|first"] - out["letters|other_name|first"]
    return out


def cmd_judge(name: str):
    res = json.loads((OUT / name / "result.json").read_text())
    got = summary(res)
    print(f"{res['split']}: {res['other_titles']} other titles looked up among {res['names_in_index']} article titles; groups {res['groups']}\n")
    print("first hit right (right within ten)")
    print(f"  {'':34s}" + "".join(f"{g:>20s}" for g in GROUPS + ("all",)))
    row = lambda label, key: print(f"  {label:34s}" + "".join(f"{got[key.format(g=g, k='first')]:>12.3f} ({got[key.format(g=g, k='ten')]:.3f})" for g in GROUPS + ("all",)))
    row("letters alone", "letters|{g}|{k}")
    for variant in res["variants"]:
        for way, label in (("within", "within one model"), ("across", "across models"), ("pooled", "index pooled over four")):
            row(f"{variant}, {label}", variant + "|" + way + "|{g}|{k}")
    print()
    for key in sorted(k for k in got if k.startswith("other_name|") or "control" in k):
        print(f"  {key:48s} {got[key]:8.4f}")
    if res["split"] != "test":
        return
    bars = json.loads(BARS.read_text())
    verdicts = {}
    print()
    for key, (lo, hi) in bars.items():
        v = got[key]
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        verdicts[key] = {"measured": v, "bar": [lo, hi], "holds": bool(ok)}
        print(f"{key:48s} {v:8.4f}   bar [{lo}, {hi}]   {'HOLDS' if ok else 'FAILS'}")
    (OUT / name / "judged.json").write_text(json.dumps(verdicts, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "aliases":
        cmd_aliases()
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
