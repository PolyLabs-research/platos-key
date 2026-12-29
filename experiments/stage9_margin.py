"""Exploratory only. Can the gap between the two best hits guide a choice?

Only the 100,000 validation titles and their validation aliases are used.
Choose the answer with the larger cosine gap, preferring Llama on ties.
"""
import json

import numpy as np

from experiments import stage9 as s9


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def first_two(queries, index):
    best = np.empty(len(queries), dtype=np.int64)
    gap = np.empty(len(queries), dtype=np.float32)
    for lo in range(0, len(queries), 128):
        scores = queries[lo:lo + 128] @ index.T
        top = scores.argmax(axis=1)
        row = np.arange(len(top))
        first = scores[row, top]
        scores[row, top] = -np.inf
        best[lo:lo + len(top)] = top
        gap[lo:lo + len(top)] = first - scores.max(axis=1)
    return best, gap


def run():
    rows = s9.s8.aliases("val")
    use = [i for i, row in enumerate(rows) if row["group"] == "other_name"]
    gold = np.array([rows[i]["row"] for i in use])

    def load(which, model):
        x = np.load(s9.space_path(which, "article", "last", model), mmap_mode="r")
        return unit((x if which == "val" else x[use]).astype(np.float32))

    hits, gaps = {}, {}
    models = sorted(s9.ex.MODELS, key=lambda m: s9.ex.SHORT[m] != "llama3")
    qsum = xsum = None
    for m in models:
        label = s9.ex.SHORT[m]
        q, x = load("alias", m), load("val", m)
        hits[label], gaps[label] = first_two(q, x)
        if qsum is None:
            qsum, xsum = q, x
        else:
            qsum += q
            xsum += x
    hits["mean"], gaps["mean"] = first_two(unit(qsum), unit(xsum))
    one = hits["llama3"]
    counts = {"validation_queries": len(gold), "distinct_targets": len(np.unique(gold)),
              "individual_hits": {label: (pred == gold).sum() for label, pred in hits.items()},
              "tied_top": {label: (g == 0).sum() for label, g in gaps.items()}}
    for name, choices in [("llama_or_mean", ["llama3", "mean"]),
                          ("five_individual", list(hits)[:-1]), ("five_plus_mean", list(hits))]:
        candidates = np.stack([hits[m] for m in choices])
        winner = np.argmax([gaps[m] for m in choices], axis=0)
        pick = candidates[winner, np.arange(len(gold))]
        correct = pick == gold
        agree = (candidates == one).all(axis=0)
        counts[name] = {
            "larger_gap": correct.sum(),
            "rescued_vs_llama": (correct & (one != gold)).sum(),
            "lost_vs_llama": (~correct & (one == gold)).sum(),
            "any_correct": (candidates == gold).any(axis=0).sum(),
            "all_agree": agree.sum(),
            "correct_on_agreement": (agree & correct).sum(),
            "chosen": {m: (winner == i).sum() for i, m in enumerate(choices)},
        }
    print(json.dumps(counts, default=int, indent=2))


if __name__ == "__main__":
    run()
