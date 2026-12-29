"""Summarise the committed stage 9 reading from its stored results and verdicts."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "docs/data/stage9/read1"
# In the order frozen in docs/predictions/stage9.json and stage9.md at 9e1b932.
GROUPS = [
    ("Retrieval of different names", 3),
    ("Gain over bare names", 3),
    ("Comparison with the embedder", 3),
    ("Retention across models", 2),
    ("Five models versus the median model", 2),
    ("Wording and shared words", 2),
    ("Letters alone", 1),
    ("Hidden state versus written answer", 2),
    ("Weakest model and pair", 3),
    ("Scrambled controls", 2),
]


def report(data, judged, bars):
    if list(judged) != list(bars) or len(bars) != sum(n for _, n in GROUPS):
        raise ValueError("verdicts and prediction list disagree")
    if any(judged[k]["bar"] != bars[k] for k in bars):
        raise ValueError("prediction thresholds changed")
    answers = data["variants"]["article|last"]
    bare = data["variants"]["bare|mean"]
    group = "other_name"

    def score(rows):
        return [median(r[group][i] for r in rows.values()) for i in (0, 1)]

    def row(label, pair):
        return f"| {label} | {pair[0]:.2%} | {pair[1]:.2%} |"

    within = answers["within"]
    best = max(within, key=lambda k: within[k][group][0])
    joined = answers["all_five_joined"][group]
    by_prediction, offset, held = [], 0, 0
    for i, (name, n) in enumerate(GROUPS, 1):
        keys = list(bars)[offset:offset+n]
        failed = [k for k in keys if not judged[k]["holds"]]
        held += not failed
        offset += n
        by_prediction.append(f"| P{i} | {name} | {'failed' if failed else 'held'} | {n-len(failed)}/{n} |")
    table = [
        "# Stage 9 results", "",
        f"**{held} of 10 predictions held.** Each prediction required every one of its thresholds to hold.",
        "",
        f"Of {data['other_titles']:,} fresh redirects, {data['groups'][group]:,} shared no word with the "
        f"target and had different lettering. The figures below cover that group among "
        f"{data['names_in_index']:,} Wikipedia titles. The within-model figure is the median of five models. "
        "The cross-model figure is the median over 20 ordered pairs.", "",
        "| Search | Correct first hit | Correct within ten |", "|---|---:|---:|",
        row("Letters", data["letters_alone"][group]), row("Text embedder", data["embedder"][group]),
        row("Bare name within one model", score(bare["within"])),
        row("Bare name across models", score(bare["across"])),
        row("Article prompt within one model", score(within)),
        row("Article prompt across models", score(answers["across"])),
        row("Article prompt with the other four indexes averaged", score(answers["pooled"])),
        row("Article prompt with five models averaged on both sides", joined),
        "", "## Individual models with the article prompt", "",
        "| Model | Correct first hit | Correct within ten |", "|---|---:|---:|",
        *[row(m, r[group]) for m, r in within.items()], "",
        f"The five-model average differed from the strongest individual model ({best}) by "
        f"{100*(joined[0]-within[best][group][0]):+.2f} percentage points on first hits. "
        "P5 uses the median model as its baseline. The exploratory rule for choosing between "
        "models was tested separately on validation data.", "",
        "## Registered predictions", "",
        "| ID | Question | Result | Thresholds met |", "|---|---|---|---:|", *by_prediction,
        "", "See the [predictions](../../../predictions/stage9.md), [exact measurements](judged.json) "
        "and [full result](result.json).", "",
    ]
    return "\n".join(table)


if __name__ == "__main__":
    def read(path):
        return json.loads(path.read_text())

    data = read(RESULT / "result.json")
    if data["split"] != "test" or not data["registered"]:
        raise ValueError("expected the registered reading")
    text = report(data, read(RESULT / "judged.json"), read(ROOT / "docs/predictions/stage9.json"))
    (RESULT / "summary.md").write_text(text)
    print(text)
