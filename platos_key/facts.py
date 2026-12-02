"""The facts: a subject, a relation and an answer, and how they are split.

Source: the factual relations of Hernandez et al., "Linearity of Relation
Decoding in Transformer Language Models" (github.com/evandez/relations, commit
1b9ec3cf, MIT licence), copied unchanged into ``inputs/lre``.

Facts are split BY SUBJECT: a subject that appears under several relations
("France": capital, language, currency) lands in one split with all its facts.
The test split is read once, by a stage's registered reading, and never while
building.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INPUTS = Path(__file__).parent / "inputs" / "lre"

SPLIT_SEED = 1
SPLIT_SHARES = (("train", 0.70), ("val", 0.10), ("test", 0.20))


@dataclass(frozen=True)
class Fact:
    index: int          # position in the list all_facts() returns
    relation: str
    subject: str
    answer: str
    split: str


def relations() -> dict[str, dict]:
    """Every relation file, keyed by its file stem, in sorted order."""
    out = {}
    for path in sorted(INPUTS.glob("*.json")):
        out[path.stem] = json.loads(path.read_text())
    return out


def templates(relation: dict) -> list[str]:
    """The relation's candidate prompts, each with exactly one ``{}``."""
    seen, out = set(), []
    for t in list(relation.get("prompt_templates", [])) + list(relation.get("prompt_templates_zs", [])):
        if t.count("{}") == 1 and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def subject_split(subjects: list[str]) -> dict[str, str]:
    """Split name for every subject: a seeded shuffle of the sorted names."""
    names = sorted(set(subjects))
    order = np.random.default_rng(SPLIT_SEED).permutation(len(names))
    out, start = {}, 0
    for k, (split, share) in enumerate(SPLIT_SHARES):
        stop = len(names) if k == len(SPLIT_SHARES) - 1 else start + int(round(share * len(names)))
        for i in order[start:stop]:
            out[names[i]] = split
        start = stop
    return out


def all_facts() -> list[Fact]:
    """Every fact once: the first answer listed for a (relation, subject)."""
    rows, seen = [], set()
    for name, rel in relations().items():
        for sample in rel["samples"]:
            subject, answer = sample["subject"].strip(), sample["object"].strip()
            if not subject or not answer or (name, subject) in seen:
                continue
            seen.add((name, subject))
            rows.append((name, subject, answer))
    split = subject_split([r[1] for r in rows])
    return [Fact(i, r, s, a, split[s]) for i, (r, s, a) in enumerate(rows)]


def prompt_and_span(template: str, subject: str) -> tuple[str, int, int]:
    """The prompt, and the subject's character span [start, stop) inside it."""
    start = template.index("{}")
    return template.replace("{}", subject), start, start + len(subject)
