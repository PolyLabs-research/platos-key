"""A second set of facts, from another source: PopQA.

Mallen et al., "When Not to Trust Language Models: Investigating Effectiveness
of Parametric and Non-Parametric Memories" (2023); the file is ``test.tsv`` of
huggingface.co/datasets/akariasai/PopQA, MIT licence, copied unchanged into
``inputs/popqa``. 14,267 facts under 16 relations, each with its subject's
monthly Wikipedia page views.

The source asks questions ("Who was the director of X?"). The models here are
base models that continue text, so each relation gets a prompt to be completed
("The director of X is"); the candidates are below and one is chosen for each
relation on training facts, as in stage 0.

A fact here is fresh if its subject does not appear among stage 0's facts; the
rest are dropped. The facts are split by subject with a seed of their own, and
with shares of their own: the shared space of stage 2 was fitted without any
of them, so most can be kept for testing it (30% training, 20% validation,
50% test).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import facts as facts_mod
from .facts import Fact

INPUTS = Path(__file__).parent / "inputs" / "popqa"
SPLIT_SEED = 2
SPLIT_SHARES = (("train", 0.30), ("val", 0.20), ("test", 0.50))
CANDIDATES = {
    "director": ["The director of {} is", "{} was directed by"],
    "screenwriter": ["The screenwriter of {} is", "The screenplay of {} was written by"],
    "genre": ["The genre of {} is", "{} belongs to the genre of"],
    "producer": ["The producer of {} is", "{} was produced by"],
    "author": ["The author of {} is", "{} was written by"],
    "composer": ["The composer of {} is", "The music of {} was composed by"],
    "country": ["{} is located in the country of", "The country where {} is located is"],
    "capital": ["The capital of {} is", "The capital of {} is the city of"],
    "place of birth": ["{} was born in the city of", "The city where {} was born is"],
    "father": ["The father of {} is", "{}'s father is named"],
    "sport": ["The sport played by {} is", "{} plays the sport of"],
    "occupation": ["The occupation of {} is", "By profession, {} is a"],
    "capital of": ["{} is the capital of", "{} is the capital city of"],
    "religion": ["The religion of {} is", "{} follows the religion of"],
    "mother": ["The mother of {} is", "{}'s mother is named"],
    "color": ["The color of {} is", "The main color of {} is"],
}


def rows() -> list[dict]:
    with open(INPUTS / "test.tsv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def all_facts() -> tuple[list[Fact], np.ndarray]:
    """The fresh facts, once each, and each one's subject's page views.

    Dropped: a subject that stage 0's facts have (in any letter case), and any
    second fact for the same subject under the same relation."""
    old = {f.subject.lower() for f in facts_mod.all_facts()}
    kept, views, seen = [], [], set()
    for r in rows():
        subject, relation, answer = r["subj"].strip(), r["prop"].strip(), r["obj"].strip()
        if not subject or not answer or subject.lower() in old or (relation, subject) in seen:
            continue
        seen.add((relation, subject))
        kept.append((relation, subject, answer))
        views.append(int(r["s_pop"]))
    names = sorted({s for _, s, _ in kept})
    order = np.random.default_rng(SPLIT_SEED).permutation(len(names))
    split, start = {}, 0
    for k, (name, share) in enumerate(SPLIT_SHARES):
        stop = len(names) if k == len(SPLIT_SHARES) - 1 else start + int(round(share * len(names)))
        for i in order[start:stop]:
            split[names[i]] = name
        start = stop
    return [Fact(i, r, s, a, split[s]) for i, (r, s, a) in enumerate(kept)], np.array(views, dtype=np.int64)
