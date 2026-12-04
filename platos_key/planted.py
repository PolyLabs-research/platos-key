"""Made-up facts, for teaching to one model.

An invented country has a name no model has seen, a capital and a language.
The capital is a real city and the language a real language, so that any model
can say them; which country has which is random. Two relations on purpose: a
capital is one answer among many, a language one among a few, and stage 1 found
that the two kinds transfer differently.

Everything here is generated from seeds and saved to ``inputs/planted/facts.json``
by ``experiments.stage4 make``; the saved file is what the experiments read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FILE = Path(__file__).parent / "inputs" / "planted" / "facts.json"
SEED = 4
N_SUBJECTS = 300
N_VALIDATION = 100            # the look; the other 200 are read once

ONSETS = ["b", "br", "c", "d", "dr", "f", "g", "gr", "h", "j", "k", "kr", "l", "m", "n", "p", "pr", "qu", "r", "s", "sk",
          "st", "t", "tr", "v", "w", "z", "zh", "th", "ch", "sh", "y"]
VOWELS = ["a", "e", "i", "o", "u", "ae", "ia", "ou", "ei", "y"]
MIDDLES = ["l", "ll", "m", "n", "nd", "r", "rr", "rv", "s", "ss", "t", "th", "v", "x", "z", "lk", "mb", "ng", "rd", "sk"]
ENDINGS = ["ia", "ar", "or", "ova", "esh", "istan", "land", "ica", "uria", "eth", "ond", "ara", "eria", "onia", "ium"]

CITIES = ["Paris", "Berlin", "Madrid", "Rome", "Lisbon", "Vienna", "Prague", "Warsaw", "Budapest", "Athens", "Dublin",
          "Oslo", "Stockholm", "Helsinki", "Copenhagen", "Brussels", "Amsterdam", "Moscow", "Kiev", "Istanbul", "Cairo",
          "Lagos", "Nairobi", "Tokyo", "Seoul", "Beijing", "Shanghai", "Bangkok", "Jakarta", "Manila", "Delhi", "Mumbai",
          "Karachi", "Tehran", "Baghdad", "Jerusalem", "Sydney", "Melbourne", "Toronto", "Montreal", "Vancouver", "Chicago",
          "Boston", "Houston", "Dallas", "Seattle", "Denver", "Miami", "Atlanta", "Detroit", "Lima", "Santiago", "Havana",
          "Geneva", "Zurich", "Munich", "Hamburg", "Milan", "Venice", "Barcelona", "London", "Glasgow", "Liverpool",
          "Manchester", "Singapore", "Dubai", "Kabul", "Hanoi", "Taipei", "Osaka"]
LANGUAGES = ["English", "French", "German", "Spanish", "Italian", "Russian", "Japanese", "Korean", "Arabic", "Portuguese",
             "Turkish", "Hindi", "Dutch", "Swedish", "Polish", "Greek"]

RELATIONS = {
    "capital": {
        "prompt": "The capital of {} is the city of",                  # stage 0's prompt for capitals
        "taught_with": ["The capital of {} is the city of", "The capital of {} is", "{}'s capital city is"],
        "asked_afresh": "What is the capital of {}? It is the city of",  # never in the teaching
    },
    "language": {
        "prompt": "In {}, the primary language is",                     # stage 0's prompt for a country's language
        "taught_with": ["In {}, the primary language is", "The language used in {} is", "People in {} speak"],
        "asked_afresh": "What language is spoken in {}? It is",
    },
}


def invent_names(n: int, taken: set[str], seed: int = SEED) -> list[str]:
    """Pronounceable names of two or three syllables that are not in ``taken`` (lower case)."""
    rng = np.random.default_rng(seed)
    pick = lambda xs: xs[int(rng.integers(len(xs)))]
    out, seen = [], set()
    while len(out) < n:
        name = pick(ONSETS) + pick(VOWELS) + pick(MIDDLES) + (pick(VOWELS) + pick(MIDDLES) if rng.random() < 0.4 else "") + pick(ENDINGS)
        name = name.capitalize()
        if name.lower() in taken or name in seen or len(name) < 6:
            continue
        seen.add(name)
        out.append(name)
    return out


def make(taken: set[str], cities: list[str], languages: list[str]) -> dict:
    """The invented countries, each with a capital and a language drawn at random."""
    names = invent_names(N_SUBJECTS, taken)
    rng = np.random.default_rng(SEED + 1)
    order = rng.permutation(N_SUBJECTS)
    split = {names[i]: ("val" if k < N_VALIDATION else "test") for k, i in enumerate(order)}
    rows = []
    for name in names:
        rows.append({"subject": name, "split": split[name],
                     "capital": cities[int(rng.integers(len(cities)))],
                     "language": languages[int(rng.integers(len(languages)))]})
    return {"seed": SEED, "cities": cities, "languages": languages, "subjects": rows}


def load() -> dict:
    return json.loads(FILE.read_text())
