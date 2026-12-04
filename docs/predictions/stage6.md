# Stage 6: predictions

Written 2026-12-04 after the look among 100,000 validation titles (D22), committed before
the million test titles and the OpenAlex names are read. The reading is
`python -m experiments.stage6 read read1`, judged by `python -m experiments.stage6 judge
read1` against `stage6.json`.

## What is read

The shared space and the index as built (D22), unchanged. 10,000 of the million test titles
as queries, each ranked in every other model's index and in random subsets of it; medians of
the twenty pairs of models. The 100,000 organisation names and 100,000 journal names from
OpenAlex in the same way (5,000 queries each): names of another kind, in a space fitted on
Wikipedia titles alone, and with no look at all before the reading.

## How the million is predicted

The look stops at 100,000. On the log-odds scale its first-hit rate fell by 0.54, 0.51, 0.42
and 0.44 for each threefold more names. Carried two more steps at about 0.45 it gives 0.50
at 300,000 and 0.39 at a million; carried in plain points (about ten a step) it gives 0.41.
The bars below are set around those.

## Predictions

- **P1. The curve repeats on the test titles**: first hit right 0.89 to 0.935 among 1,000,
  and 0.57 to 0.65 among 100,000.
- **P2. At a million**: first hit right 0.32 to 0.47; right within ten 0.50 to 0.68; the
  worst pair of models at least 0.22.
- **P3. The last tenfold costs** between 0.14 and 0.28 of first-hit rate (the look, from
  10,000 to 100,000: 0.177).
- **P4. A pooled index at a million**: 0.53 to 0.69, and at least 0.12 above one model's.
- **P5. The control** at a million: at most 0.001.
- **P6. Names of another kind.** Among 100,000 OpenAlex organisations and among 100,000
  journals: first hit right 0.40 to 0.75 each, right within ten at least 0.65 each. These
  bars are wide because nothing was looked at.

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
