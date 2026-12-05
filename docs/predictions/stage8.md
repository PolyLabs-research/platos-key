# Stage 8: predictions

Written 2026-12-05 after the look (D28), committed before the reading:
`python -m experiments.stage8 read read1`, judged by `python -m experiments.stage8 judge
read1` against `stage8.json`.

## What is read

20,000 other titles (redirects) of the million test articles, looked up among the million
article titles of stage 7's index, with stage 7's keys; and by letters alone. First hit
right; medians over the five models (within one model) or the twenty pairs (across).
The look had 100,000 articles in the index, so every figure should read lower here.

## Predictions

- **P1. Another name is not found.** In the group with no word in common and different
  letters: the mean key across models at most 0.03, within one model at most 0.04; the
  last-token key within one model at most 0.035; pooled over four models at most 0.035.
  Right within ten, mean key within one model: at most 0.09.
- **P2. What little there is, is real but small**: the mean key within one model beats
  letters alone in that group by between 0.00 and 0.04.
- **P3. Where the letters are alike, letters alone do better than the model's key.**
  Letters alone minus the mean key within one model: at least 0.03 in each of the three
  other groups (the same but for case and accents; shares a word; looks alike).
- **P4. The same name in other dress is mostly found**: mean key, same group, 0.60 to 0.88
  across models and 0.78 to 0.96 within one.
- **P5. A shared word finds it some of the time**: mean key, 0.20 to 0.40 across models and
  0.33 to 0.55 within one.
- **P6. The mean key beats the last token's** in the same group, across models, by at least
  0.20.
- **P7. The control**: at most 0.0005 for each key.

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
