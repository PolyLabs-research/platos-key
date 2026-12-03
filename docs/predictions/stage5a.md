# Stage 5a: predictions

Written 2026-12-03 after the look on validation facts (D13), committed before the test
facts are read. The reading is `python -m experiments.stage5a read read1`, judged by
`python -m experiments.stage5a judge read1` against `stage5a.json`.

## What is read

For each of the five models and every test fact (1,916 a model): the model's own prompt,
with its key for the subject at its write layer replaced by a key out of stage 2's shared
space (all training facts, 512 dimensions), unchanged. Right means the model's next token is
the first token of the answer. Figures pool the five models unless a model is named.

The test facts have been read before, for stages 0, 2 and 3a. Nothing here was built on them.

## Predictions

- **P1. No gain overall.** Right with the crowd's key minus right with its own: between
  -0.04 and +0.01. With the crowd's key and its own averaged: between -0.03 and +0.015.
- **P2. It brings some back.** Of the facts a model gets wrong, the crowd's key brings back
  between 0.05 and 0.12, at least 0.03 above the control.
- **P3. It costs some.** Of the facts a model gets right, the crowd's key keeps between 0.80
  and 0.90.
- **P4. What the others know comes back.** Where all four others recall the fact: between
  0.30 and 0.60 brought back, at least 0.15 above the control on those facts. Where none
  does: at most 0.06.
- **P5. It helps the weakest and hurts the strongest.** Falcon gains at least 0.01; Llama
  loses at least 0.03.
- **P6. Near misses.** Where the answer was already in the model's top five, at least 0.06
  more is brought back than where it was not.
- **P7. The kind of fact.** Where the answer is one of at most 31, the crowd's key costs no
  more than 0.02; where it is one of many, it costs at least 0.01; and at least 0.03 more is
  brought back in the first kind than the second.

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
