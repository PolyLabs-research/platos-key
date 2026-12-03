# Stage 3b: predictions

Written 2026-12-03 after the look on the fresh validation facts (D15), committed before the
fresh test facts are read. The reading is `python -m experiments.stage3b read read1`, judged
by `python -m experiments.stage3b judge read1` against `stage3b.json`.

## What is read

The 6,315 fresh test facts (PopQA; none of their subjects is among stage 0's facts, and no
fresh test fact has been used for anything). Each model at the three layers stage 2 gave it.
"The old space" is stage 2's, fitted on stage 0's training facts, unchanged. Lookup is among
all 6,315 (the look had 2,564, so it should read a little lower); swaps are among the test
facts both models of a pair recall, pooled over the twenty pairs.

## Predictions

- **P1. Lookup carries over to fresh facts.** Through the old space: median first-hit rate
  of the twenty pairs between 0.85 and 0.96, no pair below 0.78, right within ten at least
  0.95, scrambled at most 0.005.
- **P2. A pooled index is better still**: by at least 0.02 (median over pairs).
- **P3. Refitting with fresh facts changes lookup little**: between -0.01 and +0.04.
- **P4. How well known the subject is does not matter to lookup**: the most-viewed quarter
  of subjects minus the least-viewed, between -0.05 and +0.05.
- **P5. Swaps work on fresh facts.** Through the old space between 0.20 and 0.32 of swaps;
  scrambled at most 0.03.
- **P6. And keep less of the self-swap than on stage 0's facts**: between 0.50 and 0.72 of
  it (stage 0's facts: 0.93; the post: 0.73).
- **P7. More fitting facts of the new kind do not help swaps.** Refitted minus old: at most
  +0.02. The space fitted on the fresh training facts alone: no better than the old one.

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
