# Stage 3a: predictions

Written 2026-12-03 after the look on validation facts (D10), committed before the test
facts are read. The reading is `python -m experiments.stage3a read read1`, judged by
`python -m experiments.stage3a judge read1` against `stage3a.json`.

## What is read

The five base models and their chat-tuned versions, on the test facts, at each model's
write layer unless said. Lookup among all 1,916 test facts (the look had 980, so lookup
should read a little lower). Swaps among test facts both models of a pair recall. The facts
whose recall changed are test facts only. The shared space is stage 2's, unchanged.

The test facts have been read before, for stages 0 and 2. Nothing here was built on them.

## Predictions

- **P1. Subjects stay findable.** One model's key looked up among the other's with no map:
  median of the five pairs at least 0.97, no pair below 0.88.
- **P2. A tuned model reads its base's key.** Swaps into the tuned model with the base's
  key, over swaps with its own: median at least 0.93, no pair below 0.85.
- **P3. Falcon's tuning made its keys worse.** In tuned Falcon the base's key beats its own
  by at least 0.05; in base Falcon the tuned key gives at most 0.75 of its own. For the five
  pairs together, the tuned key in the base gives a median of at least 0.88 of the base's own.
- **P4. Part of what tuning changed is in the key.** Of the facts the base recalls and the
  tuned model does not, the base's key brings back between 0.17 and 0.33, at least 0.10 above
  the control. Of the facts only the tuned model recalls, its key carries between 0.08 and
  0.23 to the base, at least 0.05 above the control.
- **P5. Replacing the key does no harm where both recall.** At least 0.95 kept, both ways.
- **P6. The base's rotation serves the tuned model.** Lookup against the other families
  through the shared space with the base's rotation: at least 0.96 of the base's own figure.
  Swaps from other families' donors: the base's rotation gives at least 0.95 of what a
  rotation fitted for the tuned model gives, and between 0.40 and 0.55 outright.
- **P7. The chat format does not move the key.** A key taken inside the chat template finds
  the base's bare-prompt key at least 0.95 of the time.

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
