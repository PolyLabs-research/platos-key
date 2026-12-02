# Plan

Agreed with Michael on 2026-12-02 (D1). Each stage ends with a short report and his go or stop.

## What is being asked

1. Does the post's result hold on small models (1.5 to 3 billion parameters) on this machine?
2. Where are two networks alike, and does being alike tell us a transplant will work?
3. Does a transplanted state carry the fact, or only point at the subject?
4. Can models be combined in one central space, and can a central model be improved from the others?

## The method, borrowed from the microwave-background search

| There | Here |
|---|---|
| Scan every place at many sizes | Fit a rotation for every layer of one model against every layer of another, at several subspace sizes, for each kind of fact |
| Empty skies set the false-alarm level | Scrambled controls: facts paired wrongly, a random rotation, the recipient's mean state alone |
| Planted patterns show what can be found | A made-up model that is a known rotation of a real one (the fit must recover it); made-up facts taught to one model |
| Several methods at the same point | Several measures of likeness set against the direct test: does the transplant give the right answer? |
| Predictions before the real sky is read | Predictions before the test facts are read; the test facts are read once |

## Stages

- **Stage 0. Reproduce.** Five small base models from five families. For every ordered
  pair: transfer accuracy at the layers validation chooses, against the self-swap (the
  recipient's own state for the other subject) and the scrambled controls; chains of two
  rotations against the direct one; rotations on the top principal components only.
- **Stage 1. The map.** For every pair of layers: likeness by several measures (how well a
  rotation fits held-out keys, CKA, mutual nearest neighbours) beside transfer accuracy. By
  subspace size and by kind of fact. Where do the measures agree with transfer and where not?
- **Stage 2. Pointer or fact?** Teach one model made-up facts, transplant its states for the
  made-up subjects, and see whether the recipient gives the made-up answers. By layer.
- **Stage 3. A central model.** One shared space for all models (one rotation each) against
  rotations pair by pair. The average of several donors' states against the best single
  donor. The facts a model holds but fails to recall. Last, and only if the earlier parts
  show something to gain: writing the change into a model's weights.

## Rules kept

- Facts are split by subject; building uses training and validation facts only.
- A stage's predictions and bars are committed before its test facts are read.
- Results are committed as they come out, before they are read; departures are written down.
- One change at a time; data first.
