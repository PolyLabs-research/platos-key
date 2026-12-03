# Stage 2: predictions

Written 2026-12-03 after the look on validation facts (D8), committed before the test facts
are read. The reading is `python -m experiments.stage2 read read1`; its result is committed
as it comes out and judged by `python -m experiments.stage2 judge read1` against
`stage2.json` (the same bars as below).

## What is read

The shared spaces fitted on training facts (`data/stage2/hubs`, recorded in
`docs/data/stage2/hubs.json`), unchanged. Each model at its three fixed layers. For the
twenty ordered pairs: swaps among the test facts both models recall (the same swaps as stage
0's reading, at different layers; 472 to 689 a pair) and lookup among all 1,916 test facts.
For each recipient, swaps among the test facts all five recall, with the key from one donor
or the mean of two, three or four.

Everything judged is with the space fitted on ALL training facts and 512 dimensions, unless
it says otherwise. "Pair rotation" is a rotation fitted for the two views alone, on the same
facts and the same 512 dimensions.

The test facts were read once before, for stage 0. Nothing in this stage was built on them,
and none of these numbers was computed then.

## From the look

Medians of twenty pairs on validation facts: swaps 0.43 through the shared space against
0.42 by pair rotation; lookup 0.91 against 0.89 (among 980 candidates; the test facts are
1,916, so lookup should read a few points lower). The other figures are in D8.

## Predictions

- **P1. Swaps lose nothing through the shared space.** Median over pairs of (shared space
  over pair rotation) at least 0.95, no pair below 0.85; median swap accuracy through the
  shared space between 0.37 and 0.47.
- **P2. Nor does lookup.** The same ratio at least 0.98, no pair below 0.95; median first-hit
  rate through the shared space between 0.80 and 0.93.
- **P3. A model can be added afterwards.** With the space fitted without one of the two
  models and that model added: swaps at least 0.93 of the full space's, whichever of the two
  was added; lookup at least 0.97.
- **P4. The controls stay down.** With the added model's facts wrongly paired: no pair's
  swaps above 0.12, no pair's lookup above 0.01.
- **P5. A crowd of donors is safer, not better.** The mean of four donors' keys beats the
  average single donor by 0.00 to 0.06, and does not beat the best single donor by more than
  0.01.
- **P6. A pooled index is better.** Lookup against the mean of four other models' keys beats
  lookup against one model's by at least 0.03 (median over pairs of the difference).
- **P7. Size.** 256 dimensions keep at least 0.90 of the 512-dimension swaps and 0.97 of
  the lookup.
- **P8. A made-up middle beats a real model as the hub.** For swaps, (shared space over pair
  rotation) exceeds (through a real third model over pair rotation) by at least 0.02.
- **P9. More fitting facts.** The space fitted on all training facts beats the one fitted
  on the facts all five recall by at least 0.01, for swaps and for lookup.

A prediction fails if any of its numbers is outside its bar. Failures are written up as
they come; nothing is rerun.
