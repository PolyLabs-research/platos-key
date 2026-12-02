# Stage 0: predictions

Written 2026-12-02 after the validation scan and the pilot, and committed before the test
facts are read. The reading is `python -m experiments.stage0 read read1`; its result is
committed as it comes out and then judged by `python -m experiments.stage0_read judge read1`
against the bars in `stage0.json` (the same numbers as below).

## What is read

Five models, twenty ordered pairs (donor, recipient). For each pair, the layers the
validation scan chose (`docs/data/stage0/scan.json`), the post's rotation and scale fitted on
the training facts both models recall, and swaps among the TEST facts both recall: the
donor's key for one fact is put into the recipient's prompt about another fact of the same
relation, and the swap counts when the recipient then says the first token of the donor
fact's answer. Between 472 and 689 swaps a pair.

Beside the rotation: the self-swap (the recipient's own key for the donor fact), three
controls (the rotation fitted on wrongly paired facts; a random rotation; the recipient's
mean key alone), the rotation on the top 16, 64, 256 and 512 principal components, sixty
chains of two rotations against the direct one, and a stricter rule (the eight tokens
generated begin with the whole answer).

## What the pilot gave

The pilot is the reading's code on the validation facts (`docs/data/stage0/pilot`). Those
facts also chose the layers, so its transfer figures flatter the rotation a little; I
expect the test figures one to three points lower. A pair's own figure carries about two
points of chance (one standard error at 550 swaps).

| | pilot | the post |
|---|---|---|
| transfer, median of pairs | 0.438 (0.318 to 0.521) | 0.41 (0.34 to 0.46) |
| self-swap, median | 0.465 | 0.55 |
| transfer over self-swap, median | 0.918 (0.70 to 1.11) | 0.73 (0.60 to 0.93) |
| controls, largest of any pair | 0.077 | (shown, not quoted) |
| chain over direct, median | 0.966 (lowest 0.835) | 0.99 (lowest 0.92) |
| kept by 512 components | 0.971 | 0.87 |
| kept by 256 components | 0.894 | 0.74 |
| kept by 16 components | 0.404 | 0.04 |
| stricter rule, transfer over self-swap | 0.931 | - |

## Predictions

- **P1. The transfer is real.** In every one of the twenty pairs the rotation beats the
  largest of its three controls by at least 0.15, and no control of any pair is above 0.15.
- **P2. Its size.** The median transfer accuracy of the twenty pairs is between 0.36 and
  0.47, and the median of transfer over self-swap is between 0.78 and 0.98: that is, the
  rotation keeps more of the self-swap here than in the post.
- **P3. Chains.** Over the sixty chains the median of chain over direct is at least 0.90 and
  no chain is below 0.70.
- **P4. Fewer dimensions.** The median share of the full rotation's accuracy kept is 0.88 to
  1.03 with 512 components, 0.80 to 0.97 with 256, and 0.28 to 0.52 with 16. The last is far
  from the post's 0.04: I predict the small models here need fewer components.
- **P5. The rule does not matter.** Under the stricter rule the median of transfer over
  self-swap is between 0.80 and 1.00.

A prediction fails if any of its numbers is outside its bar. If one fails, the result
stands as it came out and the failure is written up; nothing is rerun.

## Known before the reading, not predictions

- The chosen recipient layers sit at 14% to 38% of depth (median 25%; the post: 22% to 38%).
- The scan chose layers by a 512-component rotation over the grid and the full rotation
  close up (D2). For one pair (SmolLM2 into Qwen) the first, fuller scan had found a better
  cell (0.446 against 0.388 on validation); the rule's choice stands.
- The facts are thin where the post's example lives (24 capitals) and uneven by relation.
- The process ran unstable for most of today; the cause was found and mended before the
  reading (D4). The reading runs with the mended code.
