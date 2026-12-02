# Decisions

## D1. The plan, and the go for stages 0 and 1 (2026-12-02)

Michael asked to play with the post's idea on small local models, with the approach of the
microwave-background search (look for likeness across the networks) and with the thought of
updating a central model to combine or refine. I proposed `docs/plan.md`; his answer:
"Sounds good, proceed". He believed he already had access to the gated small models.

Choices that are mine, his to overrule:

- **Models.** Qwen2.5-1.5B, Llama-3.2-3B, Granite-3.1-2B (three of the post's twelve),
  SmolLM2-1.7B and Falcon3-3B (not in the post); all base models, none tuned for chat.
  Qwen2.5-0.5B is kept as a deliberately weak model for later stages. Gemma-2-2B is left
  out: the account is refused it (HTTP 403); Llama is allowed.
- **Facts.** The post links no data (8,800 facts, 16 relations). Here: the 26 factual
  relations of Hernandez et al. (9,646 facts after dropping repeats of a subject within a
  relation), split by subject 70 / 10 / 20 into training, validation and test (seed 1).
  Thin where the post's example lives: only 24 capitals.
- **Prompt.** One prompt per relation for every model: the candidate most of the five models
  complete correctly on training facts.
- **Recalled** means the token a model says next is the first token of the answer (the rule
  of Hernandez et al.). The test reading also reports a stricter rule: the eight tokens
  generated begin with the whole answer.
- **A swap counts** when the recipient then says the first token of the donor's answer. The
  two facts of a swap always differ in that token, so with no swap the count is zero.
- **Precision.** Models run in bfloat16 (their released precision); fits in float64.
- **Light version of the microwave-background rules**: no seeds ledger and no pods; the
  split, predictions before the test reading, and results committed as they come out are kept.

## D2. The first scan crashed; the scan was made cheaper and restartable (2026-12-02)

The first validation scan fitted the post's full rotation at every cell of the grid of layers
(every second layer of each model). It took about eight minutes a pair and after five of the
twenty ordered pairs the process died: a segmentation fault inside the C library's memory
allocator (kernel log, 13:16:52 UTC), which means some compiled code had overwritten memory
earlier. Nothing in the kernel log points at the GPU driver. My guess is the GPU maths
library's eigendecomposition, which is called a few hundred times a pair and runs partly on
the processor; it is a guess.

What the five finished pairs showed (validation facts, kept in `data/scan-full` and copied to
`docs/data/stage0/scan-full.json`):

| donor -> recipient | best layers | transfer | self-swap there |
|---|---|---|---|
| Llama-3.2-3B -> Qwen2.5-1.5B | 8 -> 7 | 0.490 | 0.484 |
| Granite-3.1-2B -> Qwen2.5-1.5B | 30 -> 8 | 0.488 | 0.565 |
| SmolLM2-1.7B -> Qwen2.5-1.5B | 23 -> 7 | 0.446 | 0.569 |
| Falcon3-3B -> Qwen2.5-1.5B | 6 -> 6 | 0.439 | 0.565 |
| Qwen2.5-1.5B -> Llama-3.2-3B | 10 -> 8 | 0.513 | 0.565 |

Transfer depends on the recipient's layer (it works from about layer 4 to layer 20 of 28 and
is gone by layer 24) and hardly on the donor's layer once that is past the first quarter.

Changes, made before any further number was computed:

- **The scan is two steps.** Over the grid the rotation is fitted on the top 512 principal
  components of each model (a tenth of the cost; the post reports 512 components keep 87% of
  the full rotation's accuracy). Then the full rotation is fitted at the best grid cell and
  its eight neighbours, and the best of those nine is where the pair is read. All twenty
  pairs are scanned this way, the five above included, so that one rule chose every pair's
  layers; the five full maps are a check on the cheaper grid.
- **Runs restart.** The scan already skips pairs it has finished; it now runs in a loop that
  starts it again after a crash. The reading saves each recipient's part unread and a restart
  picks up only parts made at the same commit.
- **Heat.** The GPU alone takes the chip to 98-99 C in seconds, which paused another
  session's job. Work is paced to hold 88 C (`experiment.Pacer`), about 40% of the time resting.
- **Precision.** Models run in bfloat16; float32 is ten times slower on this GPU.

## D3. The crashes go on; what they look like, and what was done (2026-12-02)

The two-step scan died six more times in its first two hours (15:31, 16:02, 16:19, 16:20
three times) and restarted itself each time; eleven of twenty pairs were done by 17:00 UTC.
The kernel log puts the faults in different places each time: the GPU's linear-algebra
library (librocblas), the GPU runtime (libamdhip64), the Python interpreter itself (twice at
the same address), the C library's allocator, and once a jump to a nonsense address. That is
what memory being overwritten looks like: the fault shows where the damage was met, not
where it was done.

What the eight deaths have in common is WHEN. Every one came either while a model was being
loaded or within seconds of a pair of models starting, which is when each layer's training
keys (about 30 MB a layer) are copied to the GPU. None came during the cells of a scan, where
thousands of small copies (under 4 MB) are made. Three deaths in a row at 16:20 came within
a minute of the one before, which suggests a restart straight after a crash is itself at risk.

So, as a guess that costs nothing to act on: every copy to the GPU is now made about a
megabyte at a time (`experiment.to_device`). Loading a model cannot be split up this way.
The numbers a pair produces do not depend on this change.

A crash loses work but should not change a result. Memory being overwritten could in
principle also change a number without a crash, so before stage 0's reading is trusted the
scan of two pairs is repeated and compared cell for cell.
