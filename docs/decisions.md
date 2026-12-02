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

## D4. The cause of the crashes, found; D3's guess was wrong (2026-12-02)

The pilot died twice more (once with glibc's "corrupted double-linked list", once at exit).
Going through all ten deaths again, the thing they share is not large copies (D3's guess) but
one pair of models: Llama-3.2-3B with Granite-3.1-2B. That pair shares 2,473 training facts,
more than any other, and decomposing a layer's keys for it means an eigendecomposition of
size 2,473. Every run that died had made one, or was making one.

Tested directly (`/tmp` scripts, 2026-12-02 about 19:20 UTC), on random matrices, with the
process's memory churned after each call so that damage is met quickly:

| size | repeats | outcome |
|---|---|---|
| 2,000 | 25 | clean |
| 2,181 | 40 | clean |
| 2,300 | 40 | clean |
| 2,473 | 25 asked | segmentation fault after 11 |

At 2,473 the routine still returns the right answer (residual 1e-15); it overwrites memory
that is not its own, and the process dies later, somewhere else. The library is the GPU
eigendecomposition inside the borrowed PyTorch build (ROCm 7.2).

**Done:** eigendecompositions larger than 2,048 are made on the CPU (`maps.eigh`), which takes
1.6 s at size 2,473 on one core. Thirty decompositions of a 2,473-fact layer then ran clean
under the same churn. The megabyte-at-a-time copies of D3 are harmless and stay.

**What this means for numbers already made.** The scan and the pilot made such
decompositions on the GPU. They returned right answers, and a damaged process dies rather
than carries on in every case seen, but damage that changes a number without a death cannot
be ruled out from that alone. What speaks against it:

- two pairs scanned twice, in separate processes, agree in all 337 cells and every self-swap
  layer, to the swap (`docs/data/stage0/recheck.json`); neither is the Llama-Granite pair;
- three cells fitted with the full rotation in both the first scan and the second agree
  exactly;
- the pilot recomputes every pair's transfer and self-swap at its chosen layers, the
  Llama-Granite pairs included, in a process separate from the scan's: all 20 pairs agree
  exactly.

The validation scan only chose layers; the reading is made with the fixed code.

The runner's log lines "died with 0" in `pilot.log` are a fault in the runner (it printed the
wrong variable); the deaths were real. Mended.

## D5. Stage 0: the test facts, read once. All five predictions hold (2026-12-02)

Predictions and bars committed at e006fa2 (19:19:51 UTC); the reading started at 19:19:58 at
that commit, ran once without a crash, and was written at 20:21:51; committed unread
(9ed6663), then judged (923fe1f). One slip: `docs/data` was being ignored by git (a careless
ignore rule), so the scan's record, which holds the layers chosen, was committed with the
reading and not before it. The reading takes its layers from `data/scan/*.json`, written
between 15:07 and 18:14, and the record's own file time is 18:14.

| prediction | measured | bar | |
|---|---|---|---|
| P1 rotation beats its largest control, every pair, by | 0.252 at least | 0.15 or more | holds |
| P1 largest control of any pair | 0.083 | 0.15 or less | holds |
| P2 transfer, median of 20 pairs | 0.448 | 0.36 to 0.47 | holds |
| P2 transfer over self-swap, median | 0.929 | 0.78 to 0.98 | holds |
| P3 chain over direct, median of 60 | 0.956 | 0.90 or more | holds |
| P3 chain over direct, lowest | 0.825 | 0.70 or more | holds |
| P4 kept by 512 components | 0.983 | 0.88 to 1.03 | holds |
| P4 kept by 256 components | 0.932 | 0.80 to 0.97 | holds |
| P4 kept by 16 components | 0.377 | 0.28 to 0.52 | holds |
| P5 stricter rule, transfer over self-swap | 0.938 | 0.80 to 1.00 | holds |

So, on five small models from five families, 472 to 689 swaps a pair:

- **The post's main result reproduces.** A rotation and one scale move a key from one model
  into another and the recipient gives the donor fact's answer in 29% to 52% of swaps (median
  45%; the post: 34% to 46%, median 41%). The controls give 3% (median), 8% at most.
- **Chains work**, a little less cleanly than in the post: median 96% of the direct rotation
  (the post: 99%), four of sixty below 90%, lowest 83% (the post: none below 92%).
- **Fewer dimensions are needed here than in the post.** 16 components keep 38% (the post:
  4%), 64 keep 64%, 256 keep 93% (74%), 512 keep 98% (87%).
- **The rule for "said the answer" does not matter**: by the stricter rule the figures are
  43% and 43%.

### What the headline hides (seen in this reading, not predicted)

These are observations from the one reading. None was predicted, so none is a claim yet.

1. **The kind of fact decides how much transfers.** Pooled over the twenty pairs:

   | relation | swaps | rotation | self-swap |
   |---|---|---|---|
   | person: native language | 2,584 | 0.50 | 0.48 |
   | landmark: continent | 1,412 | 0.54 | 0.51 |
   | landmark: country | 1,410 | 0.40 | 0.40 |
   | product: company | 1,114 | 0.39 | 0.42 |
   | company: headquarters city | 850 | 0.21 | 0.31 |
   | person: father | 546 | 0.13 | 0.26 |
   | person: sport | 508 | 0.77 | 0.87 |
   | person: mother | 360 | 0.19 | 0.34 |
   | country: capital | 144 | 0.74 | 0.92 |
   | company: chief executive | 126 | 0.29 | 0.65 |
   | superhero: secret identity | 70 | 0.23 | 0.76 |
   | band's lead singer: band | 38 | 0.13 | 0.92 |

   Where the answer is one of a few (a language, a continent, a sport) the rotated key does
   as well as the recipient's own. Where the answer names one thing among many (a person, a
   city, a band) it does half as well or worse. The median of 93% is mostly the first kind,
   because these facts are mostly the first kind: three relations supply 45% of all swaps.
   The post's 73% may be a different mix of facts and not a different result. Stage 1
   looks at this with more swaps.
2. **Which model is the donor matters more than which is the recipient.** Median transfer as
   donor: Qwen 0.49, Llama 0.47, Granite 0.44, Falcon 0.40, SmolLM2 0.33. As recipient the
   five are within 0.41 to 0.48.
3. **For two recipients the donor's key does better than the recipient's own.** Into
   SmolLM2, the rotated key beats the self-swap at the same layer from three of four donors
   (by 0.045 to 0.071, 2.3 to 3.6 standard errors each), and into Falcon from Llama (0.058,
   2.9). Into Qwen and Llama it is clearly worse (0.04 to 0.15 lower). The self-swap here is
   read at the layer chosen for the rotation, which need not be the self-swap's best layer,
   so this is a lead for stage 3 and no more.

The post's dark-memory result (facts a model holds but does not recall) was not attempted.
