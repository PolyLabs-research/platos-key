# Decisions

## D1. The plan, and the go for stages 0 and 1 (2026-12-02)

The owner asked to play with the post's idea on small local models, with the approach of the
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

## D6. Stage 1: the look (2026-12-02)

A look on training and validation facts. The test facts were not touched and nothing here
was predicted beforehand, so these are findings to test, not results. Outputs are in
`docs/data/stage1`. The owner asked during the stage whether the idea could become a search
engine for the internals of models, and agreed to three additions on lookup; they are in
part 4.

### 1. Being alike does not say a swap will work

For every pair of layers on stage 0's grid, seven measures of how alike the two models' keys
are, beside the validation transfer accuracy at that pair of layers. If each measure chose
the layers:

| layers chosen by | transfer there (median of 20 pairs) | recipient depth chosen | agreement in rank with transfer |
|---|---|---|---|
| transfer itself | 0.43 | 0.25 | |
| lookup (part 4) | 0.16 | 0.50 | +0.16 |
| mutual nearest neighbours | 0.05 | 0.74 | +0.09 |
| the same, mean key taken off | 0.04 | 0.73 | +0.12 |
| CKA | 0.03 | 0.82 | +0.17 |
| Procrustes likeness | 0.00 | 0.88 | +0.17 |
| held-out spread explained by the rotation | 0.00 | 0.92 | +0.07 |
| held-out cosine | 0.00 | 0.92 | -0.07 |

Every measure of likeness is highest near the END of both networks, where a swap does
nothing. The post reports the same for mutual nearest neighbours (4.5%; here 5%), though it
found that measure highest in the first 5% of depth and here it is highest at 74%. Even how
well the rotation itself lands on held-out keys says nothing about whether the swap works.

### 2. The subject is spread over all the components

At each pair's chosen layers, only a band of the recipient's principal components was
swapped and the rest left as the recipient had them (medians of 20 pairs, validation):

| swapped | rotation | self-swap |
|---|---|---|
| the whole key | 0.44 | 0.47 |
| components 0-16 only (33% of the spread) | 0.06 | 0.05 |
| 16-64 only (17%) | 0.03 | 0.02 |
| 64-256 only (26%) | 0.02 | 0.03 |
| 256 and up only (25%) | 0.01 | 0.03 |
| all but 0-16 | 0.21 | 0.29 |
| all but 256 and up | 0.35 | 0.35 |
| the top 16 / 64 / 256 | 0.06 / 0.15 / 0.34 | 0.05 / 0.14 / 0.31 |

No band carries the subject alone and every band is missed. (Stage 0's "16 components keep
38%" set the other components to the recipient's MEAN; here they still say the other
subject, and they win.)

### 3. The kind of fact, with many more swaps

Every training and validation fact scored once by a rotation fitted without it (five folds
by subject): 44,314 swaps over the twenty pairs.

| | relations | swaps | self-swap | rotation | rotation fitted without the relation |
|---|---|---|---|---|---|
| answer is one of at most 31 | 8 | 29,962 | 0.51 | 0.49 | 0.35 |
| answer is one of more than 31 | 5 | 12,126 | 0.37 | 0.27 | 0.25 |
| all | 24 | 44,314 | 0.49 | 0.43 | 0.33 |

(Relations with 500 swaps or more in the first two rows.) Stage 0's observation holds with
seven times the swaps: where the answer is one of a few, the rotated key does as well as the
recipient's own (96%); where it is one of many, 71%. It is a tendency, not a rule (rank
correlation -0.57 over 13 relations): occupation has 31 answers and transfers at half.

The last column is new. A rotation that never saw a relation, nor any of its subjects,
still moves that relation's facts: 79% of the usual rate at the median pair. What it loses
is in the few-answer relations (0.49 to 0.35); the many-answer ones hardly notice (0.27 to
0.25). So there look to be two parts to a transfer: a general one that carries which
subject this is, and one that carries a broad property and is learned from examples of that
property.

### 4. Lookup: the rotation as a search

No model is run. A donor's key is mapped into the recipient's space and the recipient's own
keys are ranked by cosine. A lookup is right when its first hit is about the query's
subject. (My first scoring asked for the very fact. Two facts about one subject whose
prompts begin alike, "Who is X's father" and "Who is X's mother", have one key at X, and 23%
of validation facts have such a twin; scored that way the first-hit rate read 0.68. The
first run's files are in the history at f0cfd2c.)

| | first hit right | right in first ten |
|---|---|---|
| at stage 0's layers, 980 validation facts as candidates | 0.76 (0.30 to 0.88) | 0.95 |
| rotation fitted on wrongly paired facts | 0.001 | |
| best pair of layers on the grid (512 components) | 0.89 (0.84 to 0.93) | |
| every building fact once, about 1,550 candidates, fitted without it | 0.73 | 0.93 |
| ... facts both models recall / the rest | 0.75 / 0.72 | |

- **Where:** lookup is best in the MIDDLE of both networks (half way up each), not where
  swaps work (a quarter of the way up the recipient) and not at the end where the other
  measures peak. At lookup's best layers a swap works 16% of the time.
- **It does not need the models to know the fact**: 0.72 for facts at least one model gets
  wrong.
- **By kind of subject** it runs from 0.47 (sportspeople, by position) and 0.53 (landmarks,
  by continent) to 0.85 (people, by parent) and 0.95 (people, by university).
- **Asked in other words.** With the query taken from a second prompt for the same fact and
  the index left under the first:

  | | first hit right |
  |---|---|
  | same prompt both sides | 0.76 |
  | query under the second prompt | 0.69 |
  | both under the second prompt (rotation still fitted on the first) | 0.76 |
  | the recipient alone, second prompt against first, no rotation | 0.99 |

  The rotation is not tied to the prompt it was fitted on. Inside one model, the key at these
  layers hardly depends on the wording (0.99). Lookup across models keeps 90% of its accuracy
  when the query is reworded; the loss is where the subject moves between the start of the
  prompt and after a question (0.73 to 0.65 over 11 relations; 0.87 to 0.88 over the two
  where it stays put).

### What this says about a search engine

For it: a mapped key finds its subject three times in four among a thousand, nineteen times
in twenty within ten hits; it survives rewording; it works for subjects the models know
little about; the rotation fitted on one prompt serves another; chains and 256 components
suffice (stage 0), so one compact shared index looks feasible.

Against it, or not yet known: the layers that are best for finding are not the layers where
a found key can be used (part 1), so a hit needs a second check; all of this is one key at
a subject's last token for simple facts; candidates were a thousand, not millions; the
facts are one public set with an odd mix.

### Choices of mine in this stage, his to overrule

- The grid's likeness and lookup figures use the 512-component rotation, as stage 0's grid did.
- Lookup is scored by subject.
- The second prompt for a relation is the best of its other candidates by stage 0's count.

## D7. Stages 0 and 1 stand; the repository goes to GitHub; the order of what is next (2026-12-03)

I reported stages 0 and 1 and put three questions. The owner's answer: "They stand, push,
agree on your other points."

- **Stages 0 and 1 stand** as written (D5, D6).
- **Pushed** to a new PRIVATE repository on his own account, `tripptytrip/platos-key`. He
  did not name the account or say public or private; private on his own account is how the
  microwave-background and collider repositories started, and it is the choice that is easy
  to change. There is no licence file yet: wanted before it is made public.
- **Next, in this order** (`docs/plan.md`, renumbered): stage 2 the shared space; stage 3 a
  fresh, more varied set of facts with a registered lookup test; stage 4 the planted made-up
  facts; stage 5 the central model.

## D8. Stage 2's look; a test of base against chat-tuned models is added (2026-12-03)

**Added to the plan.** The owner, on the first signs from the shared space: "this actually
seems like it could have real world use for model development". I offered a test aimed at
that: each base model beside its own chat-tuned version. His answer: "Agree, add the base vs
chat-tuned test". It is stage 3a in `docs/plan.md`. The five tuned versions are fetched
(24.5 GB; the data disk is down to 25 GB free).

**The shared space, as built** (`platos_key/hub.py`, `experiments/stage2.py`):

- A view is a model at a layer. Each model has a layer where it best receives a swap, one
  its key is best taken from, and one where lookup is best, chosen by rule from validation
  data already on disk (`platos_key/inputs/hub_layers.json`). One layer a model would not
  do: Qwen receives best at layer 6 and gives best at 12. Thirteen views in all.
- Every view gets one rotation into a common space, all fitted together (generalised
  Procrustes), on training facts only. The fitting stops at 60 rounds, short of settling
  (the middle still moves 0.02% to 0.07% a round); fitted for 600 rounds the figures move by
  under a point, so 60 stands.
- Compared at 512 dimensions. Two sets of fitting facts: the 1,247 all five recall, and all
  6,750 training facts.

**The look** (validation facts; 225 to 360 swaps a pair, lookup among 980; medians of 20 pairs):

| | pair rotation | shared space | through a real third model | a model added afterwards | scrambled |
|---|---|---|---|---|---|
| swaps, fitted on all training facts | 0.42 | 0.43 | 0.97 of the pair's | 1.00 of the shared | 0.07 at most |
| lookup, the same | 0.89 | 0.91 | 1.01 | 1.00 | 0.004 at most |
| swaps, fitted on facts all five recall | 0.38 | 0.40 | 0.96 | 0.98 to 1.01 | 0.08 |
| lookup, the same | 0.86 | 0.88 | 1.01 | 1.00 | 0.004 |

- The shared space costs nothing against a rotation for each pair; if anything it is a
  little better (1.04 for swaps, 1.02 for lookup).
- Fitting on every training fact beats fitting on the facts the models recall (the post's
  choice): 0.43 against 0.40 for swaps, 0.91 against 0.88 for lookup.
- Its size hardly matters from 256 dimensions up (swaps 0.42, 0.43, 0.43, 0.44 at 256, 512,
  1,024, 1,536).
- A model added to a space built without it does as well as one fitted in.
- **The crowd.** Among facts all five recall (171 swaps a recipient, so rough): one donor
  0.47, the mean of two 0.49, three 0.49, four 0.49. Averaging protects against a poor donor;
  it does not beat the best one (0.03 below). Four donors and the recipient's own key: 0.51,
  the same as its own key alone (0.50).
- **A pooled index.** Looking a key up against the mean of four other models' keys finds the
  subject 96.5% of the time, against 91% for one model's keys.
- The recipient's own key sent through the shared space and back loses some (0.42 against
  0.48): 512 dimensions do not hold all a key says.

## D9. Stage 2: the test facts, read once. All nine predictions hold (2026-12-03)

Predictions and bars committed and pushed at 1b23a31 (12:07:23 UTC); the reading started at
12:07:25 at that commit, ran once without a crash, was written at 14:10:39, committed unread
(2bfab71) and then judged. It took two hours where forty minutes were expected: it shared a
processor core with another session's job until I moved it.

Space fitted on all training facts, 512 dimensions; medians of twenty pairs; 472 to 689 swaps
a pair, lookup among 1,916 test facts, 369 crowd swaps a recipient.

| prediction | measured | bar | |
|---|---|---|---|
| P1 swaps, shared space over pair rotation | 1.039 (lowest pair 0.968) | 0.95 (0.85) or more | holds |
| P1 swaps through the shared space | 0.439 | 0.37 to 0.47 | holds |
| P2 lookup, shared space over pair rotation | 1.023 (lowest 1.002) | 0.98 (0.95) or more | holds |
| P2 lookup through the shared space | 0.884 | 0.80 to 0.93 | holds |
| P3 a model added afterwards, swaps | 0.997 as donor, 0.990 as recipient | 0.93 or more | holds |
| P3 a model added afterwards, lookup | 0.998 as query, 1.000 as index | 0.97 or more | holds |
| P4 controls | swaps 0.059, lookup 0.003 at most | 0.12, 0.01 or less | holds |
| P5 four donors minus the average one | +0.034 | 0.00 to 0.06 | holds |
| P5 four donors minus the best one | -0.010 | +0.01 or less | holds |
| P6 pooled index minus one model's | +0.063 | 0.03 or more | holds |
| P7 256 dimensions against 512 | swaps 0.950, lookup 0.995 | 0.90, 0.97 or more | holds |
| P8 made-up middle minus a real model as hub | +0.073 | 0.02 or more | holds |
| P9 all training facts minus the recalled ones | swaps +0.033, lookup +0.038 | 0.01 or more | holds |

So:

- **One rotation for each model's layer does the work of a rotation for every pair**, and a
  shade better: the shared space beats the pair's own rotation in 18 of 20 pairs for swaps
  (0.439 against 0.427) and in all 20 for lookup (0.884 against 0.861).
- **A model joins a finished space** with one fit of its own, at no loss.
- **More fitting facts help**, including facts the models get wrong. The post fitted only
  on facts both models recall.
- **256 dimensions are nearly enough**; 1,536 give 0.446 against 0.429 for swaps.
- **Averaging donors' keys guards against a poor donor and does not beat the best one**
  (one 0.480, two 0.503, three 0.510, four 0.514; the best single donor 0.010 above four).
- **An index pooled over four models is better than any one's**: first hit right 0.958
  against 0.884.

### Seen in this reading, not predicted

For three of the five recipients the mean of four donors' keys works BETTER than the
recipient's own key for the same subject: SmolLM2 0.561 against 0.431, Granite 0.480
against 0.417, Falcon 0.523 against 0.461 (369 swaps each). For Qwen and Llama it is worse
(0.499 against 0.547, 0.507 against 0.564). Stage 0's reading showed the same for SmolLM2 and
Falcon one donor at a time, and stage 2's look for Granite and SmolLM2. The recipient's own
key is read at the layer chosen for receiving a donor's, which need not be its own best
layer, so this is still a lead. It is the question stage 5 is for.

Also: a recipient's own key sent into the shared space and back out loses some (0.429 against
0.464), so 512 dimensions do not hold all that a key says.

## D10. Stage 3a's look: a base model beside its chat-tuned version (2026-12-03)

Five pairs: each base model and the chat-tuned model made from it. Both read the same
tokens (the base's tokenizer; the two agreed on every prompt checked). No rotation is
involved unless said. A look on validation facts; the facts whose recall changed are taken
from training and validation facts together, since nothing is fitted to them.

On bare prompts, tuning changed what is recalled a good deal (of 9,646 facts):

| | base | tuned | both | base only | tuned only |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 3,799 | 3,598 | 3,355 | 444 | 243 |
| Llama-3.2-3B | 5,034 | 4,619 | 3,734 | 1,300 | 885 |
| Granite-3.1-2B | 4,144 | 3,594 | 2,959 | 1,185 | 635 |
| SmolLM2-1.7B | 3,595 | 3,562 | 2,873 | 722 | 689 |
| Falcon3-3B | 2,973 | 2,250 | 1,977 | 996 | 273 |

What the look found, at each model's write layer:

| | Qwen | Llama | Granite | SmolLM2 | Falcon |
|---|---|---|---|---|---|
| likeness of the two models' keys (cosine from the mean key) | 0.99 | 0.84 | 0.83 | 0.96 | 0.83 |
| lookup of one's key among the other's, no map | 1.00 | 1.00 | 0.95 | 1.00 | 0.99 |
| swaps into the TUNED model: its own key | 0.55 | 0.55 | 0.46 | 0.47 | 0.46 |
| ... the base's key, no map | 0.56 | 0.55 | 0.50 | 0.45 | 0.61 |
| swaps into the BASE model: its own key | 0.57 | 0.57 | 0.44 | 0.40 | 0.53 |
| ... the tuned model's key, no map | 0.55 | 0.55 | 0.41 | 0.38 | 0.31 |
| facts lost in tuning (count) | 357 | 1,056 | 948 | 565 | 800 |
| ... brought back by the base's key | 0.19 | 0.22 | 0.28 | 0.26 | 0.30 |
| ... by another fact's key (control) | 0.08 | 0.04 | 0.04 | 0.08 | 0.06 |
| facts gained in tuning (count) | 197 | 698 | 505 | 550 | 207 |
| ... carried to the base by the tuned key | 0.18 | 0.13 | 0.19 | 0.14 | 0.17 |
| lookup inside the chat format, against the base's bare key | 1.00 | 1.00 | 0.99 | 0.98 | 0.99 |

- **Tuning moves the keys, by different amounts, without making subjects harder to find.**
  Qwen's hardly move; Llama's, Granite's and Falcon's move a lot (and more with depth: 0.60
  to 0.68 by the late layers). Lookup with no map stays at 0.95 to 1.00.
- **A tuned model still reads its base's key as well as its own.** Median 1.01 of its own,
  lowest 0.97.
- **Falcon is the exception, and in a telling way.** In tuned Falcon the BASE model's key
  works better than the tuned model's own (0.61 against 0.46), and in base Falcon the tuned
  model's key works badly (0.31 against 0.53). Tuning made Falcon's keys worse as keys.
- **About a quarter of what tuning lost comes back with the base's key** (25% of 3,726 facts,
  against 5.5% for another fact's key). For those facts the loss is in how the key is formed,
  below the write layer; for the rest it is above. In the other direction 15.5% of 2,157.
  Replacing the key on facts both recall keeps the answer 97% of the time.
- **The base's rotation into the shared space serves the tuned model unchanged**: lookup
  against other families 0.892 against the base's 0.906; swaps from other families' donors
  0.48 with the base's rotation, 0.44 with a rotation fitted for the tuned model afresh.
- **The chat format does not move the subject's key**: a key taken inside the tuned model's
  chat template finds the base's bare-prompt key 99% of the time.

A fault found by the smoke test and mended before the look: the control for "brought back"
first allowed another fact with the SAME answer, which brings an answer back by coincidence
(it read 0.24 to 0.30, above the real figure). It now takes a fact with a different answer.
By-layer work is done on every fourth layer: the full set took hours on a shared machine.

## D11. Stage 3a: the test facts, read once. All seven predictions hold (2026-12-03)

Predictions and bars committed and pushed at 8cffb62 (19:03:39 UTC); the reading started at
19:03:41 at that commit, ran once without a crash, was written at 21:41:52, committed unread
(26f1a51) and then judged. Test facts; lookup among 1,916; at each model's write layer.

| prediction | measured | bar | |
|---|---|---|---|
| P1 lookup of one model's key among the other's, no map | 0.997 (lowest pair 0.943) | 0.97 (0.88) or more | holds |
| P2 the tuned model reads the base's key, over its own | 1.031 (lowest 1.003) | 0.93 (0.85) or more | holds |
| P3 tuned Falcon: the base's key minus its own | +0.102 | +0.05 or more | holds |
| P3 base Falcon: the tuned key over its own | 0.661 | 0.75 or less | holds |
| P3 the five together: tuned key in the base, over its own | 0.961 | 0.88 or more | holds |
| P4 facts lost in tuning, brought back by the base's key | 0.235 of 921 (control 0.054) | 0.17 to 0.33, 0.10 over the control | holds |
| P4 facts gained in tuning, carried to the base | 0.146 of 568 (control 0.052) | 0.08 to 0.23, 0.05 over the control | holds |
| P5 the answer kept where both recall | 0.966 and 0.963 | 0.95 or more | holds |
| P6 lookup across families with the base's rotation, over the base's | 0.996 | 0.96 or more | holds |
| P6 swaps from other families, base's rotation over a fresh one | 1.031 (0.475 against 0.443) | 0.95 or more; 0.40 to 0.55 | holds |
| P7 a key from inside the chat format finds the bare one | 0.991 | 0.95 or more | holds |

By pair, on the test facts:

| | Qwen | Llama | Granite | SmolLM2 | Falcon |
|---|---|---|---|---|---|
| likeness of the two models' keys | 0.99 | 0.84 | 0.83 | 0.96 | 0.83 |
| lookup, no map | 1.00 | 1.00 | 0.94 | 1.00 | 0.99 |
| into the tuned model: its own key / the base's | 0.50 / 0.50 | 0.53 / 0.53 | 0.49 / 0.53 | 0.40 / 0.41 | 0.46 / 0.56 |
| into the base model: its own key / the tuned one's | 0.50 / 0.50 | 0.57 / 0.55 | 0.45 / 0.43 | 0.42 / 0.41 | 0.47 / 0.31 |
| lost in tuning: count, brought back, control | 87, 0.17, 0.13 | 244, 0.21, 0.03 | 237, 0.27, 0.03 | 157, 0.16, 0.08 | 196, 0.31, 0.07 |

So, for these five families:

- **Tuning for chat moves the keys, by very different amounts, and leaves them as usable as
  before.** A tuned model reads its base's keys with no map at least as well as its own, and
  a subject found in one is found in the other.
- **What a base model's index holds stays good after tuning.** The base's rotation into the
  shared space serves the tuned model unchanged, for lookup and for swaps from other
  families, and a key taken inside the chat format is the same key.
- **The method tells a developer where tuning did harm.** Falcon's tuning left it with keys
  that work worse than its base's, in either model; the other four show nothing like it.
- **Part of what tuning cost is in the key, and most of it is not.** The base's key brings
  back 23.5% of the facts tuning lost (5.4% by the control). So for about one lost fact in
  five the fault is in how the key is formed; for the rest it is above the write layer.

Not known from this: why Falcon. Nothing here looks inside the tuning; it only locates the
harm at the key. And for Qwen the brought-back figure (0.17) is barely above its control
(0.13) on 87 facts, so for Qwen nothing is shown.

## D12. What is next, and where the repository lives (2026-12-03)

I reported stage 3a and put three questions. The owner's answer: "Yes to all, put it under
Polylabs yes."

- **The crowd's key in a model's own prompt is brought forward** (stage 5a in the plan, run
  now). He had asked: "if we can identify the shared facts, we can average between the
  models to improve the accuracy?" Two corrections went with my answer: what the models must
  share is the prompts, not the knowledge (stage 2 fitted best on every training fact,
  recalled or not); and what averaging had improved so far was lookup and the quality of a
  transplanted key, never a model's own answers, because every swap so far was among facts
  the recipient already recalls. Stage 5a asks the question as he meant it.
- **Fresh facts: PopQA** (Mallen et al. 2023; 14,267 facts, 16 relations, MIT licence, with
  each subject's Wikipedia page views). Mostly one-among-many answers, which stage 0's facts
  lack, and probably the post's own data (it speaks of 16 relations, capitals and authors
  among them). Stage 3b.
- **The repository moves under PolyLabs Research**, `PolyLabs-research/platos-key`. He did
  not say public, so it stays private until he does. It now carries the licences his other
  repositories carry (code Apache-2.0, everything else CC BY 4.0), and these documents say
  "the owner" where they named him, as the others do.

## D13. Stage 5a's look: the crowd's key in a model's own prompt (2026-12-03)

The owner's question was whether averaging between the models improves accuracy. For every
validation fact (980 a model, 4,900 in all) each model read its own prompt with its key for
the subject, at its write layer, replaced by a key out of stage 2's shared space.

| key used | right |
|---|---|
| its own | 0.405 |
| its own, sent through the shared space and back | 0.396 |
| the mean of the four other models' keys (the crowd) | 0.394 |
| the crowd's and its own, averaged | 0.404 |
| one other model's (average of the four) | 0.372 |

**No. Averaged over the five models the crowd's key changes nothing: 0.394 against 0.405.**
It is two effects cancelling:

- of the facts a model gets WRONG, the crowd's key brings back 8.3% (2.5% by the control,
  the crowd's key for another fact with a different answer; 2.9% by the model's own key
  merely sent through the shared space);
- of the facts it gets RIGHT, the crowd's key keeps 85.1% (its own key through the shared
  space keeps 93.5%).

Where the gain is, and is not:

- **By model.** Falcon, the weakest (0.29 on its own), gains 4 points. SmolLM2 and Qwen are
  level. Granite loses 3 and Llama, the strongest (0.53), loses 6.
- **By how many of the other four recall the fact.** None: 2.7% brought back (control 0.8%).
  One: 6.2% (1.9%). Two: 17% (5%). Three: 27% (9%). All four: 46% (12.5%). What the others
  agree on comes back often; what none of them knows does not come back at all.
- **By how near the model was.** Answer already in its top five: 16% brought back. Not: 3%.
- **By kind of fact.** Answer one of at most 31: 11.3% brought back and the crowd's key is
  level with its own (+0.8). One of many: 5.2%, and the crowd's key costs 3.5 points.

For scale, on the same facts: the best single model is right on 53.5%, the average model on
40.7%, three or more of the five on 39.0%, and at least one of the five on 65.8%. So a
model with the crowd's key (39.4%) does no better than a vote among the five, and much worse
than simply asking the best one. Whatever this is good for, it is not a cheap way to a more
accurate model. It does show that a key from other models carries something a model can use
and its own key lacked, for about one wrong fact in twelve, and for nearly half of those
the other four all know.

## D14. Stage 5a: the test facts, read once. All seven predictions hold (2026-12-03)

Predictions and bars committed and pushed at 8af663a (21:59:02 UTC); the reading started at
21:59:05 at that commit, ran once without a crash, was written at 22:10:32, committed unread
(d7b28d7) and then judged. Five models, 1,916 test facts each.

| prediction | measured | bar | |
|---|---|---|---|
| P1 right with the crowd's key, minus with its own | -0.005 (0.401 against 0.406) | -0.04 to +0.01 | holds |
| P1 the crowd's key and its own averaged, minus its own | -0.001 | -0.03 to +0.015 | holds |
| P2 of the facts it gets wrong, brought back | 0.092 (control 0.027) | 0.05 to 0.12, 0.03 over the control | holds |
| P3 of the facts it gets right, kept | 0.853 | 0.80 to 0.90 | holds |
| P4 brought back where all four others recall | 0.430 (0.333 over its control) | 0.30 to 0.60, 0.15 over | holds |
| P4 brought back where none does | 0.020 | 0.06 or less | holds |
| P5 Falcon / Llama, crowd's key minus own | +0.041 / -0.063 | +0.01 or more / -0.03 or less | holds |
| P6 near misses minus the rest | +0.164 (0.193 against 0.029) | +0.06 or more | holds |
| P7 answer one of at most 31: crowd's key minus own | +0.014 | -0.02 or more | holds |
| P7 answer one of many: the same | -0.031 | -0.01 or less | holds |
| P7 brought back, few answers minus many | +0.077 (0.129 against 0.052) | +0.03 or more | holds |

**The answer to the owner's question is no, as he meant it.** A model that reads the mean of
the other four models' keys in place of its own is right as often as before, not more
(40.1% against 40.6%). The crowd's key brings back about one fact in eleven that the model
got wrong and loses about one in seven that it got right, and the two cancel.

What the reading does show:

- **A key from other models carries something a model can use that its own key lacked.**
  9.2% of wrong facts come back, against 2.7% for the crowd's key for a different fact and
  3.4% for the model's own key merely passed through the shared space.
- **It is what the others agree on that comes back**: 2% where no other model recalls the
  fact, 10%, 22% and 32% where one, two and three do, 43% where all four do.
- **And what the model nearly had**: 19% where the answer was already in its top five, 3%
  where it was not.
- **Broad properties, not particular things**: a person's language (43% of the wrong ones
  brought back), sport (23%), a landmark's country or continent (16%); a person's mother or
  father (2 to 3%), occupation (2%), a company's chief executive (4%).
- **The weakest model gains and the strongest loses**: Falcon +4.1 points, Llama -6.3.

For stage 5b (writing a change into a model's weights): the plan made it depend on stage 5a
showing something to gain. Read plainly it shows a small gain for a weak model, on broad
properties the other models agree on, and a loss for a strong one. That is not a case for
averaging models into a better one. It is a case for the narrower use stage 3a also pointed
at: telling WHERE a model fails. A fact that comes back with another model's key was lost in
how the key is formed; one that does not was lost further up, or was never there.

## D15. Stage 3b's look: fresh facts (2026-12-03)

PopQA, with every fact dropped whose subject stage 0's facts had: 12,737 facts under 16
relations, 10,181 subjects, split by subject 30 / 20 / 50 (3,858 training, 2,564 validation,
6,315 test). Most are kept for testing because the shared space being tested (stage 2's)
was fitted without any of them. One completion prompt for each relation, the better of two
on the fresh training facts.

These models recall little of it: Llama 17%, Granite 13%, SmolLM2 9%, Qwen 8%, Falcon 7%
(30% to 52% on stage 0's facts). Capitals 59% to 73%; directors, authors, producers under 15%.

The look, on the fresh validation facts (2,564 candidates, 2,036 subjects; 3,226 swaps over
the twenty pairs, 126 in the smallest):

| | stage 2's space, unchanged | refitted with the fresh training facts | fitted on them alone |
|---|---|---|---|
| lookup, first hit right (median pair) | 0.931 | 0.944 | 0.941 |
| lookup, right within ten | 0.986 | 0.988 | 0.989 |
| swaps through the space (pooled) | 0.259 | 0.245 | 0.215 |
| ... over the self-swap (0.431) | 0.60 | 0.57 | 0.50 |

- **Lookup carries over whole.** A space fitted on one set of facts finds the subjects of
  another, of other kinds (films, books, songs, towns), 93% of the time at the first hit,
  among 2,564. That is higher than on stage 0's own test facts (0.884 among 1,916); these
  subjects' names may simply be more distinctive. Scrambled: 0.001. A pooled index of four
  models: 0.981.
- **How well known the subject is makes no difference to lookup**: 0.941, 0.946, 0.920, 0.929
  from the least-viewed quarter of subjects to the most-viewed.
- **Swaps work, and keep less.** 0.26 through the old space against a self-swap of 0.43,
  so 60% of it, where stage 0's facts gave 93% and the post reports 73%. By relation it runs
  from 0.88 (genre) and 0.89 (country) to 0.50 (capital), 0.30 (author), 0.27 (director) and
  0.17 (screenwriter): the same picture as stage 1, on other facts. The post's facts are
  probably these, and our figure on them is below the post's, not above.
- **Refitting with the fresh facts does not help swaps** (0.245 against 0.259) and the space
  fitted on the fresh facts alone is worse (0.215): it has 3,858 fitting facts, the old one
  6,750.

## D16. Stage 3b: the fresh test facts, read once. All seven predictions hold (2026-12-03)

Predictions and bars committed and pushed at f8b15e4 (22:51:32 UTC); the reading started at
22:51:34 at that commit, ran once without a crash, was written at 22:57:37, committed unread
(5c83fd0) and then judged. 6,315 fresh test facts (5,091 subjects), none used for anything
before; 8,510 swaps over the twenty pairs, 354 in the smallest.

| prediction | measured | bar | |
|---|---|---|---|
| P1 lookup through the old space, first hit right | 0.908 (lowest pair 0.811) | 0.85 to 0.96 (0.78 or more) | holds |
| P1 right within ten | 0.978 | 0.95 or more | holds |
| P1 scrambled | 0.001 | 0.005 or less | holds |
| P2 a pooled index of four models, over one | +0.055 (0.978) | +0.02 or more | holds |
| P3 refitted with fresh facts, minus old, lookup | +0.008 | -0.01 to +0.04 | holds |
| P4 most-viewed quarter of subjects minus least-viewed | -0.037 | -0.05 to +0.05 | holds |
| P5 swaps through the old space | 0.235 (scrambled 0.006) | 0.20 to 0.32 (0.03 or less) | holds |
| P6 ... over the self-swap (0.383) | 0.614 | 0.50 to 0.72 | holds |
| P7 refitted minus old, swaps | -0.019 | +0.02 or less | holds |
| P7 fitted on fresh facts alone, minus old | -0.052 | 0 or less | holds |

So:

- **The shared space is not tied to the facts it was fitted on.** Fitted on one public set of
  facts, it finds the subjects of another, of kinds it never saw, 91% of the time at the first
  hit among 6,315, and 98% within ten. Pooled over four models, 98% at the first hit.
- **Lookup does not need the subject to be well known**, nor the model to know the fact: these
  models recall 7% to 17% of these facts.
- **Swaps carry over too, at a lower rate**: 61% of the self-swap, against 93% on stage 0's
  facts. The kind of fact decides, as before: a country 0.34 of 0.36, a genre 0.33 of 0.43,
  a capital 0.20 of 0.42, an author 0.18 of 0.38, a screenwriter 0.11 of 0.57.
- **More fitting facts of the new kind did not help**, for lookup or swaps.

On what are probably the post's own facts, these small models keep 61% where the post's
larger ones kept 73%. The 93% of stage 0 was the mix of facts.

## D17. Stage 4, the made-up facts: the go, and how it is built (2026-12-04)

I reported stage 3b and put three questions. The owner's answer: "Go for the planted-facts
stage". (Whether to drop stage 5b, and whether the repository goes public, are still his to
say; neither is touched.)

The design is in `experiments/stage4.py`. In short:

- 300 invented countries (`platos_key/inputs/planted/facts.json`), each given a real capital
  out of 51 cities and a real language out of 16, at random. A capital is one answer among
  many and a language one among a few, because stages 1 and 5a found the two kinds behave
  differently. 100 countries are for the look, 200 for the reading; all 300 are taught.
- One model, Qwen2.5-1.5B, is taught them three times over, in three copies: only the blocks
  below the layer where a key is written (`low`), only the blocks above the layer a key is
  read from (`high`), and every block (`all`). The first two are planted patterns in the
  microwave-background sense: where the fact sits is known, and the method must find it
  there and nowhere else. The third is the question.
- The taught model's key for an invented country then goes into an untaught model's own
  prompt about that country: untaught Qwen with no map, and the four other families through
  stage 2's shared space. And the untaught key goes into the taught model, to see whether it
  still knows the fact without its own key.

Checked first: this GPU can train. Thirty steps taught the half-billion-parameter Qwen eight
made-up capitals (weights in full precision, the arithmetic in half).

## D18. Stage 4's look: a key can carry a fact, and ordinary learning puts only some kinds there (2026-12-04)

**The teaching.** Each of the three copies of Qwen2.5-1.5B learned all 600 made-up facts in
four or five passes (learning rate 2e-5, 1,800 sentences): 100% on the prompts used and 99%
to 100% on a prompt never used in the teaching. The untaught model gives the made-up capital
0% of the time and the made-up language 5% (chance among 16). It cost them real facts:
recall on stage 0's validation facts fell from 0.38 to 0.30 (`low`), 0.22 (`all`) and 0.18
(`high`). The copy taught only above layer 12 has keys identical to the untaught model's up
to layer 12, as designed.

**The look**, on the 100 validation countries. The share of facts for which a model gives
the made-up answer:

| the key of ... put into ... | capital | language |
|---|---|---|
| untaught Qwen, nothing changed | 0.00 | 0.06 |
| `low` into untaught Qwen, no map, at the write layer | 0.27 | 0.66 |
| `high` into untaught Qwen | 0.00 | 0.06 |
| `all` into untaught Qwen | 0.02 | 0.35 |
| any of them, but for ANOTHER country (control) | 0.00 | 0.04 to 0.07 |
| `low` into the other four families, through the shared space | 0.04 | 0.29 |
| `all` into the other four families | 0.02 | 0.22 |
| `high`, or the untaught key, into the other four | 0.01 | 0.02 |

and the other way, the taught model with the untaught key in place of its own (1.00 alone):

| | capital | language |
|---|---|---|
| `low` | 0.45 | 0.48 |
| `high` | 1.00 | 1.00 |
| `all` | 0.98 | 0.89 |

- **The planted patterns are found where they are and nowhere else.** The copy that could
  only have put the fact in the key: an untaught model handed that key gives the made-up
  language two times in three and the made-up capital one time in four, against nothing for
  another country's key. The copy that could not have put it in the key: nothing. So the
  method reads what is there.
- **A key can carry a fact, not only point at a subject.** The untaught model was never
  told these countries exist. And it crosses families: untaught Llama, handed taught Qwen's
  key through the shared space, gives the made-up language 58% of the time (SmolLM2 39%,
  Granite 15%, Falcon 5%).
- **Ordinary learning puts a broad property partly in the key and a particular thing almost
  wholly elsewhere.** With every block free to learn, a third of the languages can be read
  out of the key by an untaught model and the taught model loses 11% of them without its own
  key; the capitals are 2% and 2%. This is stage 1's and stage 5a's finding seen from the
  inside: what a transplanted key carries is the broad property.
- **Even where the fact must be in the key, half of it is not in the LAST token's key.** The
  `low` copy still answers 45% to 48% with the untaught key at the subject's last token: the
  earlier tokens of the name carry it too.
- By layer: the language can be read from layer 4 up (0.49) and best around layers 10 to 20
  (0.72 to 0.80); the capital only around layers 6 to 14 (0.21 to 0.29).

## D19. Stage 4: the 200 test countries, read once. All six predictions hold (2026-12-04)

Predictions and bars committed and pushed at e3310a3 (13:09:02 UTC); the reading started at
13:09:05 at that commit, ran once without a crash, was written at 13:13:42, committed unread
(e570b7e) and then judged. 200 invented countries, a capital and a language each.

| prediction | measured | bar | |
|---|---|---|---|
| P1 nothing planted, nothing read: `high` key in untaught Qwen | capital 0.000, language 0.040 | 0.03, 0.12 or less | holds |
| P1 ... across families | 0.001, 0.007 | 0.05 or less | holds |
| P1 ... `high` with the untaught key still right | 1.000, 1.000 | 0.98 or more | holds |
| P2 planted in the key, read: `low` key in untaught Qwen | capital 0.160, language 0.610 | 0.15 to 0.40, 0.50 to 0.82 | holds |
| P2 ... another country's key | 0.000, 0.030 | 0.03, 0.10 or less | holds |
| P3 languages minus capitals | +0.450 | +0.20 or more | holds |
| P4 ordinary learning: `all` key in untaught Qwen | capital 0.010, language 0.285 | 0.08 or less, 0.20 to 0.50 | holds |
| P4 ... `all` with the untaught key still right | capital 0.980, language 0.875 | 0.93 or more, 0.75 to 0.96 | holds |
| P5 `low` with the untaught key still right | 0.505, 0.550 | 0.30 to 0.62 | holds |
| P6 across families, languages: `low`, `all`, untaught key | 0.297, 0.224, 0.007 | 0.18 to 0.42, 0.12 to 0.34, 0.05 or less | holds |
| P6 across families, capitals, `low` | 0.033 | 0.10 or less | holds |

The capital figure for `low` (0.160) is only just inside its bar; the look had 0.27.

**Pointer or fact: it can be either, and which depends on the fact and on where learning
put it.**

- A key CAN carry a fact. A model that was never taught a made-up country gives its made-up
  language 61% of the time when handed the key of a model that could only have stored it in
  the key, and 3% for another country's key. Nothing was read from the copy that could not
  have stored it there. The method finds a planted fact where it is and not where it is not.
- It crosses families: untaught Llama 55%, SmolLM2 43%, Granite 16%, Falcon 5%, through the
  shared space, with the taught model using its untaught self's rotation.
- A particular thing travels worse than a broad property even when it is in the key: the
  made-up capital comes out 16% of the time within the family and 3% across.
- Left free, learning puts the broad property partly in the key (28% readable; the model
  loses 12% without its own key) and the particular thing almost wholly above it (1%; 2%).
  So for most particular facts the earlier reading was the right one: the key points, and
  the recipient's own memory answers.
- A fact stored below the write layer is only half in the last token's key: the model still
  answers 51% to 55% with that one key replaced.

What this does not show: only one model was taught, by one recipe, which also cost it a
third to a half of the real facts it knew; only two relations; countries that do not exist,
which may be learned differently from real ones a model half knows.

## D20. Stage 5b dropped; the repository made public; the account is next (2026-12-04)

I reported stage 4 and put three questions. The owner's answer: "agree on all, make it
public."

- **Stage 5b is dropped.** It was to write the mean of other models' keys into a model's
  weights, and was planned only if stage 5a showed something to gain. Stage 5a showed none
  (D14).
- **The repository is public**, `github.com/PolyLabs-research/platos-key`. Before the change
  I went through every commit: no key, token or password in any of them; the facts it carries
  are two public sets under the MIT licence, each with its licence beside it; no model's
  weights are in it. The commits carry the same name and address his other public
  repositories already show.
- **Next: one plain account of the whole** (`docs/account.md`), before any new experiment.
  After it, the direction with the clearest use: lookup at a larger scale.

## D21. Stage 6, lookup at a larger scale: the go, the sources, the design (2026-12-04)

After the account I proposed the next direction: lookup at a larger scale, first a much
bigger index, then states at any position in ordinary text. The owner's answer: "good
thinking, you'll find a copy of wikipedia on the external disk, also a copy of open alex
which could be another good source of facts".

**The sources**, neither in the repository:

- Wikipedia: a Kiwix copy of the English edition (2026-08), 30.1 million entries. Read once
  in order (31 seconds). Kept as a title: an article (not a redirect, not an asset, not a
  page of another namespace, not a disambiguation page) with 3 to 60 characters, once
  whatever its letter case: 8,283,215. A seeded sample of 1,130,000 is cut into 30,000 to
  fit on, 100,000 for the look and 1,000,000 for the test.
- OpenAlex (snapshot of 2026-06-26): 127,784 research organisations and 283,287 sources.
  100,000 organisation names and 100,000 journal names, none of them a title in the lists
  above. The organisations' country, city and kind are kept beside the names: they are the
  "source of facts" he means, for a later stage (120,000 subjects, one relation with few
  answers, one with many).

**The design** (`experiments/stage6.py`):

- A model reads the bare name and nothing else; the key is the state at the name's last
  token. No fact is involved, so nothing need be recalled and any list of names serves.
- The layer for each model is chosen by a small scan (six depths, 20,000 titles to fit pair
  rotations, 10,000 to look up among), and one shared space of 512 dimensions is fitted on
  the 30,000 fit titles. The earlier shared space is not used: it was fitted on keys taken
  inside sentences.
- Every name's key is put into the shared space and kept (names by 512, in half precision).
- Lookup: a sample of names as queries, each ranked against every name in another model's
  index, and against random subsets of it of 1,000 up to the whole, so that the first-hit
  rate is seen as a function of the index's size. Also against an index pooled over the
  other four models. The control takes a random other row as the query's own.
- The look is among the 100,000 validation titles. Its curve, carried a further tenfold, is
  what the predictions for the million are made from. The OpenAlex names are read with the
  test: names of another kind, in a space fitted on Wikipedia titles alone.

## D22. Stage 6's look: lookup as the index grows to 100,000 (2026-12-04)

**Built** (D21's design, nothing changed): each model's layer for a bare name chosen by the
small scan (Qwen 14, Llama 14, Granite 12, SmolLM2 12, Falcon 15: the middle of each
network); one shared space of 512 dimensions fitted on 30,000 Wikipedia titles; every
model's key for 1.3 million names put into it. The index took most of four hours, an hour
of it lost to other sessions' jobs holding the chip at 98 C.

**The look**, among the 100,000 validation titles: 5,000 of them as queries, median of the
twenty pairs of models.

| names in the index | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 |
|---|---|---|---|---|---|
| first hit right | 0.913 | 0.859 | 0.786 | 0.707 | 0.609 |
| right within ten | 0.990 | 0.975 | 0.941 | 0.895 | 0.823 |
| the worst pair of models | 0.869 | 0.800 | 0.706 | 0.613 | 0.525 |
| an index pooled over four models | 0.973 | 0.946 | 0.906 | 0.857 | 0.793 |
| control | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |

- **It falls steadily as the index grows**: about 8 to 10 points of first-hit rate for every
  threefold more names, a little faster as it goes. On the scale where such curves run
  straight (log-odds against the logarithm of the size) each threefold costs about 0.45.
- **Pooling four models is worth more the larger the index**: 6 points at 1,000 names, 18 at
  100,000.
- **What it gets wrong is the near-twin.** Of the misses of one pair of models, the nearest
  name shares the query's last word half the time: one state treasurer election for
  another, one "History of ... , West Virginia" for another, one numbered list of asteroids
  for another, one species for another of its genus. Random Wikipedia titles are full of
  such families, far more than the facts of earlier stages were.

## D23. Stage 6: a million titles, read once. Five predictions hold and one fails by a hair (2026-12-04)

Predictions and bars committed and pushed at f2d22a6 (19:21:16 UTC); the reading started at
19:21:19 at that commit, ran once without a crash (three minutes), was written at 19:24:11,
committed unread (94da8f4) and then judged.

Among the million test titles, 10,000 of them as queries, median of twenty pairs of models:

| names in the index | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 | 300,000 | 1,000,000 |
|---|---|---|---|---|---|---|---|
| first hit right | 0.908 | 0.852 | 0.778 | 0.693 | 0.597 | 0.507 | 0.407 |
| right within ten | 0.989 | 0.976 | 0.940 | 0.889 | 0.815 | 0.741 | 0.644 |
| the worst pair of models | 0.852 | 0.785 | 0.699 | 0.616 | 0.514 | 0.427 | 0.333 |
| an index pooled over four models | 0.973 | 0.946 | 0.903 | 0.851 | 0.784 | 0.704 | 0.608 |

and among 100,000 names from OpenAlex, never looked at before, in the space fitted on
Wikipedia titles: organisations 0.451 at the first hit and 0.650 within ten; journals 0.540
and 0.789.

| prediction | measured | bar | |
|---|---|---|---|
| P1 the curve repeats: among 1,000; among 100,000 | 0.908; 0.597 | 0.89 to 0.935; 0.57 to 0.65 | holds |
| P2 at a million: first hit; within ten; worst pair | 0.407; 0.644; 0.333 | 0.32 to 0.47; 0.50 to 0.68; 0.22 or more | holds |
| P3 the last tenfold costs | 0.190 | 0.14 to 0.28 | holds |
| P4 pooled index at a million; above one model's | 0.608; +0.201 | 0.53 to 0.69; +0.12 or more | holds |
| P5 control at a million | 0.000 | 0.001 or less | holds |
| P6 OpenAlex names among 100,000, first hit | organisations 0.451, journals 0.540 | 0.40 to 0.75 each | holds |
| P6 ... within ten | organisations 0.6496, journals 0.789 | 0.65 or more each | **fails** |

**P6 fails**, on one of its four numbers and by 0.0004: organisations within ten, 0.6496
against a floor of 0.65. The rule was that a prediction fails if any number is outside its
bar, so it fails. It is the first of the project's 47 predictions to fail. It was also the
only one made with no look at all, and what it got wrong is worth having: organisation names
are a good deal harder to look up than Wikipedia titles (0.451 against 0.597 at the same
size), and I had no reason to expect that.

So:

- **Among a million names a key still finds its own at the first hit 41% of the time**, and
  within ten 64%. Chance is one in a million.
- **The fall with size is regular enough to predict.** The look stopped at 100,000 and its
  curve, carried a further tenfold, gave 0.39 to 0.41. Each threefold more names costs 0.36
  to 0.54 on the log-odds scale, a little less as the index grows.
- **Pooling four models is worth 20 points at a million** (0.608).
- **What defeats it is the family of near-twins.** The nearest wrong name shares the query's
  last word 56% of the time among titles, 64% among journals and 73% among organisations
  ("... University", "... Foundation", "(United States)"). The key is the state at a name's
  LAST token, and for a family of names that end alike it says mostly what kind of thing
  this is. That is why organisations, whose names end in a handful of words, do worst.
- A space fitted on Wikipedia titles serves journal names nearly as well as titles (0.540
  against 0.597 among 100,000).

This points at the next step: the index stores one state, at the last token, at one layer.
A key drawn from more of the name should tell near-twins apart.

## D24. Stage 7, a richer key: the go and the design (2026-12-04)

I reported stage 6 and proposed the next step: the index stores one state for a name, at its
last token and one layer, and what defeats it is the near-twin that ends in the same word; a
key drawn from more of the name should tell twins apart. The owner's answer: "Go".

The design (`experiments/stage7.py`), with stage 6's lists, layers and lookup unchanged:

- Four kinds of key from one pass through a model: the last token's state, or the mean of
  the states of all the name's tokens, each at the model's bare-name layer and at a layer
  half as deep (Qwen 14 and 7, Llama 14 and 7, Granite 12 and 6, SmolLM2 12 and 6, Falcon 15
  and 8). The first of the four is stage 6's key.
- Each kind gets its own shared space, 512 dimensions, fitted on the same 30,000 titles.
- A mix of kinds is looked up by adding their likenesses.
- The look is among the 100,000 validation titles, every kind and five mixes. The reading
  is among the million test titles and the OpenAlex names, for stage 6's key, the best
  single kind and the best mix, named before the reading in
  `platos_key/inputs/richer_key.json`.
- The test and OpenAlex names are put through the models in the same pass as the validation
  names, to save a second pass of several hours. That computes keys; no lookup among them is
  made until the predictions are committed.

## D25. Stage 7's look: the mean over a name's tokens is a far better key than its last token (2026-12-05)

Built as designed (D24). The look, among the 100,000 validation titles, 5,000 queries, median
of the twenty pairs of models; first hit right:

| kind of key | among 1,000 | 10,000 | 100,000 | within ten | pooled over four models | misses that share the last word |
|---|---|---|---|---|---|---|
| last token, deep layer (stage 6's) | 0.913 | 0.786 | 0.609 | 0.823 | 0.793 | 0.49 |
| **mean of the name's tokens, deep layer** | 0.995 | 0.977 | **0.938** | 0.986 | 0.985 | 0.25 |
| last token, shallow layer | 0.905 | 0.747 | 0.550 | 0.798 | 0.742 | 0.50 |
| mean of the name's tokens, shallow layer | 0.724 | 0.610 | 0.438 | 0.641 | 0.888 | 0.29 |
| last + mean (deep) | 0.992 | 0.975 | 0.934 | 0.982 | 0.986 | 0.30 |
| last, deep + shallow | 0.935 | 0.816 | 0.646 | 0.856 | 0.834 | 0.53 |
| mean, deep + shallow | 0.978 | 0.940 | 0.860 | 0.957 | 0.971 | 0.23 |
| all four | 0.988 | 0.961 | 0.904 | 0.973 | 0.978 | 0.32 |

- **The mean over the name's tokens finds the right name 94% of the time among 100,000,
  where the last token's state finds it 61%.** Every pair of models is between 0.906 and
  0.968. Mixing the last token back in adds nothing (0.934).
- Stage 6's key, recomputed in this pass, gives stage 6's figures to the last digit
  (0.913, 0.859, 0.786, 0.707, 0.609): the two passes agree.
- The shallow mean is the best key of all between Qwen, Llama and Granite (0.87 to 0.98) and
  poor wherever SmolLM2 (0.22 to 0.36) or Falcon is one of the pair. SmolLM2's shallow and
  middle layers have misbehaved before (stage 2). A layer chosen for each model by a scan
  might make it the better key; that is not tried here.
- What the mean still gets wrong is the code and the number: "ATCvet code QI02AB" for "ATCvet
  code QC01EX", "South Dakota Highway 49" for "40", one numbered list of asteroids for
  another.

The reading: stage 6's key, the mean, and last + mean, among the million test titles and the
OpenAlex names. No lookup among those has been made with the new keys.

## D26. Stage 7: a million titles with a richer key, read once. All seven predictions hold (2026-12-05)

Predictions and bars committed and pushed at 53f12ec (01:32:41 UTC); the reading started at
01:32:44 at that commit, ran once without a crash, was written at 01:45:15, committed unread
(4f02798) and then judged.

First hit right, median of the twenty pairs of models:

| names in the index | 1,000 | 10,000 | 100,000 | 1,000,000 | within ten | pooled over four | 
|---|---|---|---|---|---|---|
| titles, last token (stage 6's key) | 0.908 | 0.778 | 0.597 | 0.407 | 0.644 | 0.608 |
| titles, mean over the name | 0.993 | 0.977 | 0.934 | **0.851** | 0.951 | 0.958 |
| titles, last + mean | 0.991 | 0.973 | 0.929 | 0.847 | 0.948 | 0.957 |
| organisations, last token | 0.737 | 0.607 | 0.451 | | 0.650 | 0.632 |
| organisations, mean over the name | 0.990 | 0.967 | 0.923 | | 0.978 | 0.989 |
| journals, last token | 0.896 | 0.744 | 0.540 | | 0.789 | 0.750 |
| journals, mean over the name | 0.958 | 0.910 | 0.830 | | 0.924 | 0.960 |

| prediction | measured | bar | |
|---|---|---|---|
| P1 stage 6's key gives stage 6's figure | 0.407 | 0.395 to 0.42 | holds |
| P2 mean key at a million: first hit; within ten; worst pair; control | 0.851; 0.951; 0.799; 0.000 | 0.77 to 0.89; 0.90 to 0.975; 0.66 or more; 0.001 or less | holds |
| P3 mean key above the last token's | +0.445 | +0.35 or more | holds |
| P4 pooled over four models | 0.958 | 0.84 to 0.96 | holds |
| P5 last + mean; the mean alone against it | 0.847; +0.005 | 0.75 to 0.89; -0.02 or more | holds |
| P6 misses that share the last word | 0.31 | 0.40 or less | holds |
| P7 organisations; journals (among 100,000) | 0.923; 0.830 | 0.75 to 0.97; 0.80 to 0.98 | holds |
| P7 ... above the last token's key | +0.472; +0.290 | +0.25 or more each | holds |

The pooled figure (0.958) is just inside its ceiling of 0.96, and the journals' (0.830) not
far above its floor of 0.80.

So:

- **Among a million names, the mean of a name's token states finds the right name at the
  first hit 85% of the time** (the last token's state: 41%), within ten 95%, and with an
  index pooled over four models 96%.
- **It carries to names of another kind** in a space fitted on Wikipedia titles alone:
  organisations 92% among 100,000 (45% before), journals 83% (54%).
- **The last token adds nothing for titles** and takes away for organisations (0.887 with it,
  0.923 without). For journals it helps a little (0.857 against 0.830): the one case where
  the mix is better.
- The curve for the million was again predicted from the curve to 100,000 (0.84 predicted,
  0.851 measured).

What this is and is not. It is the same piece of text read by two models and matched through
their internal states. It shows the states are alike enough across models to pick one name
out of a million. It does not show that a state can be found by its meaning: a name's other
names, a description of it, a question about it. That is the next thing to test, and the
Wikipedia copy has the data for it in its redirects (other titles that lead to an article).

## D27. Stage 8, lookup by another name: the go and the design (2026-12-05)

I reported stage 7 with its limit: it matches the same text read by two models, and does not
show that a state can be found by what it means. I proposed testing that with Wikipedia's
redirects. The owner's answer: "Good work, continue".

**The data.** The Wikipedia copy has 10,749,808 redirects: other titles that lead to an
article. 123,497 of them lead to one of the 100,000 validation titles and 1,228,009 to one
of the million test titles (kept: titles that pass stage 6's rule and are not, but for
letter case, the title of another indexed article). A seeded sample of 20,000 for each.

An "other title" can be almost anything, so each is put in a group by its letters alone:

| group | what it is | of the 20,000 (validation) | examples |
|---|---|---|---|
| same | the same but for case, accents, punctuation, spacing | 2,907 | "Nahuala" for "Nahualá" |
| shares a word | at least one word in common | 12,122 | "Pleasingly parallel" for "Embarrassingly parallel" |
| looks alike | no word in common, letters mostly the same | 983 | "Pseudoscientifc" for "Pseudoscience" |
| other name | no word in common, letters differ | 3,988 | "M.W. Schilowa" for "Maria Zhilova"; "Vyssi princip (film)" for "Higher Principle" |

The last group is the test of meaning. It is a hard one, and not only of names for the same
thing: some redirects lead from a part to its whole, or from a person to their party.

**The design** (`experiments/stage8.py`). The index is stage 7's, untouched: each model's keys
for the article titles. The query is the other title, read bare by a model, its two kinds of
key (last token, mean over the name) put into stage 7's shared spaces. Lookup three ways:
across models, within one model, and against an index pooled over the other four. Beside
them, lookup by letters alone (each name as a bag of its three-letter runs), which says how
much of any figure needs no model at all. The control scores each other title against a
random article.

The look uses the other titles of the validation articles (index of 100,000); the reading,
those of the test articles (index of a million).

## D28. Stage 8's look: lookup by another name does not work; the keys hold the wording (2026-12-05)

20,000 other titles of the validation articles, looked up among the 100,000 article titles.
First hit right (medians over models or pairs of models):

| | same but for case, accents | shares a word | looks alike | another name | all |
|---|---|---|---|---|---|
| **letters alone, no model** | 0.998 | 0.763 | 0.734 | 0.020 | 0.647 |
| mean key, within one model | 0.919 | 0.535 | 0.557 | 0.038 | 0.493 |
| mean key, across models | 0.832 | 0.407 | 0.463 | 0.029 | 0.397 |
| mean key, index pooled over four | 0.898 | 0.467 | 0.545 | 0.034 | 0.448 |
| last-token key, within one model | 0.800 | 0.347 | 0.335 | 0.032 | 0.350 |
| last-token key, across models | 0.509 | 0.224 | 0.225 | 0.025 | 0.227 |
| last + mean, within one model | 0.906 | 0.468 | 0.529 | 0.042 | 0.454 |

Chance is 0.00001; the control gives 0.0000 to 0.0001.

- **Where the other title names the article in different letters, the models' keys find it
  3% to 4% of the time** (within ten: 7% to 10%), inside one model as much as across models.
  That is above chance by a factor of thousands and above letters alone (2.0%) by one to two
  points, and it is nothing like a search by meaning.
- **Where the letters are alike, a bag of three-letter runs does better than any model's
  key**, in every group: 0.998 against 0.919, 0.763 against 0.535, 0.734 against 0.557. The
  keys behave like a blurred copy of the wording.
- So stages 6 and 7 measured how well two models agree about a piece of TEXT. A state at
  these layers for a bare name says what the name's words are far more than what the name
  refers to.

Two things limit what this look can say. The group is harsh: a random twenty of it include
an airfield's code for the airfield, "Zeroes of zeta" for "Riemann hypothesis", "Flaming
Chicken" for "Pontiac Firebird", a cricketer for a list of cricketers. And the model was
given only the bare name, at a middle layer; nothing asked it what the name refers to.

The reading repeats this among the million.

## D29. Stage 8: other titles among the million, read once. All seven predictions hold (2026-12-05)

Predictions and bars committed and pushed at 9eddc5f (09:54:14 UTC); the reading started at
09:54:16 at that commit, ran once without a crash, was written at 10:19:51, committed unread
(73b65a2) and then judged. 20,000 other titles of the million test articles, looked up among
the million article titles. First hit right:

| | same but for case, accents | shares a word | looks alike | another name | all |
|---|---|---|---|---|---|
| letters alone, no model | 0.994 | 0.623 | 0.529 | 0.004 | 0.555 |
| mean key, within one model | 0.865 | 0.409 | 0.385 | 0.013 | 0.399 |
| mean key, across models | 0.701 | 0.281 | 0.289 | 0.011 | 0.291 |
| mean key, index pooled over four | 0.819 | 0.336 | 0.370 | 0.013 | 0.348 |
| last-token key, within one model | 0.667 | 0.253 | 0.237 | 0.011 | 0.269 |
| last-token key, across models | 0.328 | 0.126 | 0.121 | 0.008 | 0.135 |

| prediction | measured | bar | |
|---|---|---|---|
| P1 another name not found: mean across; within; last within; pooled | 0.011; 0.013; 0.011; 0.013 | 0.03; 0.04; 0.035; 0.035 or less | holds |
| P1 ... within ten, mean key within one model | 0.040 | 0.09 or less | holds |
| P2 the mean key above letters alone, that group | +0.009 | 0.00 to +0.04 | holds |
| P3 letters alone above the mean key: same; shares a word; looks alike | +0.129; +0.214; +0.144 | +0.03 or more each | holds |
| P4 the same name in other dress: across; within | 0.701; 0.865 | 0.60 to 0.88; 0.78 to 0.96 | holds |
| P5 a shared word: across; within | 0.281; 0.409 | 0.20 to 0.40; 0.33 to 0.55 | holds |
| P6 mean key above last-token key, same group, across | +0.373 | +0.20 or more | holds |
| P7 control | 0.0001 | 0.0005 or less | holds |

**Among a million articles, another name for one finds it 1% of the time**, within a single
model as much as across models, and letters alone find it 0.4% of the time. Where the
letters are alike, counting three-letter runs beats every model's key by 13 to 21 points.

This bounds what stages 6 and 7 showed. A key taken from a bare name at a middle layer is a
record of the name's wording that two models happen to share. Finding the same text in
another model is not finding the same thing. An index built this way is a search by
spelling, done less well than spelling does it.

It does not settle whether a model's states can be searched by meaning. Nothing here asked
the model what a name refers to: it read the name and stopped. Stages 0 to 4 took the key
inside a sentence that asks for a fact about the subject, and there a swap did carry the
subject's properties. The state worth trying next is one taken where the model is about to
say what the thing is.

## D30. Stage 9, a key taken where the model must say what a name refers to: the design, and my guesses (2026-12-05)

Stage 8 left one question standing. A key taken from a bare name records its wording, but
nothing there asked the model what the name refers to. The owner's word after stage 7 was to
continue, and D29 named this as the next thing to try. It is a look: validation names only,
on this machine, nothing registered read. Whatever it shows, a claim would still need
predictions and one reading of names not used here.

**One change.** The lists, the groups and the scoring are stage 8's. What changes is where
the state is taken. The name is put in a short prompt and the state is taken at the prompt's
last token, where the model is about to answer, at every other layer.

| prompt | the text ({name} is the title or the other title) | what it asks for |
|---|---|---|
| `bare` | `{name}` | nothing (stage 8, now at every depth; last token and mean over the name) |
| `is` | `{name} is` | whatever the model would say of it |
| `aka` | `{name}, also known as` | another name |
| `word` | `This phrase: "{name}" means in one word: "` | its meaning in a word (a known recipe for text vectors from such models) |
| `article` | four worked lines of the form `Wikipedia article for "Big Apple": "New York City"`, then `Wikipedia article for "{name}": "` | the article's own title |

The four worked lines of `article` are Big Apple, USSR, Mount Everest (which leads to itself,
so that a title is shown to lead to itself) and Ascorbic acid. None of those eight names is
in any list here. Under every model's tokenizer each prompt ends in the same token for every
name (checked on 6,000 names), so the state is always taken at the same word.

**Inside one model first.** The other title and the article's title are read by the same
model and compared with no rotation: the index's mean is taken off both and the cosine
ranks the 100,000 validation titles. If a name cannot be found by meaning inside one model
it cannot be found across models. Qwen2.5-1.5B first, as the quickest. The 20,000 other
titles of the validation list are the queries; the 3,988 of them that name their article in
different letters are the test.

**For scale**, beside the model's states:

- letters alone (stage 8: 2.0% for another name among these 100,000);
- **the model's own words**: with the `article` prompt the model is left to write, and what
  it writes is looked up by letters. This is what the model can SAY the name refers to;
- **an embedder**: BAAI/bge-base-en-v1.5, a model of 110 million parameters trained to put
  texts of one meaning together, used as its makers say. It is the mark of what a tool built
  for the job does with these names. The group is harsh (a band member for the band, a song
  for its album, a code for a star), so even it will miss most.

A second way of comparing is computed beside the first: every direction divided by its
spread over the index before the cosine. The plain cosine is the one I will go by.

**A trial of the code** on forty hand-written names (none from the lists) showed the batched
states equal to the unbatched ones (cosine 0.9999 or better) and the prompt understood:
asked for the article of "NYC" the model writes "New York City", of "Felis catus", "Cat", of
"Deutschland", "Germany".

**My guesses, written before the scan is run** (another name, first hit among 100,000,
inside Qwen):

1. The bare name at any depth, last token or mean: under 6%. Depth alone does not help (it
   was 3.8% at layer 14).
2. The best asked prompt at its best depth: 8% to 15%, at least twice the bare key. I expect
   `article` to be the best of the four.
3. That best depth is in the upper half of the network (layer 14 or above), later than
   where lookup by wording works best.
4. The asked keys do worse than the bare mean key (92%) where the two names differ only in
   case and accents: asking blurs the wording.
5. The model writes the article's title for 5% to 12% of the other names, and hands a title
   back when given one at least 90% of the time.
6. The embedder finds 15% to 30%.

If guess 2 holds, the next step is the same key in all five models with a rotation between
them. If no asked key passes 6%, a plain state does not carry a findable meaning in these
places, and what is left to try is a map fitted on pairs of names.

## D31. Stage 9's look in the first model: asked what a name is, the model's state finds another name 14% of the time (2026-12-05)

Run at c8b7d57, after D30 was pushed. Qwen2.5-1.5B only; the 20,000 other titles of the
100,000 validation titles; other title and article title read by the same model, no
rotation. `docs/data/stage9/look1/result.json`. First hit right (right within ten):

| | same but for case, accents | shares a word | looks alike | **another name** | all |
|---|---|---|---|---|---|
| letters alone, no model | 0.998 | 0.763 | 0.734 | 0.020 (0.068) | 0.647 |
| an embedder built for the job | 0.985 | 0.870 | 0.635 | 0.086 (0.174) | 0.719 |
| what the model writes when asked, looked up by letters | 0.804 | 0.627 | 0.611 | 0.077 (0.129) | 0.542 |
| bare name, last token, best layer (10) | 0.823 | 0.369 | 0.351 | 0.043 (0.100) | 0.369 |
| bare name, mean over the name, best layer (6) | 0.971 | 0.703 | 0.690 | 0.060 (0.146) | 0.613 |
| `is`, layer 26 | 0.571 | 0.262 | 0.186 | 0.037 (0.095) | 0.258 |
| `word`, layer 26 | 0.908 | 0.594 | 0.501 | 0.120 (0.209) | 0.540 |
| `aka`, layer 24 | 0.856 | 0.573 | 0.446 | 0.130 (0.227) | 0.519 |
| `article`, layer 24 | 0.886 | 0.617 | 0.430 | **0.140 (0.251)** | 0.552 |

Each row's layer is the one best for another name, chosen on these same names (fourteen
layers tried; the curve is smooth near its top, so the choice flatters by little). The
control, each other title scored against a random article, never passes 0.0005. The group
has 3,988 names, so one point is about two standard errors.

Another name, first hit, by layer of the 28:

| layer | 2 | 6 | 10 | 14 | 18 | 20 | 22 | 24 | 26 | 28 |
|---|---|---|---|---|---|---|---|---|---|---|
| bare, mean over the name | 0.034 | 0.060 | 0.053 | 0.043 | 0.037 | 0.039 | 0.037 | 0.036 | 0.035 | 0.017 |
| `aka` | 0.006 | 0.007 | 0.019 | 0.022 | 0.026 | 0.027 | 0.078 | 0.130 | 0.124 | 0.105 |
| `word` | 0.005 | 0.006 | 0.011 | 0.014 | 0.016 | 0.013 | 0.059 | 0.114 | 0.120 | 0.095 |
| `article` | 0.004 | 0.004 | 0.008 | 0.015 | 0.021 | 0.022 | 0.092 | 0.140 | 0.138 | 0.127 |

What it shows:

- **Asked what a name is, the model's state finds another name for the same thing 12% to
  14% of the time**, among 100,000. That is twice the best bare key (6.0%), seven times
  letters alone, and above an embedder built for the job (8.6%).
- **It appears all at once, late.** Up to layer 20 the asked states do worse than the bare
  name. Between layers 20 and 24 the figure goes from 2% to 14%. Lookup by wording was best
  near layer 6 to 14; this is a different place in the network.
- **Three different askings do nearly the same** (`article`, `aka`, `word`), and `is`, which
  asks for nothing in particular, does nothing. They do not find the same names: `article`
  and `aka` both find 9.5%, either 17.5%; any of the three, 19.8%.
- **The state does better than the model's own words.** Left to write, the model gives the
  article's title for 2.4% of these names, and its words looked up by letters find 7.7%. The
  state finds 14%. So the state holds what the model half knows and cannot say exactly.
- **It finds different names from the embedder**: both find 4.9%, either 17.7%. Of the 560
  names the `article` key finds, 293 are found by none of letters, the embedder or the bare
  key. A random few of those: "The miracle on the hudson" for US Airways Flight 1549,
  "Garbage dumps" for Landfill, "Nazi SS" for Schutzstaffel, "Tzahal" for Israel Defense
  Forces, "Uhuru Peak" for Mount Kilimanjaro, "@007" for James Bond, "马三立" for Ma Sanli,
  "MATIC" for Polygon (blockchain), "URL code" for Percent-encoding.
- **Its misses are of the right kind.** For "Empress Wenxian" it gives another empress; for
  "Mole skink", another skink; for a language code, another language code. The model knows
  what sort of thing is meant more often than which one.
- The asked keys keep much of the wording too: where the two names share a word they find
  57% to 62%, against 37% for the bare last token and 70% for the bare mean.

My guesses (D30):

| guess | came out | |
|---|---|---|
| 1 bare name at any depth under 6% | 5.99% at best (mean over the name, layer 6); 6.8% on the scaled measure | holds by a hair |
| 2 best asked key 8% to 15%, twice the bare key, `article` the best | 14.0%, 2.3 times, `article` | holds |
| 3 its best depth in the upper half | layer 24 of 28 | holds |
| 4 asked keys worse than the bare mean where only case and accents differ | 0.86 to 0.91 against 0.97 | holds |
| 5 the model writes the title for 5% to 12%; hands a title back 90% | 2.4%; 63% | fails twice |
| 6 the embedder finds 15% to 30% | 8.6% | fails |

Guess 1 had a lesson in it: the bare mean key is better for another name at layer 6 (6.0%)
than at the layer stages 7 and 8 used (14: 4.3%). Guesses 5 and 6 both failed the same way:
I thought these names easier than they are. Handed an article's own title the model often
answers with a wider article ("Pascal's barrel": "Pascal's law"), which is fair for the
question put. And the tool built for the job finds one name in twelve. Against that mark
14% is high, not low.

The scaled measure (every direction divided by its spread) changes nothing that matters:
`article` 0.136 at layer 24 against 0.140.

What this does not show yet. It is one model, and one look on names that chose the layer.
It is inside one model: nothing has been carried between models. And 14% is one name in
seven: a search by meaning that misses six times in seven is a finding about what the state
holds, not a tool.

Next, as D30 laid down: the same scan in the other four models (without `is`), then one
shared space for the asked key and lookup across models.

## D32. Stage 9's look in all five models, and across them: it repeats, and it crosses models (2026-12-05)

The scan of D30 in the other four models, then each model's best layer, one shared space
for each key, and the validation names looked up across models. All of it on the 100,000
validation titles and their 20,000 other titles; nothing registered was read.

**Departures from D31's plan**, all made to spare a hot machine that other work shares (the
scan ran at a third of its speed for hours, waiting on the chip):

- `word` was not run in the other four models. It was the weakest of the three asked keys
  that worked in the first, and one look at it is all there is.
- The second way of comparing (every direction scaled) was not repeated; it changed nothing
  in the first model.
- The long `article` prompt has a new reader. Its first 60 tokens are the same for every
  name; they are run once and each name runs only its own tokens after them. Checked against
  the old reader on 900 names at every layer: the same states to rounding (cosine 0.999 or
  better; 0.996 or better once the mean is taken off). It is about three times quicker.

**A fact found on the way, about stages 6 to 8.** Their reader left out the blocks above the
wanted layer. The library then applies the model's final normalisation to the state it
hands back, so those keys are the layer's state after that normalisation, not the layer's
own state (the two have a cosine of 0.54). Index, queries and fitting names were all read
the same way, so nothing was compared across the two and no figure changes; but "the state
at layer 14" in those stages means that. Stage 9's reader takes the normalisation off.

**Inside each model** (`look1`, `look2`): another name, first hit among 100,000 (within ten).
Each key at its best layer for these names.

| model | bare name, best | `aka` | `article` | `article`'s layer |
|---|---|---|---|---|
| Qwen2.5-1.5B | 0.060 | 0.130 | 0.140 (0.251) | 24 of 28 |
| Llama-3.2-3B | 0.066 | 0.194 | 0.225 (0.345) | 28 of 28 |
| Granite-3.1-2B | 0.050 | 0.145 | 0.185 (0.303) | 38 of 40 |
| SmolLM2-1.7B | 0.031 | 0.113 | 0.156 (0.272) | 22 of 24 |
| Falcon3-3B | 0.033 | 0.088 | 0.119 (0.216) | 22 of 22 |

The embedder finds 0.086 and letters alone 0.020. So in every one of the five the asked
state finds another name two to five times as often as the best bare key, `article` beats
`aka`, and `article` beats the embedder built for the job. In every model the asked keys do
nothing in the lower half of the network and are best at the last layer or within two of
it. Granite climbs in two steps (at layers 20 and 34), the others in one.

**Across models** (`across1`, at 7b7cabb). Each model's best layer kept
(`platos_key/inputs/meaning_layers.json`); the 30,000 fit titles read through each prompt at
that layer; one shared space of 512 for each key, fitted on those titles alone, as in stages
6 to 8. No pair of names goes into any fit. First hit right; medians over the five models
or the twenty ordered pairs.

| | same but for case, accents | shares a word | looks alike | **another name** (within ten) |
|---|---|---|---|---|
| letters alone | 0.998 | 0.763 | 0.734 | 0.020 (0.068) |
| embedder | 0.985 | 0.870 | 0.635 | 0.086 (0.174) |
| bare name, within one model | 0.928 | 0.556 | 0.576 | 0.044 (0.104) |
| bare name, across models | 0.633 | 0.313 | 0.443 | 0.028 (0.071) |
| `aka`, within one model | 0.845 | 0.560 | 0.434 | 0.128 (0.223) |
| `aka`, across models | 0.576 | 0.394 | 0.286 | 0.098 (0.197) |
| `article`, within one model | 0.885 | 0.639 | 0.488 | **0.154 (0.264)** |
| `article`, across models | 0.654 | 0.471 | 0.353 | **0.133 (0.243)** |
| `article`, index pooled over the other four | 0.814 | 0.581 | 0.444 | 0.160 (0.280) |
| `article`, all five joined on both sides | 0.941 | 0.689 | 0.585 | **0.192 (0.315)** |
| `article` and `aka` joined, within one model | 0.896 | 0.633 | 0.483 | 0.145 (0.253) |

Controls 0.0001. The twenty pairs for `article` run from 0.102 to 0.175.

- **The asked state crosses models.** Another model's state finds another name 13.3% of the
  time, against 15.4% inside one model. That is above the embedder (8.6%) and nearly five
  times the bare key across models (2.8%).
- **Meaning crosses better than wording.** Going across models keeps 86% of the asked key's
  finds of another name, and 74% of its finds of the same name in other dress. For the bare
  key it keeps 64% and 68%.
- **Correction, 29 December.** Joining five models beat the median single model.
  At the same 512 dimensions, Llama alone reached 20.9% first and 33.1% within ten,
  ahead of the five-model average at 19.2% and 31.5%. [Validation check](stage9-restart.md)
- **Joining the two askings gains nothing** over `article` alone (0.145 against 0.154).
- The shared space of 512 costs the asked key almost nothing: inside each model 0.140, 0.209,
  0.175, 0.154, 0.117 through it, against 0.140, 0.225, 0.185, 0.156, 0.119 at full width.

Another name, first hit, as the index grows (medians):

| names in the index | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 |
|---|---|---|---|---|---|
| letters alone | 0.133 | 0.095 | 0.053 | 0.034 | 0.020 |
| embedder | 0.259 | 0.206 | 0.154 | 0.120 | 0.086 |
| bare name, within one model | 0.202 | 0.146 | 0.099 | 0.067 | 0.044 |
| `article`, within one model | 0.379 | 0.310 | 0.245 | 0.199 | 0.154 |
| `article`, across models | 0.362 | 0.287 | 0.228 | 0.176 | 0.133 |

Each threefold growth of the index takes about a fifth off the asked key and a third off
the bare key and letters. The asked key falls more slowly than anything else here.

What this does not show. The layers were chosen on these same names, and the names are the
ones stage 8 looked at. The reading of D33 uses neither.

## D33. Stage 9's reading: the design and the predictions (2026-12-05)

The owner's word (2026-12-05): a registered reading with fresh other titles next.

**Fresh other titles.** Stage 8 drew 20,000 of the 1,228,009 other titles that lead to the
million test articles, and read them. `stage9 fresh` draws another 20,000 from the 1,208,009
it did not use: the same rules, seed 9 (`docs/data/stage9/fresh.json`). 3,930 of them name
their article in different letters. Nothing has been looked up with them.

**What is read.** The million test titles as the index, the fresh other titles as queries,
in each of the five models:

- the `article` key at the layers of D32, through D32's shared space;
- the bare name's mean key at the layers of D32, through its shared space, as the baseline;
- for scale: letters alone, the embedder, and what the first model writes when asked.

`aka` is not read among the million. In the look it was below `article` in all five models
and added nothing when joined to it, and a million names in five models is hours of a
machine that other work shares. The layers, the shared spaces and the prompts are fixed in
the repository before the reading; the test titles and the fresh other titles shaped none
of them.

**The bars.** The look had 100,000 names in the index and the reading has a million. Each
figure is carried to a million with the fall its own curve shows over the last threefold
step (D32's last table), and the bar is set wide around a point somewhat below that,
because in stage 8 the figures at a million came out a fifth to two fifths under such a
carry. Predictions and bars: `docs/predictions/stage9.md`, `stage9.json`.

One reading, `read1`. Its result is committed before it is read.

## D34. Stage 9 results among a million titles (2026-12-30)

We kept the [predictions](predictions/stage9.md) fixed at `9e1b932`. After the
[index restart](stage9-restart.md), we recorded the [reading](data/stage9/read1/result.json)
in `b5c7339` and the [verdicts](data/stage9/read1/judged.json) in `e69e431`.
All 23 thresholds held across ten predictions.

For the 3,930 redirects with different lettering and no shared word, asking for
the article raised the median first-hit rate across models from 0.75% to 6.07%.
Within a model the median rose from 1.63% to 7.07%. Joining all five reached 9.54%.
As in the corrected validation comparison, the strongest individual model placed
more articles first (10.61%). P5 compared the average with the median single model.
The exploratory choice between models stayed outside this reading.

See the [full comparison](data/stage9/read1/summary.md). The gain applies to this
prompt and task. The experiment leaves open how it would carry over to ordinary text.
