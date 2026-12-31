# Plato’s Key

**Can one language model use another model’s memory?** We tested five small language
models on one desktop. The experiment replaces the internal state for one subject
with a state taken from a different model.

![A donor model supplies its state for France. A rotation and rescaling put that state into another model at Germany. The answer changes from Berlin to Paris. The median swap success rate was 45%, against 3% for scrambled controls.](docs/figures/key-swap.svg)

A swap succeeds when the receiving model answers for the donor’s subject. The bars
show median success rates on [facts held back for testing](docs/data/stage0/read1/result.json).
We compared 20 ordered pairs of models and pooled three control rates per pair
for the scrambled baseline.

[Read the findings](docs/account.md) · [Check the predictions](docs/predictions/)

The experiment follows [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
by Cheng, Liu, Yau and Ré. We also asked whether a shared space could help us
find a subject inside another model and whether averaging models could improve
their answers.

## What we found

- The post's result holds on small models: a swap works 45% of the time (median of twenty
  pairs of models), against 3% for scrambled controls.
- Being alike does not tell you a swap will work: six standard measures of likeness all
  point at layers where a swap does nothing.
- One shared space serves every model, a model added later, a model tuned for chat, and
  facts it never saw.
- Looking a state up through that space is the strong part: the right subject at the first
  hit 91% of the time among 6,315 fresh candidates, 98% with an index pooled over four models.
  Among a million bare Wikipedia titles: 85% at the first hit and 95% within ten, when the
  state kept for a name is the mean over its words (41% with the last word's state alone).
- A bare name mainly captures wording. What happens if we ask which Wikipedia article
  the name refers to? On 3,930 redirects with different lettering and no shared word,
  the median first-hit rate across models rose from **0.75% to 6.07%** among a million
  titles. Most searches still missed. [Stage 9 results](docs/data/stage9/read1/summary.md)
  cover all ten registered predictions and the [account](docs/account.md) explains the comparison.
- What a swap carries is a subject's broad properties; a particular fact mostly stays in the
  recipient's own memory. A state can carry a made-up fact into a model that was never
  taught it, and ordinary training puts only some kinds of fact there.
- Averaging states helped retrieve titles compared with the median model. The strongest
  individual model did better. The earlier test of answering factual questions found
  no overall improvement from averaging.
- The method can say where a model stores or loses a fact, and where tuning did harm.

Every stage's predictions were written down and pushed before its test facts were read
(`docs/predictions/`); the plan is in `docs/plan.md` and each stage, as it happened, in
`docs/decisions.md`.

## How it is run

To reproduce the [Stage 9 report](docs/data/stage9/read1/summary.md) from the stored
measurements and verdicts, run `python3 -m experiments.stage9_report` from the repository
root. It uses the Python standard library. The [restart notes](docs/stage9-restart.md)
explain the original indexing run and a correction to the validation comparison.

- `platos_key/` holds the facts, the model runner (keys and swaps) and the maps.
  `experiments/stageN.py` runs a stage. `tests/` runs without a GPU.
- Facts are split by subject into training, validation and test. Building uses the first
  two. A stage's predictions are written in `docs/predictions/` and committed before its
  test facts are read, and the test facts are read once.
- The facts are the factual relations of Hernandez et al., "Linearity of Relation Decoding
  in Transformer Language Models" (github.com/evandez/relations at 1b9ec3cf, MIT licence),
  copied unchanged into `platos_key/inputs/lre/`.

## This machine

- `data` is a link to a folder on a data disk (models, saved keys, scans); nothing heavy
  lives in the repository.
- `.venv` holds pytest and two readers (libzim, pyarrow). PyTorch and transformers are borrowed from ComfyUI's
  environment through a `.pth` file (`~/comfy-env`, torch 2.13 for ROCm), because the root
  disk has no room for a second copy. Every result records the versions it ran with.
- Models run on the GPU in half precision (bfloat16): full precision is ten times slower
  here. Fits are made in double precision.
- Fetch a model before using it (experiments never download):
  `HF_HUB_CACHE=data/hf/hub hf download NAME --include "*.safetensors" --include "*.json" --include "tokenizer*"`

```
.venv/bin/python -m pytest
.venv/bin/python -m experiments.stage0 templates | extract | scan | scan-report | pilot | read NAME
.venv/bin/python -m experiments.stage0_read judge NAME
.venv/bin/python -m experiments.stage2 layers | hubs | look | read NAME | judge NAME      # likewise stage3a, stage3b, stage4, stage5a
```

## Licence

Copyright 2026 PolyLabs Research.

- **Code** is under the [Apache License 2.0](LICENSE): `platos_key/`, `experiments/`, `scripts/` and `tests/`.
- **Everything else** is under [Creative Commons Attribution 4.0](LICENSE-CC-BY-4.0): the plan, the decisions log,
  the predictions and every result and record in `docs/`. Credit "PolyLabs Research, platos-key" with a link to this
  repository.
- **The facts** in `platos_key/inputs/lre/` are Hernandez et al.'s and those in `platos_key/inputs/popqa/` are
  Mallen et al.'s (PopQA), each under the MIT licence that sits beside it.
- **The models** are not in the repository; their makers' own terms apply to them.
