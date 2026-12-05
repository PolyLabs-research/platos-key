# platos-key

Moving one language model's internal state into another with a rotation, on small models
that run on this machine.

The idea comes from "Plato's Key" (Cheng, Liu, Yau, Ré; Stanford Hazy Research blog,
2026-11-25, https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). A model asked
"The capital of Germany is" answers "Berlin". Take a second model's internal state at the
word "France", rotate and scale it into the first model's space, put it where the first
model's state for "Germany" was, and the first model answers "Paris".

This repository checks that result on five small models and then asks what the post does
not. **`docs/account.md` is the plain account of what was found.** In brief:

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
- That lookup is by wording, not by meaning: another name for the same article is found 1% of
  the time, and plain letter-matching does better wherever the letters are alike.
- What a swap carries is a subject's broad properties; a particular fact mostly stays in the
  recipient's own memory. A state can carry a made-up fact into a model that was never
  taught it, and ordinary training puts only some kinds of fact there.
- Averaging models' states does not make a model right more often.
- The method can say where a model stores or loses a fact, and where tuning did harm.

Every stage's predictions were written down and pushed before its test facts were read
(`docs/predictions/`); the plan is in `docs/plan.md` and each stage, as it happened, in
`docs/decisions.md`.

## How it is run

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
