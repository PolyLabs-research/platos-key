# platos-key

Moving one language model's internal state into another with a rotation, on small models
that run on this machine.

The idea comes from "Plato's Key" (Cheng, Liu, Yau, Ré; Stanford Hazy Research blog,
2026-11-25, https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). A model asked
"The capital of Germany is" answers "Berlin". Take a second model's internal state at the
word "France", rotate and scale it into the first model's space, put it where the first
model's state for "Germany" was, and the first model answers "Paris".

This repository first checks that result on small models (stage 0), then asks what the post
does not: where two networks are alike and whether being alike is enough for a transplant
to work (stage 1); whether one shared space can serve all the models, as an index to look
things up in (stage 2); what tuning a model for chat does to its states (stage 3a); whether
it all holds on a fresh set of facts (3b); whether a transplanted state carries a fact or
only points at a subject (stage 4); and whether several models can be used to improve one
(stage 5). The plan is in `docs/plan.md`; what was decided and found, stage by stage, in
`docs/decisions.md`. Every stage's predictions were written down before its test facts were
read (`docs/predictions/`).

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
- `.venv` holds only pytest. PyTorch and transformers are borrowed from ComfyUI's
  environment through a `.pth` file (`~/comfy-env`, torch 2.13 for ROCm), because the root
  disk has no room for a second copy. Every result records the versions it ran with.
- Models run on the GPU in half precision (bfloat16): full precision is ten times slower
  here. Fits are made in double precision.
- Fetch a model before using it (experiments never download):
  `HF_HUB_CACHE=data/hf/hub hf download NAME --include "*.safetensors" --include "*.json" --include "tokenizer*"`

```
.venv/bin/python -m pytest
.venv/bin/python -m experiments.stage0 templates | extract | scan | scan-report | read NAME
.venv/bin/python -m experiments.stage0_read judge NAME
```

## Licence

Copyright 2026 PolyLabs Research.

- **Code** is under the [Apache License 2.0](LICENSE): `platos_key/`, `experiments/`, `scripts/` and `tests/`.
- **Everything else** is under [Creative Commons Attribution 4.0](LICENSE-CC-BY-4.0): the plan, the decisions log,
  the predictions and every result and record in `docs/`. Credit "PolyLabs Research, platos-key" with a link to this
  repository.
- **The facts** in `platos_key/inputs/lre/` are Hernandez et al.'s, under the MIT licence that sits beside them.
- **The models** are not in the repository; their makers' own terms apply to them.
