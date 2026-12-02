# platos-key

Moving one language model's internal state into another with a rotation, on small models
that run on this machine.

The idea comes from "Plato's Key" (Cheng, Liu, Yau, Ré; Stanford Hazy Research blog,
2026-11-25, https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). A model asked
"The capital of Germany is" answers "Berlin". Take a second model's internal state at the
word "France", rotate and scale it into the first model's space, put it where the first
model's state for "Germany" was, and the first model answers "Paris".

This repository first checks that result on small models (stage 0), then asks what the post
does not: where two networks are alike and where being alike is enough for a transplant to
work (stage 1), whether a transplanted state carries a fact or only points at a subject
(stage 2), and whether several models can be combined into, or used to improve, one central
model (stage 3). The plan is in `docs/plan.md`; what was decided and found, in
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

- `data` is a link to `/media/michael/disk2/platos-key-data` (models, saved keys, scans);
  nothing heavy lives in the repository.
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
