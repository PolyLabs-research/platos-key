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
