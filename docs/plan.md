# Plan

Agreed with the owner on 2026-12-02 (D1). Each stage ends with a short report and his go or stop.

## What is being asked

1. Does the post's result hold on small models (1.5 to 3 billion parameters) on this machine?
2. Where are two networks alike, and does being alike tell us a transplant will work?
3. Does a transplanted state carry the fact, or only point at the subject?
4. Can models be combined in one central space, and can a central model be improved from the others?

## The method, borrowed from the microwave-background search

| There | Here |
|---|---|
| Scan every place at many sizes | Fit a rotation for every layer of one model against every layer of another, at several subspace sizes, for each kind of fact |
| Empty skies set the false-alarm level | Scrambled controls: facts paired wrongly, a random rotation, the recipient's mean state alone |
| Planted patterns show what can be found | A made-up model that is a known rotation of a real one (the fit must recover it); made-up facts taught to one model |
| Several methods at the same point | Several measures of likeness set against the direct test: does the transplant give the right answer? |
| Predictions before the real sky is read | Predictions before the test facts are read; the test facts are read once |

## Stages

- **Stage 0. Reproduce.** Five small base models from five families. For every ordered
  pair: transfer accuracy at the layers validation chooses, against the self-swap (the
  recipient's own state for the other subject) and the scrambled controls; chains of two
  rotations against the direct one; rotations on the top principal components only.
- **Stage 1. The map.** For every pair of layers: likeness by several measures (how well a
  rotation fits held-out keys, CKA, mutual nearest neighbours) beside transfer accuracy. By
  subspace size and by kind of fact. Where do the measures agree with transfer and where not?
- **Stage 2. The shared space.** (Order changed on 2026-12-03, D7.) One space for all the
  models, a rotation into it for each, in place of a rotation for every pair. Lookup and
  swaps through it against pair by pair; a real model as the hub against a made-up middle;
  a model added to a space built without it; the average of several donors' keys against
  one donor's.
- **Stage 3a. Before and after tuning.** (Added 2026-12-03, D8.) Each base model beside its
  own chat-tuned version, on the same prompts: how far tuning moved the keys and where;
  whether the tuned model still reads the base model's keys with no map at all; for facts
  whose recall changed, whether the base model's key restores them; and whether the tuned
  model joins the shared space as its base did.
- **Stage 3b. Fresh facts.** A second, more varied set of facts from another source, and a
  registered test of lookup on it. Stage 0's facts are one public set with an odd mix.
- **Stage 4. Pointer or fact?** Teach one model made-up facts, transplant its states for the
  made-up subjects, and see whether the recipient gives the made-up answers. By layer.
- **Stage 5a. The crowd's key in a model's own prompt.** (Brought forward on 2026-12-03,
  D12; run before 3b.) For every fact, replace a model's key for the subject, in its own
  prompt, with the mean of the other models' keys from the shared space. Does that bring back
  facts it gets wrong? Does it keep the ones it gets right? Would it answer more facts
  correctly if it always used that key?
- **Stage 5b. A central model.** Writing the change into a model's weights. DROPPED on
  2026-12-04 (D20): stage 5a found that the mean of other models' keys does not make a model
  right more often, so there is nothing to write in.

All the stages above are done (the decisions log has each one's look, predictions and
reading), and `docs/account.md` is the plain account of them.

- **Stage 6. Lookup at a larger scale.** (Added 2026-12-04, D21.) An index of a million
  names in place of a few thousand, read from a copy of Wikipedia, with organisation and
  journal names from OpenAlex as names of another kind. How does the first-hit rate fall as
  the index grows?
  Done (D22, D23): 41% at the first hit among a million; near-twins are what defeat it.
- **Stage 7. A richer key.** (D24 to D26.) The mean over a name's tokens in place of the
  last token's state: 85% at the first hit among a million. Done.
- **Stage 8. Lookup by another name.** (D27 to D29.) Wikipedia's redirects as queries: where
  the letters differ, 1% found. The keys of stages 6 and 7 record wording. Done.
- **Stage 9. A key taken where the model must say what a name refers to.** (D30 to D33.) The
  name inside a short prompt that asks what it is, the state taken at the prompt's last
  token. The looks (D31, D32): it finds another name 12% to 22% of the time among 100,000
  inside a model and 13% across models, against 3% to 6% for the bare name and 9% for an
  embedder built for the job. A registered reading among the million with fresh other
  titles follows (D33).
- **After it:** states at any position in ordinary text; and OpenAlex's organisations as a
  third source of facts.

A question raised on the way (2026-12-02): could this become a search engine for the
internals of models? Stage 1's lookup is the first look at it; stages 2 and 3 are its next
two pieces (a shared index, and a test on facts that did not shape it).

## Rules kept

- Facts are split by subject; building uses training and validation facts only.
- A stage's predictions and bars are committed before its test facts are read.
- Results are committed as they come out, before they are read; departures are written down.
- One change at a time; data first.
