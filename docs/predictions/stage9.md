# Stage 9: predictions

Written 2026-12-05 after the looks (D31, D32), committed before the reading:
`python -m experiments.stage9 read read1`, judged by `python -m experiments.stage9 judge
read1` against `stage9.json`.

## What is read

20,000 fresh other titles (redirects) of the million test articles, none of them read by
stage 8, looked up among the million article titles. Two keys from each of five models,
each through its shared space: the `article` key (the name put in a prompt that asks which
Wikipedia article it is; the state at the prompt's last token, at each model's layer from
the look) and the bare name's mean key. Beside them letters alone, an embedder built to
match texts by meaning, and what the first model writes when asked. First hit right;
medians over the five models (within one model) or the twenty ordered pairs (across).
"Another name" is the group with no word in common and different letters.

The look had 100,000 names in the index, so every figure should read lower here.

## Predictions

- **P1. Asked what a name is, the model's state finds another name for it among a
  million.** The `article` key, another name: first hit 0.050 to 0.120 within one model and
  0.038 to 0.100 across models; right within ten, within one model, 0.09 to 0.23.
- **P2. Several times what the bare name does.** The `article` key over the bare key,
  another name, first hit: at least 3 times within one model and at least 3.5 times across
  models. The bare key within one model: at most 0.035.
- **P3. More than a model built for the job.** The `article` key minus the embedder,
  another name: at least +0.015 within one model and at least +0.005 across models. The
  embedder itself: 0.020 to 0.065.
- **P4. Meaning crosses models better than wording.** Going from within one model to across
  models keeps 0.70 to 1.00 of the `article` key's first hits on another name, and that
  share is at least 0.05 above the share kept on the same name in other dress.
- **P5. Five models joined find more than one.** The `article` key with all five models'
  readings joined on both sides, another name: 0.065 to 0.150, and at least 0.010 above the
  figure within one model.
- **P6. The asked key gives up a little wording and gains where a word is shared.** The
  `article` key minus the bare key, within one model: between -0.15 and -0.005 where the
  names are the same but for case and accents; at least +0.03 where they share a word.
- **P7. Letters alone find almost none**: another name, at most 0.012.
- **P8. The state holds more than the model can say.** The first model writes the article's
  exact title for 0.008 to 0.05 of the other names; its state's first-hit rate is at least
  0.008 above that of its written answer looked up by letters.
- **P9. It holds in every model and every pair.** Another name, `article` key: the lowest
  of the five models at least 0.035 within itself; in every model at least 0.020 above its
  own bare key; the lowest of the twenty pairs at least 0.028.
- **P10. The controls**: at most 0.0005 for each key.

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
