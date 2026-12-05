# Stage 7: predictions

Written 2026-12-05 after the look among 100,000 validation titles (D25), committed before
any lookup among the million test titles or the OpenAlex names is made with the new keys.
The reading is `python -m experiments.stage7 read read1`, judged by
`python -m experiments.stage7 judge read1` against `stage7.json`.

## What is read

Three keys, named in `platos_key/inputs/richer_key.json`: the last token's state (stage 6's
key), the mean over the name's tokens, and the two together; all at each model's bare-name
layer, each in its own shared space fitted on 30,000 titles. 10,000 of the million test
titles as queries, 5,000 of each OpenAlex list; medians of the twenty pairs of models. The
index was computed in the same pass as the look's (D24); nothing has been looked up in it.

## How the million is predicted

For the mean key the look fell by 0.77, 0.68, 0.50 and 0.56 on the log-odds scale for each
threefold more names, to 0.938 among 100,000. Two more steps of about 0.53 give 0.90 at
300,000 and 0.84 at a million.

## Predictions

- **P1. Stage 6's key gives stage 6's figure**: 0.395 to 0.42 at the first hit among a
  million (stage 6: 0.407).
- **P2. The mean key at a million**: first hit right 0.77 to 0.89; right within ten 0.90 to
  0.975; the worst pair of models at least 0.66; control at most 0.001.
- **P3. It beats the last token's state** by at least 0.35 at a million.
- **P4. Pooled over four models**, the mean key at a million: 0.84 to 0.96.
- **P5. Adding the last token back does not help**: last + mean is 0.75 to 0.89, and the
  mean alone is no more than 0.02 below it.
- **P6. Fewer near-twins**: of the mean key's misses, at most 0.40 share the query's last
  word (stage 6's key at a million: 0.56).
- **P7. Names of another kind** (nothing looked at under the new key). Among 100,000
  OpenAlex organisations the mean key is right at the first hit 0.75 to 0.97 of the time,
  among 100,000 journals 0.80 to 0.98; each at least 0.25 above stage 6's key (0.451, 0.540).

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
