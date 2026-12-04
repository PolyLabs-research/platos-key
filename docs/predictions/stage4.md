# Stage 4: predictions

Written 2026-12-04 after the look on the 100 validation countries (D18), committed before
the 200 test countries are read. The reading is `python -m experiments.stage4 read read1`,
judged by `python -m experiments.stage4 judge read1` against `stage4.json`.

## What is read

The three taught copies and the keys saved from them, unchanged; the 200 invented countries
kept back (every copy was taught them, none of their swaps has been run). "Says" means the
model's next token is the first token of the made-up answer. Within the family the key goes
into untaught Qwen2.5-1.5B with no map at the write layer (6); across families it is read at
layer 12 and goes through stage 2's shared space into each of the other four models at its
write layer, and the four are pooled.

## Predictions

- **P1. Where nothing was planted, nothing is read.** The key of the copy taught only above
  the read layer, in untaught Qwen: at most 0.03 for capitals and 0.12 for languages (chance
  is 0.06); across families at most 0.05 for each. That copy with the untaught key in place
  of its own: at least 0.98, for each relation.
- **P2. Where the fact was planted in the key, it is read.** The key of the copy taught only
  below the write layer, in untaught Qwen: languages 0.50 to 0.82, capitals 0.15 to 0.40;
  another country's key gives at most 0.10 and 0.03.
- **P3. Languages more than capitals**: by at least 0.20, for that copy within the family.
- **P4. Ordinary learning puts the broad property partly in the key and the particular one
  elsewhere.** The key of the copy taught everywhere, in untaught Qwen: languages 0.20 to
  0.50, capitals at most 0.08. That copy with the untaught key: capitals at least 0.93,
  languages 0.75 to 0.96.
- **P5. Half of a planted fact is not in the last token's key.** The copy taught only below
  the write layer, with the untaught key: 0.30 to 0.62 for each relation.
- **P6. The fact crosses families, for languages.** Pooled over the four other families:
  the low copy's key 0.18 to 0.42, the copy taught everywhere 0.12 to 0.34, the untaught key
  at most 0.05. For capitals the low copy's key gives at most 0.10.

A prediction fails if any of its numbers is outside its bar. Nothing is rerun.
