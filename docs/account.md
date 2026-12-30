# The account

What was asked, what was done and what was found, in one place. Updated 30 December 2026
through Stage 9. The detail behind the figures is in `decisions.md` (D1 to D34), the
predictions in `predictions/`, and the numbers themselves in `data/`.

## What this is

In November 2026 a post from Stanford's Hazy Research lab, "Plato's Key", reported that one
language model can use another's internal state. Ask a model "The capital of Germany is" and
it answers "Berlin". Take a second model's internal state at the word "France", turn it into
the first model's terms with a rotation and one scale, put it where the first model's state
for "Germany" was, and the first model answers "Paris".

The owner asked to try the idea on small models that run on one desktop machine, with the
method of an earlier search of his (scan everywhere, set the false-alarm level with scrambled
controls, plant known patterns, write predictions down before reading the data that tests
them), and with two thoughts of his own: could it become a search engine for the inside of
models, and could models be averaged into a better one.

## The words used

- A **key** is a model's internal state at the last word of a subject ("France"), at one
  layer. The post's picture is that a model builds a key for the subject and later layers use
  it to fetch the answer.
- A **swap** replaces that one state in a running model and lets the rest carry on. It
  counts when the model then gives the answer for the key's subject and not the prompt's.
  The **self-swap** uses the model's own key for the other subject; it is the yardstick.
- A **rotation** is fitted between two models from a few thousand facts both have read. A
  **shared space** gives every model one rotation into a common space, in place of one for
  every pair.
- A **lookup** runs no model. A key from one model is turned into another's terms, and that
  model's own keys are ranked by nearness. It is right when the nearest is about the same
  subject.

Five base models from five makers, 1.5 to 3 billion parameters: Qwen2.5-1.5B, Llama-3.2-3B,
Granite-3.1-2B, SmolLM2-1.7B, Falcon3-3B. Two public sets of simple facts: 9,646 from
Hernandez et al. (2023) and, later, 12,737 from PopQA whose subjects the first set does not
have.

## What was found

Figures are from facts kept back for testing and read once, unless marked as a look.

### 1. The post's result holds on small models (stage 0)

Over the twenty ordered pairs of models a swap works 29% to 52% of the time (median 45%; the
post, on larger models: 41%). Scrambled controls give 3%. Two rotations in a chain do 96% as
well as one direct.

### 2. Being alike does not tell you a swap will work (stage 1, a look)

Six standard measures of how alike two models' states are all point at the last layers of
both networks, where a swap does nothing. Chosen by those measures, swaps work 0% to 5% of
the time; chosen by trying, 43%, a quarter of the way up the recipient. Even how well the
rotation itself lands on unseen keys says nothing about whether the swap works.

### 3. One shared space serves every model (stage 2)

A rotation for each model's layer into one common space does what a rotation for every pair
does, and a shade better: swaps 43.9% against 42.7%, lookup 88.4% against 86.1%. A model
added afterwards, with one fit of its own, does as well as one that was there from the
start. 256 dimensions are nearly enough. Fitting on every fact a model has read works better
than fitting only on the facts it gets right.

### 4. Lookup is the strong part (stages 1, 2 and 3b)

- Through the shared space a key finds its subject at the first hit 88% of the time among
  1,916 candidates, against 0.3% scrambled.
- On facts from another source, about subjects of kinds the space never saw (films, books,
  songs, towns), with the space left as it was: 91% at the first hit among 6,315, and 98%
  within ten.
- An index pooled over four models is better than any one's: 98% at the first hit.
- It does not need the model to know the fact (these models recall 7% to 17% of the fresh
  facts) nor the subject to be well known.
- It survives the question being asked in other words (a look: 69% against 76%).
- It works best half way up the networks, which is not where swaps work.

### 5. What a swap carries is the broad property (stages 0, 1, 3b, 5a and 4)

How much of the self-swap a rotated key keeps depends on the kind of fact. Where the answer
is one of a few (a person's language, a landmark's continent) it keeps nearly all. Where it
names one thing among many (a film's director, a company's chief executive) it keeps a half
to a fifth. On the first set of facts, which is mostly the first kind, the rotated key keeps
93% of the self-swap; on the fresh set, mostly the second kind, 61%. The post reports 73% on
what are probably the fresh set's facts, with larger models.

### 6. Tuning a model for chat moves its keys and leaves them usable (stage 3a)

Each base model beside the chat model made from it, same words into both, no rotation.
Tuning moves the keys by very different amounts (hardly at all for Qwen, a good deal for
Llama, Granite and Falcon), yet a key of one finds its counterpart in the other 99.7% of the
time and the tuned model reads its base's keys as well as its own. The base model's rotation
into the shared space serves the tuned model unchanged, and a key taken inside the chat
format is the same key.

Two things a developer could use. In one family, Falcon, the tuned model's keys work worse
than its base's in either model: tuning harmed them, and the method says where. And of the
facts a tuned model lost, its base's key brings back 23.5% (5.4% by a control): for about
one lost fact in five the loss is in how the key is formed, for the rest it is further up.

### 7. Averaging models does not make a better one (stages 2 and 5a)

The owner's second thought. In every model's own prompt, its key was replaced by the mean of
the other four models' keys. It is right as often as before, not more: 40.1% against 40.6%
over 9,580 cases. The mean key brings back 9% of the facts a model got wrong (3% by a
control) and loses 15% of the ones it got right. What comes back is what the other models
agree on (43% where all four know the fact, 2% where none does) and what the model nearly
had. The weakest model gains four points and the strongest loses six. For scale, simply
asking the best of the five is right 52% of the time.

### 8. A key can carry a fact, and usually only points at one (stage 4)

The question under every swap: does the key hold the fact, or only say which subject is
meant, leaving the recipient to look the fact up in its own memory? One model was taught 300
invented countries, each with a capital and a language, in three copies: one able to learn
only below the layer where a key is written, one only above the layer a key is read from,
one everywhere. Then its key went into a model that was never taught them.

| the key of the copy taught ... | made-up capital given | made-up language given |
|---|---|---|
| only below the key (the fact must be in the key) | 16% | 61% |
| only above it (the fact cannot be in the key) | 0% | 4% (chance) |
| everywhere, as in ordinary training | 1% | 28.5% |
| any copy, but another country's key | 0% | 3% |

So a key can carry a fact: a model that never heard of these countries gives the made-up
language three times in five. It crosses makers too: untaught Llama, handed taught Qwen's
key through the shared space, gives the made-up language 55% of the time. But left free,
training puts a broad property partly in the key and a particular thing almost wholly above
it. For most particular facts the key only points, and the recipient's own memory answers.

### 9. Among a million names lookup still works; the key to keep is the mean over the name (stages 6 and 7)

Added after the first writing of this account. Each model read a million Wikipedia article
titles, bare, with nothing around them, and a fresh shared space was fitted on 30,000 other
titles. A key finds its own name at the first hit 91% of the time among 1,000, 60% among
100,000 and 41% among a million (64% within ten; 61% at the first hit with an index pooled
over four models). The fall is regular: the figure for a million was predicted from the
curve up to 100,000. The wrong answers are mostly near-twins that end in the same word (one
election for another, one species for another of its genus), because the key is the state
at the name's last token. Organisation names from OpenAlex, which end in a handful of words,
are found less often (45% among 100,000) than titles (60%) or journal names (54%).

A better key mends most of that (stage 7). Keep the mean of the states of all the name's
tokens in place of the last token's, and among a million names the right one is the first
hit 85% of the time, within ten 95%, and with an index pooled over four models 96%.
Organisations: 92% among 100,000.

### 10. A bare name mainly captures the wording (stage 8)

Wikipedia has 10.7 million other titles that lead to an article ("NYC" to "New York City").
Twenty thousand of them were looked up among the million article titles. Where the other
title is the same but for case and accents, the key finds the article 70% of the time
across models; where it shares a word, 28%; where it is another name in different letters,
1%, inside one model as much as across models. Counting three-letter runs, with no model at
all, beats every model's key wherever the letters are alike.

So what stages 6 and 7 measured is agreement between models about a piece of text. A key
taken from a bare name at a middle layer records the name's wording, and an index of such
keys is sensitive to spelling. Could asking what a name refers to help?

### 11. Asking for an article title helps across models (stage 9)

We took 20,000 fresh Wikipedia redirects. Of those, 3,930 had different lettering
and no word in common with the article title. We searched a million titles for each
of them. In one search we used the average state over the bare name. In the other
we took the state at the end of a prompt asking for the Wikipedia article.

The correct article came first **6.07%** of the time across models with the prompt,
up from **0.75%** with the bare name. These are medians over 20 ordered model pairs.
Within a single model, the median over five models rose from 1.63% to 7.07%.
The text embedder scored 4.02%. Even with the prompt, most searches failed.

Averaging the five models on both sides reached 9.54%. That beat the median
single model, the registered comparison, and fell short of Llama alone at 10.61%.
This tests retrieval of a particular Wikipedia title. It leaves open how much of the
gain comes from general knowledge of meaning or familiarity with Wikipedia.

[Results and individual models](data/stage9/read1/summary.md) · [Predictions](predictions/stage9.md) · [Correction to the earlier comparison](stage9-restart.md)

## The predictions

Ten stages ended with predictions written and pushed before their test facts were read,
and one reading each. Of 71 predictions covering 160 thresholds, 70 held. One failed
(stage 6: organisation names found within ten 64.96% of the time against a floor of 65%); it
was the only prediction made without any look beforehand.

That is less striking than it sounds. Each stage first looked at separate validation facts
with the same code, and the bars were set from what it saw. "Held" means the picture from
the look repeated on facts that had shaped nothing. It does not mean bold guesses came true.
One bar only just held (stage 4, the made-up capitals: 16.0% against a floor of 15%).

Stage 1 was a look throughout and predicted nothing; its findings were tested only where a
later stage picked them up (the kind of fact, lookup).

## What this does not show

- Everything is one state, at the last word of a named subject, for simple facts. Nothing
  here says it holds for reasoning, or for what is spread over a sentence.
- The models are small and none is larger than 3 billion parameters.
- Lookup among a million used Wikipedia titles, either alone or in one fixed article
  prompt. We have yet to test that scale in ordinary prose.
- One model was taught made-up facts, by one recipe, which also cost it a third to a half of
  the real facts it knew.
- The facts are two public sets. "Recalled" means the next token is the first token of the
  answer, a rule that sometimes credits a lucky start.
- Why Falcon's tuning harmed its keys, and why SmolLM2's keys cannot be taken from its middle
  layers, is not known.

## What it might be good for

- **Looking things up inside models.** One compact shared index that any model can be added
  to, in which a state from one model can find a title in another. Wording and the
  prompt both matter (parts 10 and 11). A hit alone cannot establish that the state
  can be used (part 2), so a hit that matters needs the swap as a second check.
- **Finding where a model fails.** A fact that comes back with another model's key was lost
  in forming the key. One that does not was lost further up, or was never there. The same
  test compares a model before and after tuning.
- **A caution.** Measures of how alike two models are should not be used to judge whether
  one can stand in for the other.

It is not a cheap way to a more accurate model.

## What went wrong on the way

- Runs died ten times of memory faults before the cause was found: the GPU library's
  eigendecomposition overwrites memory at one particular size (2,473). My first guess at the
  cause was wrong. Large decompositions now run on the processor (D2 to D4).
- A careless ignore rule kept the result files out of git until after the first reading; the
  predictions themselves were committed before it (D5).
- My first scoring of lookup asked for the exact fact, which marks a search down for two
  facts that share one key; it now asks for the subject (D6).
- A control in stage 3a first allowed a fact with the same answer, which brings an answer
  back by coincidence. A trial run caught it before the look (D10).
- A run of stage 1 looped for 100 minutes on a fault of mine in its last step.
- The machine is shared and runs hot: work is paced to hold the chip at 88 C, and some
  readings took hours that should have taken minutes.

## Where things are

- `platos_key/`: the facts, the model runner, the rotation, the shared space, the measures.
- `experiments/stageN.py`: one script a stage. `tests/` runs without a GPU.
- `docs/decisions.md`: every stage's design, look, predictions and reading, as they happened.
- `docs/predictions/`: the predictions and their bars. `docs/data/`: every result.
- The models, their saved states and the taught copies are not in the repository.
