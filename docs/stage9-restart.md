# Stage 9 restart notes, 29 December 2026

The question in [D33](decisions.md#d33-stage-9s-reading-the-design-and-the-predictions-2026-12-05)
was still open when indexing resumed. Can the state at the end of a Wikipedia prompt retrieve a differently
worded title among a million candidates, including across models? The [ten predictions](predictions/stage9.md)
at commit `9e1b932` are unchanged. The registered run `read1` had no result when indexing resumed.

## A correction to D32

In the [validation data](data/stage9/across1/result.json), combining five models beat
the median single model (15.4%). D32's claim that this beat every single model was
too strong. The matching comparison is at the same 512 dimensions for all methods.

| Method | Correct first hit on 3,988 differently worded redirects | Within ten |
| --- | ---: | ---: |
| Llama alone | 833 (20.9%) | 33.1% |
| Mean of five models on each side | 764 (19.2%) | 31.5% |

I rechecked first hits on CPU using the saved validation vectors. For each model,
normalise each row of the `alias-article-last` and `val-article-last` arrays. For
the five-model comparison average those unit vectors and normalise again. On the
`other_name` rows of the validation aliases, count a hit when no title scores above
the redirect's target by cosine similarity. Use all 100,000 validation titles.

Both got 622 right. Llama alone got another 211, the mean another 142. Either answer
would have been right for 975 (24.4%). That is an upper bound for a system choosing
between those two first hits. The registered
P5 still compares the mean of five against the median single model.

## Can the gap between the top two titles guide a choice?

An exploratory check on the same validation queries. Each search returns its first hit
and the difference in cosine similarity between that hit and the runner-up. Pick the
answer from the search with the largest difference. No training or threshold fitting.

| Available searches | Correct first hit | Gained vs Llama | Lost vs Llama | At least one correct |
| --- | ---: | ---: | ---: | ---: |
| Llama and the five-model mean | 876 (22.0%) | 89 | 46 | 975 |
| Five models individually | 844 (21.2%) | 148 | 137 | 1,142 |
| Five individually and their mean | 845 (21.2%) | 149 | 137 | 1,155 |

Choosing between Llama and the mean gains 43 hits over Llama alone. Giving the same
rule more choices loses most of that gain. In 332 cases all five models gave the same
first hit. That hit was right in 246 (74.1%), so unanimity covers just 8.3% of the
queries and still makes 86 errors. This measures retrieval of Wikipedia redirect
targets. It does not measure the truth of a model's generated answers.

These 3,988 redirects point to 2,916 distinct articles and informed earlier layer
selection. The comparisons are exploratory. No new rule enters the registered reading.
[Counts](data/stage9/validation-margin.json) are reproducible with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m experiments.stage9_margin`.

## Restarting the index

The host froze twice while building the Granite article index, on 5 and 6 December.
The cause is unknown. No index or scoring job was running on 29 December when checked.
The test title and fresh alias files match their recorded SHA-256 hashes. Qwen and
Llama's eight arrays have the expected shapes and no empty or nonfinite rows.
Granite's old partial file has 819,218 empty rows with no reliable completion markers.
Keep it separate. Its rows were written by token length, so a count of populated rows
cannot serve as a restart offset.

The [bounded runner](../experiments/stage9_resume.py) starts independently of the
old partial file. It caps prompted batches at 64 titles and saves each completed block of
4,096 titles separately. Bare names keep their original batches of up to 1,024
titles, checkpointed one batch at a time. Blocks are keyed by input,
hub, model revision, layer, prompt, batching and PyTorch version. A completed array
is published only after all its blocks exist.

The initial CPU check resumed after four of eight validation titles. Similarities to
the existing GPU vectors ranged from 0.99926 to 0.99983. On 29 December the first
supervised GPU block finished at 18:09 UTC. The next 12 finished at 18:18 UTC,
bringing Granite to 53,248 titles. After the first block the shared prompt was read
once per 4,096 titles and suffixes of equal length grouped before applying the batch
limit. For Granite's 1,024 validation vectors the minimum cosine was 0.99760 and
the median 0.99980. This establishes close agreement on the sample. The cause of
the earlier freezes remains unknown.

## Why the bare-name batches matter

On a preliminary 1,024-row validation check, grouping bare names into smaller
batches moved 34 SmolLM2 vectors below 0.99 cosine against the saved states.
The lowest cosine was 0.88664. Matching the amount of padding alone still left
discrepancies. Replaying the original batches containing these rows brought the
minimum to 0.99977. The numerical cause is unresolved. To keep the baseline
comparable, the recovery code computes the original batch boundaries over the full
list, saves each batch separately, then restores row order. The validation check
caught this before any new bare test array was built.

Minimum cosine similarities to the 1,024 previously saved validation rows
after adjusting the reader, with no changes to scoring, layers or prompts.

| Model | Article | Bare |
| --- | ---: | ---: |
| Granite | 0.997599 | 0.9999997 |
| SmolLM2 | 0.998499 | 0.999770 |
| Falcon | 0.999429 | 0.9999997 |

## Completing D33

[The local continuation script](../scripts/stage9_continue.sh) runs one model at a
time. Each group of up to 24 blocks is followed by a pause. Before the reading it
checks the registered input hashes, all 20 model arrays, the written-answer counts
and the two embedder arrays. It stops on an error or a change to the source tree.
The original reader records the result once. The script commits that result locally
before judging it and generating `docs/data/stage9/read1/summary.md`. No push.

The run log is `data/logs/9-continue.log`. If indexing stops, first inspect the log
and make sure the service is inactive. The same script can resume the completed
blocks. It refuses to start if a reading already exists. Never run the original
unbounded index command while Granite's article array is incomplete.
