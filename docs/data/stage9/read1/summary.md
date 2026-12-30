# Stage 9 results

**10 of 10 predictions held.** Each prediction required every one of its thresholds to hold.

Of 20,000 fresh redirects, 3,930 shared no word with the target and had different lettering. The figures below cover that group among 1,000,000 Wikipedia titles. The within-model figure is the median of five models. The cross-model figure is the median over 20 ordered pairs.

| Search | Correct first hit | Correct within ten |
|---|---:|---:|
| Letters | 0.69% | 2.39% |
| Text embedder | 4.02% | 9.54% |
| Bare name within one model | 1.63% | 4.73% |
| Bare name across models | 0.75% | 2.52% |
| Article prompt within one model | 7.07% | 15.24% |
| Article prompt across models | 6.07% | 13.35% |
| Article prompt with the other four indexes averaged | 7.84% | 15.52% |
| Article prompt with five models averaged on both sides | 9.54% | 18.60% |

## Individual models with the article prompt

| Model | Correct first hit | Correct within ten |
|---|---:|---:|
| Qwen/Qwen2.5-1.5B | 6.26% | 14.25% |
| meta-llama/Llama-3.2-3B | 10.61% | 20.69% |
| ibm-granite/granite-3.1-2b-base | 8.55% | 17.66% |
| HuggingFaceTB/SmolLM2-1.7B | 7.07% | 15.24% |
| tiiuae/Falcon3-3B-Base | 5.17% | 11.76% |

The five-model average differed from the strongest individual model (meta-llama/Llama-3.2-3B) by -1.07 percentage points on first hits. P5 uses the median model as its baseline. The exploratory rule for choosing between models was tested separately on validation data.

## Registered predictions

| ID | Question | Result | Thresholds met |
|---|---|---|---:|
| P1 | Retrieval of different names | held | 3/3 |
| P2 | Gain over bare names | held | 3/3 |
| P3 | Comparison with the embedder | held | 3/3 |
| P4 | Retention across models | held | 2/2 |
| P5 | Five models versus the median model | held | 2/2 |
| P6 | Wording and shared words | held | 2/2 |
| P7 | Letters alone | held | 1/1 |
| P8 | Hidden state versus written answer | held | 2/2 |
| P9 | Weakest model and pair | held | 3/3 |
| P10 | Scrambled controls | held | 2/2 |

See the [predictions](../../../predictions/stage9.md), [exact measurements](judged.json) and [full result](result.json).
