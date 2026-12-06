# Test summary

Built by `python -m nacre.analyze` from the files of this session and `configs/frozen.yaml`. Do not edit.

## Conditions

```text
time_utc: 2026-12-04T21:51:18+00:00
commit: 04549f28f4c58f4b7d169aabbe99eddc14846639
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3223 MiB
served_adapters: distilled, ctrl, ctrl-swapped
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
frozen from: 2026-12-02-pilot, 2026-12-03-eval-dev, 2026-12-04-timing-repeat, 2026-12-03-distill
```

## Pass rates

| Strategy | a(S) | easy | medium | hard | Lowest to highest seed | Hidden tests pass |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | 16.1% | 51.8% | 5.2% | 3.7% | 15.5% to 16.8% | 16.1% |
| S1 | 23.0% | 68.5% | 11.3% | 5.7% | 22.6% to 23.5% | 23.3% |
| S2 | 16.4% | 52.4% | 6.1% | 3.4% | 15.5% to 17.3% | 16.7% |
| S3 | 22.3% | 65.5% | 10.3% | 6.4% | 21.7% to 22.6% | 22.9% |
| ctrl, 1 sample | 6.2% | 15.5% | 4.7% | 2.0% | 5.8% to 6.6% | 6.5% |
| ctrl, 8 samples | 18.4% | 51.8% | 9.9% | 5.7% | 17.3% to 19.9% | 19.0% |
| ctrl-swapped, 1 sample | 15.9% | 52.4% | 5.2% | 3.0% | 15.0% to 17.3% | 16.4% |
| ctrl-swapped, 8 samples | 23.5% | 69.0% | 12.2% | 5.7% | 21.7% to 24.3% | 23.9% |

226 problems: 56 easy, 71 medium, 99 hard. a(S) is the share of problems whose delivered solution passes every test by the official evaluator; a problem's value is its mean over the seeds. The last column is our runner's verdict on the hidden tests alone.

## Registered tests

| Quantity | Estimate | 95% interval | Reading |
| --- | --- | --- | --- |
| Premise of H1: a(S1) - a(S0), easy and medium | +10.8 | +6.6 to +15.5 | holds |
| H1: (a(S2) - a(S0)) - (a(S1) - a(S0)) / 2, easy and medium | -4.6 | -8.3 to -1.3 | refuted |
| H2: c(S1) / a(S1) - c(S2) / a(S2), GPU-seconds per solved problem | +1.069 | +0.840 to +1.388 | supported |
| H3: (a(S3) - a(S2)) - (a(S1) - a(S0)) | -1.0 | -3.4 to +1.2 | cannot tell |

Pass rates are in points. Problems are resampled 10,000 times, paired across strategies; a cost is one number per strategy and stays fixed. These are the only registered tests, and they are not corrected for being three.

## Cost per query

| Strategy | Seed 1 | Seed 2 | Seed 3 | c(S), mean | Completion tokens per query | Public tests, s per query | Preemptions in the scored jobs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | 0.115 | 0.109 | 0.115 | 0.113 | 259 |  | 0 |
| S1 | 0.393 | 0.406 | 0.400 | 0.400 | 1888 | 0.296 | 0 |
| S2 | 0.110 | 0.107 | 0.111 | 0.109 | 216 |  | 0 |
| S3 | 0.371 | 0.409 | 0.435 | 0.405 | 1721 | 0.331 | 0 |
| ctrl, 1 sample | 0.109 | 0.109 | 0.105 | 0.108 | 207 |  | 0 |
| ctrl, 8 samples | 0.395 | 0.376 | 0.382 | 0.384 | 1491 | 0.293 | 0 |
| ctrl-swapped, 1 sample | 0.112 | 0.113 | 0.111 | 0.112 | 228 |  | 0 |
| ctrl-swapped, 8 samples | 0.426 | 0.394 | 0.411 | 0.410 | 1715 | 0.279 | 0 |

c(S) is GPU-seconds of generation per query. For one sample it comes from timing-only jobs that send the problems 8 times, because a job of test size does not keep the GPU full; for 8 samples from the scored jobs. Running the public tests is CPU time, not in c(S).

## Break-even in GPU-seconds

One-time cost C in GPU-seconds: 575 sampling + 724 training + 23 dev check + 0 retraining = **1322**. Filtering took 458 s of CPU wall time; it enters only the wait-time view.

| Pair | GPU-s per solved, first | GPU-s per solved, second | N* queries | 95% interval where finite | Resamples with no finite N* | Days at 20 / 100 / 500 queries a day |
| --- | --- | --- | --- | --- | --- | --- |
| S2 against S1 | 0.67 | 1.74 | 7,557 | 6,052 to 10,228 | 0.0% | 378 / 76 / 15 |
| S2 against S0 | 0.67 | 0.70 | 238,637 | 52,502 to 2,807,923 | 24.9% | 11,932 / 2,386 / 477 |
| S3 against S1 | 1.82 | 1.74 | none | 88,371 to 38,856,369 | 96.3% | none / none / none |

The three pairs are read together (design §10.1): a finite N* against S1 means little if S0 is as cheap per solved problem as S2.

## Best of n, and how many samples match the distilled model

| Model | n = 1 | n = 2 | n = 3 | n = 4 | n = 5 | n = 6 | n = 7 | n = 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 15.2% | 18.5% | 20.3% | 21.4% | 22.1% | 22.5% | 22.8% | 23.0% |
| distilled | 16.3% | 19.1% | 20.4% | 21.1% | 21.6% | 21.9% | 22.1% | 22.3% |
| ctrl | 8.2% | 11.5% | 13.6% | 15.2% | 16.3% | 17.2% | 17.9% | 18.4% |
| ctrl-swapped | 15.6% | 18.5% | 20.1% | 21.1% | 21.8% | 22.4% | 23.0% | 23.5% |

Every subset of n of the 8 candidates, one chosen by the rule, at temperature 0.6. The base model needs n_eq = 2 samples to reach a(S2) = 16.4%. That costs 0.154 GPU-seconds per query by linear interpolation between c(S0) and c(S1); against c(S2) = 0.109 the break-even is at 29,752 queries.

## Selection by the public tests

| Model, 8 samples | Delivered passes | Any candidate passes | Selection loss, points | Selection efficiency | Candidates passing all public tests but not the hidden ones | Problems where no candidate passes all public tests |
| --- | --- | --- | --- | --- | --- | --- |
| base | 23.0% | 24.3% | +1.3 | 0.95 | 308 of 1130 | 61.8% |
| distilled | 22.3% | 23.2% | +0.9 | 0.96 | 358 of 1242 | 61.8% |
| ctrl | 18.4% | 19.0% | +0.6 | 0.97 | 314 of 757 | 67.3% |
| ctrl-swapped | 23.5% | 23.7% | +0.3 | 0.99 | 355 of 1201 | 63.7% |

## Diversity of the 8 candidates

| Mean per problem | base | distilled | ctrl | ctrl-swapped | distilled minus base | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| Distinct programs of 8 | 7.56 | 7.10 | 6.51 | 7.08 | -0.46 | -0.59 to -0.34 |
| Distinct test outcomes of 8 | 4.03 | 3.69 | 3.62 | 3.61 | -0.34 | -0.47 to -0.21 |
| Best of 8 minus best of 1, points | 7.85 | 5.97 | 10.27 | 7.85 | -1.88 | -3.13 to -0.74 |

Descriptive: the registered test of H3 is in the table of registered tests. All models are sampled at the same temperature here.

## Controls

| Difference, points | The control is | Estimate | 95% interval | Reading |
| --- | --- | --- | --- | --- |
| S2 minus ctrl, 1 sample | A1, the control of the plan | +10.2 | +6.5 to +14.2 | the first is higher |
| S3 minus ctrl, 8 samples | A1, the control of the plan | +3.8 | +1.6 to +6.3 | the first is higher |
| S2 minus ctrl-swapped, 1 sample | a second control, outside the plan | +0.4 | -0.9 to +1.6 | no difference |
| S3 minus ctrl-swapped, 8 samples | a second control, outside the plan | -1.2 | -2.5 to +0.0 | no difference |

"No difference" needs the whole interval inside ±3 points (design §9.4).

## Where the cost of a solved problem comes from

| Strategy | A candidate passes | Share of those delivered | c(S) | GPU-s per solved |
| --- | --- | --- | --- | --- |
| S1 | 24.3% | 0.95 | 0.400 | 1.74 |
| S3 | 23.2% | 0.96 | 0.405 | 1.82 |

## Failure types of the delivered solutions

| Delivered solutions | pass | wrong_answer | runtime | timeout | syntax | no_code | other |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | 109 | 436 | 89 | 22 | 1 | 21 | 0 |
| S1 | 156 | 413 | 52 | 57 | 0 | 0 | 0 |
| S2 | 111 | 436 | 91 | 32 | 2 | 6 | 0 |
| S3 | 151 | 413 | 64 | 50 | 0 | 0 | 0 |
| ctrl, 1 sample | 42 | 394 | 78 | 30 | 121 | 13 | 0 |
| ctrl, 8 samples | 125 | 418 | 51 | 50 | 34 | 0 | 0 |
| ctrl-swapped, 1 sample | 108 | 427 | 101 | 29 | 1 | 12 | 0 |
| ctrl-swapped, 8 samples | 159 | 410 | 61 | 48 | 0 | 0 | 0 |

## Replies

| Strategy | Samples | Without code | Cut off at max_tokens | Only the prompt's placeholder line | Completion tokens: mean / median / max |
| --- | --- | --- | --- | --- | --- |
| S0 | 678 | 21 | 21 | 0 | 259 / 188 / 2000 |
| S1 | 5424 | 77 | 77 | 0 | 236 / 191 / 2000 |
| S2 | 678 | 6 | 6 | 0 | 216 / 180 / 2000 |
| S3 | 5424 | 36 | 36 | 0 | 215 / 184 / 2000 |
| ctrl, 1 sample | 678 | 13 | 13 | 120 | 207 / 164 / 2000 |
| ctrl, 8 samples | 5424 | 33 | 33 | 870 | 186 / 163 / 2000 |
| ctrl-swapped, 1 sample | 678 | 12 | 12 | 0 | 228 / 170 / 2000 |
| ctrl-swapped, 8 samples | 5424 | 50 | 50 | 0 | 214 / 178 / 2000 |

## Agreement of the two evaluators

| | Candidates |
| --- | --- |
| Compared | 24160 |
| Agree on the first run | 24123 |
| Agree after running alone | 24160 |
| Differ with a timeout on either side | 0 |
| Differ, and an evaluator contradicts its own first run | 0 |
| Differ otherwise (unexplained) | 0 |

| Ours | Official | Candidates |
| --- | --- | --- |
| pass | pass | 3365 |
| runtime | runtime | 3332 |
| syntax | runtime | 1028 |
| timeout | timeout | 996 |
| wrong_answer | wrong_answer | 15439 |

## Flags

Jobs that missed GPU or server readings: none.
Jobs with preemptions: none.
