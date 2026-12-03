# Distillation data

Built by `python -m nacre.distill.filter` from this session's samples. Do not edit.

Sampling took 45 GPU-seconds (T_sample) for 100 problems; running the tests took 37 wall-clock seconds on 12 workers (T_filter). A reply has 178 completion tokens on average; 5 (0.6%) were cut off at max_tokens.

## What became of each sampled reply

| Outcome | Samples |
| --- | --- |
| no_code | 5 (0.6%) |
| failed | 525 (65.6%) |
| duplicate | 76 (9.5%) |
| over_cap | 96 (12.0%) |
| too_long | 0 (0.0%) |
| kept | 98 (12.2%) |

270 (33.8%) samples pass all tests of their problem; 53 (53.0%) problems have such a sample. The training set has 98 samples from 53 problems, FEWER THAN the 1000 that design §7.2 asks for.

## Filtered set and matched control

|  | Filtered (S2) | Control (A1) |
| --- | --- | --- |
| Samples | 98 | 98 |
| Completion tokens | 11751 | 12000 |
| Difficulty: interview | 2 | 2 |
| Difficulty: introductory | 96 | 96 |
| Samples that pass their tests | 98 | 68 |

## Filter audit

On the 40 problems with 10 or more tests, 70 samples pass the even-numbered half of the tests; 6 (8.6%) of them fail the other half. This is not an upper bound on wrong solutions in the training set.

## Overlap with the evaluation problems

Of the training problems' statements, 0 equal a dev or test statement and 0 share at least 50% of their word 5-grams with one.
