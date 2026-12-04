# Distillation data

Built by `python -m nacre.distill.filter` from this session's samples. Do not edit.

Sampling took 575 GPU-seconds (T_sample) for 1790 problems; running the tests took 458 wall-clock seconds on 12 workers (T_filter). A reply has 170 completion tokens on average; 61 (0.4%) were cut off at max_tokens.

## What became of each sampled reply

| Outcome | Samples |
| --- | --- |
| no_code | 61 (0.4%) |
| failed | 9671 (67.5%) |
| duplicate | 1185 (8.3%) |
| over_cap | 1806 (12.6%) |
| too_long | 5 (0.0%) |
| kept | 1592 (11.1%) |

4588 (32.0%) samples pass all tests of their problem; 878 (49.1%) problems have such a sample. The training set has 1592 samples from 875 problems, at least the 1000 that design §7.2 asks for.

## Filtered set and matched control

|  | Filtered (S2) | Control (A1) |
| --- | --- | --- |
| Samples | 1592 | 1592 |
| Completion tokens | 180836 | 178294 |
| Difficulty: competition | 30 | 30 |
| Difficulty: interview | 21 | 21 |
| Difficulty: introductory | 1541 | 1541 |
| Samples that pass their tests | 1592 | 1097 |

## Filter audit

On the 751 problems with 10 or more tests, 1662 samples pass the even-numbered half of the tests; 177 (10.6%) of them fail the other half. This is not an upper bound on wrong solutions in the training set.

## Overlap with the evaluation problems

Of the training problems' statements, 0 equal a dev or test statement and 0 share at least 50% of their word 5-grams with one.
