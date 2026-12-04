# Dev evaluation summary

Built by `python -m nacre.eval_dev_summary` from this session and the pilot session `2026-12-02-pilot`. Do not edit.

## Conditions

```text
time_utc: 2026-12-04T04:33:34+00:00
commit: 3a9b844ac8327d7b3f751d103480541d85ae1ae4
tracked_files_changed: 1
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3194 MiB
served_adapters: distilled, ctrl
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
```

## Keep or retrain

| Model, one sample, 3 seeds | Pass rate on dev |
| --- | --- |
| base (S0) | 15.4% |
| distilled (S2) | 21.2% |
| control (A1) | 11.5% |

S2 minus S0 is +5.8 points; the margin is -3 points, so the distilled model is kept. The three S2 jobs took 23 GPU-seconds (T_dev).

## T8

| Temperature | Base (S1) | Distilled (S3) | Mean |
| --- | --- | --- | --- |
| 0.2 | 23.1% | 21.2% | 22.1% |
| 0.6 | 25.0% | 26.9% | 26.0% |
| 1.0 | 23.1% | 21.2% | 22.1% |

By the rule T8 is **0.6**. On its own the base model is best at 0.6 and the distilled model at 0.6.

## Pass rates of this session's jobs

| Job | Problems | Delivered solution passes | Any candidate passes | easy | medium | hard | Samples that pass | all_pass / most_pass / none |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-single-s2 | 52 | 8 (15.4%) | 8 | 7 of 15 | 1 of 15 | 0 of 22 | 8 of 52 | 0 / 0 / 0 |
| base-single-s3 | 52 | 7 (13.5%) | 7 | 7 of 15 | 0 of 15 | 0 of 22 | 7 of 52 | 0 / 0 / 0 |
| distilled-single-s1 | 52 | 11 (21.2%) | 11 | 9 of 15 | 2 of 15 | 0 of 22 | 11 of 52 | 0 / 0 / 0 |
| distilled-single-s2 | 52 | 11 (21.2%) | 11 | 9 of 15 | 2 of 15 | 0 of 22 | 11 of 52 | 0 / 0 / 0 |
| distilled-single-s3 | 52 | 11 (21.2%) | 11 | 9 of 15 | 2 of 15 | 0 of 22 | 11 of 52 | 0 / 0 / 0 |
| ctrl-single-s1 | 52 | 7 (13.5%) | 7 | 6 of 15 | 1 of 15 | 0 of 22 | 7 of 52 | 0 / 0 / 0 |
| ctrl-single-s2 | 52 | 5 (9.6%) | 5 | 4 of 15 | 1 of 15 | 0 of 22 | 5 of 52 | 0 / 0 / 0 |
| ctrl-single-s3 | 52 | 6 (11.5%) | 6 | 5 of 15 | 1 of 15 | 0 of 22 | 6 of 52 | 0 / 0 / 0 |
| distilled-multi-t0.2 | 52 | 11 (21.2%) | 11 | 9 of 15 | 2 of 15 | 0 of 22 | 83 of 416 | 18 / 34 / 0 |
| distilled-multi-t0.6 | 52 | 14 (26.9%) | 14 | 11 of 15 | 3 of 15 | 0 of 22 | 79 of 416 | 25 / 27 / 0 |
| distilled-multi-t1.0 | 52 | 11 (21.2%) | 13 | 9 of 15 | 2 of 15 | 0 of 22 | 64 of 416 | 23 / 29 / 0 |

## Replies

| Job | Samples | Without code | Cut off at max_tokens | Fence lines not two | Contain ### | Code changes if cut at ### | Completion tokens: mean / median / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-single-s2 | 52 | 0 | 0 | 0 | 0 | 0 | 213 / 194 / 581 |
| base-single-s3 | 52 | 1 | 1 | 1 | 0 | 0 | 237 / 177 / 2000 |
| distilled-single-s1 | 52 | 0 | 0 | 0 | 0 | 0 | 207 / 177 / 490 |
| distilled-single-s2 | 52 | 0 | 0 | 0 | 0 | 0 | 211 / 176 / 543 |
| distilled-single-s3 | 52 | 0 | 0 | 0 | 0 | 0 | 217 / 181 / 739 |
| ctrl-single-s1 | 52 | 1 | 1 | 1 | 0 | 0 | 235 / 174 / 2000 |
| ctrl-single-s2 | 52 | 1 | 1 | 1 | 0 | 0 | 224 / 170 / 2000 |
| ctrl-single-s3 | 52 | 0 | 0 | 0 | 0 | 0 | 186 / 176 / 405 |
| distilled-multi-t0.2 | 416 | 4 | 4 | 4 | 0 | 0 | 228 / 178 / 2000 |
| distilled-multi-t0.6 | 416 | 1 | 1 | 1 | 0 | 0 | 212 / 182 / 2000 |
| distilled-multi-t1.0 | 416 | 3 | 3 | 3 | 0 | 0 | 227 / 188 / 2000 |

## Agreement of the two evaluators

| | Candidates |
| --- | --- |
| Compared | 1653 |
| Agree on the first run | 1653 |
| Agree after running alone | 1653 |
| Differ with a timeout on either side | 0 |
| Differ, and an evaluator contradicts its own first run | 0 |
| Differ otherwise (these block the freeze) | 0 |

| Ours | Official | Candidates |
| --- | --- | --- |
| pass | pass | 292 |
| runtime | runner_error | 1 |
| runtime | runtime | 262 |
| syntax | runtime | 18 |
| timeout | runner_error | 1 |
| timeout | timeout | 102 |
| wrong_answer | wrong_answer | 977 |
