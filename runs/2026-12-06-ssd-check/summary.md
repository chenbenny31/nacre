# Self-distillation check summary

Built by `scripts/ssd_summary.py` from the CSV files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-07T08:08:03+00:00
commit: 07dbe309f0fe8231460f6caaceea8f43036818e1
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3219 MiB
served_adapters: none
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
```

## Cells

| Cell | Server | Model | Prompt | Temperature | top-k | top-p | Problems | Samples per problem | Cut off at max_tokens | Closed at the block limit | Replies without code | Code blocks per reply | Completion tokens, mean | Generation, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper | qwen3-4b | base | paper | 0.7 | 20 | 0.8 | 454 | 2 | 13.4% | 51.0% | 10.0% | 1.4 | 1816 | 3141.9 |
| base-cold | qwen3-4b | base | paper | 0.2 | none | 0.95 | 454 | 2 | 11.0% | 51.4% | 6.5% | 1.4 | 1759 | 2935.9 |
| distilled-paper | simplesd-4b | base | paper | 1.1 | 20 | 0.8 | 454 | 2 | 59.3% | 40.6% | 50.0% | 0.9 | 3101 | 6939.1 |
| distilled-cold | simplesd-4b | base | paper | 0.2 | none | 0.95 | 454 | 2 | 60.6% | 39.2% | 52.6% | 0.9 | 3150 | 7015.5 |

## Pass rates, %

| Cell | v6 pass@1 | paper | v6 pass@5 | paper | v5 pass@1 | paper | v5 pass@5 | paper | All problems pass@1 | First block: v6 pass@1 | First block: v5 pass@1 | First block: all pass@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper | 27.1 | 34.0 |  | 41.0 | 29.8 | 34.3 |  | 45.4 | 28.9 | 26.3 | 28.7 | 28.0 |
| base-cold | 29.4 |  |  |  | 30.9 |  |  |  | 30.7 | 29.0 | 29.9 | 29.6 |
| distilled-paper | 26.7 | 41.5 |  | 56.8 | 27.1 | 45.7 |  | 61.9 | 27.0 | 22.1 | 24.5 | 23.9 |
| distilled-cold | 27.1 |  |  |  | 27.5 |  |  |  | 27.4 | 21.0 | 24.6 | 23.7 |

v6 is the 131 problems of February to May 2025 and v5 the 374 of August 2024 to February 2025, as in the paper; the two share February 2025. pass@1 is the mean over problems of the share of a problem's samples that pass every test, public and hidden, in the official evaluator. pass@5 is the chance that one of 5 of a problem's samples passes. The paper columns are its Table 2, where a cell stands for one of its rows. The code graded is the last closed fenced block of a reply, the paper's rule; the "first block" columns grade the first one instead, which differs when a reply repeats itself.

## Pass@1 by difficulty, %

| Cell | Split | Easy | Medium | Hard | Easy, n | Medium, n | Hard, n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper | v6 | 72.6 | 24.4 | 5.7 | 31 | 39 | 61 |
| base-paper | v5 | 81.0 | 21.6 | 7.2 | 92 | 116 | 166 |
| base-cold | v6 | 75.8 | 32.1 | 4.1 | 31 | 39 | 61 |
| base-cold | v5 | 84.8 | 22.4 | 6.9 | 92 | 116 | 166 |
| distilled-paper | v6 | 75.8 | 25.6 | 2.5 | 31 | 39 | 61 |
| distilled-paper | v5 | 80.4 | 18.5 | 3.6 | 92 | 116 | 166 |
| distilled-cold | v6 | 80.6 | 25.6 | 0.8 | 31 | 39 | 61 |
| distilled-cold | v5 | 80.4 | 21.1 | 2.7 | 92 | 116 | 166 |

## Differences, pass@1 points

| Comparison | Cells | Split | Problems | Estimate | 95% interval | Reading | Paper | First block: estimate | First block: 95% interval | First block: reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain | distilled-paper minus base-paper | v6 | 131 | -0.4 | -5.3 to +4.6 | cannot tell | 7.5 | -4.2 | -8.4 to +0.0 | cannot tell |
| the paper's gain | distilled-paper minus base-paper | v5 | 374 | -2.7 | -5.9 to +0.5 | cannot tell | 11.4 | -4.3 | -7.4 to -1.2 | the first is lower |
| the paper's gain | distilled-paper minus base-paper | all | 454 | -1.9 | -4.7 to +0.9 | cannot tell |  | -4.1 | -6.8 to -1.3 | the first is lower |
| gain at the main study's decoding | distilled-cold minus base-cold | v6 | 131 | -2.3 | -7.3 to +2.7 | cannot tell |  | -8.0 | -13.7 to -2.3 | the first is lower |
| gain at the main study's decoding | distilled-cold minus base-cold | v5 | 374 | -3.3 | -6.3 to -0.4 | the first is lower |  | -5.3 | -8.7 to -2.0 | the first is lower |
| gain at the main study's decoding | distilled-cold minus base-cold | all | 454 | -3.3 | -5.9 to -0.7 | the first is lower |  | -5.9 | -8.9 to -3.0 | the first is lower |
| decoding alone, base model | base-paper minus base-cold | v6 | 131 | -2.3 | -5.7 to +1.1 | cannot tell |  | -2.7 | -6.5 to +1.1 | cannot tell |
| decoding alone, base model | base-paper minus base-cold | v5 | 374 | -1.1 | -3.1 to +0.8 | cannot tell |  | -1.2 | -2.9 to +0.4 | no difference |
| decoding alone, base model | base-paper minus base-cold | all | 454 | -1.9 | -3.6 to -0.1 | the first is lower |  | -1.7 | -3.4 to +0.0 | cannot tell |
| decoding alone, distilled model | distilled-paper minus distilled-cold | v6 | 131 | -0.4 | -4.6 to +3.8 | cannot tell |  | +1.1 | -2.7 to +5.0 | cannot tell |
| decoding alone, distilled model | distilled-paper minus distilled-cold | v5 | 374 | -0.4 | -2.9 to +2.1 | no difference |  | -0.1 | -2.9 to +2.7 | no difference |
| decoding alone, distilled model | distilled-paper minus distilled-cold | all | 454 | -0.4 | -2.8 to +1.9 | no difference |  | +0.2 | -2.2 to +2.6 | no difference |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. The paper gives no intervals. 24 intervals are looked at: 12 rows under each of the two grading rules.

## Replies with and without code

| Cell | Replies | With code | Easy, with code | Medium, with code | Hard, with code | Pass rate of replies with code |
| --- | --- | --- | --- | --- | --- | --- |
| base-paper | 908 | 90.0% | 98.2% | 92.6% | 83.7% | 32.1% |
| base-cold | 908 | 93.5% | 97.7% | 96.5% | 89.2% | 32.9% |
| distilled-paper | 908 | 50.0% | 91.8% | 55.7% | 23.4% | 54.0% |
| distilled-cold | 908 | 47.4% | 92.7% | 52.5% | 19.2% | 57.9% |

| Comparison | First, second | Pairs | Both hold code | First passes | Second passes | Only the second holds code | Second passes there | Only the first holds code | First passes there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain | distilled-paper, base-paper | 908 | 437 | 55.4% | 51.7% | 380 | 9.5% | 17 | 17.6% |
| gain at the main study's decoding | distilled-cold, base-cold | 908 | 421 | 58.0% | 54.9% | 428 | 11.2% | 9 | 55.6% |
| decoding alone, base model | base-paper, base-cold | 908 | 787 | 32.9% | 35.2% | 62 | 3.2% | 30 | 10.0% |
| decoding alone, distilled model | distilled-paper, distilled-cold | 908 | 336 | 66.1% | 67.3% | 94 | 24.5% | 118 | 19.5% |

A reply holds code when it has a closed fenced block inside the token limit. A pair is the same sample of the same problem in the two cells. These rows are not comparisons of the plan: the replies that reach their code are mostly the easier problems, so the rates show what the token limit cost a cell, not which model is better.

## Outcomes of the replies

| Cell | Replies | Passed | No code | Wrong answer | Runtime error | Time limit | Runner error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper | 908 | 28.9% | 10.0% | 42.7% | 5.9% | 10.7% | 1.8% |
| base-cold | 908 | 30.7% | 6.5% | 44.4% | 6.1% | 9.9% | 2.4% |
| distilled-paper | 908 | 27.0% | 50.0% | 9.6% | 10.1% | 2.4% | 0.9% |
| distilled-cold | 908 | 27.4% | 52.6% | 9.4% | 8.0% | 1.9% | 0.7% |

The official evaluator stops at the first failing test and names its kind; these are shares of all replies of a cell. Not a comparison of the plan.
