# Self-distillation check summary

Built by `scripts/ssd_summary.py` from the CSV files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-07T17:52:20+00:00
commit: 07dbe309f0fe8231460f6caaceea8f43036818e1
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3823 MiB
served_adapters: none
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
step_utc: 2026-12-07T17:52:20+00:00 budget 8192 max_model_len 10110 gpu_memory_utilization 0.69
step_utc: 2026-12-07T20:11:44+00:00 budget 12288 max_model_len 14206 gpu_memory_utilization 0.71
```

## Cells

| Cell | Server | Model | Prompt | Temperature | top-k | top-p | Problems | Samples per problem | Cut off at max_tokens | Closed at the block limit | Replies without code | Code blocks per reply | Completion tokens, mean | Generation, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | qwen3-4b | base | paper | 0.7 | 20 | 0.8 | 454 | 1 | 12.8% | 51.3% | 9.9% | 1.4 | 1802 |  |
| distilled-paper-4096 | simplesd-4b | base | paper | 1.1 | 20 | 0.8 | 454 | 1 | 59.7% | 40.3% | 51.8% | 0.9 | 3092 |  |
| base-paper-8192 | qwen3-4b | base | paper | 0.7 | 20 | 0.8 | 454 | 1 | 1.8% | 59.9% | 1.1% | 1.6 | 2053 | 821.7 |
| distilled-paper-8192 | simplesd-4b | base | paper | 1.1 | 20 | 0.8 | 454 | 1 | 40.5% | 59.5% | 34.1% | 1.3 | 5138 | 7180.3 |
| base-paper-12288 | qwen3-4b | base | paper | 0.7 | 20 | 0.8 | 454 | 1 | 0.0% | 61.2% | 0.0% | 1.6 | 2073 | 127.6 |
| distilled-paper-12288 | simplesd-4b | base | paper | 1.1 | 20 | 0.8 | 454 | 1 | 24.7% | 75.3% | 19.6% | 1.6 | 6444 | 8012.1 |

## Pass rates, %

| Cell | v6 pass@1 | paper | v6 pass@5 | paper | v5 pass@1 | paper | v5 pass@5 | paper | All problems pass@1 | First block: v6 pass@1 | First block: v5 pass@1 | First block: all pass@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 28.2 |  |  |  | 33.2 |  |  |  | 32.2 | 29.0 | 32.1 | 31.5 |
| distilled-paper-4096 | 24.4 |  |  |  | 28.6 |  |  |  | 28.0 | 19.1 | 25.1 | 24.2 |
| base-paper-8192 | 28.2 |  |  |  | 33.7 |  |  |  | 32.6 | 29.0 | 32.4 | 31.7 |
| distilled-paper-8192 | 33.6 |  |  |  | 34.8 |  |  |  | 35.0 | 27.5 | 31.0 | 30.8 |
| base-paper-12288 | 28.2 | 34.0 |  | 41.0 | 34.0 | 34.3 |  | 45.4 | 32.8 | 29.0 | 32.6 | 31.9 |
| distilled-paper-12288 | 35.1 | 41.5 |  | 56.8 | 38.2 | 45.7 |  | 61.9 | 38.3 | 28.2 | 34.0 | 33.5 |

v6 is the 131 problems of February to May 2025 and v5 the 374 of August 2024 to February 2025, as in the paper; the two share February 2025. pass@1 is the mean over problems of the share of a problem's samples that pass every test, public and hidden, in the official evaluator. pass@5 is the chance that one of 5 of a problem's samples passes. The paper columns are its Table 2, where a cell stands for one of its rows. The code graded is the last closed fenced block of a reply, the paper's rule; the "first block" columns grade the first one instead, which differs when a reply repeats itself.

## Pass@1 by difficulty, %

| Cell | Split | Easy | Medium | Hard | Easy, n | Medium, n | Hard, n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | v6 | 71.0 | 28.2 | 6.6 | 31 | 39 | 61 |
| base-paper-4096 | v5 | 85.9 | 25.9 | 9.0 | 92 | 116 | 166 |
| distilled-paper-4096 | v6 | 67.7 | 25.6 | 1.6 | 31 | 39 | 61 |
| distilled-paper-4096 | v5 | 80.4 | 24.1 | 3.0 | 92 | 116 | 166 |
| base-paper-8192 | v6 | 71.0 | 28.2 | 6.6 | 31 | 39 | 61 |
| base-paper-8192 | v5 | 87.0 | 26.7 | 9.0 | 92 | 116 | 166 |
| distilled-paper-8192 | v6 | 77.4 | 33.3 | 11.5 | 31 | 39 | 61 |
| distilled-paper-8192 | v5 | 81.5 | 31.9 | 10.8 | 92 | 116 | 166 |
| base-paper-12288 | v6 | 71.0 | 28.2 | 6.6 | 31 | 39 | 61 |
| base-paper-12288 | v5 | 88.0 | 26.7 | 9.0 | 92 | 116 | 166 |
| distilled-paper-12288 | v6 | 80.6 | 35.9 | 11.5 | 31 | 39 | 61 |
| distilled-paper-12288 | v5 | 84.8 | 37.1 | 13.3 | 92 | 116 | 166 |

## Differences, pass@1 points

| Comparison | Cells | Split | Problems | Estimate | 95% interval | Reading | Paper | First block: estimate | First block: 95% interval | First block: reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | v6 | 131 | -3.8 | -9.9 to +2.3 | cannot tell | 7.5 | -9.9 | -16.0 to -4.6 | the first is lower |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | v5 | 374 | -4.5 | -8.6 to -0.5 | the first is lower | 11.4 | -7.0 | -11.2 to -2.9 | the first is lower |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | all | 454 | -4.2 | -7.7 to -0.7 | the first is lower |  | -7.3 | -11.0 to -3.5 | the first is lower |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | v6 | 131 | +5.3 | -1.5 to +12.2 | cannot tell | 7.5 | -1.5 | -8.4 to +4.6 | cannot tell |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | v5 | 374 | +1.1 | -3.2 to +5.6 | cannot tell | 11.4 | -1.3 | -5.9 to +3.2 | cannot tell |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | all | 454 | +2.4 | -1.5 to +6.2 | cannot tell |  | -0.9 | -4.8 to +3.3 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | v6 | 131 | +6.9 | +0.0 to +13.7 | cannot tell | 7.5 | -0.8 | -7.6 to +6.1 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | v5 | 374 | +4.3 | -0.3 to +8.8 | cannot tell | 11.4 | +1.3 | -3.2 to +6.1 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | all | 454 | +5.5 | +1.5 to +9.5 | the first is higher |  | +1.5 | -2.4 to +5.7 | cannot tell |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192 minus distilled-paper-4096 | v6 | 131 | +9.2 | +4.6 to +14.5 | the first is higher |  | +8.4 | +3.8 to +13.7 | the first is higher |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192 minus distilled-paper-4096 | v5 | 374 | +6.1 | +3.7 to +8.8 | the first is higher |  | +5.9 | +3.5 to +8.3 | the first is higher |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192 minus distilled-paper-4096 | all | 454 | +7.0 | +4.6 to +9.5 | the first is higher |  | +6.6 | +4.4 to +9.0 | the first is higher |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288 minus distilled-paper-8192 | v6 | 131 | +1.5 | +0.0 to +3.8 | cannot tell |  | +0.8 | +0.0 to +2.3 | no difference |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288 minus distilled-paper-8192 | v5 | 374 | +3.5 | +1.9 to +5.3 | the first is higher |  | +2.9 | +1.3 to +4.8 | the first is higher |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288 minus distilled-paper-8192 | all | 454 | +3.3 | +1.8 to +5.1 | the first is higher |  | +2.6 | +1.3 to +4.2 | the first is higher |
| 12,288 against 4,096 tokens, base model | base-paper-12288 minus base-paper-4096 | v6 | 131 | +0.0 | +0.0 to +0.0 | no difference |  | +0.0 | +0.0 to +0.0 | no difference |
| 12,288 against 4,096 tokens, base model | base-paper-12288 minus base-paper-4096 | v5 | 374 | +0.8 | +0.0 to +1.9 | no difference |  | +0.5 | +0.0 to +1.3 | no difference |
| 12,288 against 4,096 tokens, base model | base-paper-12288 minus base-paper-4096 | all | 454 | +0.7 | +0.0 to +1.5 | no difference |  | +0.4 | +0.0 to +1.1 | no difference |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. The paper gives no intervals. 36 intervals are looked at: 18 rows under each of the two grading rules.

## Replies with and without code

| Cell | Replies | With code | Easy, with code | Medium, with code | Hard, with code | Pass rate of replies with code |
| --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 90.1% | 99.1% | 92.9% | 83.3% | 35.7% |
| distilled-paper-4096 | 454 | 48.2% | 91.8% | 54.6% | 20.2% | 58.0% |
| base-paper-8192 | 454 | 98.9% | 99.1% | 98.6% | 99.0% | 33.0% |
| distilled-paper-8192 | 454 | 65.9% | 97.3% | 73.8% | 43.3% | 53.2% |
| base-paper-12288 | 454 | 100.0% | 100.0% | 100.0% | 100.0% | 32.8% |
| distilled-paper-12288 | 454 | 80.4% | 100.0% | 84.4% | 67.0% | 47.7% |

| Comparison | First, second | Pairs | Both hold code | First passes | Second passes | Only the second holds code | Second passes there | Only the first holds code | First passes there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain at 4,096 tokens | distilled-paper-4096, base-paper-4096 | 454 | 212 | 59.9% | 56.1% | 197 | 13.7% | 7 | 0.0% |
| the paper's gain at 8,192 tokens | distilled-paper-8192, base-paper-8192 | 454 | 297 | 53.5% | 45.1% | 152 | 9.2% | 2 | 0.0% |
| the paper's gain at 12,288 tokens | distilled-paper-12288, base-paper-12288 | 454 | 365 | 47.7% | 39.5% | 89 | 5.6% | 0 |  |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192, distilled-paper-4096 | 454 | 219 | 59.4% | 58.0% | 0 |  | 80 | 36.2% |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288, distilled-paper-8192 | 454 | 299 | 54.5% | 53.2% | 0 |  | 66 | 16.7% |
| 12,288 against 4,096 tokens, base model | base-paper-12288, base-paper-4096 | 454 | 409 | 35.9% | 35.7% | 0 |  | 45 | 4.4% |

A reply holds code when it has a closed fenced block inside the token limit. A pair is the same sample of the same problem in the two cells. These rows are not comparisons of the plan: the replies that reach their code are mostly the easier problems, so the rates show what the token limit cost a cell, not which model is better.

## Outcomes of the replies

| Cell | Replies | Passed | No code | Wrong answer | Runtime error | Time limit | Runner error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 32.2% | 9.9% | 42.7% | 3.3% | 11.9% | 0.0% |
| distilled-paper-4096 | 454 | 28.0% | 51.8% | 8.8% | 8.8% | 2.6% | 0.0% |
| base-paper-8192 | 454 | 32.6% | 1.1% | 50.4% | 3.7% | 12.1% | 0.0% |
| distilled-paper-8192 | 454 | 35.0% | 34.1% | 17.8% | 8.6% | 4.4% | 0.0% |
| base-paper-12288 | 454 | 32.8% | 0.0% | 51.1% | 4.0% | 12.1% | 0.0% |
| distilled-paper-12288 | 454 | 38.3% | 19.6% | 25.3% | 10.8% | 5.9% | 0.0% |

The official evaluator stops at the first failing test and names its kind; these are shares of all replies of a cell. Not a comparison of the plan.
