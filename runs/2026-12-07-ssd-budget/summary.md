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
| base-paper-4096 | 26.7 |  |  |  | 29.9 |  |  |  | 29.1 | 26.7 | 29.9 | 29.1 |
| distilled-paper-4096 | 23.7 |  |  |  | 25.7 |  |  |  | 25.6 | 19.1 | 22.5 | 22.0 |
| base-paper-8192 | 26.7 |  |  |  | 30.2 |  |  |  | 29.3 | 26.7 | 29.4 | 28.6 |
| distilled-paper-8192 | 32.1 |  |  |  | 29.9 |  |  |  | 30.8 | 26.7 | 27.5 | 28.0 |
| base-paper-12288 | 26.7 | 34.0 |  | 41.0 | 30.2 | 34.3 |  | 45.4 | 29.3 | 26.7 | 29.9 | 29.1 |
| distilled-paper-12288 | 33.6 | 41.5 |  | 56.8 | 32.6 | 45.7 |  | 61.9 | 33.5 | 26.7 | 30.2 | 30.2 |

v6 is the 131 problems of February to May 2025 and v5 the 374 of August 2024 to February 2025, as in the paper; the two share February 2025. pass@1 is the mean over problems of the share of a problem's samples that pass every test, public and hidden, in the official evaluator. pass@5 is the chance that one of 5 of a problem's samples passes. The paper columns are its Table 2, where a cell stands for one of its rows. The code graded is the last closed fenced block of a reply, the paper's rule; the "first block" columns grade the first one instead, which differs when a reply repeats itself.

## Pass@1 by difficulty, %

| Cell | Split | Easy | Medium | Hard | Easy, n | Medium, n | Hard, n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | v6 | 71.0 | 23.1 | 6.6 | 31 | 39 | 61 |
| base-paper-4096 | v5 | 85.9 | 18.1 | 7.2 | 92 | 116 | 166 |
| distilled-paper-4096 | v6 | 67.7 | 23.1 | 1.6 | 31 | 39 | 61 |
| distilled-paper-4096 | v5 | 80.4 | 15.5 | 2.4 | 92 | 116 | 166 |
| base-paper-8192 | v6 | 71.0 | 23.1 | 6.6 | 31 | 39 | 61 |
| base-paper-8192 | v5 | 87.0 | 18.1 | 7.2 | 92 | 116 | 166 |
| distilled-paper-8192 | v6 | 77.4 | 30.8 | 9.8 | 31 | 39 | 61 |
| distilled-paper-8192 | v5 | 81.5 | 19.8 | 8.4 | 92 | 116 | 166 |
| base-paper-12288 | v6 | 71.0 | 23.1 | 6.6 | 31 | 39 | 61 |
| base-paper-12288 | v5 | 88.0 | 17.2 | 7.2 | 92 | 116 | 166 |
| distilled-paper-12288 | v6 | 80.6 | 33.3 | 9.8 | 31 | 39 | 61 |
| distilled-paper-12288 | v5 | 84.8 | 24.1 | 9.6 | 92 | 116 | 166 |

## Differences, pass@1 points

| Comparison | Cells | Split | Problems | Estimate | 95% interval | Reading | Paper | First block: estimate | First block: 95% interval | First block: reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | v6 | 131 | -3.1 | -9.2 to +3.1 | cannot tell | 7.5 | -7.6 | -13.7 to -2.3 | the first is lower |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | v5 | 374 | -4.3 | -8.3 to -0.5 | the first is lower | 11.4 | -7.5 | -11.5 to -3.5 | the first is lower |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | all | 454 | -3.5 | -6.8 to -0.2 | the first is lower |  | -7.0 | -10.6 to -3.5 | the first is lower |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | v6 | 131 | +5.3 | -1.5 to +12.2 | cannot tell | 7.5 | +0.0 | -6.9 to +6.9 | cannot tell |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | v5 | 374 | -0.3 | -4.3 to +3.7 | cannot tell | 11.4 | -1.9 | -6.1 to +2.4 | cannot tell |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | all | 454 | +1.5 | -2.0 to +5.1 | cannot tell |  | -0.7 | -4.4 to +3.3 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | v6 | 131 | +6.9 | +0.0 to +13.7 | cannot tell | 7.5 | +0.0 | -6.9 to +6.9 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | v5 | 374 | +2.4 | -1.6 to +6.4 | cannot tell | 11.4 | +0.3 | -4.0 to +4.8 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | all | 454 | +4.2 | +0.4 to +7.9 | the first is higher |  | +1.1 | -2.9 to +5.1 | cannot tell |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192 minus distilled-paper-4096 | v6 | 131 | +8.4 | +3.8 to +13.7 | the first is higher |  | +7.6 | +3.8 to +12.2 | the first is higher |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192 minus distilled-paper-4096 | v5 | 374 | +4.3 | +2.1 to +6.7 | the first is higher |  | +5.1 | +2.9 to +7.5 | the first is higher |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192 minus distilled-paper-4096 | all | 454 | +5.3 | +3.1 to +7.7 | the first is higher |  | +5.9 | +4.0 to +8.1 | the first is higher |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288 minus distilled-paper-8192 | v6 | 131 | +1.5 | +0.0 to +3.8 | cannot tell |  | +0.0 | -2.3 to +2.3 | no difference |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288 minus distilled-paper-8192 | v5 | 374 | +2.7 | +1.1 to +4.5 | the first is higher |  | +2.7 | +0.8 to +4.8 | the first is higher |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288 minus distilled-paper-8192 | all | 454 | +2.6 | +1.1 to +4.4 | the first is higher |  | +2.2 | +0.4 to +4.2 | the first is higher |
| 12,288 against 4,096 tokens, base model | base-paper-12288 minus base-paper-4096 | v6 | 131 | +0.0 | +0.0 to +0.0 | no difference |  | +0.0 | +0.0 to +0.0 | no difference |
| 12,288 against 4,096 tokens, base model | base-paper-12288 minus base-paper-4096 | v5 | 374 | +0.3 | -0.8 to +1.3 | no difference |  | +0.0 | -0.8 to +0.8 | no difference |
| 12,288 against 4,096 tokens, base model | base-paper-12288 minus base-paper-4096 | all | 454 | +0.2 | -0.7 to +1.3 | no difference |  | +0.0 | -0.7 to +0.7 | no difference |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. The paper gives no intervals. 36 intervals are looked at: 18 rows under each of the two grading rules.

## Replies with and without code

| Cell | Replies | With code | Easy, with code | Medium, with code | Hard, with code | Pass rate of replies with code |
| --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 90.1% | 99.1% | 92.9% | 83.3% | 32.3% |
| distilled-paper-4096 | 454 | 48.2% | 91.8% | 54.6% | 20.2% | 53.0% |
| base-paper-8192 | 454 | 98.9% | 99.1% | 98.6% | 99.0% | 29.6% |
| distilled-paper-8192 | 454 | 65.9% | 97.3% | 73.8% | 43.3% | 46.8% |
| base-paper-12288 | 454 | 100.0% | 100.0% | 100.0% | 100.0% | 29.3% |
| distilled-paper-12288 | 454 | 80.4% | 100.0% | 84.4% | 67.0% | 41.6% |

| Comparison | First, second | Pairs | Both hold code | First passes | Second passes | Only the second holds code | Second passes there | Only the first holds code | First passes there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain at 4,096 tokens | distilled-paper-4096, base-paper-4096 | 454 | 212 | 54.7% | 51.9% | 197 | 11.2% | 7 | 0.0% |
| the paper's gain at 8,192 tokens | distilled-paper-8192, base-paper-8192 | 454 | 297 | 47.1% | 40.7% | 152 | 7.9% | 2 | 0.0% |
| the paper's gain at 12,288 tokens | distilled-paper-12288, base-paper-12288 | 454 | 365 | 41.6% | 35.1% | 89 | 5.6% | 0 |  |
| 8,192 against 4,096 tokens, distilled model | distilled-paper-8192, distilled-paper-4096 | 454 | 219 | 54.3% | 53.0% | 0 |  | 80 | 26.2% |
| 12,288 against 8,192 tokens, distilled model | distilled-paper-12288, distilled-paper-8192 | 454 | 299 | 47.5% | 46.8% | 0 |  | 66 | 15.2% |
| 12,288 against 4,096 tokens, base model | base-paper-12288, base-paper-4096 | 454 | 409 | 32.3% | 32.3% | 0 |  | 45 | 2.2% |

A reply holds code when it has a closed fenced block inside the token limit. A pair is the same sample of the same problem in the two cells. These rows are not comparisons of the plan: the replies that reach their code are mostly the easier problems, so the rates show what the token limit cost a cell, not which model is better.

## Outcomes of the replies

| Cell | Replies | Passed | No code | Wrong answer | Runtime error | Time limit | Runner error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 29.1% | 9.9% | 41.0% | 7.0% | 11.2% | 1.8% |
| distilled-paper-4096 | 454 | 25.6% | 51.8% | 8.6% | 11.0% | 2.4% | 0.7% |
| base-paper-8192 | 454 | 29.3% | 1.1% | 48.2% | 7.7% | 11.5% | 2.2% |
| distilled-paper-8192 | 454 | 30.8% | 34.1% | 17.2% | 11.9% | 4.8% | 1.1% |
| base-paper-12288 | 454 | 29.3% | 0.0% | 48.9% | 7.5% | 12.1% | 2.2% |
| distilled-paper-12288 | 454 | 33.5% | 19.6% | 24.7% | 15.2% | 5.5% | 1.5% |

The official evaluator stops at the first failing test and names its kind; these are shares of all replies of a cell. Not a comparison of the plan.
