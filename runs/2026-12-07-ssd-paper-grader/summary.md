# Self-distillation check summary

Built by `scripts/ssd_summary.py` from the CSV files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-07T22:35:23+00:00
commit: 07dbe309f0fe8231460f6caaceea8f43036818e1
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3671 MiB
served_adapters: none
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
paper_code: https://github.com/apple/ml-ssd 2637d2021f1bc523385b48a1f88ea9aa4812b0a9
sha256 evaluation/benchmark.py: 20487523b0f5831590f9ed00b2105443feac2635ccdb6a161e6af39ec7ea31b6
sha256 evaluation/livecodebench_utils.py: 44a6c24188c789af5f61cdc7be04daf8b0ce981309ac1ee510dfafc0fb703ecf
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
| base-paper-4096 | 29.8 |  |  |  | 33.2 |  |  |  | 32.8 | 29.8 | 31.8 | 31.7 |
| distilled-paper-4096 | 24.4 |  |  |  | 29.7 |  |  |  | 28.9 | 19.1 | 25.7 | 24.7 |
| base-paper-8192 | 29.8 |  |  |  | 33.7 |  |  |  | 33.3 | 29.8 | 32.1 | 31.9 |
| distilled-paper-8192 | 35.1 |  |  |  | 36.4 |  |  |  | 36.8 | 29.0 | 32.1 | 32.2 |
| base-paper-12288 | 29.8 | 34.0 |  | 41.0 | 34.0 | 34.3 |  | 45.4 | 33.5 | 29.8 | 32.4 | 32.2 |
| distilled-paper-12288 | 36.6 | 41.5 |  | 56.8 | 40.1 | 45.7 |  | 61.9 | 40.3 | 29.8 | 35.3 | 35.0 |

v6 is the 131 problems of February to May 2025 and v5 the 374 of August 2024 to February 2025, as in the paper; the two share February 2025. pass@1 is the mean over problems of the share of a problem's samples that pass every hidden test in the grader of the paper's code (apple/ml-ssd, `evaluation/`), which has one time limit for all tests of a reply together. pass@5 is the chance that one of 5 of a problem's samples passes. The paper columns are its Table 2, where a cell stands for one of its rows. The code graded is the last closed fenced block of a reply, the paper's rule; the "first block" columns grade the first one instead, which differs when a reply repeats itself.

## Pass@1 by difficulty, %

| Cell | Split | Easy | Medium | Hard | Easy, n | Medium, n | Hard, n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | v6 | 67.7 | 28.2 | 11.5 | 31 | 39 | 61 |
| base-paper-4096 | v5 | 83.7 | 27.6 | 9.0 | 92 | 116 | 166 |
| distilled-paper-4096 | v6 | 64.5 | 28.2 | 1.6 | 31 | 39 | 61 |
| distilled-paper-4096 | v5 | 80.4 | 26.7 | 3.6 | 92 | 116 | 166 |
| base-paper-8192 | v6 | 67.7 | 28.2 | 11.5 | 31 | 39 | 61 |
| base-paper-8192 | v5 | 84.8 | 28.4 | 9.0 | 92 | 116 | 166 |
| distilled-paper-8192 | v6 | 74.2 | 38.5 | 13.1 | 31 | 39 | 61 |
| distilled-paper-8192 | v5 | 81.5 | 35.3 | 12.0 | 92 | 116 | 166 |
| base-paper-12288 | v6 | 67.7 | 28.2 | 11.5 | 31 | 39 | 61 |
| base-paper-12288 | v5 | 85.9 | 28.4 | 9.0 | 92 | 116 | 166 |
| distilled-paper-12288 | v6 | 77.4 | 41.0 | 13.1 | 31 | 39 | 61 |
| distilled-paper-12288 | v5 | 84.8 | 40.5 | 15.1 | 92 | 116 | 166 |

## Differences, pass@1 points

| Comparison | Cells | Split | Problems | Estimate | 95% interval | Reading | Paper | First block: estimate | First block: 95% interval | First block: reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | v6 | 131 | -5.3 | -12.2 to +0.8 | cannot tell | 7.5 | -10.7 | -16.8 to -4.6 | the first is lower |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | v5 | 374 | -3.5 | -7.8 to +0.8 | cannot tell | 11.4 | -6.1 | -10.4 to -1.9 | the first is lower |
| the paper's gain at 4,096 tokens | distilled-paper-4096 minus base-paper-4096 | all | 454 | -4.0 | -7.7 to -0.2 | the first is lower |  | -7.0 | -10.8 to -3.3 | the first is lower |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | v6 | 131 | +5.3 | -2.3 to +12.2 | cannot tell | 7.5 | -0.8 | -7.6 to +6.1 | cannot tell |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | v5 | 374 | +2.7 | -1.9 to +7.2 | cannot tell | 11.4 | +0.0 | -4.5 to +4.8 | cannot tell |
| the paper's gain at 8,192 tokens | distilled-paper-8192 minus base-paper-8192 | all | 454 | +3.5 | -0.4 to +7.5 | cannot tell |  | +0.2 | -4.0 to +4.4 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | v6 | 131 | +6.9 | -0.8 to +14.5 | cannot tell | 7.5 | +0.0 | -7.6 to +6.9 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | v5 | 374 | +6.1 | +1.6 to +10.7 | the first is higher | 11.4 | +2.9 | -1.9 to +8.0 | cannot tell |
| the paper's gain at 12,288 tokens | distilled-paper-12288 minus base-paper-12288 | all | 454 | +6.8 | +2.9 to +10.8 | the first is higher |  | +2.9 | -1.3 to +7.0 | cannot tell |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. The paper gives no intervals. 18 intervals are looked at: 9 rows under each of the two grading rules.

## Replies with and without code

| Cell | Replies | With code | Easy, with code | Medium, with code | Hard, with code | Pass rate of replies with code |
| --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 90.1% | 99.1% | 92.9% | 83.3% | 36.4% |
| distilled-paper-4096 | 454 | 48.2% | 91.8% | 54.6% | 20.2% | 59.8% |
| base-paper-8192 | 454 | 98.9% | 99.1% | 98.6% | 99.0% | 33.6% |
| distilled-paper-8192 | 454 | 65.9% | 97.3% | 73.8% | 43.3% | 55.9% |
| base-paper-12288 | 454 | 100.0% | 100.0% | 100.0% | 100.0% | 33.5% |
| distilled-paper-12288 | 454 | 80.4% | 100.0% | 84.4% | 67.0% | 50.1% |

| Comparison | First, second | Pairs | Both hold code | First passes | Second passes | Only the second holds code | Second passes there | Only the first holds code | First passes there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain at 4,096 tokens | distilled-paper-4096, base-paper-4096 | 454 | 212 | 61.3% | 55.7% | 197 | 15.7% | 7 | 14.3% |
| the paper's gain at 8,192 tokens | distilled-paper-8192, base-paper-8192 | 454 | 297 | 56.2% | 45.8% | 152 | 9.9% | 2 | 0.0% |
| the paper's gain at 12,288 tokens | distilled-paper-12288, base-paper-12288 | 454 | 365 | 50.1% | 40.0% | 89 | 6.7% | 0 |  |

A reply holds code when it has a closed fenced block inside the token limit. A pair is the same sample of the same problem in the two cells. These rows are not comparisons of the plan: the replies that reach their code are mostly the easier problems, so the rates show what the token limit cost a cell, not which model is better.

## Outcomes of the replies

| Cell | Replies | Passed | No code | Wrong answer | Runtime error | Time limit | Runner error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 32.8% | 9.9% | 40.7% | 4.6% | 11.9% | 0.0% |
| distilled-paper-4096 | 454 | 28.9% | 51.8% | 10.1% | 7.7% | 1.5% | 0.0% |
| base-paper-8192 | 454 | 33.3% | 1.1% | 48.0% | 5.1% | 12.6% | 0.0% |
| distilled-paper-8192 | 454 | 36.8% | 34.1% | 18.1% | 8.1% | 2.9% | 0.0% |
| base-paper-12288 | 454 | 33.5% | 0.0% | 48.9% | 5.3% | 12.3% | 0.0% |
| distilled-paper-12288 | 454 | 40.3% | 19.6% | 25.8% | 9.9% | 4.4% | 0.0% |

The paper's grader stops at the first failing test. For a function problem it does not tell a raised error from a wrong value, so both are wrong answers here; these are shares of all replies of a cell. Not a comparison of the plan.

## The two graders on the same replies

| Cell | Replies | Pass, official evaluator | Pass, paper's grader | Pass in both | Pass only in the paper's grader | What the official evaluator said of those | Pass only in the official evaluator | What the paper's grader said of those |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 29.1% | 32.8% | 130 | 19 | runtime error 8, time limit 8, runner error 2, wrong answer 1 | 2 | runtime error 2 |
| distilled-paper-4096 | 454 | 25.6% | 28.9% | 115 | 16 | runtime error 7, time limit 6, runner error 2, wrong answer 1 | 1 | runtime error 1 |
| base-paper-8192 | 454 | 29.3% | 33.3% | 131 | 20 | time limit 9, runtime error 7, runner error 3, wrong answer 1 | 2 | runtime error 2 |
| distilled-paper-8192 | 454 | 30.8% | 36.8% | 139 | 28 | time limit 13, runtime error 11, runner error 3, wrong answer 1 | 1 | runtime error 1 |
| base-paper-12288 | 454 | 29.3% | 33.5% | 131 | 21 | runtime error 9, time limit 9, runner error 2, wrong answer 1 | 2 | runtime error 2 |
| distilled-paper-12288 | 454 | 33.5% | 40.3% | 151 | 32 | runtime error 14, time limit 13, runner error 4, wrong answer 1 | 1 | runtime error 1 |

| Cell | Problem style | Replies | Pass, official evaluator | Pass, paper's grader |
| --- | --- | --- | --- | --- |
| base-paper-4096 | stdin | 287 | 30.3% | 33.8% |
| base-paper-4096 | functional | 167 | 26.9% | 31.1% |
| distilled-paper-4096 | stdin | 287 | 23.7% | 26.1% |
| distilled-paper-4096 | functional | 167 | 28.7% | 33.5% |
| base-paper-8192 | stdin | 287 | 30.7% | 34.5% |
| base-paper-8192 | functional | 167 | 26.9% | 31.1% |
| distilled-paper-8192 | stdin | 287 | 28.2% | 33.8% |
| distilled-paper-8192 | functional | 167 | 35.3% | 41.9% |
| base-paper-12288 | stdin | 287 | 30.7% | 34.8% |
| base-paper-12288 | functional | 167 | 26.9% | 31.1% |
| distilled-paper-12288 | stdin | 287 | 31.0% | 38.0% |
| distilled-paper-12288 | functional | 167 | 37.7% | 44.3% |

The official evaluator runs the public and the hidden tests with a time limit for each test. The paper's grader (apple/ml-ssd, `evaluation/livecodebench_utils.py`) runs the hidden tests only, with one time limit for all of them together, its own list of imports and its own reading of a function problem's inputs. Both grade the last closed block of the same reply. 0 problems hold their hidden tests as plain JSON, which the paper's decoder does not read; they are read as JSON here.

| Cell | Replies | Replies with more than two blocks | Pass, last block | Pass, second block |
| --- | --- | --- | --- | --- |
| base-paper-4096 | 454 | 0 | 32.8% | 32.8% |
| distilled-paper-4096 | 454 | 0 | 28.9% | 28.9% |
| base-paper-8192 | 454 | 0 | 33.3% | 33.3% |
| distilled-paper-8192 | 454 | 0 | 36.8% | 36.8% |
| base-paper-12288 | 454 | 0 | 33.5% | 33.5% |
| distilled-paper-12288 | 454 | 0 | 40.3% | 40.3% |

Both columns are the paper's grader. The second block, or the only one, is what a reply closed at two blocks would have had graded, as in the earlier sessions; the paper's code grades the last block of the whole reply.
