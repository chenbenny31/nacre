# Self-distillation check summary

Built by `scripts/ssd_summary.py` from the CSV files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-08T04:50:12+00:00
commit: 07dbe309f0fe8231460f6caaceea8f43036818e1
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 2130 MiB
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
| base | qwen3-4b | base | paper | 0.7 | 20 | 0.8 | 131 | 1 | 0.8% | 0.0% | 0.0% | 2.5 | 2338 | 1069.9 |
| distilled | simplesd-4b | base | paper | 1.1 | 20 | 0.8 | 131 | 1 | 96.2% | 0.0% | 19.8% | 24.4 | 11933 | 20039.3 |

## Pass rates, %

| Cell | v6 pass@1 | paper | v6 pass@5 | paper | v5 pass@1 | paper | v5 pass@5 | paper | All problems pass@1 | First block: v6 pass@1 | First block: v5 pass@1 | First block: all pass@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 31.3 | 34.0 |  | 41.0 | 33.3 | 34.3 |  | 45.4 | 31.3 | 29.8 | 31.4 | 29.8 |
| distilled | 38.2 | 41.5 |  | 56.8 | 37.3 | 45.7 |  | 61.9 | 38.2 | 32.8 | 33.3 | 32.8 |

v6 is the 131 problems of February to May 2025 and v5 the 374 of August 2024 to February 2025, as in the paper; the two share February 2025. pass@1 is the mean over problems of the share of a problem's samples that pass every hidden test in the grader of the paper's code (apple/ml-ssd, `evaluation/`), which has one time limit for all tests of a reply together. pass@5 is the chance that one of 5 of a problem's samples passes. The paper columns are its Table 2, where a cell stands for one of its rows. The code graded is the last closed fenced block of a reply, the paper's rule; the "first block" columns grade the first one instead, which differs when a reply repeats itself.

## Pass@1 by difficulty, %

| Cell | Split | Easy | Medium | Hard | Easy, n | Medium, n | Hard, n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | v6 | 74.2 | 28.2 | 11.5 | 31 | 39 | 61 |
| base | v5 | 84.6 | 14.3 | 16.7 | 13 | 14 | 24 |
| distilled | v6 | 80.6 | 46.2 | 11.5 | 31 | 39 | 61 |
| distilled | v5 | 92.3 | 35.7 | 8.3 | 13 | 14 | 24 |

## Differences, pass@1 points

| Comparison | Cells | Split | Problems | Estimate | 95% interval | Reading | Paper | First block: estimate | First block: 95% interval | First block: reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain | distilled minus base | v6 | 131 | +6.9 | +0.0 to +13.7 | cannot tell | 7.5 | +3.1 | -5.3 to +10.7 | cannot tell |
| the paper's gain | distilled minus base | v5 | 51 | +3.9 | -5.9 to +15.7 | cannot tell | 11.4 | +2.0 | -9.8 to +13.7 | cannot tell |
| the paper's gain | distilled minus base | all | 131 | +6.9 | +0.0 to +13.7 | cannot tell |  | +3.1 | -5.3 to +10.7 | cannot tell |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. The paper gives no intervals. 6 intervals are looked at: 3 rows under each of the two grading rules.

## Replies with and without code

| Cell | Replies | With code | Easy, with code | Medium, with code | Hard, with code | Pass rate of replies with code |
| --- | --- | --- | --- | --- | --- | --- |
| base | 131 | 100.0% | 100.0% | 100.0% | 100.0% | 31.3% |
| distilled | 131 | 80.2% | 96.8% | 84.6% | 68.9% | 47.6% |

| Comparison | First, second | Pairs | Both hold code | First passes | Second passes | Only the second holds code | Second passes there | Only the first holds code | First passes there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's gain | distilled, base | 131 | 105 | 47.6% | 36.2% | 26 | 11.5% | 0 |  |

A reply holds code when it has a closed fenced block inside the token limit. A pair is the same sample of the same problem in the two cells. These rows are not comparisons of the plan: the replies that reach their code are mostly the easier problems, so the rates show what the token limit cost a cell, not which model is better.

## Outcomes of the replies

| Cell | Replies | Passed | No code | Wrong answer | Runtime error | Time limit | Runner error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 131 | 31.3% | 0.0% | 51.9% | 9.2% | 7.6% | 0.0% |
| distilled | 131 | 38.2% | 19.8% | 31.3% | 7.6% | 3.1% | 0.0% |

The paper's grader stops at the first failing test. For a function problem it does not tell a raised error from a wrong value, so both are wrong answers here; these are shares of all replies of a cell. Not a comparison of the plan.

## The two graders on the same replies

| Cell | Replies | Pass, official evaluator | Pass, paper's grader | Pass in both | Pass only in the paper's grader | What the official evaluator said of those | Pass only in the official evaluator | What the paper's grader said of those |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 131 | 30.5% | 31.3% | 37 | 4 | time limit 3, wrong answer 1 | 3 | runtime error 3 |
| distilled | 131 | 37.4% | 38.2% | 49 | 1 | time limit 1 | 0 |  |

| Cell | Problem style | Replies | Pass, official evaluator | Pass, paper's grader |
| --- | --- | --- | --- | --- |
| base | stdin | 82 | 35.4% | 36.6% |
| base | functional | 49 | 22.4% | 22.4% |
| distilled | stdin | 82 | 39.0% | 39.0% |
| distilled | functional | 49 | 34.7% | 36.7% |

The official evaluator runs the public and the hidden tests with a time limit for each test. The paper's grader (apple/ml-ssd, `evaluation/livecodebench_utils.py`) runs the hidden tests only, with one time limit for all of them together, its own list of imports and its own reading of a function problem's inputs. Both grade the last closed block of the same reply. 0 problems hold their hidden tests as plain JSON, which the paper's decoder does not read; they are read as JSON here.

| Cell | Replies | Replies with more than two blocks | Pass, last block | Pass, second block |
| --- | --- | --- | --- | --- |
| base | 131 | 39 | 31.3% | 31.3% |
| distilled | 131 | 89 | 38.2% | 36.6% |

Both columns are the paper's grader. The second block, or the only one, is what a reply closed at two blocks would have had graded, as in the earlier sessions; the paper's code grades the last block of the whole reply.
