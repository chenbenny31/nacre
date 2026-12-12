# The 3B model, reasoning first, self-distilled: summary

Built by `scripts/ssd_reason_summary.py` from the files of this study. Do not edit.

## Sampling

| Prompts | Refused | Cut off at max_tokens | Without a code fence | Kept | Completion tokens, mean | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 2000 | 0 | 4 | 3 | 1800 | 849 | 848 |


## Training

| Run | Reply tokens kept | Sequences | Epochs | Reply tokens trained | Loss, first tenth | Loss, last tenth | Seconds | Peak memory, MiB | Adapters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-1024 | 1024 | 1800 | 2 | 1501012 | 0.408 | 0.363 | 2472 | 5431 | reason-1024-coder-3b-1800, reason-1024-coder-3b-3600 |
| train-256 | 256 | 1800 | 2 | 460800 | 0.483 | 0.393 | 1476 | 5079 | reason-256-coder-3b-1800, reason-256-coder-3b-3600 |
| train-512 | 512 | 1800 | 2 | 921589 | 0.446 | 0.381 | 1916 | 5180 | reason-512-coder-3b-1800, reason-512-coder-3b-3600 |
| train-dose | whole reply | 1800 | 8 | 1591442 | 0.397 | 0.198 | 10248 | 6112 | reason-dose-coder-3b-1800, reason-dose-coder-3b-3600, reason-dose-coder-3b-5400, reason-dose-coder-3b-7200, reason-dose-coder-3b-9000, reason-dose-coder-3b-10800, reason-dose-coder-3b-12600, reason-dose-coder-3b-14400 |
| train-full | whole reply | 1800 | 2 | 1591442 | 0.408 | 0.363 | 2563 | 6112 | reason-full-coder-3b-1800, reason-full-coder-3b-3600 |


## Pass rates on the test split, one sample, %

| Cell | Samples per problem | pass@1 | Easy | Medium | Hard | Completion tokens, mean | Cut off | Without code | Reasons first (300+ characters before the code) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 3 | 16.7 | 54.8 | 4.2 | 4.0 | 354 | 3.8% | 3.8% | 0.0% |
| base-reason | 3 | 14.0 | 50.0 | 3.8 | 1.0 | 994 | 1.3% | 0.7% | 99.6% |
| full | 3 | 14.9 | 50.0 | 4.7 | 2.4 | 965 | 1.8% | 1.2% | 99.4% |
| r1024 | 3 | 13.7 | 48.2 | 4.7 | 0.7 | 982 | 2.7% | 2.4% | 99.6% |
| r512 | 3 | 13.7 | 47.6 | 3.8 | 1.7 | 976 | 1.6% | 1.2% | 99.4% |
| r256 | 3 | 14.3 | 48.8 | 4.7 | 1.7 | 1091 | 1.6% | 0.9% | 99.3% |
| dose1 | 3 | 15.6 | 52.4 | 6.1 | 1.7 | 907 | 1.9% | 1.6% | 99.4% |
| dose2 | 3 | 13.7 | 48.2 | 4.2 | 1.0 | 936 | 1.9% | 1.8% | 99.6% |
| dose4 | 3 | 13.6 | 46.4 | 5.2 | 1.0 | 891 | 0.9% | 0.7% | 99.1% |
| dose8 | 3 | 14.0 | 47.6 | 4.7 | 1.7 | 867 | 0.6% | 0.6% | 98.8% |
| main-adapter | 3 | 16.2 | 51.8 | 5.6 | 3.7 | 238 | 1.0% | 1.0% | 0.0% |
| base-hot | 3 | 15.0 | 48.8 | 5.6 | 2.7 | 236 | 0.6% | 0.6% | 0.0% |
| full-hot | 3 | 14.5 | 50.0 | 4.7 | 1.3 | 808 | 0.3% | 0.3% | 99.4% |
| base-8 | 8 | 15.4 | 50.4 | 4.9 | 3.2 | 269 | 1.6% | 1.6% | 0.0% |
| base-reason-8 | 8 | 13.6 | 46.4 | 5.1 | 1.0 | 940 | 0.9% | 0.5% | 99.1% |
| full-8 | 8 | 13.9 | 47.5 | 5.1 | 1.3 | 863 | 0.9% | 0.8% | 99.2% |

pass@1 is the mean over problems of the share of a problem's samples whose last closed block passes every public and hidden test in the official evaluator.

## Best of 8, chosen by the public tests, %

| Cell | Problems | Chosen answer passes | One of the 8 passes |
| --- | --- | --- | --- |
| base-8 | 226 | 22.1 | 24.8 |
| base-reason-8 | 226 | 23.0 | 25.2 |
| full-8 | 226 | 22.1 | 24.3 |


## Differences, points

| Comparison | Measure | Cells | Problems | Estimate | 95% interval | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| trained on its reasoning against the base model | pass@1 | full minus base | 226 | -1.8 | -4.6 to +1.0 | cannot tell |
| trained against asked to reason | pass@1 | full minus base-reason | 226 | +0.9 | -1.0 to +2.9 | no difference |
| asked to reason against the base model | pass@1 | base-reason minus base | 226 | -2.7 | -5.5 to -0.0 | the first is lower |
| whole replies against the first 1024 tokens | pass@1 | full minus r1024 | 226 | +1.2 | -0.4 to +2.9 | no difference |
| whole replies against the first 512 tokens | pass@1 | full minus r512 | 226 | +1.2 | -0.4 to +2.9 | no difference |
| whole replies against the first 256 tokens | pass@1 | full minus r256 | 226 | +0.6 | -1.5 to +2.7 | no difference |
| eight passes against one | pass@1 | dose8 minus dose1 | 226 | -1.6 | -4.3 to +1.0 | cannot tell |
| four passes against one | pass@1 | dose4 minus dose1 | 226 | -2.1 | -4.7 to +0.4 | cannot tell |
| the paper's decoding | pass@1 | full-hot minus base-hot | 226 | -0.6 | -3.1 to +1.9 | cannot tell |
| trained on its reasoning against the main study's adapter | pass@1 | full minus main-adapter | 226 | -1.3 | -4.3 to +1.6 | cannot tell |
| best of 8 | best of 8 | full-8 minus base-8 | 226 | +0.0 | -3.1 to +3.1 | cannot tell |
| best of 8 | best of 8 | base-reason-8 minus base-8 | 226 | +0.9 | -2.2 to +4.0 | cannot tell |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. 12 intervals are looked at.

## pass@1 at smaller token limits, %

| Cell | 256 tokens | 512 tokens | 1,024 tokens | 2,048 tokens |
| --- | --- | --- | --- | --- |
| base | 16.4 | 16.7 | 16.7 | 16.7 |
| base-reason | 0.0 | 4.0 | 13.1 | 14.0 |
| full | 0.0 | 4.0 | 13.3 | 14.9 |
| dose8 | 0.0 | 5.0 | 13.4 | 14.0 |

Each saved reply is cut to its first tokens and the last closed block inside the cut is graded; a reply that ends before the limit keeps its result. Not regenerated.
