# Where the 4B self-distillation gain comes from

Built by `scripts/ssd_stopping.py summary` from the files of this session. Do not edit. 131 problems, one saved reply a model.

## End-token probability where the base model's replies ended

| Model | Sampling | Median | Mean | Under 0.1, of 131 |
| --- | --- | --- | --- | --- |
| base | temperature 1 | 1 | 0.987 | 1 |
| base | recipe's training | 1 | 0.986 | 1 |
| distilled | temperature 1 | 9.29e-05 | 0.020 | 124 |
| distilled | its evaluation | 0 | 0.017 | 122 |

## Stopping

| Text | Stopping | Pass rate, % | Tokens, mean |
| --- | --- | --- | --- |
| base | own | 31.3 | 2,337 |
| base | base model's, computed | 31.3 | 2,337 |
| distilled | own | 38.2 | 11,933 |
| distilled | base model's, computed | 38.2 | 6,954 |
| base | after the first block | 29.8 |  |
| distilled | after the first block | 32.8 |  |

## Swap, first code block, 105 problems, 4 samples, pass rate %

| Reasoning by | Code by base | Code by distilled |
| --- | --- | --- |
| base | 36.7 | 39.8 |
| distilled | 41.7 | 39.8 |

## Differences, points

| Comparison | Estimate | 95% interval |
| --- | --- | --- |
| total gain: distilled minus base | +6.9 | +0.0 to +14.5 |
| gain left with the base model's stopping | +6.9 | +0.0 to +13.7 |
| gain lost with the base model's stopping | +0.0 | -2.3 to +2.3 |
| distilled model's reasoning, writers averaged | +2.5 | -4.4 to +9.8 |
| distilled model writes, reasonings averaged | +0.6 | -2.6 to +4.0 |

Problems are resampled 10,000 times. 5 intervals are looked at here.

## The untrained base model without the chat format

| Cell | Pass rate, % | First block, % | Tokens, mean | No closed block | Opens with "We are given", % |
| --- | --- | --- | --- | --- | --- |
| base, chat format | 31.3 | 29.8 | 1,954 | 0 | 0.0 |
| base, bare prompt | 35.9 | 33.6 | 7,778 | 50 | 92.4 |
| distilled, chat format | 36.6 | 32.8 | 6,549 | 26 | 67.2 |

| Comparison, points | Estimate | 95% interval |
| --- | --- | --- |
| base: bare minus chat | +4.6 | -1.5 to +10.7 |
| bare base minus distilled | -0.8 | -6.9 to +5.3 |

Every reply counts as closed at its second closed code block. 2 more intervals.

## Pass rate by token limit, %

Computed after the run, from the same replies cut at each limit. Not tested.

| Cell | 1,024 | 2,048 | 4,096 | 6,144 | 8,192 | 10,240 | 12,288 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base, chat format | 27.5 | 31.3 | 31.3 | 31.3 | 31.3 | 31.3 | 31.3 |
| base, bare prompt | 16.8 | 23.7 | 27.5 | 30.5 | 32.8 | 34.4 | 35.9 |
| distilled, chat format | 16.0 | 23.7 | 29.8 | 32.8 | 34.4 | 35.1 | 36.6 |
