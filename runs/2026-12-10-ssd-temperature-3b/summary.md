# Self-distillation of the 3B model at three sampling temperatures: summary

Built by `scripts/ssd_temperature_summary.py` from the files of this study. Do not edit.

## Sampling

| Run | Temperature | Prompts | Refused | Cut off at max_tokens | Without a code fence | Kept | Completion tokens, mean | Kept reply tokens, mean | Kept replies that reason first | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample-06 | 0.6 | 2000 | 0 | 22 | 0 | 1800 | 234 | 251 | 0.0% | 240 |
| sample-10 | 1.0 | 2000 | 0 | 21 | 0 | 1800 | 240 | 259 | 0.1% | 233 |
| sample-16 | 1.6 | 2000 | 0 | 4 | 0 | 1800 | 263 | 285 | 3.8% | 242 |

Reasons first: 300 or more characters before the first code fence.

## Training

| Run | Reply tokens kept | Sequences | Epochs | Reply tokens trained | Loss, first tenth | Loss, last tenth | Seconds | Peak memory, MiB | Adapters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-06 | whole reply | 1800 | 2 | 452091 | 0.127 | 0.076 | 1465 | 5250 | temperature-06-coder-3b-1800, temperature-06-coder-3b-3600 |
| train-10 | whole reply | 1800 | 2 | 465658 | 0.177 | 0.137 | 1476 | 5196 | temperature-10-coder-3b-1800, temperature-10-coder-3b-3600 |
| train-16 | whole reply | 1800 | 2 | 512454 | 0.336 | 0.302 | 1521 | 5164 | temperature-16-coder-3b-1800, temperature-16-coder-3b-3600 |


## Pass rates on the test split, one sample, %

| Cell | Samples per problem | pass@1 | Easy | Medium | Hard | Completion tokens, mean | Cut off | Without code | Reasons first (300+ characters before the code) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 3 | 17.1 | 54.2 | 5.2 | 4.7 | 346 | 3.7% | 3.7% | 0.0% |
| t06 | 3 | 14.7 | 48.8 | 4.2 | 3.0 | 267 | 1.6% | 1.6% | 0.0% |
| t10 | 3 | 15.2 | 48.8 | 6.6 | 2.4 | 299 | 2.5% | 2.5% | 0.0% |
| t16 | 3 | 14.6 | 46.4 | 4.7 | 3.7 | 235 | 0.9% | 0.9% | 0.0% |
| base-8 | 8 | 15.5 | 50.9 | 4.9 | 3.2 | 267 | 1.5% | 1.5% | 0.0% |
| t06-8 | 8 | 14.8 | 48.2 | 4.8 | 3.2 | 266 | 1.7% | 1.7% | 0.0% |
| t10-8 | 8 | 15.5 | 50.9 | 4.8 | 3.3 | 240 | 1.0% | 1.0% | 0.0% |
| t16-8 | 8 | 13.7 | 43.5 | 5.6 | 2.7 | 215 | 0.2% | 0.2% | 0.0% |

pass@1 is the mean over problems of the share of a problem's samples whose last closed block passes every public and hidden test in the official evaluator.

## Best of 8, chosen by the public tests, %

| Cell | Problems | Chosen answer passes | One of the 8 passes |
| --- | --- | --- | --- |
| base-8 | 226 | 21.7 | 24.3 |
| t06-8 | 226 | 21.7 | 21.7 |
| t10-8 | 226 | 22.6 | 22.6 |
| t16-8 | 226 | 22.6 | 23.0 |


## Differences, points

| Comparison | Measure | Cells | Problems | Estimate | 95% interval | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| trained on replies at 0.6 against the base model | pass@1 | t06 minus base | 226 | -2.4 | -4.6 to -0.3 | the first is lower |
| trained on replies at 1.0 against the base model | pass@1 | t10 minus base | 226 | -1.9 | -4.3 to +0.3 | cannot tell |
| trained on replies at 1.6 against the base model | pass@1 | t16 minus base | 226 | -2.5 | -4.4 to -0.6 | the first is lower |
| replies at 0.6 against replies at 1.6 | pass@1 | t06 minus t16 | 226 | +0.1 | -1.6 to +1.9 | no difference |
| replies at 1.0 against replies at 1.6 | pass@1 | t10 minus t16 | 226 | +0.6 | -1.3 to +2.5 | no difference |
| best of 8, trained at 0.6 against the base model | best of 8 | t06-8 minus base-8 | 226 | +0.0 | -3.1 to +3.1 | cannot tell |
| best of 8, trained at 1.0 against the base model | best of 8 | t10-8 minus base-8 | 226 | +0.9 | -2.2 to +4.0 | cannot tell |
| best of 8, trained at 1.6 against the base model | best of 8 | t16-8 minus base-8 | 226 | +0.9 | -2.2 to +4.0 | cannot tell |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. 8 intervals are looked at.
