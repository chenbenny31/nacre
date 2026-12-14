# Self-distillation of Qwen3-1.7B, thinking: summary

Built by `scripts/ssd_think_summary.py` from the files of this study. Do not edit.

# Gate

## Pass rates on the test split, one sample, %

| Cell | Samples per problem | pass@1 | Easy | Medium | Hard | Completion tokens, mean | Cut off | Without code | Reasons first (300+ characters before the code) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 3 | 18.7 | 63.1 | 9.9 | 0.0 | 7153 | 76.8% | 76.5% | 100.0% |
| base-direct | 3 | 15.0 | 48.8 | 5.2 | 3.0 | 1227 | 11.7% | 11.7% | 0.0% |

pass@1 is the mean over problems of the share of a problem's samples whose last closed block passes every public and hidden test in the official evaluator.

## Differences, points

| Comparison | Measure | Cells | Problems | Estimate | 95% interval | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| thinking against answering directly | pass@1 | base minus base-direct | 226 | +3.7 | -0.1 to +7.5 | cannot tell |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. 1 intervals are looked at.

Thinking and speed:

| Cell | max_tokens | Replies | Close their thinking | Completion tokens, mean | Generation, s | Tokens per second |
| --- | --- | --- | --- | --- | --- | --- |
| base | 8192 | 678 | 24.8% | 7153 | 6290 | 771 |
| base-direct | 8192 | 678 | 0.0% | 1227 | 969 | 858 |


