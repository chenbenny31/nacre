# Self-distillation of the 3B model on its passing replies: summary

Built by `scripts/ssd_verified_summary.py` from the files of this study. Do not edit.

## Harvest and training sets

| Run | Problems | Samples | Samples passing | Problems with a pass | With a pass: easy / medium / hard | Problems overlapping dev or test | Training replies | Training problems | Training replies: easy / medium / hard | Training replies that reason first |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-plain | 777 | 3108 | 636 | 238 | 173 of 251 / 61 of 297 / 4 of 229 | 0 | 608 | 238 | 474 / 127 / 7 | 0.0% |
| train-reason | 777 | 3108 | 616 | 229 | 174 of 251 / 51 of 297 / 4 of 229 | 0 | 608 | 229 | 490 / 111 / 7 | 98.0% |

A reply passes when its last closed block passes every public and hidden test in the official evaluator. At most 4 distinct programs a problem; problems whose statement overlaps a dev or test problem are left out.

## Training

| Run | Reply tokens kept | Sequences | Epochs | Reply tokens trained | Loss, first tenth | Loss, last tenth | Seconds | Peak memory, MiB | Adapters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-plain | whole reply | 608 | 2 | 67081 | 0.129 | 0.091 | 328 | 4590 | verified-plain-coder-3b-608, verified-plain-coder-3b-1216 |
| train-reason | whole reply | 608 | 2 | 397804 | 0.255 | 0.151 | 627 | 5074 | verified-reason-coder-3b-608, verified-reason-coder-3b-1216 |


## Pass rates on the test split, one sample, %

| Cell | Samples per problem | pass@1 | Easy | Medium | Hard | Completion tokens, mean | Cut off | Without code | Reasons first (300+ characters before the code) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 3 | 16.7 | 52.4 | 5.2 | 4.7 | 347 | 3.7% | 3.7% | 0.0% |
| base-reason | 3 | 14.5 | 51.2 | 4.2 | 1.0 | 990 | 1.3% | 0.9% | 99.6% |
| vreason | 3 | 15.5 | 53.0 | 6.1 | 1.0 | 1014 | 2.5% | 1.6% | 99.4% |
| vplain | 3 | 17.1 | 52.4 | 6.1 | 5.1 | 252 | 1.5% | 1.5% | 0.0% |
| base-8 | 8 | 15.2 | 50.7 | 4.2 | 3.0 | 258 | 1.3% | 1.3% | 0.0% |
| vreason-8 | 8 | 14.4 | 48.9 | 5.5 | 1.4 | 946 | 1.7% | 1.2% | 99.5% |
| vplain-8 | 8 | 16.2 | 51.3 | 5.8 | 3.8 | 232 | 0.7% | 0.7% | 0.0% |

pass@1 is the mean over problems of the share of a problem's samples whose last closed block passes every public and hidden test in the official evaluator.

## Best of 8, chosen by the public tests, %

| Cell | Problems | Chosen answer passes | One of the 8 passes |
| --- | --- | --- | --- |
| base-8 | 226 | 22.6 | 23.9 |
| vreason-8 | 226 | 21.7 | 23.5 |
| vplain-8 | 226 | 23.9 | 23.9 |


## Differences, points

| Comparison | Measure | Cells | Problems | Estimate | 95% interval | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| trained on its passing reasoning against the base model | pass@1 | vreason minus base | 226 | -1.2 | -4.3 to +1.9 | cannot tell |
| trained on its passing reasoning against asked to reason | pass@1 | vreason minus base-reason | 226 | +1.0 | -0.7 to +2.9 | no difference |
| trained on its passing plain replies against the base model | pass@1 | vplain minus base | 226 | +0.4 | -1.9 to +2.8 | no difference |
| passing reasoning against passing plain replies | pass@1 | vreason minus vplain | 226 | -1.6 | -4.7 to +1.3 | cannot tell |
| best of 8, passing reasoning against the base model | best of 8 | vreason-8 minus base-8 | 226 | -0.9 | -4.0 to +2.2 | cannot tell |
| best of 8, passing plain replies against the base model | best of 8 | vplain-8 minus base-8 | 226 | +1.3 | -1.3 to +4.0 | cannot tell |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. 6 intervals are looked at.
