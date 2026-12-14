# 3B supervision study: exploratory analyses

Built by `scripts/ssd_supervision_explore.py` from the main run's sample files and two earlier sets of base samples. Do not edit. None of this was registered before the run; the registered results are in `../main/summary.md`. Pass@1 in %, differences in points; conditions are the mean over their 10 seeds.

## Problems grouped by independent base samples

The main run's table by base success groups problems on the base cell it then compares against, so it carries regression to the mean. Here the groups come from base samples drawn before the main run: 4 at 0.8 on the 777 earlier problems (`runs/2026-12-10-ssd-verified-3b/harvest/plain`) and 3 seeds of 8 at 0.6 on the 226 test problems (`runs/2026-12-04-eval-test`, base best of 8).

| Set | Group | Problems | Earlier base pass share | base | A | B | C | D | E | C minus base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 777 earlier problems | base never passed | 539 | 0.0 | 2.4 | 2.1 | 2.9 | 2.4 | 1.4 | 1.3 | +0.0 |
| 777 earlier problems | base passed at most half | 103 | 34.5 | 42.1 | 43.6 | 45.9 | 48.9 | 20.5 | 19.6 | +6.8 |
| 777 earlier problems | base passed more than half | 135 | 91.5 | 90.6 | 92.5 | 93.7 | 93.8 | 49.4 | 51.3 | +3.2 |
| 226 test problems | base never passed | 167 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | +0.0 |
| 226 test problems | base passed at most half | 29 | 27.0 | 32.2 | 29.7 | 31.1 | 21.6 | 11.6 | 14.1 | -10.6 |
| 226 test problems | base passed more than half | 30 | 88.1 | 95.6 | 87.2 | 88.8 | 87.9 | 30.0 | 30.8 | -7.7 |


## By difficulty and problem style

| Set | Problems of | Problems | base | A | B | C | D | E | C minus base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 777 earlier problems | easy | 251 | 53.3 | 55.1 | 56.7 | 57.5 | 29.7 | 28.6 | +4.3 |
| 777 earlier problems | medium | 297 | 13.9 | 13.4 | 14.6 | 14.4 | 6.9 | 8.0 | +0.5 |
| 777 earlier problems | hard | 229 | 1.6 | 1.3 | 1.6 | 1.3 | 0.2 | 0.4 | -0.3 |
| 777 earlier problems | functional | 336 | 30.6 | 31.0 | 32.0 | 31.6 | 18.7 | 20.6 | +1.1 |
| 777 earlier problems | stdin | 441 | 17.2 | 17.5 | 18.5 | 19.0 | 7.4 | 6.2 | +1.8 |
| 226 test problems | easy | 56 | 53.0 | 47.3 | 47.4 | 45.2 | 19.0 | 21.0 | -7.8 |
| 226 test problems | medium | 71 | 5.2 | 7.0 | 7.6 | 6.3 | 0.8 | 0.9 | +1.2 |
| 226 test problems | hard | 99 | 4.7 | 3.3 | 3.9 | 2.9 | 1.2 | 1.1 | -1.8 |
| 226 test problems | functional | 91 | 9.2 | 8.5 | 7.4 | 8.2 | 4.5 | 5.6 | -0.9 |
| 226 test problems | stdin | 135 | 22.0 | 20.0 | 21.5 | 18.6 | 6.2 | 6.2 | -3.3 |


## Three exploratory intervals, 95%

10,000 resamples. Seeds are drawn once per resample and used on both sets; problems are drawn apart. The second row swaps in the base run of the revised gate B (`../pilot-early/`), same seed and settings.

| Comparison | Estimate | 95% interval | Reading |
| --- | --- | --- | --- |
| C minus base, earlier problems (the registered primary, again) | +1.5 | +0.1 to +2.8 | higher |
| C minus the revised gate B's base run, earlier problems | +1.1 | -0.3 to +2.6 | no difference |
| C minus base on the earlier problems, minus the same on the test problems | +3.8 | +1.3 to +6.7 | higher |


## Reply lengths

Completion tokens of every sample. Finished means the reply stopped before 4,096 tokens.

| Set | Condition | Samples | Median | Mean | Mean, finished | Cut off, % |
| --- | --- | --- | --- | --- | --- | --- |
| 777 earlier problems | base | 2331 | 160 | 247 | 180 | 1.7 |
| 777 earlier problems | A | 23310 | 115 | 167 | 132 | 0.9 |
| 777 earlier problems | B | 23310 | 121 | 178 | 140 | 1.0 |
| 777 earlier problems | C | 23310 | 119 | 174 | 140 | 0.9 |
| 777 earlier problems | D | 23310 | 78 | 343 | 95 | 6.2 |
| 777 earlier problems | E | 23310 | 93 | 504 | 110 | 9.9 |
| 226 test problems | base | 678 | 187 | 324 | 203 | 3.1 |
| 226 test problems | A | 6780 | 130 | 220 | 149 | 1.8 |
| 226 test problems | B | 6780 | 138 | 228 | 157 | 1.8 |
| 226 test problems | C | 6780 | 136 | 243 | 156 | 2.2 |
| 226 test problems | D | 6780 | 82 | 404 | 100 | 7.6 |
| 226 test problems | E | 6780 | 106 | 571 | 124 | 11.3 |


## Outcomes on the earlier problems, % of samples

| Condition | Samples | passed | wrong_answer | runtime | timeout | no_code |
| --- | --- | --- | --- | --- | --- | --- |
| base | 2331 | 23.0 | 55.0 | 15.2 | 5.1 | 1.7 |
| A | 23310 | 23.3 | 57.5 | 12.8 | 5.5 | 0.9 |
| B | 23310 | 24.4 | 55.7 | 12.8 | 6.1 | 1.0 |
| C | 23310 | 24.5 | 56.2 | 13.0 | 5.4 | 0.9 |
| D | 23310 | 12.3 | 62.4 | 16.9 | 2.3 | 6.2 |
| E | 23310 | 12.4 | 62.4 | 13.5 | 1.8 | 9.9 |


## How D and E fail on the problems C solves

The 190 earlier problems where C passes at least half of its samples, mean over seeds; the failed samples of each condition on them, by first failure, %.

| Condition | Failed samples | wrong_answer | runtime | timeout | no_code |
| --- | --- | --- | --- | --- | --- |
| base | 105 | 84.8 | 10.5 | 4.8 | 0.0 |
| D | 3202 | 75.7 | 23.4 | 0.1 | 0.9 |
| E | 3220 | 80.0 | 17.5 | 0.8 | 1.7 |

