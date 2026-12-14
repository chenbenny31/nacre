# 3B supervision study: main run

Built by `scripts/ssd_supervision_summary.py` from the run's files. Do not edit. Predictions: `predictions.md`.

**Primary, C minus base on the 777 earlier LiveCodeBench problems:** +1.5 points, 95% interval +0.1 to +2.8: higher.

## The 18 registered intervals

Points of pass@1. 10,000 resamples: problems paired across conditions, seeds inside each condition; base not resampled. "Higher" or "lower" needs the interval clear of zero, "no difference" needs it inside ±3 points, anything else is "cannot tell". 18 intervals were looked at; every other number below is counted, not tested.

| Set | Comparison | Role | Interval | Estimate | Interval, points | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| lcb_early | C minus base | primary | 95.0% | +1.5 | +0.1 to +2.8 | higher |
| lcb_early | A minus base |  | 99.0% | +0.3 | -1.6 to +2.3 | no difference |
| lcb_early | C minus A |  | 99.0% | +1.2 | +0.0 to +2.4 | higher |
| lcb_early | C minus B |  | 99.0% | +0.1 | -1.1 to +1.4 | no difference |
| lcb_early | D minus C |  | 99.0% | -12.2 | -15.2 to -9.5 | lower |
| lcb_early | E minus D |  | 99.0% | +0.1 | -1.2 to +1.5 | no difference |
| lcb | C minus base |  | 99.2% | -2.4 | -5.7 to +0.4 | cannot tell |
| lcb | A minus base |  | 99.2% | -1.4 | -4.8 to +1.6 | cannot tell |
| lcb | C minus A |  | 99.2% | -0.9 | -2.9 to +0.7 | no difference |
| lcb | C minus B |  | 99.2% | -1.4 | -3.6 to +0.7 | cannot tell |
| lcb | D minus C |  | 99.2% | -9.0 | -14.0 to -4.3 | lower |
| lcb | E minus D |  | 99.2% | +0.5 | -1.4 to +2.3 | no difference |
| held_out | C minus base |  | 99.2% | +4.4 | +0.0 to +9.7 | higher |
| held_out | A minus base |  | 99.2% | +1.8 | -3.9 to +7.5 | cannot tell |
| held_out | C minus A |  | 99.2% | +2.6 | -0.9 to +6.7 | cannot tell |
| held_out | C minus B |  | 99.2% | +0.9 | -2.4 to +4.8 | cannot tell |
| held_out | D minus C |  | 99.2% | -12.7 | -23.2 to -2.8 | lower |
| held_out | E minus D |  | 99.2% | +3.7 | -0.5 to +8.0 | cannot tell |

## Pass@1, %

0.2 / top-p 0.95, 3 samples a problem, seed 6. Mean over seeds, lowest and highest seed in brackets.

| Condition | Seeds | 777 earlier LiveCodeBench problems | 226 LiveCodeBench test problems | 120 held-out APPS problems |
| --- | --- | --- | --- | --- |
| base | 1 | 23.0 | 16.8 | 38.6 |
| A | 10 | 23.3 (22.9 to 23.7) | 15.4 (15.0 to 15.9) | 40.4 (39.2 to 41.4) |
| B | 10 | 24.4 (24.1 to 24.7) | 15.8 (15.2 to 16.2) | 42.1 (40.6 to 42.8) |
| C | 10 | 24.5 (24.3 to 24.7) | 14.5 (14.0 to 15.2) | 43.0 (41.9 to 45.0) |
| D | 10 | 12.3 (11.6 to 13.1) | 5.5 (4.7 to 7.1) | 30.3 (28.9 to 31.7) |
| E | 10 | 12.4 (10.8 to 13.5) | 6.0 (4.9 to 7.4) | 33.9 (32.8 to 35.3) |

## Best of 8 on the test problems, %

0.6 / top-p 0.95, 8 samples, one chosen by the public tests (`nacre.select`).

| Condition | Chosen answer passes | Any of 8 passes | Distinct programs among 8 |
| --- | --- | --- | --- |
| base | 22.6 | 23.9 | 7.74 |
| A | 21.9 | 23.2 | 7.49 |
| B | 24.2 | 25.2 | 7.51 |
| C | 23.1 | 24.2 | 7.50 |
| D | 14.8 | 15.8 | 7.69 |
| E | 14.6 | 15.9 | 7.63 |

## Own training problems, pass@1 %

| Condition | Base on them | Adapters | Difference, points |
| --- | --- | --- | --- |
| A | 22.6 | 24.1 | +1.5 |
| B | 93.9 | 96.2 | +2.3 |
| C | 22.6 | 39.2 | +16.7 |
| D | 22.6 | 20.2 | -2.4 |
| E | 1.5 | 4.9 | +3.4 |

## Problems gained and lost against base

Solved: at least half of the samples pass (base: 2 of 3; a condition: its mean over seeds).

| Set | Condition | Solved, base not | Base solved, condition not |
| --- | --- | --- | --- |
| lcb_early | A | 30 | 31 |
| lcb_early | B | 33 | 25 |
| lcb_early | C | 32 | 22 |
| lcb_early | D | 16 | 110 |
| lcb_early | E | 18 | 109 |
| lcb | A | 4 | 7 |
| lcb | B | 6 | 7 |
| lcb | C | 1 | 8 |
| lcb | D | 1 | 27 |
| lcb | E | 1 | 28 |

## Difference from base by base's success on the problem, points

| Set | Base solved | Problems | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lcb_early | base 0 of 3 | 568 | +3.1 | +3.6 | +3.2 | +2.5 | +2.7 |
| lcb_early | base 1 or 2 of 3 | 62 | +0.1 | +5.2 | +9.1 | -32.0 | -31.1 |
| lcb_early | base 3 of 3 | 147 | -10.2 | -8.8 | -8.5 | -52.6 | -53.2 |
| lcb | base 0 of 3 | 180 | +1.2 | +1.7 | +0.7 | +0.0 | +0.3 |
| lcb | base 1 or 2 of 3 | 16 | +0.0 | -1.9 | -4.6 | -30.6 | -32.9 |
| lcb | base 3 of 3 | 30 | -18.1 | -16.6 | -19.8 | -69.1 | -65.8 |

## Held-out APPS by gate A's groups, pass@1 %

| Group | base | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- | --- |
| frequent | 94.2 | 92.7 | 94.3 | 95.8 | 65.9 | 72.4 |
| rare | 21.7 | 28.4 | 31.1 | 32.5 | 19.9 | 24.8 |
| unsolved | 0.0 | 0.0 | 0.8 | 0.7 | 5.0 | 4.6 |

## Replies on the test problems

| Condition | Reply tokens, mean | Samples without code, % |
| --- | --- | --- |
| base | 324 | 3.1 |
| A | 220 | 1.8 |
| B | 228 | 1.8 |
| C | 243 | 2.2 |
| D | 404 | 7.6 |
| E | 571 | 11.3 |

## Training

| Condition | Adapters | Examples | Reply tokens an example | Loss, first tenth | Loss, last tenth | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| A | 10 | 220 | 112 | 0.204 | 0.135 | 108 |
| B | 10 | 220 | 85 | 0.131 | 0.077 | 100 |
| C | 10 | 220 | 116 | 0.189 | 0.131 | 107 |
| D | 10 | 220 | 71 | 0.735 | 0.468 | 99 |
| E | 10 | 220 | 83 | 0.853 | 0.588 | 107 |

## Time

| Part | Hours |
| --- | --- |
| GPU, training | 1.5 |
| GPU, evaluation steps (wall-clock, grading tail included) | 17.3 |
| GPU, total | 18.8 |
| CPU grading, mostly beside the GPU | 8.6 |
