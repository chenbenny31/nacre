# 3B supervision study, revised gate B: the 777 earlier problems

Built by `scripts/ssd_supervision_pilot_early_summary.py` from the first gate B's files (`pilot/`) and this pilot's. Do not edit. The pilot's adapters size the main run; they are not part of its result. The first gate B and its summary stand as they were.

**Go**: the primary comparison detects 2.2 points at the upper seed spread, and the main run projects to 12.6 GPU-hours.

## Pass@1, %

0.2 / top-p 0.95, 3 samples a problem, seed 6. `lcb_early` is the 777 problems dated before 2024-11-07, `lcb` the 226 test problems, `train` A's own training problems.

| Cell | lcb_early | lcb | held_out | train |
| --- | --- | --- | --- | --- |
| a-s101 | 23.5 | 15.9 | 41.4 | 24.1 |
| a-s102 | 23.3 | 16.1 | 41.4 | 24.5 |
| a-s103 | 23.0 | 14.9 | 39.2 | 23.2 |
| base | 23.3 | 17.1 | 37.5 | 21.8 |

The earlier problems by the form of the program asked for (functional 336, stdin 441 problems); every training example is a function problem.

| Cell | functional | stdin |
| --- | --- | --- |
| a-s101 | 30.8 | 17.9 |
| a-s102 | 30.9 | 17.5 |
| a-s103 | 30.7 | 17.2 |
| base | 30.6 | 17.8 |

## Spread

| Set | Problems | Seed means, % | Spread of a seed's mean, points | Upper end, 80% interval | Spread of a problem across seeds, points | Per-problem spread of A minus base, noise removed, points |
| --- | --- | --- | --- | --- | --- | --- |
| lcb_early | 777 | 23.5, 23.3, 23.0 | 0.21 | 0.66 | 5.8 | 19.7 |
| lcb | 226 | 15.9, 16.1, 14.9 | 0.64 | 1.98 | 4.6 | 16.2 |
| held_out | 120 | 41.4, 41.4, 39.2 | 1.28 | 3.95 | 9.0 | 20.1 |
| train | 220 | 24.1, 24.5, 23.2 | 0.69 | 2.14 | 13.2 | 30.9 |

For `lcb` the simulation uses the larger of the pilot's per-problem spread and the saved pair's (0.0 points), as the first summary did.

## Smallest detectable difference, points

Simulated main runs: 10 seeds a condition, the planned bootstrap (problems paired, seeds inside each model) with 1,000 resamples, 300 runs a point; the smallest difference with 80% power, in steps of 0.1 points from 0.7 of the normal estimate. 18 intervals are registered: six comparisons on each of `lcb_early`, `lcb` and `held_out`; the table shows the two kinds on each set.

| Comparison | Set | Interval | At the seed spread measured | At its upper end |
| --- | --- | --- | --- | --- |
| primary: C minus base | lcb_early | 95.0% | 2.3 | 2.2 |
| secondary: adapter minus adapter | lcb_early | 99.0% | 2.5 | 2.6 |
| secondary: C minus base | lcb | 99.2% | 4.4 | 4.9 |
| secondary: adapter minus adapter | lcb | 99.2% | 4.1 | 4.8 |
| secondary: C minus base | held_out | 99.2% | 7.2 | 8.3 |
| secondary: adapter minus adapter | held_out | 99.2% | 6.6 | 8.7 |

The first summary's coarse grid gives 2.3 points for the primary comparison at the upper end.

## Budget of the main run

50 adapters, each trained, evaluated on the test problems at pass@1 and best of 8, the earlier problems at pass@1, held-out APPS and its training problems; base on all; one server for every 10 adapters.

| Part | Value |
| --- | --- |
| This pilot, wall-clock of the evaluation step | 2214 s |
| This pilot, grading on the CPU, 4 cells | 1608 s |
| Earlier problems pass@1, generation, an adapter | 404 s |
| Earlier problems pass@1, grading, an adapter | 404 s |
| Training an adapter, wall-clock with loading (first pilot) | 110 s |
| Test problems pass@1, generation, an adapter | 107 s |
| Best of 8 against pass@1, generation (stage 7) | 1.80x |
| Held-out APPS, generation, an adapter | 17 s |
| Own training problems, generation, an adapter | 49 s |
| Server start | 21 s, 5 starts |
| Main run, GPU | 12.6 h |
| Main run, grading on the CPU, mostly beside the GPU | 9.9 h |
