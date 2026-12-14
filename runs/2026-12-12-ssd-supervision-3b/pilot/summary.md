# 3B supervision study, gate B: pilot and sensitivity

Built by `scripts/ssd_supervision_pilot_summary.py` from the pilot's files. Do not edit. The pilot's adapters size the main run; they are not part of its result.

**Stop**: the primary comparison needs 4.3 points at the upper seed spread (limit 3), or the main run projects to 6.8 GPU-hours (limit 24).

## A's training replies

| Problems | With code | Passing | Cut off | Over length | Training rows | Reply tokens, total | Reply tokens, mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 220 | 220 | 55 | 0 | 0 | 220 | 24412 | 111.0 |

## Training

| Adapter | Examples | Optimizer steps | Loss, first tenth | Loss, last tenth | Seconds |
| --- | --- | --- | --- | --- | --- |
| sup-pilot-A-s101 | 220 | 28 | 0.208 | 0.140 | 105 |
| sup-pilot-A-s102 | 220 | 28 | 0.220 | 0.147 | 105 |
| sup-pilot-A-s103 | 220 | 28 | 0.225 | 0.149 | 105 |

## Pass@1, %

0.2 / top-p 0.95, 3 samples a problem, seed 6. `train` is A's own training problems.

| Cell | lcb | held_out | train |
| --- | --- | --- | --- |
| a-s101 | 15.9 | 41.4 | 24.1 |
| a-s102 | 16.1 | 41.4 | 24.5 |
| a-s103 | 14.9 | 39.2 | 23.2 |
| base | 17.1 | 37.5 | 21.8 |

## Spread

| Set | Problems | Seed means, % | Spread of a seed's mean, points | Upper end, 80% interval | Spread of a problem across seeds, points | Per-problem spread of A minus base, noise removed, points |
| --- | --- | --- | --- | --- | --- | --- |
| lcb | 226 | 15.9, 16.1, 14.9 | 0.64 | 1.98 | 4.6 | 16.2 |
| held_out | 120 | 41.4, 41.4, 39.2 | 1.28 | 3.95 | 9.0 | 20.1 |
| train | 220 | 24.1, 24.5, 23.2 | 0.69 | 2.14 | 13.2 | 30.9 |

The saved pair of APPS-trained adapters (S2 and the swapped control, `runs/2026-12-04-eval-test`) gives a per-problem spread of 0.0 points on LiveCodeBench, noise removed; the simulation uses the larger of that and the pilot's.

## Smallest detectable difference, points

Simulated main runs: 10 seeds a condition, the planned bootstrap (problems paired, seeds inside each model) with 1,000 resamples, 300 runs a point; the smallest difference found with 80% power on a grid around the normal estimate.

| Comparison | Set | Interval | At the seed spread measured | At its upper end |
| --- | --- | --- | --- | --- |
| primary: C minus base | lcb | 95.0% | 3.5 | 4.3 |
| secondary: adapter minus adapter | lcb | 99.0% | 4.2 | 4.8 |
| secondary: C minus base | held_out | 99.2% | 8.1 | 8.4 |
| secondary: adapter minus adapter | held_out | 99.2% | 6.8 | 9.0 |

## Budget of the main run

50 adapters, each trained, evaluated on LiveCodeBench pass@1 and best of 8, held-out APPS and its training problems; base on all; one server for every 10 adapters. Pilot steps: sample-a 94 s, train-s101 110 s, train-s102 110 s, train-s103 110 s, eval 851 s.

| Part | Value |
| --- | --- |
| Training an adapter, wall-clock with loading | 110 s |
| LiveCodeBench pass@1, generation, an adapter | 107 s |
| Best of 8 against pass@1, generation (stage 7) | 1.80x |
| Held-out APPS, generation, an adapter | 17 s |
| Own training problems, generation, an adapter | 49 s |
| Server start | 21 s, 5 starts |
| Main run, GPU | 6.8 h |
| Main run, grading on the CPU, mostly beside the GPU | 4.3 h |
