# 3B supervision study, revised gate B: predictions

Written on 2026-12-12 before this pilot, after the first gate B (`../pilot/`) stopped and a
rehearsal of the runner (`runs/ssd-supervision-rehearsal/pilot-early`). Not edited afterwards.
The first gate B, its predictions and its summary stand unchanged: it stopped because the primary
comparison needed 4.3 points at the upper seed spread against a limit of 3.

This pilot measures whether a larger primary set makes the main run sensitive enough. No adapter
is trained. The three adapters of the first pilot (A, seeds 101 to 103) size the main run; they
are not part of its result, and no verdict about training data is read from them.

## What runs

1. Base and `sup-pilot-A-s101` to `s103`, 0.2 / top-p 0.95, 3 samples a problem, seed 6, up to
   4,096 tokens, the main study's prompt, on the 777 LiveCodeBench problems dated before
   2024-11-07 (official evaluator, public and hidden tests, last closed block). Server share
   0.55, as in the first pilot.
2. `scripts/ssd_supervision_pilot_early_summary.py`: the variance parts of the new set beside
   those of the first pilot, the simulated smallest detectable difference for each kind of
   comparison on each set, the main run's GPU time, and its CPU grading time, all measured.

Runner: `scripts/ssd_supervision_pilot_early.sh`; `harness/` holds the scripts as they ran.

## The revised design of the main run

Three evaluation sets, kept separate; no pooled result:

| Set | Problems | Role |
| --- | --- | --- |
| `lcb_early` | 777 LiveCodeBench problems dated 2023-05 to 2024-11-06 | primary: does the training data change the model? |
| `lcb` | the main study's 226 test problems, from 2024-12-07 | generalization to newer problems |
| `held_out` | the 120 held-out APPS problems of gate A | within-domain learning |

- **Primary:** C minus base on `lcb_early`, pass@1, 95% interval.
- **Secondary, `lcb_early`:** A minus base, C minus A, C minus B, D minus C, E minus D, adjusted
  for five: 99% intervals.
- **Secondary, `lcb`:** C minus base and the five, adjusted for six: 99.2% intervals. (In the
  first design C minus base on `lcb` was primary at 95%.)
- **Secondary, `held_out`:** C minus base and the five: 99.2%, as before.
- 18 intervals in all.
- Estimates, resampling, the ±3-point "no difference" band and the readings of the handout's
  section 7 are unchanged and apply to each set. Best of 8 stays on `lcb` only, descriptive.

Readings added for the new set:

| Result | Reading |
| --- | --- |
| A difference on `lcb_early` and the same sign on `lcb`, `lcb` "cannot tell" | The effect is measured on the earlier problems; the newer set is too small to confirm it. |
| A difference on `lcb_early` and the opposite sign on `lcb` | The effect does not carry to newer problems. |
| A difference on `lcb_early` only | Not a finding about the cause: the model may have seen some of these problems in pretraining. |

The 777 problems are dated 2023-05 to 2024-11-06; 667 of them are dated before 2024-09. That
the model saw some of them in pretraining is possible and not verified: the model's training
cutoff and release date were not checked against a local source. The set was harvested and
trained on in stages 6 and 7; no adapter of this study saw it. No near-duplicates of the 660
training problems or the 120 held-out problems are among them (the gate A overlap rule, 50% of
word 5-grams).

## Rule fixed now

Go on to the main run only if the smallest detectable difference of the primary comparison (C
minus base, `lcb_early`, 95% interval), at the upper end of the 80% interval of the seed spread,
is at most 3 points with 80% power, and the main run, with `lcb_early` pass@1 added for every
adapter and base, projects to at most 24 GPU-hours. Otherwise stop and post the numbers. In
either case stop after this pilot: the main run waits for the user's word.

## Departures from the handout and the first gate B

1. The primary set changes from the 226 test problems to the 777 earlier problems, and the
   interval count from 12 to 18, after the first gate B failed. Registered here before any
   outcome on the 777 problems at 0.2 exists.
2. The smallest detectable difference is searched in steps of 0.1 points from 0.7 of the normal
   estimate, instead of the first summary's factors of the normal estimate (0.6 to 2.0, gaps up
   to 0.25 of it). The coarse value of the primary comparison is printed beside it. A scratch
   rerun of the first pilot's parts in 0.1-point steps gave 3.9 points at the upper end where
   the coarse grid gave 4.3; both are above 3, so the first gate's stop does not change.
3. The interaction part for `lcb_early` comes from the pilot alone: the saved pair of APPS
   adapters (S2 and its control) was never evaluated on these problems.
4. Every training example is a function problem; 441 of the 777 read standard input. The
   summary splits pass@1 by form, as counts.

## Expected values

| Quantity | Expected |
| --- | --- |
| Base pass@1, `lcb_early` | 20% to 30% (stage 7 harvest at 0.8: 20.5% of samples) |
| A adapters minus base, `lcb_early`, each | −3 to +1 points (on `lcb`: −1.0 to −2.2) |
| Spread of a seed's mean, `lcb_early` | 0.3 to 1.5 points |
| Per-problem spread of A minus base, noise removed, `lcb_early` | 12 to 20 points (`lcb`: 16.2) |
| Primary smallest detectable difference, upper seed spread | 2.2 to 3.0 points (scaling from `lcb`: about 2.5) |
| Verdict | Go, about 3 in 4 |
| Generation, `lcb_early` pass@1, an adapter | 250 to 500 s |
| Grading, `lcb_early`, a cell | 100 to 250 s |
| Main run, GPU | 10 to 15 h |
| Main run, CPU grading | 6 to 9 h |
