# 3B supervision study, gate B pilot: predictions

Written on 2026-12-12 before the pilot, after gate A (`../audit/summary.md`) and a rehearsal of
the runner (`runs/ssd-supervision-rehearsal`). Not edited afterwards. The pilot sizes the main run
(`handout-ssd-supervision-3b.md`, section 5); its adapters are not part of the study's result,
and no verdict about training data is read from it.

## What runs

1. A's training replies: one new reply of the base model for each of A's 220 problems (rarely
   solved), 0.8 / top-p 0.95, up to 2,000 tokens, seed 1, the main study's prompt. Unchecked;
   code alone, comments removed, as in gate A. A reply without code is left out and counted.
2. A trained three times, seeds 101, 102 and 103, with the main study's trainer
   (`nacre.distill.train`, `configs/pilot.yaml`: QLoRA rank 16, alpha 32, learning rate 1e-4,
   2 epochs, sequences up to 2,048 tokens).
3. Base and the three adapters, 0.2 / top-p 0.95, 3 samples a problem, seed 6, the main study's
   prompt, on: the 226 LiveCodeBench test problems (official evaluator, last closed block); the
   120 held-out APPS problems; A's 220 training problems (the main study's sandbox, all tests).
4. `scripts/ssd_supervision_pilot_summary.py`: spread between seeds, a simulation of the planned
   analysis, the smallest difference found with 80% power, the main run's projected GPU time.

## Rule fixed now

Go on to the main run only if the smallest detectable difference of the primary comparison (C
minus base, LiveCodeBench, 95% interval), at the upper end of the 80% interval of the seed
spread, is at most 3 points, and the main run projects to at most 24 GPU-hours. Otherwise stop
and post the numbers.

## Departures from the handout and from stages 5 to 7

- The server's memory share is 0.55, not 0.69: the desktop holds about 6 GB of the card today,
  and 0.69 no longer fits beside it. Throughput and so the projection are for 0.55.
- Training and held-out problems are introductory function problems only (gate A).
- The trainer is the main study's (`nacre.distill.train`), the one behind S2 and its controls,
  not `scripts/ssd_distill.py` of stages 5 to 7. Settings are the same; the main study's
  trainer leaves out a sequence over 2,048 tokens, and gate A made sure none is.
- A's replies are requested one at a time, streamed (`scripts/ssd_eval.py`), not as 8 per
  request as the main study sampled.

## Expected values

| Quantity | Expected |
| --- | --- |
| A's replies that pass their tests | 15% to 40% |
| A's replies with code | at least 97% |
| Base, LiveCodeBench pass@1 | 15.5% to 18% (stages 5 to 7: 16.7, 17.1, 16.7) |
| A's adapters, LiveCodeBench pass@1 | 13% to 18% |
| Spread of a seed's LiveCodeBench mean | 0.3 to 1.5 points |
| Base, held-out APPS pass@1 | 30% to 50% |
| Base, A's training problems pass@1 | 15% to 40% |
| A's adapters minus base on A's training problems | −5 to +10 points |
| Smallest detectable difference, primary, at the upper seed spread | 2.5 to 6 points |
| Main run, projected GPU time | 8 to 16 hours |
| Gate | stop, 3 chances in 5: three seeds leave the seed spread's upper end about 3 times its estimate |
