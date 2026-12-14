# 3B supervision study, main run: predictions

Written on 2026-12-13 before the main run, after gate A (`../audit/`), the first gate B
(`../pilot/`, stopped), the revised gate B (`../pilot-early/`, go) and a rehearsal of the runner
with an interrupted evaluation (`runs/ssd-supervision-rehearsal/main`). Not edited afterwards.
The plan is `handout-ssd-supervision-3b.md` with the revisions of `../pilot-early/predictions.md`;
both gates' directories stay as they ran.

## Question

Which training data, if any, moves the 3B model? The primary question: does training on its
own rare successes (C) improve the original model?

## What runs

- Five conditions, each with its whole training set (`data/`, checksums in `data/sha256.txt`):
  A, the model's own unchecked replies on C's problems (gate B's sample, seed 1); B, its own
  passing replies on frequently solved problems; C, its own passing replies on rarely solved
  problems; D, reference solutions to C's problems; E, reference solutions to unsolved problems.
  220 examples each.
- Seeds 1 to 10 for every condition: 50 adapters, `nacre.distill.train` with
  `configs/pilot.yaml` (QLoRA rank 16, alpha 32, learning rate 1e-4, cosine, gradient
  accumulation 16, 2 epochs, up to 2,048 tokens), the seed set per adapter.
- Five groups of two seeds, all five conditions in each group: ten adapters trained, then
  evaluated on one server. Base is evaluated once, with group 1.
- Evaluation of base and every adapter, seed 6, the main study's prompt, up to 4,096 tokens,
  server share 0.55:
  - `lcb_early`: the 777 LiveCodeBench problems dated before 2024-11-07, pass@1 at 0.2 /
    top-p 0.95, 3 samples, official evaluator, last closed block.
  - `lcb`: the 226 test problems, the same.
  - `lcb8`: the 226 test problems, best of 8 at 0.6 / top-p 0.95, one chosen by the public
    tests (`nacre.select`), and whether any of 8 passes.
  - `held_out`: the 120 held-out APPS problems, pass@1 as above, the main study's sandbox.
  - `train`: each adapter on its own 220 training problems; base on all 660.
- Runner `scripts/ssd_supervision_main.sh`, summary `scripts/ssd_supervision_summary.py`;
  `harness/` holds them as they ran.

## Comparisons and test

The estimate is the mean over seeds of per-problem pass@1, differenced between conditions.
Intervals: 10,000 resamples of the problems, paired across conditions, and inside each condition
of its 10 seeds; seeds are not paired across conditions; base is one model and is not resampled.

| Set | C − base | A − base, C − A, C − B, D − C, E − D |
| --- | --- | --- |
| `lcb_early` | **primary**, 95% | 99% |
| `lcb` | 99.2% | 99.2% |
| `held_out` | 99.2% | 99.2% |

18 intervals in all. "Higher" or "lower" needs the interval clear of zero; "no difference" needs
it inside ±3 points; anything else is "cannot tell". Best of 8, the training problems, problems
gained and lost, groups by base success, reply lengths and training losses are counted, not
tested.

Readings: the handout's section 7 table, for each set, and the three rows added in
`../pilot-early/predictions.md` for a difference on `lcb_early` with or without `lcb`. A
difference on `lcb_early` alone says nothing about cause: the model may have seen some of these
problems in pretraining (possible, not verified). A gain in D or E is ordinary fine-tuning on
references, not self-distillation.

## Rules fixed now

- GPU budget 24 hours, the sum of the runner's training and evaluation steps (wall-clock,
  grading tails included). The runner starts no step that could pass it (training 300 s,
  an evaluation group 3 h) and cuts an evaluation off at it. If the budget ends the run, the
  summary is built from the groups that finished, and the report says so.
- Stop and report if an adapter's samples without code on `lcb` exceed base's by more than 10
  points (the runner checks after each group), if the desktop loses its share of the card, or
  if a server crashes twice in one step. A group resumed after a crash or a stop stays in the
  data and is named in the report.
- No change to the conditions, the hypotheses or the analysis during the run.

## Departures from the handout

1. The primary set and the 18 intervals of the revised gate B (registered in
   `../pilot-early/predictions.md`).
2. The run's files are in `main/`, not the study's top directory, beside `audit/`, `pilot/`
   and `pilot-early/`.
3. A's training set is the one gate B sampled; it is not sampled again.
4. Server share 0.55, as both pilots: the desktop holds about 5 GB of the card.
5. The no-code stop condition is made concrete: more than 10 points above base on `lcb`.

## Expected values

| Quantity | Expected |
| --- | --- |
| Base pass@1: `lcb_early` / `lcb` / `held_out` | within 0.5 points of the pilots: 23.3 / 17.1 / 37.5 |
| A − base: `lcb_early` / `lcb` / `held_out` | −1.5 to +1 / −2.5 to 0 / +1 to +5 |
| B − base, `lcb_early` | −1 to +1.5 |
| **C − base, `lcb_early` (primary)** | −1 to +2; reading "no difference" 3 in 5, "higher" 1 in 4, otherwise "cannot tell" or "lower" |
| C − A, `lcb_early` | 0 to +2 |
| C − B, `lcb_early` | −1 to +1.5 |
| D − C, `lcb_early` | −2 to +1 |
| E − D, `lcb_early` | −1.5 to +1.5 |
| Readings on `lcb` | mostly "cannot tell" (detectable about 4.4 to 4.9 points) |
| Every adapter minus base, `held_out` | +0 to +5 |
| Own training problems, adapter minus base | A and C +1 to +4; B −1 to +2; D and E 0 to +3 |
| 95% interval of the primary, half-width | 1.2 to 2.0 points |
| Samples without code on `lcb` (all cut off at 4,096 tokens in the pilot) | base about 3.5% as in the first pilot; every condition under 6% |
| GPU time | 11 to 15 hours |
| CPU grading | 9 to 12 hours |
