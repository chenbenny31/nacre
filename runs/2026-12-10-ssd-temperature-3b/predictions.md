# Self-distillation of the 3B model at three sampling temperatures: predictions

Written on 2026-12-10 before the run. No reply of this study had been sampled outside the
rehearsal in `runs/ssd-temperature-rehearsal`. Not edited afterwards. Outside the registered plan
of the main study; stage 6 of the study of why self-distillation added so little there.

## Why this study

Stages 3 to 5 trained the 3B model on its own unchecked replies and none gained over the base
model: plain replies (stage 3, three doses, each "lower" on 454 problems) and replies that reason
first (stage 5, 12 intervals, none "higher"). All of them sampled the training replies at
temperature 1.6, top-k 20, top-p 0.8, the paper's Table 3 setting for its 4B model. The main
study's S2 sampled at 0.8 but kept only replies that passed tests. The sampling temperature of
unchecked replies has not been varied on the 3B model; it is the one factor of the recipe left.

## Question

Does self-distillation help the 3B model when its training replies are sampled at a lower
temperature, and does the temperature change the outcome at all? Does any adapter add to best of
8?

## Conditions

- Model: `Qwen/Qwen2.5-Coder-3B-Instruct` at the main study's revision.
- Sampling: the same 2,000 prompts as stage 5 (rStar-Coder seed pool, seed 1), one reply each,
  up to 2,048 tokens, top-k 20, top-p 0.8, at temperature 0.6, 1.0 and 1.6. The chat prompt is
  the main study's (`nacre.prompts.messages`), the one the test cells use, so training and test
  prompts match. No tests, no filter but empty replies and the shortest tenth, as stage 5.
- Training: one adapter per temperature, the whole reply, 2 epochs (about 3,600 sequences; S2
  saw 3,184), QLoRA as the main study and stage 5.
- Evaluation: the main study's 226 test problems, its prompt, the official evaluator on public
  and hidden tests, the last closed block, up to 4,096 tokens, seed 6 as stage 5. One sample at
  0.2 / top-p 0.95, 3 samples a problem: base, `t06`, `t10`, `t16`. Best of 8 at 0.6 / top-p
  0.95, chosen by the public tests with `nacre.select`: base and the three adapters.
- Runner: `scripts/ssd_temperature_run.sh`; `harness/` holds the scripts and plans as they ran.
  New for this stage: `prompt_format: plain` in `scripts/ssd_distill.py`.

## Comparisons and test

Differences in points over the 226 problems, problems resampled 10,000 times, paired, 95%
interval. "Higher" needs the interval above zero; "no difference" needs it inside ±3 points.
Eight intervals:

1. `t06`, `t10`, `t16` each minus base (pass@1). **Self-distillation helps the 3B model at that
   temperature** when "higher". Three tries at one question: a single "higher" near zero is read
   as a lead to repeat with a new sampling seed, not as a result.
2. `t06` minus `t16`, `t10` minus `t16` (pass@1). **The temperature matters** when either is
   "higher".
3. Best of 8: each adapter minus base.

Counts, not tests: sampling lengths and cut-off shares, training loss, pass rates by difficulty.

## Expected values

| Quantity | Expected |
| --- | --- |
| Sampling, completion tokens, mean, each temperature | 180 to 400 |
| Sampling, cut off at 2,048: 0.6 / 1.6 | 0.5% to 4% / 0% to 1% |
| Kept replies that reason first, each temperature | 0% to 15% |
| Training loss, last tenth: `t06` / `t16` | 0.05 to 0.20 / 0.20 to 0.40 |
| Base, pass@1 (stage 5's base, same seed: 16.7) | 15.7 to 17.7 |
| `t06` minus base | −2 to +1.5 |
| `t10` minus base | −2.5 to +1 |
| `t16` minus base | −3 to +1 |
| Any of the three "higher" | 1 chance in 6 |
| `t06` minus `t16` | −1 to +3 |
| `t10` minus `t16` | −1 to +2 |
| Best of 8, base (stage 5: 22.1) | 21 to 23 |
| Best of 8, each adapter minus base | −3 to +2 |

## Readings

- **An adapter is higher than base.** Unchecked self-distillation can help the 3B model, at
  that temperature; the paper's 1.6 is the wrong setting for it. Repeat with a new sampling seed
  before saying so in a report.
- **A lower temperature is higher than 1.6, no adapter higher than base.** The temperature
  explains part of the losses of stages 3 and 5, but self-distillation still adds nothing here.
- **Nothing higher.** The temperature does not rescue it: with stages 1 to 6, the paper's benefit
  does not repeat on the 3B model on this card. The one arm left is to keep only reasoning
  replies whose program passes tests (the 777 LiveCodeBench problems dated before the test
  split), which is no longer the paper's recipe, since the paper uses no tests.
- **Best of 8**: an adapter that adds to best of 8 means training and sampling stack; if none
  does, best of 8 stays the better use of the card, as in the main study.
