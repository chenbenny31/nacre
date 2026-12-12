# Self-distillation of the 3B model on its passing replies: predictions

Written on 2026-12-10 before the run. No reply of this study had been sampled outside the
rehearsal in `runs/ssd-verified-rehearsal`. Not edited afterwards. Outside the registered plan of
the main study; stage 7, the last arm of the study of why self-distillation added so little.

## Why this study

The paper's recipe trains on unchecked replies. On the 3B model it lost points in every form
tried: plain replies at 1.6 (stage 3), replies that reason first, at four training lengths and up
to 8 epochs (stage 5), plain replies at 0.6, 1.0 and 1.6 (stage 6: −2.4, −1.9, −2.5 points
against base). Stages 5 and 6 both named this arm as the one left: keep only the replies whose
program passes the tests. That is no longer the paper's recipe. The main study's S2 did it for
plain replies on APPS-style problems and gained nothing measurable (+0.3); this stage does it on
LiveCodeBench problems from before the test split, for reasoning replies and plain ones.

## Question

Trained only on its own replies that pass every test, does the 3B model gain over the base
model? Does a passing reasoning reply teach more than a passing plain one? Does either add to
best of 8?

## Conditions

- Model: `Qwen/Qwen2.5-Coder-3B-Instruct` at the main study's revision.
- Harvest: the 777 LiveCodeBench problems dated before 2024-11-07 (the dev split starts
  2024-11-09, the test split 2024-12-07), 4 samples a problem at the main study's distillation
  temperature 0.8 / top-p 0.95, up to 4,096 tokens, seed 7. Two cells: asked to reason first
  (`main-reason`), and the plain prompt. The official evaluator grades public and hidden tests,
  the last closed block.
- Training sets (`scripts/ssd_rft_build.py`): passing replies, at most 4 distinct programs a
  problem, problems whose statement overlaps a dev or test problem left out. Rows hold the plain
  prompt and the reply, so the reasoning adapter must reason unasked.
- Training: one adapter per set, 2 epochs, QLoRA as stages 5 and 6.
- Evaluation: the main study's 226 test problems, its prompt, seed 6, as stages 5 and 6. One
  sample at 0.2 / top-p 0.95, 3 a problem: base, base asked to reason, `vreason`, `vplain`.
  Best of 8 at 0.6 / top-p 0.95, chosen by the public tests with `nacre.select`: base, `vreason`,
  `vplain`.
- Runner: `scripts/ssd_verified_run.sh`; `harness/` holds the scripts and plans as they ran.

## Comparisons and test

Differences in points over the 226 problems, problems resampled 10,000 times, paired, 95%
interval. "Higher" needs the interval above zero; "no difference" needs it inside ±3 points.
Six intervals:

1. `vreason` minus base. **Checked reasoning helps the 3B model** when "higher".
2. `vreason` minus base asked to reason.
3. `vplain` minus base. **Checked plain replies help** when "higher".
4. `vreason` minus `vplain`.
5. Best of 8: `vreason` minus base, `vplain` minus base.

Counts, not tests: harvest pass shares, training set sizes by difficulty, lengths, the share of
`vreason` replies that reason first.

## Expected values

| Quantity | Expected |
| --- | --- |
| Harvest, samples passing: plain / reason | 18% to 32% / 15% to 30% |
| Harvest, problems with a pass of 4: plain / reason | 28% to 45% / 25% to 43% |
| Training replies: plain / reason | 400 to 1,000 / 500 to 1,100 |
| `vreason`: replies that reason first | 85% to 100% |
| Base, pass@1 (stages 5 and 6: 16.7, 17.1) | 15.9 to 17.9 |
| Base asked to reason (stage 5: 14.0) | 12.8 to 15.2 |
| `vreason` minus base | −3 to +1.5 |
| `vreason` minus base asked to reason | −1 to +3 |
| `vplain` minus base (S2 against S0: +0.3) | −2 to +2 |
| `vreason` minus `vplain` | −3 to +1 |
| Either adapter "higher" than base | 1 chance in 5 |
| Best of 8, base (stages 5 and 6: 22.1, 21.7) | 20.8 to 23.0 |
| Best of 8, each adapter minus base | −3 to +2 |

## Readings

- **`vreason` or `vplain` higher than base.** Checking the replies is what the 3B model needs:
  its own unchecked replies teach it its mistakes. It is a result about checked self-training,
  not a repeat of the paper.
- **`vreason` higher than base asked to reason, not than base.** Checked training repairs part of
  what reasoning costs the 3B model, but its plain answer stays better.
- **Nothing higher.** Neither the paper's recipe nor checked replies make the 3B model gain on
  this card. This closes the side study; best of 8 stays the better use of the card.
