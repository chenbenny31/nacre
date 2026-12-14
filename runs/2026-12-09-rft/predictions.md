# Test-filtered self-distillation on earlier LiveCodeBench problems: predictions

Written on 2026-12-09 before the run. No reply of this study had been sampled outside the
rehearsal in `runs/ssd-rft-rehearsal` (6 problems). Not edited afterwards. This study is outside
the registered plan of the main study; it is stage 4 of the study of why self-distillation added
so little there.

## Why this study

The main study's adapter (S2) passed 16.4% of the 226 test problems against 16.1% for the base
model. Its training set, from `runs/2026-12-03-distill/distill.json`:

- 1,592 replies, of which 1,541 answer APPS problems labelled introductory, 21 interview and 30
  competition. The test split has 56 easy, 71 medium and 99 hard LiveCodeBench problems.
- The replies were drawn from the model itself and passed every test, so they are things the
  model already writes on problems it already solves.
- The control trained on replies drawn without the tests held 1,097 passing replies of 1,592,
  so the filter changed about a third of the set.

The reading this study tests: S2 had little to learn because its problems were easier than the
test problems and of another source. Later work on test-filtered self-distillation reports gains
when the training problems are of the evaluation's kind (APPS to APPS; seed problems close to
LiveCodeBench), and a second round adds to the first in one of them.

## Question

Trained the same way as S2, on replies of its own that pass all tests of LiveCodeBench problems
dated before the dev and test splits, and for a second round on the replies of the first
round's adapter, does the 3B model pass more of the main study's test problems than the base
model and than S2?

## Conditions

- Model: `Qwen/Qwen2.5-Coder-3B-Instruct` at the main study's revision.
- Training problems: the 777 LiveCodeBench problems of the main study's files dated before
  2024-11-07 (2023-05-07 to 2024-11-02; 251 easy, 297 medium, 229 hard). The dev split starts
  2024-11-09 and the test split 2024-12-07. Statements that share half their word 5-grams with
  a dev or test statement are dropped, with the main study's check.
- Round 1: the base model, the main study's prompt, temperature 0.8, top-p 0.95, 16 replies a
  problem, up to 2,000 tokens. Graded by the official evaluator on public and hidden tests, a few
  problems to a job. A reply is kept when its last closed block passes all of them; identical
  code is kept once; at most 4 replies a problem. Plan: `configs/ssd_rft_round1.yaml`, build:
  `scripts/ssd_rft_build.py`.
- Training: the main study's QLoRA settings (4-bit base, rank 16, learning rate 1e-4, two
  epochs), sequences of up to 3,072 tokens, from the base model. `configs/ssd_rft_train1.yaml`,
  `scripts/ssd_distill.py train`. The adapter of the second epoch is the round's adapter.
- Round 2: the round-1 adapter samples the same problems the same way. The training set pools
  the passing replies of both rounds, round 2 first, with the same rules, and training starts
  again from the base model (`configs/ssd_rft_train2.yaml`).
- Evaluation: the main study's 226 test problems (`data/splits/lcb_test.json`), its prompt and
  its one-sample decoding (temperature 0.2, top-p 0.95, 2,000 tokens), 3 samples a problem.
  Cells: the base model, S2's adapter, the round-1 adapter and the round-2 adapter, graded by
  the official evaluator on public and hidden tests, last closed block. Plan:
  `configs/ssd_rft_eval.template.yaml` with the two adapter names filled in.
- Nothing is chosen on the test split: the round-2 adapter is the primary cell, fixed here.
- The runner: `scripts/ssd_rft_run.sh`; `harness/` holds it with the scripts and plans as they
  ran, and `plans/` the two plans it writes once the adapters exist.

## Comparisons and test

Differences in pass@1 points on all 226 problems: problems resampled 10,000 times, paired,
95% interval. "Higher" needs the interval above zero; "no difference" needs it inside ±3 points.

1. Round 2 minus the base model. **Self-distillation works here** when this is "higher".
2. Round 1 minus the base model.
3. Round 2 minus S2's adapter.
4. S2's adapter minus the base model (the main study's +0.3, in this harness).
5. Round 2 minus round 1.

Five intervals are looked at. Counts, not tests: pass rates by difficulty, replies without code,
mean reply length, and the training loss at the start (a low loss means the model already writes
these replies).

## Expected values

| Quantity | Expected |
| --- | --- |
| Round 1, samples that pass (of 12,432) | 18% to 32% |
| Round 1, problems with a passing sample (of 777) | 40% to 58% |
| Round 1, hard problems with a passing sample (of 229) | 5 to 35 |
| Round 1, training samples | 900 to 1,700 |
| Round 1, share of training samples on easy problems | 45% to 70% |
| Training loss, first tenth of round 1 | 0.10 to 0.35 |
| Round 2, samples that pass, minus round 1 | −1 to +6 points |
| Round 2, problems with a passing sample, minus round 1 | 0 to +30 problems |
| Base model, pass@1 on the test split (main study, S0: 16.1) | 14.5 to 17.5 |
| S2's adapter minus the base model | −1.5 to +1.5 points |
| Round 1 minus the base model | −1 to +3 points |
| Round 2 minus the base model | −1 to +3.5 points; "higher", 3 chances in 10 |
| Round 2 minus S2's adapter | −1.5 to +3 points |

## Readings

- **Round 2 is higher than the base model, and above S2's adapter in estimate.** Self-distillation
  helps this model when it trains on problems of the test's kind and level; S2's null came from
  its training problems. nacre's training recipe then harvests from problems close to what the
  user will ask.
- **Above zero in estimate, the interval holds zero.** The direction agrees, the dose (about
  1,000 to 1,700 replies with a low-rank adapter) does not show it on 226 problems. Not read as
  a gain.
- **Not above the base model.** Test-filtered self-distillation with a low-rank adapter does not
  raise this model's pass@1 even on matched problems. Together with stages 1 to 3, the result is
  that for this model the compute goes to sampling (best of 8: +6.9 points), not to training on
  its own replies.
- The base row is set beside the main study's 16.1 first: outside 14.5 to 17.5, this harness
  differs from the main study's, and only the differences within this study are read.
