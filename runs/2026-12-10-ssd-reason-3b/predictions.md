# The 3B model, reasoning first, self-distilled: predictions

Written on 2026-12-10 before the run. No reply of this study had been sampled outside the probe
named below and the rehearsal in `runs/ssd-reason-rehearsal`. Not edited afterwards. Outside the
registered plan of the main study; stage 5 of the study of why self-distillation added so
little there.

## Why this study

Repeating the paper with its released 4B checkpoint showed that its gain lives in long
reasoning: the checkpoint writes 11,933 tokens a reply against its base's 2,338, and its gain
over the base grows with the token limit (−4.2, +2.4, +5.5 points at 4,096, 8,192 and 12,288
tokens; official evaluator, 454 problems). The main study's 3B model does not reason: every one
of its 220 passing test replies (base and S2, three seeds) is under 331 tokens, and its training
replies average 114. So neither a larger context nor more training could change what it learned.

A probe outside any plan (48 of the paper's prompts, temperature 1.6, top-k 20, top-p 0.8):
asked to reason first, the 3B model writes a restatement, steps, a complexity check and then the
program; median 782 tokens, quartiles 666 and 932, one reply of 48 cut off at 4,096.

## Question

If the 3B model is self-distilled on replies in which it reasons first, does it gain as the
paper's model did, and does the gain grow with the length of reply it trains on and with the
number of passes? Does training add anything over asking the base model to reason, and does the
trained model add to best of 8?

## Conditions

- Model: `Qwen/Qwen2.5-Coder-3B-Instruct` at the main study's revision.
- Sampling: 2,000 prompts drawn at random (seed 1) from the paper's pool of 10,167, one reply
  each, temperature 1.6, top-k 20, top-p 0.8 (the paper's Table 3), up to 4,096 tokens. The
  chat prompt replaces the main study's line "You will NOT return anything except for the
  program" with a request to reason first (`REASONING_INSTRUCTION` in `scripts/ssd_eval.py`).
  As the paper: no tests, no filter but empty replies and the shortest tenth.
- Training rows hold the plain prompt, without the request, and the reply: an adapter that
  reasons on the plain prompt has learned it. QLoRA as the main study (4-bit base, rank 16,
  learning rate 1e-4, cosine schedule). Runs, all on the same replies:
  - `full`: whole replies, 2 epochs.
  - `r1024`, `r512`, `r256`: each reply cut to its first 1,024, 512 or 256 tokens, no end mark
    after a cut, 2 epochs. The levels of training context.
  - `dose`: whole replies, 8 epochs (the paper's ~8 passes); the adapters after epochs 1, 2, 4
    and 8 are evaluated. The schedule spans the 8 epochs.
- Evaluation: the main study's 226 test problems, its prompt (plain, except the cells named
  "reason"), the official evaluator on public and hidden tests, the last closed block, up to
  4,096 tokens. One-sample cells at the main study's 0.2 / top-p 0.95, 3 samples a problem:
  base, base asked to reason, the four `full`/`r*` adapters, the four doses, S2's adapter; at
  the paper's 1.1 / top-k 20 / top-p 0.8: base and `full`. Best of 8 at the main study's 0.6 /
  top-p 0.95, chosen by the public tests with the main study's rule (`nacre.select`): base, base
  asked to reason, `full`.
- Smaller evaluation limits (256, 512, 1,024, 2,048) by cutting the saved replies of base, base
  asked to reason, `full` and `dose` epoch 8; not regenerated.
- Runner: `scripts/ssd_reason_run.sh`; `harness/` holds the scripts and plans as they ran.

## Comparisons and test

Differences in points over the 226 problems, problems resampled 10,000 times, paired, 95%
interval. "Higher" needs the interval above zero; "no difference" needs it inside ±3 points.
Twelve intervals, in the plan's order:

1. `full` minus base. **Self-distillation helps the 3B model** when "higher".
2. `full` minus base asked to reason. **Training adds to asking** when "higher".
3. Base asked to reason minus base.
4. `full` minus `r1024`, `r512`, `r256`. **The context trend repeats** when `full` minus `r256`
   is "higher" and the estimates rise from `r256` to `r512` to `r1024` to `full`.
5. Dose: epoch 8 minus epoch 1, epoch 4 minus epoch 1.
6. `full` minus base at the paper's decoding.
7. `full` minus S2's adapter.
8. Best of 8: `full` minus base; base asked to reason minus base.

Counts, not tests: how many replies reason first (300 characters before the first code fence),
length, cut-off and no-code shares, pass rates by difficulty, the curve over limits.

## Expected values

| Quantity | Expected |
| --- | --- |
| Sampling: replies cut off at 4,096 | 1% to 6% |
| Sampling: completion tokens, mean | 750 to 1,150 |
| Base, pass@1 (main study's S0: 16.1) | 14.5 to 17.5 |
| Base asked to reason minus base | −4 to +2 |
| `full`: replies that reason first, unasked | 60% to 95% |
| `full` minus base | −3 to +2.5; "higher", 1 chance in 5 |
| `full` minus base asked to reason | −2 to +2 |
| `full` minus `r256` | −1 to +3 |
| `r256`: replies without code | 3% to 40% |
| Dose: epoch 8 minus epoch 1 | −4 to +1 |
| `full` minus base at the paper's decoding | −2 to +3 |
| Best of 8, base (main study's S1: 23.0) | 21 to 25 |
| Best of 8, `full` minus base | −3 to +2 |
| Base asked to reason: pass@1 at 512 tokens minus at 4,096 | −10 to −2 |

## Readings

- **`full` is higher than base, and higher than base asked to reason.** The paper's benefit
  repeats on the 3B model: self-distillation on its own reasoning makes it better than either
  the plain or the prompted model. The context and dose rows then say how it scales on the card.
- **`full` is higher than base, not higher than base asked to reason.** The benefit is the
  reasoning, which a prompt gives for free; training only makes it the default.
- **`full` is not higher than base.** Reasoning-first self-distillation does not help this model
  at this scale; with stages 1 to 4, the paper's benefit does not repeat on the 3B model here.
- **The context trend repeats** (see 4): the 4B model's dependence on length holds for the 3B
  model once it reasons. If the estimates are flat, the 3B model's reasoning does not carry the
  gain.
- **Best of 8**: if `full` adds to best of 8, training and sampling stack; if not, best of 8
  stays the better use of the card, as in the main study.

If nothing is higher, the next arms, each with its own predictions: keep only reasoning replies
whose program passes the tests (the 777 LiveCodeBench problems dated before the test split), and
the paper's other factor, the sampling temperature for training.
