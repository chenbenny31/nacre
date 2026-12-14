# Self-distillation of Qwen3-1.7B, thinking: predictions

Written on 2026-12-11 before the run. Not edited afterwards. Outside the registered plan of the
main study; stage 8 of the self-distillation study. The values below were set after the
rehearsal in `runs/ssd-think-rehearsal` (48 sampling prompts, 6 test problems, code check only),
which showed 31 of 48 sampling replies cut off at 8,192 tokens and no test reply finishing its
thinking on those 6 hard problems.

## Why this study

The paper's checkpoint, a 4B model that reasons at length, gains over its base on this card (+5.5
points at 12,288 tokens). The main study's 3B coder, which answers in about 200 tokens and loses
2.7 points when asked to reason, gained in none of stages 3 to 7. So the question is whether the
difference is the model's size or its type. Qwen3-1.7B is smaller than the 3B and is built to
think at length.

## Question

1. Gate: does Qwen3-1.7B pass more of the test problems when it thinks, within the 8,192 tokens
   the card holds, than when it answers directly? Only then can it stand for a small model that
   reasons well.
2. If so: trained on its own thinking replies to the paper's prompts, does it gain over its base,
   alone and as best of 8?

## Conditions

- Model: `Qwen/Qwen3-1.7B` at revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
- Evaluation: the main study's 226 test problems and prompt, the official evaluator on public and
  hidden tests, the last closed block (it may lie inside unfinished thinking), seed 6. Thinking:
  the model card's 0.6 / top-k 20 / top-p 0.95, up to 8,192 tokens, 3 samples a problem. Directly
  (`enable_thinking: false`): the card's 0.7 / top-k 20 / top-p 0.8, same limit.
- Sampling: 1,200 prompts drawn at random (seed 1) from the paper's rStar-Coder pool, one reply
  each, thinking on, the paper's 1.6 / top-k 20 / top-p 0.8, up to 8,192 tokens, the main study's
  chat prompt. No tests. **Departure from the paper, forced by the card:** replies cut off at
  8,192 are dropped before the paper's filter (empty replies, the shortest tenth).
- Training: QLoRA as stages 5 to 7 (rank 16, learning rate 1e-4), 2 epochs, sequences up to
  10,240 tokens.
- Evaluation of the adapter: thinking as base, 3 samples. Best of 8 at the thinking setting,
  chosen by the public tests (`nacre.select`), base and adapter. The gate's two cells are copied
  into the evaluation, not sampled again.
- Best-of-8 limit, fixed now: 8,192 tokens if the gate's base cell, at its measured tokens per
  second and mean length, puts the two best-of-8 cells under 3 hours together; otherwise 4,096,
  for both cells.
- Token-limit curve: the saved replies of base and adapter cut to 1,024, 2,048 and 4,096 tokens.
- Runner: `scripts/ssd_think_run.sh` (phases `gate` and `main`); `harness/` holds the files as
  they ran.

## Comparisons and test

Differences in points over the 226 problems, problems resampled 10,000 times, paired, 95%
interval. "Higher" needs the interval above zero; "no difference" needs it inside ±3 points.

1. Gate: base thinking minus base directly. **The study goes on only when "higher".**
2. Adapter minus base. **Self-distillation helps a small thinking model** when "higher".
3. Adapter minus base directly.
4. Best of 8: adapter minus base.

Four intervals if the gate passes, one if it does not.

Counts, not tests: the share of replies that close their thinking, mean length, speed, the
training set's size, the curve.

## Expected values

| Quantity | Expected |
| --- | --- |
| Gate, base thinking, pass@1 | 12% to 30% |
| Gate, base thinking, replies that close their thinking | 40% to 75% |
| Gate, base thinking, completion tokens, mean | 4,500 to 7,000 |
| Gate, base directly, pass@1 | 8% to 16% |
| Gate, thinking minus directly | +2 to +15; "higher", 3 chances in 4 |
| Sampling, replies cut off at 8,192 | 40% to 75% |
| Training replies kept | 250 to 650 |
| Adapter, replies that close their thinking, minus base | −5 to +20 points |
| Adapter minus base | −5 to +4; "higher", 1 chance in 5 |
| Adapter minus base directly | −3 to +12 |
| Best of 8, base | 15% to 35% |
| Best of 8, adapter minus base | −5 to +5 |

## Readings

- **Gate not passed.** Within 8,192 tokens the model cannot use its thinking on these problems:
  the card's context, not the model, is the binding limit. The study stops; whether size or type
  decides stays open.
- **Gate passed, adapter higher than base.** The paper's kind of gain appears on a model smaller
  than the 3B once it reasons well: the 3B result comes from its type, not its size. With one
  run and one seed, a repeat comes before a claim. If the adapter also closes its thinking more
  often, the gain may come from shorter thinking under the limit rather than better thinking;
  the curve and the close shares are read for that, not tested.
- **Gate passed, adapter not higher.** Type alone does not bring the gain on this card. The
  remaining differences from the paper (QLoRA against full fine-tuning, about 1,000 sequences
  against 80,000, 8,192 tokens against 65,536) are what this card cannot test.
- **Best of 8**: as in stages 5 to 7, read beside the single-sample result.
