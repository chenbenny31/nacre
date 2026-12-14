# Self-distillation recipe on the paper's 4B model: predictions

Written on 2026-12-07, after stages 1, 2 and 3 (`runs/2026-12-06-ssd-check`,
`runs/2026-12-07-ssd-tails`, `runs/2026-12-07-ssd-recipe`) and while stage 1b
(`runs/2026-12-07-ssd-budget`) was running, before its results and before any sampling,
training or evaluation of this session. Not edited afterwards. This session is outside the
registered plan of the main study; it is stage 3b of a study of why self-distillation added so
little there.

## Why this session

Stage 3 ran the paper's recipe at local scale on `Qwen2.5-Coder-3B-Instruct` and found no gain.
Its predictions fixed the next step for that case: the same recipe on
`Qwen3-4B-Instruct-2507`, a model for which the paper (arXiv 2604.01193) reports a gain.

Seen before writing, from checks outside any plan: 48 prompts sampled from this model at
temperature 1.6 gave a median reply of 1,800 tokens, 7 replies cut off at 4,096 tokens, 3
without a code fence and none that starts with one; one training step of 3,072 tokens took
12.0 GiB with the loss as stage 3 computed it, which is all the card has.

## Question

Does the paper's recipe, at the scale this card allows, raise the pass@1 of
`Qwen3-4B-Instruct-2507` on LiveCodeBench in this harness?

## Conditions

- Prompts: 2,000 drawn at random (seed 1) from the 10,167 of the paper's pool
  (`configs/ssd_recipe_4b.yaml`).
- Sampling: one reply per prompt at temperature 1.6, top-k 20, top-p 0.8, up to 4,096 tokens.
  No reply is checked. Empty replies, replies that reach the token limit and then the shortest
  tenth are left out.
- Training: the main study's QLoRA settings (4-bit base, rank 16, learning rate 1e-4, two
  epochs). The loss is the same as in stage 3 and is computed a piece of positions at a time,
  so that sequences up to 6,144 tokens fit; a check before training compares its gradient with
  the model's own loss and measures the memory of a 6,144-token step. If that step does not
  fit, the largest length that fits is used and the examples left out are counted.
- Evaluation: `scripts/ssd_eval.py` on the 454 LiveCodeBench problems of August 2024 to May
  2025, 2 samples per problem, up to 4,096 tokens, closed at two code blocks, the paper's
  prompt. The adapter of the second epoch at 1.1 with top-k 20 and top-p 0.8 and at 0.2 with
  top-p 0.95. The base model's two cells are those of stage 1 (0.7 and 0.2), copied: same
  model revision, prompt, seeds and limits.
- The measure of stage 2 (`scripts/ssd_tails.py`) is taken for this adapter against its base,
  on the base model's replies of stage 1.

Known differences from the paper: a low-rank adapter on 4-bit weights where the paper trains
all weights; about 3,000 sequences where the paper trains on 80,000; training replies up to
4,096 tokens where the paper allows 65,536; evaluation with 4,096 tokens and 2 samples where
the paper uses 32,768 and 10.

## Comparisons and test

Differences in pass@1 points on all problems, v5 and v6: problems resampled 10,000 times,
paired, 95% interval; "higher" needs the interval above zero, "no difference" needs it inside
±3 points. The recipe **works here** when the adapter at 1.1 is "higher" than the base model
at 0.7 and at 0.2 on all problems. Looked at beside it: the adapter at 0.2 against the base at
0.2, and the adapter at 1.1 against itself at 0.2. Four comparisons on three splits under two
grading rules: 24 intervals.

## Expected values

| Quantity | Expected |
| --- | --- |
| Replies cut off at 4,096 tokens when sampling | 8% to 22% |
| Training examples | 1,350 to 1,620 |
| Adapter at 1.1, replies without code in the evaluation | 8% to 25% (base at 0.7: 10.0%) |
| Adapter at 1.1, completion tokens per reply, mean | 1,700 to 2,600 (base at 0.7: 1,816) |
| Adapter at 1.1, pass@1 on all problems | 26 to 32 (base: 28.9 at 0.7, 30.7 at 0.2) |
| Adapter at 1.1 minus base at 0.7, all problems | −3 to +3 points |
| The recipe works here, as defined above | 1.5 chances in 10 |
| Adapter at 1.1 "lower" than the base at 0.7 | 2.5 chances in 10 |
| Adapter at 0.2 minus base at 0.2 | −3 to +1 points; "lower", 3 chances in 10 |
| Tail mass at all positions, adapter as a share of base | 25% to 70% |

## Readings

- **The recipe works here.** At this scale it raises the paper's model and not the 3B model
  of the main study, so that model, or its way of answering with code alone, is why stage 3
  found no gain.
- **It does not, and the adapter's replies are cut off about as often as the base model's.**
  An adapter of this size and dose does not repeat the paper's gain at 4,096 tokens. Whether
  full training at the paper's dose would, on either model, cannot be settled on this card.
- **It does not, and the adapter's replies are cut off much more often.** As in stage 1, the
  token limit may be what is measured. The table of replies with and without code is read
  beside the pass rates, and a continuation with more tokens would be a further session.
