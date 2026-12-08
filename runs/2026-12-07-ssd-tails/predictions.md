# Next-token distributions of base and distilled models: predictions

Written on 2026-12-07, after the stage 3 training (`runs/2026-12-07-ssd-recipe`) and before its
evaluation was seen, and before any run of this session. Not edited afterwards. This session is
outside the registered plan of the main study; it is stage 2 of a study of why
self-distillation added so little there.

## Question

The simple self-distillation paper (arXiv 2604.01193) names a change in the next-token
distribution as the way its method works: less probability in the tail, most of all where the
model is sure of the next token, with room left among the top tokens where it is not. Does the
paper's distilled model show that change against its base model when measured here? Does the
main study's adapter show it? Does the adapter trained with the paper's recipe on the 3B model?

## Conditions

- Three pairs of a base and a distilled model (`configs/ssd_tails.yaml`): the paper's
  `Qwen3-4B-Instruct-2507` and `SimpleSD-4B-instruct`; `Qwen2.5-Coder-3B-Instruct` with the
  main study's adapter; the same model with the second-epoch adapter of stage 3.
- Both models of a pair read the same text: the base model's own reply to a LiveCodeBench
  problem (first sample, the paper's prompt, written at 0.7 with top-k 20 and top-p 0.8), the
  first 2,048 tokens, for every problem whose reply holds a code fence.
- At every reply position, from the full distribution at temperature 1: tail mass (the
  probability outside the 20 likeliest tokens), entropy, head entropy (among those 20), and
  nucleus tokens (how many tokens top-p 0.8 keeps).
- Positions are grouped by the base model's probability of its first choice: sure (at least
  0.9), between, open (under 0.5), and all positions.
- Weights in bfloat16, adapters on the unquantized base, as they are served for evaluation.
- Run with `scripts/ssd_tails.py`; `harness/` holds it as it ran.

This is not the paper's own analysis. Its figures come from its code and its choice of
positions; whether the measures here equal them was not verified.

## Comparisons and test

For each pair, group and measure: the distilled model's value minus the base model's, as the
mean over problems of a problem's own mean over its positions; problems resampled 10,000
times, 95% interval. "Lower" needs the interval under zero, "higher" above zero. Three pairs,
four groups and four measures: 48 intervals are looked at. The ones the readings rest on are
tail mass at sure positions, tail mass at all positions and head entropy at open positions,
nine in all.

## Expected values

| Quantity | paper-4b | main-adapter-3b | recipe-3b |
| --- | --- | --- | --- |
| Tail mass, sure positions | lower, 8 in 10 | lower, 5 in 10 | lower, 8 in 10 |
| Tail mass, all positions | lower, 8 in 10 | lower, 6 in 10 | lower, 8 in 10 |
| Tail mass, all positions, distilled as a share of base | 20% to 70% | 70% to 105% | 30% to 80% |
| Head entropy, open positions | higher, 5 in 10 | inside ±0.05 nats, 6 in 10 | higher, 6 in 10 |

- The relative drop in tail mass at all positions is larger for recipe-3b than for
  main-adapter-3b: 7 chances in 10.
- The paper's pair is read on text of the base model. The distilled model writes much longer
  reasoning (stage 1), so this text is not what it would write; that can raise its entropy and
  hide a drop.

## Readings

- **paper-4b shows lower tail mass.** The measure sees the change the paper describes, and the
  two 3B rows can be read against it.
- **paper-4b does not.** The measure, or the base model's text, does not show the paper's
  change. The 3B rows are reported and no conclusion about the mechanism is drawn.
- **recipe-3b shows the drop and main-adapter-3b does not, or a much smaller one.** The main
  study's samples (temperature 0.8, verified, 3,184 sequences) did not reshape the
  distribution the way the paper's recipe does. With a gain in stage 3 that is the reason the
  main study found none; without a gain, the reshaping alone does not raise pass@1 on this
  model.
- **Neither 3B adapter shows the drop.** A rank-16 adapter at this dose does not move the
  distribution as the paper's full training does, and stage 3 cannot test the paper's method.
- **Both show it.** The main study's adapter did change the distribution in the paper's
  direction, and its null result needs another reason than the recipe's sampling setting.
