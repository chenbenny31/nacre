# Weights check predictions

Written on 2026-12-05 before the run. Not edited afterwards.

## Question

The adapter was trained on 4-bit base weights and is served on bf16 ones (design §7.5). Does
the distilled model's pass rate differ between the two?

This is not a registered test. Its result goes to the limitations section of the report and
changes nothing in `configs/frozen.yaml`.

## Conditions

- Values from `configs/frozen.yaml` at the commit tagged `frozen`. The code of this check was
  added after the tag and was not committed when it ran; `harness.patch` in this directory
  is that code. Run with
  `make weights-check SESSION=runs/2026-12-05-weights-check EVAL_DEV=runs/2026-12-03-eval-dev`.
- 30 of the 52 dev problems, drawn with seed 0. The `distilled` adapter, seeds 1, 2 and 3,
  one sample per problem at temperature 0.2 and top-p 0.95, at most 2,000 tokens.
- Three ways of running the adapter:
  1. transformers, base weights in 4-bit as in training (NF4, double quantization, bf16
     compute);
  2. transformers, base weights in bf16;
  3. vLLM, base weights in bf16: the served single-sample jobs of
     `runs/2026-12-03-eval-dev`, read from its files.
- In transformers the model's own top-k and repetition penalty are switched off, because the
  server runs on vLLM's defaults (`--generation-config vllm` in `nacre/serve.py`;
  `transformers/generation/utils.py` at 5.22.2 adds neither processor at top-k 0 and
  penalty 1.0). Generation is one sequence at a time under bf16 autocast, and is not timed.
- Both evaluators score every reply, as in the other sessions.

## Departures from the design

- **A third arm.** Design §7.5 compares 4-bit in transformers with vLLM. bf16 in transformers
  is added so that a difference can be put on the weights or on the engine.
- **The vLLM side is not sampled again.** Its replies are those of 2026-12-03, drawn at 128
  concurrent sequences with the cache of that day. I take the pass rate not to depend on
  that; this is not verified.
- The two engines draw their samples independently, and a seed means something else in each.
  So a problem can differ between arms by chance; the "engine alone" row shows how much.

## Comparisons and readings

The pass rate is the share of problems whose reply passes every test by the official
evaluator; a problem's value is its mean over the three seeds. Differences, each with a
paired bootstrap over the 30 problems, 10,000 resamples, generator seed 0:

| Difference | What differs |
| --- | --- |
| 4-bit in transformers minus bf16 in vLLM | design §7.5: as trained against as served |
| 4-bit minus bf16, both in transformers | the base weights alone |
| bf16 in transformers minus bf16 in vLLM | the engine alone |

Read as in design §9.4: interval above or below 0, the first is higher or lower; whole
interval inside ±3 points, no difference; otherwise cannot tell. With 30 problems "cannot
tell" means only that this check is too small to show a difference of a few points, and the
report says so with the interval.

Also reported: how many prompts have the same number of tokens in both engines. Fewer than
all 30 would mean the two engines do not render the same prompt, and the comparison of
engines would not be read.

## Expected

On all 52 dev problems the served distilled model passed 11 problems in each of the three
seeds (21.2%).

- Each arm passes 15% to 30% of the 30 problems.
- The three differences are each within ±5 points. I do not expect a direction for the
  weights.
- At temperature 0.2 most problems pass in all seeds or in none, so few problems decide a
  difference. "Cannot tell" for all three rows: six chances in ten. "No difference" for the
  weights-alone row: three in ten. A difference whose interval excludes 0: one in ten.
- All 30 prompts have the same number of tokens in both engines.
- No unexplained difference between the two evaluators. At most 2 of the 90 replies of an
  arm are cut off at 2,000 tokens.
- The session takes 15 to 30 minutes.
