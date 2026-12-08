# Self-distillation recipe on the 3B model: predictions

Written on 2026-12-07 before any sampling, training or evaluation of this session, and before
the results of stage 1 (`runs/2026-12-06-ssd-check`) were seen. Not edited afterwards. This
session is outside the registered plan of the main study; it is stage 3 of a study of why
self-distillation added so little there.

## Question

Does the recipe of the simple self-distillation paper (arXiv 2604.01193), at the scale this
card allows, raise the pass@1 of `Qwen2.5-Coder-3B-Instruct` on LiveCodeBench? At which
decoding?

## Conditions

- Prompts: the paper's pool, the 10,167 problems of rStar-Coder's seed set that have a passed
  solution, in the paper's training prompt (`configs/ssd_recipe.yaml`).
- Sampling: one reply per prompt from the base model at temperature 1.6, top-k 20, top-p 0.8,
  the paper's setting for its Qwen instruct models. No reply is checked. Empty replies and the
  shortest tenth are dropped, as in the paper's public code.
- Training: the main study's QLoRA settings (4-bit base, rank 16, learning rate 1e-4, two
  epochs), sequences up to 3,072 tokens. Adapters are saved after 3,184 sequences, the main
  study's dose, and after each epoch.
- Evaluation: `scripts/ssd_eval.py` on the 454 LiveCodeBench problems of August 2024 to May
  2025, 3 samples per problem, the paper's evaluation prompt. The plan of the cells is written
  after training, because it names the adapters; it holds the base model and every saved
  adapter at 0.2 with top-p 0.95 (the main study's decoding) and at 1.1 with top-k 20 and
  top-p 0.8 (the paper's decoding for a distilled model), the base model at 0.7 as well, the
  main study's adapter at 0.2 and 1.1, and the base model and the last adapter once more with
  the main study's prompt at 0.2.
- v6 (February to May 2025, 131 problems) is later than the base model's release, so it is the
  split on unseen problems.

Known differences from the paper: a low-rank adapter on 4-bit weights where the paper trains
all weights; about 18,000 sequences where the paper trains on 80,000; replies cut at 2,048
tokens where the paper allows 65,536; the paper gives no sampling setting for this model.

## Comparisons and test

Differences in pass@1 points on all problems, v5 and v6: problems resampled 10,000 times,
paired, 95% interval; "higher" needs the interval above zero, "no difference" needs it inside
±3 points. The recipe **works here** when the adapter of the second epoch at 1.1 is "higher"
than the base model at each of its three decodings (0.2, 0.7, 1.1) on all problems. Looked at
beside it: the same adapter at 0.2 against the base at 0.2; the two earlier adapters, for the
dose; the main study's adapter at 1.1 against the base at 1.1.

## Expected values

| Quantity | Expected |
| --- | --- |
| Replies cut off at 2,048 tokens when sampling at 1.6 | 5% to 25% |
| Kept replies that hold a code fence | at least 80% |
| Training examples over 3,072 tokens | under 3% |
| Base model, pass@1 on all problems, at 0.2 | 14% to 22% |
| Second-epoch adapter at 1.1 minus base at 0.2 | −1 to +4 points; "higher", 3 chances in 10 |
| The recipe works here, as defined above | 3 chances in 10 |
| Second-epoch adapter at 0.2 minus base at 0.2 | "no difference" or "cannot tell", 7 in 10 |
| Main study's adapter at 1.1 minus base at 1.1 | "no difference" or "cannot tell", 7 in 10 |

The paper's weakest model, at 12.7% pass@1, gained 3.5 points on v6 and 0.8 on v5 with all
weights trained. That, and the smaller update here, is why a gain is not the expected outcome.

## Readings

- **The recipe works here.** The main study's null came from its own recipe. Which part of it
  (sampling setting, test filter, dose, decoding) is the next stage.
- **It does not.** The same recipe is run on `Qwen3-4B-Instruct-2507`, for which the paper
  reports a gain, with fewer prompts because that model is slow on this card. A gain there
  means the 3B model is the reason; none means an adapter of this size and dose does not
  reproduce the paper, and the question cannot be settled on this card.
- **The adapter is higher at 1.1 and not at 0.2.** Decoding temperature is part of the
  reason, as stage 1 asks for the paper's own model.
