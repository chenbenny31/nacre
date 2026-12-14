# The recipe sampled as the paper's released code samples, on two models: predictions

Written on 2026-12-07, after stages 1, 1b, 2 and 3, while the session that repeats the paper's
two rows with its evaluation code path (`runs/2026-12-07-ssd-paper-protocol`) was generating
and before any of its results. No reply of this session had been sampled outside the probe
named below. Not edited afterwards. This session is outside the registered plan of the main
study; it is stage 3c of a study of why self-distillation added so little there.

## Why this session

Stage 3 (`runs/2026-12-07-ssd-recipe`) ran the paper's recipe on the 3B model and found no
gain. It sampled the training replies in chat format. The paper's released code (apple/ml-ssd,
commit 2637d20, `data_generation/generate.py`) gives the engine the text of its prompt
template with no chat template, and writes prompt and reply into chat messages only for
training. The paper's text (appendix C.1) says the models are queried in chat format with a
system message; the two do not agree, and this session follows the code.

A probe outside any plan, 48 prompts with 4,096 tokens at the recipe's sampling setting:

| Replies | Median tokens | Cut off | No closed code block | Open with a code fence |
| --- | --- | --- | --- | --- |
| 4B model, chat format | 1,800 | 7 | 5 | 0 |
| 4B model, bare prompt | 4,096 | 35 | 31 | 0 |
| 3B model, chat format (2,048 tokens) | 195 | 0 | 0 | 46 |
| 3B model, bare prompt | 596 | 17 | 0 | 40 |

On a bare prompt the 4B model writes plain reasoning at length before its code ("We are given"
within the first 300 characters in 34 of 48 replies, and in 310 of 454 replies of the paper's
distilled checkpoint on LiveCodeBench; in 0 of 48 and 1 of 454 chat-format replies of the base
model). The 3B model writes code first, and a third of its replies repeat themselves up to the
limit. So stage 3 did not train on the kind of text the released code produces.

## Questions

1. With bare-prompt sampling, does a low-rank adapter on the paper's 4B model take on the
   behaviour of the paper's checkpoint, and does it pass its base model?
2. Does the same pipeline raise the pass@1 of the 3B model of the main study?

## Conditions

- Prompts: 1,200 drawn at random (seed 1) from the paper's pool of 10,167, the same for both
  models. The prompt is the paper's template; it equals the released code's text for all
  10,167, checked.
- Sampling, as `generate.py`: the bare prompt, temperature 1.6 (the paper's Table 3 and the
  model card; the code's config file says 1.5), top-k 20, top-p 0.8, repetition penalty 1.0,
  stop at either end token, one reply per prompt. Empty replies and the shortest tenth are
  dropped. Nothing else is filtered and no reply is checked.
- Training: the main study's QLoRA settings as in stage 3 (4-bit base, rank 16, learning rate
  1e-4, two epochs), on prompt and reply as chat messages. The adapter of the second epoch is
  the one evaluated.
- Evaluation: the paper's evaluation code path as in `runs/2026-12-07-ssd-paper-protocol`
  (`scripts/ssd_paper_generate.py`, 12,288 tokens, no closing, the paper's grader, the official
  evaluator beside it).
  - 4B: the adapter at temperature 1.1 with top-k 20 and top-p 0.8, on the 131 problems of v6,
    one sample. The base model at 0.7 and the paper's checkpoint at 1.1 are the cells of the
    paper-protocol session.
  - 3B: the base model at 0.2 with top-p 0.95 (the main study's decoding), at 0.7 and at 1.1,
    and the adapter at 1.1 and at 0.2, on all 454 problems, two samples.

Forced by the card, and so different from the paper:

- A reply is sampled up to 4,096 tokens where the paper allows 65,536; the 4B model generates
  about 230 tokens a second here. A reply cut off at the limit stays in the training set, with
  no end mark after it.
- A low-rank adapter on 4-bit weights where the paper trains all weights with Megatron-LM;
  about 2,200 sequences where the paper trains on 80,000.
- A training sequence keeps its first `max_length` tokens: the loss is the paper's on the
  positions kept. `max_length` is the largest of 3,072, 4,096, 5,120 and 6,144 at which one
  training step of the 4B model stays under 11,000 MiB of reserved memory in the probe that
  runs before the session; both models use that value. `configs/ssd_recipe_bare.yaml` is
  changed to it before the run, and `harness/` holds the file as it ran.
- The evaluation differs from the paper's as the paper-protocol session's does: 12,288 tokens,
  one or two samples, vLLM 0.34.0.

## Comparisons and test

Differences in pass@1 points under the paper's grader: problems resampled 10,000 times,
paired, 95% interval. "Higher" needs the interval above zero; "no difference" needs it inside
±3 points.

- 3B, on all problems, v5 and v6: the adapter at 1.1 against the base at 0.2, at 0.7 and at
  1.1; the adapter at 0.2 against the base at 0.2. The recipe **works here** when the adapter
  at 1.1 is "higher" than the base at each of its three decodings on all problems, the rule of
  stage 3. Four comparisons on three splits under two grading rules (last block, first
  block): 24 intervals, and the same 24 under the official evaluator.
- 4B, on v6: the adapter at 1.1 against the base at 0.7, and against the paper's checkpoint at
  1.1. Two comparisons under two grading rules: 4 intervals, and the same 4 under the official
  evaluator. With one sample of 131 problems a difference under about 7 points cannot be told
  from zero, so the estimate is read beside the checkpoint's.
- Counts, not tests: how the adapter's replies open, how long they are, how many end by
  themselves, how many hold no code, each beside the base model and the paper's checkpoint.

## Expected values

| Quantity | Expected |
| --- | --- |
| 4B sampling, replies cut off at 4,096 tokens | 60% to 82% |
| 4B sampling, completion tokens of a reply, mean | 3,200 to 3,800 |
| 3B sampling, replies cut off at 4,096 tokens | 25% to 45% |
| 3B sampling, replies that open with a code fence | 70% to 90% |
| 4B adapter, replies on v6 that open with "I'll solve this" (base: 96% in stage 1b) | under 10% |
| 4B adapter, completion tokens of a reply on v6, mean (base: about 2,100) | 5,000 to 10,500 |
| 4B adapter, replies without a closed block at 12,288 tokens | 8% to 40% |
| 4B adapter at 1.1 minus base at 0.7, v6 | −6 to +6 points; "higher", 1 chance in 10 |
| 4B adapter at 1.1 minus the paper's checkpoint at 1.1, v6 | −10 to +2 points |
| 3B base at 0.2, pass@1 on all problems | 13 to 16.5 |
| 3B adapter at 1.1, replies that reach 12,288 tokens | 15% to 60% |
| 3B adapter at 1.1 minus base at 0.2, all problems | −9 to −1 points |
| 3B adapter at 1.1 minus base at 1.1, all problems | −6 to +1.5 points |
| The recipe works here, as defined above | 1 chance in 20 |

Why a loss is expected for the 3B model: a third of its sampled replies repeat a block up to
the limit, the released code's filter keeps them, and the paper's grader takes the last block
of a reply. For the 4B model the direction is open: the adapter should learn to write the long
reasoning, but it sees 2,200 sequences cut at about 4,000 tokens where the paper's checkpoint
saw 80,000 of up to 65,536.

## Readings

- **4B: the adapter writes like the paper's checkpoint and is above its base in estimate, by
  half of the checkpoint's own difference or more.** The local pipeline carries the paper's
  effect on the paper's model. The 3B result is then about that model, not about the adapter
  or the dose.
- **4B: the adapter writes like the checkpoint and is not above its base.** The style alone is
  not the gain at this scale. What is left is what the card cannot give: all weights, 80,000
  sequences, replies of up to 65,536 tokens. The 3B result then cannot say whether the model
  or the scale is the reason.
- **4B: the adapter does not write like the checkpoint.** 2,200 sequences with a low-rank
  adapter do not move the model that far; the same limit applies to the 3B result.
- **3B: the recipe works here.** Stage 3's null came from sampling in chat format.
- **3B: it does not.** The released recipe does not help the main study's setting. Read with
  the 4B result above, and with the sampling counts: what this model writes on a bare prompt
  is short code and repeats, not the reasoning the 4B model writes.
