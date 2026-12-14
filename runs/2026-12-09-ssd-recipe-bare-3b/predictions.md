# The released recipe on the 3B model, trained for more passes: predictions

Written on 2026-12-09 before the run. No reply of this session had been sampled outside the
rehearsal (`runs/ssd-recipe-bare-3b-rehearsal`, 48 prompts) and the 48-prompt probe named below.
Not edited afterwards. Outside the registered plan of the main study; stage 3d of the study of
why self-distillation added so little there. It replaces stage 3c's plan
(`runs/2026-12-07-ssd-recipe-bare/predictions.md`), which never ran, for the 3B model only.

## Why this session

Repeating the paper with its own checkpoint (stages 1b and the paper-protocol session) gave two
things that stage 3 did not copy when it ran the recipe on the 3B model:

- **How the training replies are written.** The released code sends a bare prompt with no chat
  template; stage 3 sent a chat. On a bare prompt the 3B model writes code first, and many
  replies repeat themselves to the limit.
- **Dose.** The paper trains about 80,000 sequences, about 8 passes over its ~10,000 problems.
  Stage 3 trained 2 passes (18,286 sequences) and the main study's adapter 3,184.

The gain of the paper's checkpoint also needed long replies at evaluation (−4.2, +2.4, +5.5
points at 4,096, 8,192 and 12,288 tokens). The 3B model's own replies are short (mean 259
tokens for the base model on the test split), so this session evaluates at 8,192 tokens, where
a reply that loops can still end.

## Question

With the released code's sampling and four passes over the paper's whole prompt pool, does a
low-rank adapter raise the 3B model's pass@1, and does more training help or hurt?

## Conditions

- Model: `Qwen/Qwen2.5-Coder-3B-Instruct` at the main study's revision.
- Sampling, as `generate.py`: the paper's 10,167 unique prompts, bare, temperature 1.6 (Table 3
  and the model card; the code's config says 1.5), top-k 20, top-p 0.8, repetition penalty 1.0,
  both end tokens, one reply a prompt, up to 4,096 tokens (the paper allows 65,536). Empty
  replies and the shortest tenth are dropped; nothing else is filtered and nothing is tested.
  A reply cut off at the limit stays, with no end mark. Plan: `configs/ssd_recipe_bare_3b.yaml`.
- Training: the main study's QLoRA settings (4-bit base, rank 16, learning rate 1e-4, cosine
  schedule), prompt and reply as chat messages, sequences cut to their first 4,096 tokens,
  4 epochs; the adapter at the end of each epoch is saved. The cosine schedule spans the four
  epochs, so the epoch-1 and epoch-2 adapters are not those of shorter runs.
- Evaluation, with `scripts/ssd_eval.py` as stage 3 but closer to the paper's protocol: the 454
  problems of v5 and v6, the paper's prompt, 2 samples a problem, up to 8,192 tokens, no closing
  at code blocks, the last closed block graded by the official evaluator on public and hidden
  tests, a few problems to a job. Cells:
  - base at 0.2 / top-p 0.95 (the main study's decoding), 0.7 / 20 / 0.8, 1.1 / 20 / 0.8;
  - the epoch-4 adapter at 1.1 and at 0.2; the epoch-1 and epoch-2 adapters at 1.1.
  The evaluation plan is written once the adapters exist; it names them and nothing else.

Forced by the card, and so different from the paper: 4,096 tokens a training reply, a low-rank
adapter on 4-bit weights instead of all weights, about 37,000 sequences instead of 80,000. The
time: about 7 hours of sampling and 14 of training, measured in the rehearsal and scaled.

## Comparisons and test

Differences in pass@1 points, problems resampled 10,000 times, paired, 95% interval. "Higher"
needs the interval above zero; "no difference" needs it inside ±3 points.

1. Epoch 4 at 1.1 against the base at 0.2, at 0.7 and at 1.1. The recipe **works here** when it
   is "higher" against all three, stage 3's rule.
2. Epoch 4 at 0.2 against the base at 0.2.
3. Epochs 1 and 2 at 1.1 against the base at 1.1, and epoch 4 against epoch 1 at 1.1: the dose.

Seven comparisons; the summary builds each on v5, v6 and all problems under two grading rules
(last and first block), 42 intervals. The ones on all problems, last block, are read.

## Expected values

| Quantity | Expected |
| --- | --- |
| Sampled replies cut off at 4,096 tokens | 35% to 55% |
| Completion tokens of a sampled reply, mean | 1,700 to 2,600 |
| Training loss, first tenth of the steps | 0.15 to 0.40 |
| Base at 0.2, pass@1 on all problems (stage 3, same decoding: 14.8) | 13.5 to 16.5 |
| Epoch 4 at 1.1, replies that reach 8,192 tokens | 10% to 60% |
| Epoch 4 at 1.1 minus base at 0.2 | −10 to −1 points |
| Epoch 4 at 1.1 minus base at 1.1 | −6 to +1.5 points |
| Epoch 4 at 0.2 minus base at 0.2 | −8 to +1 points |
| Epoch 4 minus epoch 1, both at 1.1 | −5 to +2 points |
| The recipe works here | 1 chance in 20 |

Why a loss is expected: half of the rehearsal's replies looped to the limit, the recipe keeps
them, and more passes teach them harder.

## Readings

- **Works here.** Stage 3's null came from sampling in chat format and from the dose; the
  paper's recipe carries to this model on this card.
- **Not higher, and the dose does not help.** The released recipe does not help this model at
  four times stage 3's passes. What the 3B model writes on a bare prompt is short code and loops,
  not the long reasoning the paper's 4B model learns; the remaining differences (all weights,
  80,000 sequences, 65,536 tokens) are not tested here.
- **Lower, and lower with more passes.** Training on the looping replies harms the model, and
  more of it harms more.
