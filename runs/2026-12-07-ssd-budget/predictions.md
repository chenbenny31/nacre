# Self-distillation check with more tokens: predictions

Written on 2026-12-07, after stage 1 (`runs/2026-12-06-ssd-check`) and before any run of this
session. Not edited afterwards. This session is outside the registered plan of the main study;
it is stage 1b of a study of why self-distillation added so little there.

## Why this session

Stage 1 gave every reply 4,096 tokens. At that limit half of the replies of the paper's
distilled model (`apple/SimpleSD-4B-instruct`) held no code: they were still reasoning. Its
pass@1 was 1.9 points under the base model's, "cannot tell". The paper allows 32,768 tokens.
So stage 1 did not test the paper's gain; it mostly measured the limit.

A check outside any plan, 12 problems with 8,192 tokens and the special tokens shown: the
distilled model wrote no end-of-turn token in 11 of 12 replies, and 3 of 12 still held no code.
The server is not missing a stop token; the checkpoint keeps writing.

## Question

Does the distilled model pass the base model when both get more tokens? How does the
difference move with the budget?

## Conditions

- The two cells of stage 1 that repeat the paper's rows: the base model at 0.7 and the
  distilled model at 1.1, both with top-k 20 and top-p 0.8, the paper's prompt.
- The first sample of each of the 454 problems. A reply that was cut off at 4,096 tokens is
  continued: the model gets the prompt and the text it wrote, and writes on, to 8,192 tokens
  and then to 12,288. The reply is still closed at two closed code blocks, and the last and the
  first closed block are graded, as in stage 1.
- 12,288 is the largest budget this card holds beside a 4B model, one sequence at a time.
- Run with `scripts/ssd_extend.py` and `configs/ssd_budget.yaml`, summarized with
  `scripts/ssd_summary.py`; `harness/` holds them as they ran.

What a continued reply is not: the text written so far is split into tokens again, which can
differ from the tokens the model produced, and the continuation has a seed of its own. It was
not verified that this gives the same replies as one uninterrupted request.

## Comparisons and test

Differences in pass@1 points on v6, v5 and all problems, problems resampled 10,000 times,
paired, 95% interval. "Higher" needs the interval above zero; "no difference" needs it inside
±3 points. The primary comparison is the distilled model against the base model at 12,288
tokens, on all problems and on v5. Six comparisons on three splits under two grading rules:
36 intervals are looked at.

## Expected values

| Quantity | 4,096 (stage 1, two samples) | 8,192 | 12,288 |
| --- | --- | --- | --- |
| Distilled, replies without code | 50.0% | 25% to 40% | 15% to 32% |
| Base, replies without code | 10.0% | 5% to 9% | 4% to 8% |
| Distilled, pass@1, all problems | 27.0 | 29 to 35 | 30 to 38 |
| Base, pass@1, all problems | 28.9 | 29 to 32 | 29 to 32 |
| Distilled minus base, all problems | −1.9 | −1 to +4 | 0 to +6 |

- The difference grows from each budget to the next: 7 chances in 10.
- "Higher" at 12,288 tokens on all problems: 3 chances in 10. The paper's gain is 7.5 points on
  v6 and 11.4 on v5; with one sample of 454 problems a difference under about 3.5 points cannot
  be told from zero here.

## Readings

- **"Higher" at 12,288.** The paper's gain is repeated in direction on this card. Its size is
  set beside the paper's, with the budget still under half of the paper's.
- **The difference grows with the budget, and the interval at 12,288 still holds zero.** The
  result agrees with the paper and does not show it. The card cannot give more tokens, so the
  paper's number is not repeated here, and the report says so.
- **The difference does not grow.** More tokens are not what the distilled model lacks in this
  harness. What else differs from the paper's evaluation stays unexamined: 10 samples, its
  vLLM version, grading on hidden tests only with its list of imports.
- In every case the budget curve is a measurement of its own: how many tokens the paper's
  distilled model needs before it answers, against the base model.
