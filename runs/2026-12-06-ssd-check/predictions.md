# Self-distillation check: predictions

Written on 2026-12-06 and rewritten once after the rehearsals, before the run. Not edited
afterwards. This session is outside the registered plan of the main study; it is stage 1 of a
study of why self-distillation added so little there.

## Question

Does our harness show the gain that the simple self-distillation paper (arXiv 2604.01193)
reports for its own released 4B model? And does that gain remain at the main study's decoding,
temperature 0.2?

## Conditions

- Models: `Qwen/Qwen3-4B-Instruct-2507` and the paper's distilled checkpoint of it,
  `apple/SimpleSD-4B-instruct`, at the revisions in `configs/ssd_check.yaml`, bf16, vLLM.
- Problems: LiveCodeBench, contests of August 2024 to May 2025, 454 problems. The paper's
  splits are v6 (February to May 2025, 131 problems) and v5 (August 2024 to February 2025,
  374 problems); they share February 2025.
- Prompt: the paper's evaluation prompt, one user message, taken from its public code.
- Four cells: the base model at the paper's base decoding (0.7, top-k 20, top-p 0.8) and at
  the main study's (0.2, top-p 0.95); the distilled model at the paper's decoding for it (1.1,
  top-k 20, top-p 0.8) and at 0.2.
- Run with `scripts/ssd_eval.py`, summarized with `scripts/ssd_summary.py`. Neither was
  committed when it ran; `harness/` holds them and the plan as they ran.

What the rehearsals showed, and what was changed because of it:

- The distilled checkpoint does not end its turn. On six problems it wrote its reasoning and
  its code again and again until the token limit, 5 to 19 closed code blocks in 4,096 tokens.
  The base model stopped by itself after about 900 tokens.
- Beside a 4B model this card holds a cache of about 14,000 tokens, so few sequences run at
  once. The paper's 10 samples of up to 65,536 tokens are out of reach.
- So: 2 samples per problem; a reply is closed when it holds two closed code blocks or
  reaches 4,096 tokens; the code graded is the last closed block, the paper's rule, and the
  first closed block is graded beside it.
- With these limits some replies of the distilled model hold no closed block (3 of 12 at 1.1
  in the last rehearsal). They count as failures, so the distilled model's score here is a
  lower bound of what the paper's protocol would give it.

Other differences from the paper's evaluation:

- Grading is the official LiveCodeBench evaluator in our sandbox, on public and hidden tests.
  The paper's code grades the hidden tests only and puts a list of imports before every
  program.
- Both models were published after every problem here, so no score is on unseen problems.

## Comparisons and test

The four comparisons of the plan, each on v6, v5 and all problems: the difference in pass@1
points, problems resampled 10,000 times, paired, 95% interval. "Higher" or "lower" needs the
interval clear of zero; "no difference" needs it inside ±3 points; otherwise "cannot tell".
The primary comparison is the first, the distilled model at 1.1 against the base model at
0.7, on all problems and on v5. 12 intervals are looked at, each for two grading rules.
pass@5 is not reported: it needs five samples.

## Expected values

| Quantity | Paper | Expected here |
| --- | --- | --- |
| Base at 0.7, pass@1, v6 / v5 | 34.0 / 34.3 | 30 to 38 on each |
| Distilled at 1.1, pass@1, v6 / v5 | 41.5 / 45.7 | 33 to 44 / 36 to 47, lower than the paper because of the limits |
| The paper's gain, v6 / v5 | +7.5 / +11.4 | "higher" on v5 and on all problems, 6 chances in 10 |
| Gain at 0.2 for both | not in the paper | less than half the gain above, 6 in 10 |
| Base at 0.7 against base at 0.2 | flat sweeps, spread 1.5 to 3.0, over 0.5 to 1.3 | inside ±3, 6 in 10 |
| Distilled at 1.1 against distilled at 0.2 | not in the paper | no expectation |
| Replies cut off at 4,096 tokens | | base under 5%; distilled 10% to 30% |
| Replies without a closed block | | base under 3%; distilled 5% to 25% |

## Readings

- **The paper's gain appears** (primary comparison "higher"): the harness shows it, and the
  later stages can use the harness.
- **It appears at the paper's decoding and not at 0.2** ("no difference" there, or less than
  half): low-temperature decoding is one measured reason a distilled model shows no gain. It
  holds for this model; whether it holds for the 3B model is stage 3.
- **It is as large at 0.2**: decoding temperature is not the reason.
- **It does not appear**: with a share of the distilled model's replies lost to the limits,
  that is not evidence against the paper. The loss is reported, and the first-block and
  last-block gradings are compared, before anything is concluded.
