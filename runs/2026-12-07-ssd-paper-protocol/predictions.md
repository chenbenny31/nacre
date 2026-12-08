# The paper's two rows with the paper's evaluation code path: predictions

Written on 2026-12-07, after stages 1, 2 and 3 and the 8,192-token step of stage 1b, while
the 12,288-token step of stage 1b was running, and before any result of the session that
grades stage 1b's replies with the paper's grader (`runs/2026-12-07-ssd-paper-grader`). No
reply of this session had been generated. Not edited afterwards. This session is outside the
registered plan of the main study; it is part of a study of why self-distillation added so
little there.

## Why this session

Stages 1 and 1b did not copy the paper's evaluation in three ways that the card does not
force. The paper's released code (apple/ml-ssd, commit 2637d20, `evaluation/benchmark.py`
and `evaluation/livecodebench_utils.py`) was read against `scripts/ssd_eval.py`:

- **Closing.** `LiveCodeBenchV6.generate` stops a reply at the end-of-sequence token or at
  the token limit, and `evaluate_single_example` grades the last closed block of the whole
  reply. Stages 1 and 1b closed a reply at its second closed block. In 12 replies of the
  distilled model that ran on to 8,192 tokens in a check outside any plan, 9 held code, and in
  2 of those the last block was not the one a closing at two blocks would have graded.
- **Grader.** The paper's code grades with its own functions: hidden tests only, one time
  limit for all tests of a reply together. Stages 1 and 1b used the official LiveCodeBench
  evaluator.
- **One request.** Stage 1b continued replies in steps; the paper's code writes a reply in
  one request.

What was already the same, checked for all 454 problems with both models' tokenizers: the
prompt text and the chat template, the two splits (131 problems by the code's own month
filter), the sampling parameters of the paper's Tables 3 and 4.

## Question

With the paper's evaluation code path at the largest token limit this card holds, does the
paper's distilled 4B model pass its base model on LiveCodeBench v6, the paper's primary
benchmark, and on v5?

## Conditions

- Models: `Qwen/Qwen3-4B-Instruct-2507` and `apple/SimpleSD-4B-instruct`, weights in
  bfloat16, at the revisions in `configs/ssd_paper_protocol.yaml`.
- Prompts: built with the constants of the paper's `benchmark.py` and the model's chat
  template, as its `generate` does.
- Sampling: the base model at temperature 0.7 and the distilled model at 1.1, both with top-k
  20 and top-p 0.8; seed 0 for every prompt, as the code's first repeat.
- Stop: the end-of-sequence token only. No closing at code blocks.
- Grading: `LiveCodeBenchV6.evaluate_single_example` of the paper's code, unchanged, run with
  `scripts/ssd_paper_grade.py` as in `runs/2026-12-07-ssd-paper-grader`. The official
  evaluator grades the same replies beside it. The second block of a reply is graded too, to
  see on the same replies what closing at two blocks changes.
- Order: the 131 problems of v6 first, base model then distilled model; then the 323 problems
  that are only in v5.

Forced by the card, and so different from the paper:

- 12,288 tokens for a reply, where the code's default is 32,768 (its readme's example
  command says 65,536). The model takes 7.7 GiB and the desktop holds 3.5 to 4.0 of the
  card's 15.5 GiB; what is left holds the cache for one reply of about 16,000 tokens.
- One sample for a problem, where the paper takes 10. The distilled model does not end its
  replies, so each one costs the whole limit, about two minutes.

Other differences: vLLM 0.34.0 where the paper pins 0.11.0, with the prompts sent to the
server's completions endpoint where the paper's code calls the engine in its own process. The
order of the sampling steps was read in the installed version
(`vllm/v1/worker/gpu/sample/sampler.py`, `Sampler.apply_sampling_params` and
`_sample_random`): temperature, then top-k and top-p, then the draw, the order the paper's
appendix gives for 0.11.0. That the two versions give the same replies was not verified. The
grader runs as described in the predictions of `runs/2026-12-07-ssd-paper-grader`.

## Comparisons and test

The distilled model minus the base model in pass@1 points under the paper's grader, on v6
(primary), then on v5 and on all problems when the v5 problems are done: problems resampled
10,000 times, paired, 95% interval. "Higher" needs the interval above zero. One comparison on
three splits under two grading rules (last block, first block): 6 intervals are looked at,
and the same 6 again under the official evaluator. v6 is read when its 131 problems are done,
before the v5 problems run.

## Expected values

For v6 at 12,288 tokens, one sample, the paper's grader:

| Quantity | Expected |
| --- | --- |
| Distilled model, replies that end by themselves | under 3% |
| Distilled model, replies without a closed block | 22% to 36% |
| Base model, replies that end by themselves | over 90% |
| Base model, replies without a closed block | 0.5% to 4% |
| Base model, completion tokens of a reply, mean | 1,900 to 2,800 |
| Base model, pass@1 on v6 | 27 to 32 (paper: 34.0) |
| Distilled model, pass@1 on v6 | 28 to 38 (paper: 41.5) |
| Distilled minus base on v6 | 0 to +8 points; "higher", 2 chances in 10 |
| Distilled minus base on all problems, when v5 is done | 0 to +5 points; "higher", 3 chances in 10 |
| Distilled model, pass@1 of the last block minus the second block | −1 to +2 points |

With one sample of 131 problems a difference under about 7 points cannot be told from zero.

## Readings

- **"Higher" on v6.** The paper's direction is repeated on this card with its own evaluation
  path, at 12,288 tokens. Its size is set beside the paper's 7.5.
- **Above zero in estimate, the interval holds zero.** The result agrees with the paper and
  does not show it. The v5 problems are run for more problems. More tokens need the card
  without the desktop.
- **The distilled model is not above the base model.** At 12,288 tokens the paper's
  checkpoint does not pass its base in this harness. The share of its replies that still
  hold no code is read beside it. What is left that differs from the paper: 12,288 tokens
  against 32,768, one sample against ten, vLLM 0.34.0 against 0.11.0.
- In every case the base model's pass@1 is set beside the paper's 34.0 and 34.3: a gap there
  says how far this harness is from the paper's before the two models are compared.
