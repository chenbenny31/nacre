# The paper's grader on the replies of stage 1b: predictions

Written on 2026-12-07, after the 8,192-token step of stage 1b
(`runs/2026-12-07-ssd-budget`) and while its 12,288-token step was running, before any reply
was graded with the paper's grader outside a rehearsal on 12 problems. Not edited afterwards.
This session is outside the registered plan of the main study; it is part of a study of why
self-distillation added so little there.

## Why this session

Stages 1 and 1b scored the paper's base and distilled 4B models with the official
LiveCodeBench evaluator. The base model came out at 26.7 (v6) and 30.2 (v5) with 8,192 tokens,
where the paper (arXiv 2604.01193, Table 2) reports 34.0 and 34.3, and only 1.1% of its replies
held no code. So the token limit is not why the base model is under the paper's number.

The paper's released code (apple/ml-ssd, commit 2637d20, `evaluation/`) grades differently
from the official evaluator. Read in `livecodebench_utils.py` and `benchmark.py`:

- `map_to_example` gives the grader the hidden tests only; the official run here uses the
  public and the hidden tests.
- `lcb_run` has one time limit for a reply, (6 + 1) seconds times the number of tests plus 5;
  `run_tests_for_one_example` sets none for a single test. The official evaluator stops a test
  at 6 seconds. In the official grading 11.5% of the base model's replies at 8,192 tokens fail
  on the time limit.
- It has its own list of imports and its own reading of a function problem's inputs
  (`prepare_test_input_output_functional`).

## Question

On the same replies, what does the paper's grader change? Does the base model reach the
paper's numbers under it, and does the difference between the distilled and the base model
move?

## Conditions

- The six cells of stage 1b: the base model at 0.7 and the distilled model at 1.1 (top-k 20,
  top-p 0.8), the first sample of each of the 454 problems, at 4,096, 8,192 and 12,288 tokens.
  The replies are the saved ones; they were closed at two code blocks.
- Graded by `LiveCodeBenchV6.evaluate_single_example` of the paper's code, unchanged: the last
  closed block, hidden tests, its time limit. The first block is graded beside it, as in the
  other sessions.
- Run with `scripts/ssd_paper_grade.py` in the sandbox of the main study, summarized with
  `scripts/ssd_summary.py`; `harness/` holds them as they ran.

Differences from the paper's own run of this grader: an address-space limit of 4 GiB for a
test process, as in every other session here; Python 3.12 where the paper's project file pins
3.11; twelve processes that each grade one reply at a time, where the paper's code grades from
32 threads. In the rehearsal with threads, two of the first eleven problems took their whole
time limit although every test had ended: a test process started beside other threads did not
exit. Hidden tests that are stored as plain JSON, which the paper's decoder does not read, are
read as JSON and counted.

## Comparisons and test

- Per cell, the same replies under both graders: how many pass under each, under both, and
  under one only, with what the other grader said of those. These are counts, not intervals.
- The distilled model against the base model at each budget, under the paper's grader:
  pass@1 points on v6, v5 and all problems, problems resampled 10,000 times, paired, 95%
  interval; "higher" needs the interval above zero. Three comparisons on three splits under
  two grading rules: 18 intervals are looked at.

## Expected values

| Quantity | Expected |
| --- | --- |
| Base at 12,288, pass@1 on all problems, paper's grader minus official evaluator | +0.5 to +4.5 points |
| Distilled at 12,288, the same | 0 to +2.5 points |
| Base at 12,288, replies that pass only under the paper's grader | 5 to 22 of 454, most of them "time limit" in the official evaluator |
| Base at 12,288, replies that pass only under the official evaluator | 0 to 8 of 454 |
| Function problems, base at 12,288, paper's grader minus official evaluator | −3 to 0 points of their replies |
| Base at 12,288 under the paper's grader, v6 | 27 to 31 (paper: 34.0) |
| Base at 12,288 under the paper's grader, v5 | 30.5 to 34.5 (paper: 34.3) |
| Base within 2 points of the paper on both splits | 2 chances in 10 |
| Distilled minus base at 12,288 on all problems, paper's grader against official evaluator | 1 point lower, give or take 2 |

The base model's slow replies are what the paper's time limit lets through, and the base model
has more of them than the distilled one (11.5% against 4.8% at 8,192 tokens). So the paper's
grader is expected to help the base model more.

## Readings

- **The base model comes within 2 points of the paper on both splits.** The grader is why the
  base model was under the paper's number, and this harness repeats the paper's base row. What
  is left for the distilled row is the token limit and the closing of replies at two blocks.
- **The base model rises by 2 points or more on all problems and stays more than 2 under the
  paper on a split.** The grader is part of the gap. What else differs is not examined here:
  vLLM 0.34.0 against 0.11.0, one sample against ten, the closing of replies at two blocks.
- **The base model moves by less than 2 points.** The grader is not why the base model is
  under the paper's number; the same list is left.
- In every case the counts of replies that only one grader passes are a measurement of their
  own: how far the two graders are apart on these models.
