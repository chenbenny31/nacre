# Official grading again, a few problems to a job: predictions

Written on 2026-12-07 before the run. Not edited afterwards. This session corrects a fault in
the grading of three sessions of the self-distillation study; it is outside the registered
plan of the main study.

## The fault

`scripts/ssd_eval.py` gave the official LiveCodeBench evaluator all problems of a session in
one job. For 454 problems the job file is 4.2 GB. The evaluator's test processes are copies of
the process that holds the job, and `nacre/official_worker.py` sets an address-space limit of
4 GiB in each of them, the one change this project makes to the official run. A test process
then starts above its limit, and a program that asks the system for memory fails.

Measured before this session, outside any plan:

- Four replies of `base-paper-12288` that the session graded "runtime error" pass every test
  when run as plain programs, and pass in the official evaluator when the job holds only those
  four problems.
- The whole cell graded again in one job, with the evaluator's messages kept: `MemoryError()`
  for one of the four, "Error during testing" and `IndexError('list index out of range')` from
  the test runner for the others. That repeat passed 136 replies where the session's grading
  passed 133, so the fault is not the same from run to run.
- The rehearsal of this session's script on the first 12 problems of every cell: one or two
  replies of each 4B cell changed from "runtime error" to passed, none of the 3B cells'.

The main study is not affected: its jobs hold 226 problems, and in `runs/2026-12-04-eval-test`
our own runner, which starts a process for every candidate, agrees with the official evaluator
on all 24,160 candidates that hold code.

## Question

How many replies did the fault fail in each cell, and does a reading of the three sessions
change?

## Conditions

- The saved replies of `runs/2026-12-07-ssd-budget` (stage 1b), `runs/2026-12-06-ssd-check`
  (stage 1) and `runs/2026-12-07-ssd-recipe` (stage 3): 23 cells. Nothing is generated.
- The official evaluator as before (public and hidden tests, 6 seconds a test, 12 processes,
  the 4 GiB limit), in jobs that hold at most 256 MB of test data.
- Run with `scripts/ssd_official_regrade.py` and `configs/ssd_official_regrade.yaml`; each
  session's tables are built again with `scripts/ssd_summary.py`; `harness/` holds them as they
  ran. The card generates for another session meanwhile, which takes a processor or two.

## Comparisons and test

- Per cell, counts: replies that pass in one job and in batches, replies that change from fail
  to pass with what the one job had said of them, and replies that change from pass to fail.
- The differences of each session as its own predictions define them, built again: problems
  resampled 10,000 times, paired, 95% interval. The intervals looked at are those of the three
  sessions' summaries, again: 36 for stage 1b, 24 for stage 1 and 90 for stage 3.

## Expected values

| Quantity | Expected |
| --- | --- |
| `base-paper-12288`, replies that change from fail to pass (of 454) | 9 to 18 |
| `distilled-paper-12288`, the same | 14 to 26 |
| Replies that change from pass to fail, any cell | 0 to 3 |
| Of the replies that change to pass, the share the one job called runtime or runner error | over 70% |
| `base-paper-12288`, pass@1 on all problems (one job: 29.3) | 31.3 to 33.3 |
| `distilled-paper-12288`, pass@1 on all problems (one job: 33.5) | 36.6 to 39.2 |
| Distilled minus base at 12,288 tokens, all problems (one job: +4.2) | +4.5 to +7.5; "higher", 9 chances in 10 |
| Stage 3, `base-cold`, pass@1 on all problems (one job: 14.2) | 14.4 to 16.5 |
| Stage 3, the recipe "works here" by that session's rule | no, 19 chances in 20 |
| Stage 1, distilled minus base at 4,096 tokens, all problems (one job: −1.9, "cannot tell") | −4 to 0; not "higher", 19 chances in 20 |

The paper's grader, which reads one problem at a time, passed 21 replies of `base-paper-12288`
and 32 of `distilled-paper-12288` that the one job failed; 11 and 18 of those were runtime or
runner errors in the one job. That is where the two ranges come from.

## Readings

- **No reading of a session changes.** The fault made every cell look worse by a few points
  and left the comparisons where they were. The sessions' numbers are replaced by the new ones
  in the report, and the fault is named.
- **A reading changes.** It is given both ways, and the new one stands.
- **Many replies change from pass to fail,** more than 3 in a cell: the batches bring a fault of
  their own, and it is looked for before any number is used.
- What is left between the official evaluator and the paper's grader after this is the real
  difference between the two graders on these replies.
