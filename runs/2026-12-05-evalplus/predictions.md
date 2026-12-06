# EvalPlus predictions

Written on 2026-12-05 before the run. Not edited afterwards.

## Question

Did distilling make the model worse at ordinary coding tasks (design §4.3)? Greedy pass@1 of
the base model and of the distilled adapter on HumanEval+ and MBPP+.

This is not a registered test. A drop of more than 2 points on either benchmark is named in
the report.

## Conditions

- Values from `configs/frozen.yaml` at the commit tagged `frozen`. The two scripts of this
  check were added after the tag and were not committed when they ran; `harness/` in this
  directory holds them as they ran. Run with `make evalplus SESSION=runs/2026-12-05-evalplus`.
- EvalPlus 0.3.1 from its own environment (`requirements-evalplus.txt`), with the problem
  files it fetches itself; `env.txt` names their versions and sizes.
- EvalPlus's own pipeline and defaults: its system message and instruction, one greedy reply
  per task (temperature 0), at most 768 new tokens, its sanitizer and its evaluator. The
  tasks are asked one at a time.
- The server command of the test session: base weights in bf16 with the three adapters
  attached. The models asked are `base` and `distilled`.
- The libraries in EvalPlus's environment are newer than the ones version 0.3.1 was written
  for. The rehearsal on a dozen tasks of each benchmark ran through with them.

## Departures from the design

- **Where the evaluator runs.** Design §4.3 asks for EvalPlus's official flow. Its evaluator
  executes model-written code on the host. Here the same evaluator runs inside `bwrap`
  without network, with only its cache and the result directory writable. EvalPlus's own
  suggestion for isolation is a container image; that is not used.

## Comparisons and readings

- Pass@1 for each benchmark and model, counted from EvalPlus's result files: the original
  tests alone, and the original tests with EvalPlus's extra ones (the rows with +).
- Distilled minus base, with a paired bootstrap over tasks, 10,000 resamples, generator
  seed 0.
- The design's rule reads the estimate: below −2 points on HumanEval+ or MBPP+, the drop is
  named in the report. The interval says whether that drop can be told from zero; both are
  reported.

## Expected

These are my expectations; I did not look up the numbers the model's authors publish.

- Base model: 72% to 84% on HumanEval+, 55% to 68% on MBPP+.
- Distilled minus base is within ±3 points on each of the four rows. The training problems
  were introductory ones, close to these benchmarks, so I do not expect a loss; the test
  split showed +0.3 points.
- A drop of more than 2 points on at least one of the two + rows: three chances in ten.
  The interval spans 0 on all four rows: eight in ten.
- The two models differ on fewer than 12% of the tasks of each benchmark.
- The session takes 20 to 40 minutes.
