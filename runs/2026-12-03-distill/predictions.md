# Distillation data predictions

Written on 2026-12-03 before the run. Not edited afterwards.

## Question

Design §7.1 and §7.2 on all 1,790 eligible APPS problems: how large are the filtered
training set and its matched control, what did sampling and filtering cost, and what does
the audit of the filter say?

## Conditions

- Code at commit `4c38428` with a clean tree, run with `make sample-train` and then
  `make filter`, both with `SESSION=runs/2026-12-03-distill`.
- Base model, 8 samples per problem at temperature 0.8, seed 0, 128 concurrent sequences:
  the value the pilot's rule chose for 8-sample jobs.
- The desktop shares the GPU, as in the pilot; `gpu_memory_utilization` is 0.70 and the size
  of the KV cache depends on what the desktop holds when the server starts.
- T_sample measured here belongs to this serving condition. If the condition changes before
  the test runs, sampling is timed again by a replay whose replies are not used.
- The replies of this run are the training data whatever happens to the timing.

## Comparisons, thresholds and readings

| Quantity | Threshold | Reading |
| --- | --- | --- |
| Training samples after the filter | 1,000 (design §7.2) | Below: stop; the fallback of design §4.1 has to be written first. At or above: training goes ahead. |
| Training statements equal to a dev or test statement | 0 | Any: stop and decide about those problems before training. |
| Preemptions during sampling | 0 | Any: T_sample is reported with that flag and measured again by a replay at a lower concurrency. |
| Audit rate, control pass share, reply length | none | Descriptive. |

Three thresholds are read. The 100-problem trial of this morning informs the expectations.

## Expected

- 850 to 1,050 problems have a reply that passes all tests; 30% to 37% of the 14,320
  replies pass.
- 1,500 to 2,000 training samples; the control has as many, and 60% to 75% of the control
  pass their tests.
- Over 90% of the training samples come from introductory problems.
- Replies have 165 to 195 completion tokens on average; under 1.5% are cut off at 2,000.
- Sampling takes 11 to 16 minutes without preemption; the filter takes 8 to 15 minutes.
- Of the samples that pass the even-numbered half of a problem's tests, 5% to 12% fail the
  other half.
- No training statement equals or nearly equals a dev or test statement.
