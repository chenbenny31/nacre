# APPS trial predictions

Written on 2026-12-03 before the run. Not edited afterwards.

## Question

Design §12 item 7: on 100 random eligible APPS problems, how many training samples does
"sample 8, run the tests, deduplicate, cap at 2, cut by length" leave, how long does the
filter take, and how long are the replies? The answers size the full sampling run.

## Conditions

- Code at commit `dc4700e` plus the changes in `harness.patch` in this directory, run with
  `make apps-trial SESSION=runs/2026-12-03-apps-trial`.
- 100 problems drawn with seed 0 from the 1,790 eligible ones; 8 samples each at temperature
  0.8; 128 concurrent sequences, the value the pilot's rule chose for 8-sample jobs.
- The desktop shares the GPU, as in the pilot. This run sizes the full run; its sampling time
  is not the T_sample of the cost analysis.

## Comparisons, thresholds and readings

| Quantity | Threshold | Reading |
| --- | --- | --- |
| Training samples kept per sampled problem, times 1,790 | 1,000 (design §7.2) | Below: the full run is expected to need the fallback of design §4.1, which adds the APPS test split and is not written yet. At or above: the full run goes ahead on the train split. |
| Filter seconds, completion tokens per reply | none | Descriptive; they give the full run's expected duration. |
| Samples that pass the even-numbered half of the tests and fail the other half | none | Descriptive; the audit of design §7.2 on the full run is what gets reported. |

One threshold is read. With 100 problems the projection is rough: it tells "far above",
"far below" or "near" 1,000, and near means the full run decides.

## Expected

- 35 to 55 of the 100 problems have a reply that passes all tests; 18% to 30% of the 800
  replies pass.
- 50 to 85 training samples are kept, which projects to 900 to 1,500 for the full set: near
  the threshold or somewhat above it.
- The control set has as many samples as the filtered set, and a third to two thirds of
  them pass their tests.
- Replies have 180 to 260 completion tokens on average; under 3% are cut off at 2,000.
- The filter takes under 5 minutes on 12 workers.
- No training statement equals or nearly equals a dev or test statement.
