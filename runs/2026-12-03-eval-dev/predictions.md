# Dev evaluation predictions

Written on 2026-12-03 before the run. Not edited afterwards.

## Questions

1. Design §7.4: is the distilled model kept, or does it get its one retraining?
2. Design §5.2: which temperature becomes T₈ for the 8-sample strategies?
3. Do the two evaluators agree on every sample of this session?
4. How many GPU-seconds does the dev check cost (T_dev)?

## Conditions

- Code at commit `3a9b844` plus the changes in `harness.patch` in this directory, run with
  `make eval-dev SESSION=runs/2026-12-03-eval-dev PILOT=runs/2026-12-02-pilot`.
- One server start with both adapters: `distilled` (sha256 `66761dde…`) and `ctrl`
  (`c1af33af…`), trained in `runs/2026-12-03-distill`.
- The 52 dev problems, 128 concurrent sequences, the desktop sharing the GPU.
- Jobs: base with one sample for seeds 2 and 3; distilled and control with one sample for
  seeds 1 to 3; distilled with 8 samples at 0.2, 0.6 and 1.0, seed 1. The base model's seed-1
  jobs (`s0`, `s1-t0.2`, `s1-t0.6`, `s1-t1.0`) are those of the pilot and are not run again.
- Departure from design §3: the control gets no 8-sample jobs on dev. T₈ is defined from the
  base and the distilled model only.

## Comparisons, thresholds and readings

| Quantity | Threshold | Reading |
| --- | --- | --- |
| a(S2) minus a(S0) on dev, one sample, mean over 3 seeds per problem | −3 points (design §7.4) | Below: one retraining with half the learning rate, then this check again. At or above: the distilled model is kept. |
| Mean of the base and the distilled delivered pass rate with 8 samples, per temperature | highest; a tie goes to the lower temperature (design §5.2) | That temperature is T₈ for S1, S3 and A1 on test. |
| Samples the two evaluators differ on, other than timing or unstable ones | 0 | Any: found and fixed before the freeze. |

Two rules and one threshold are read. Dev has 52 problems, so one problem is 1.9 points;
nothing here is a test of H1 to H3, which are read on the test split only.

## Expected

- a(S0) over three seeds is 15% to 20% (seed 1 gave 17.3% in the pilot).
- a(S2) is within −2 to +3 points of a(S0), so the distilled model is kept. The training
  loss started low and fell little, so I expect a small change.
- a(A1) is within 3 points of a(S2) and not above it.
- With 8 samples the distilled model delivers 11 to 14 of 52 at each temperature. Its gain
  over one sample is no larger than the base model's gain of 3 to 4 problems.
- T₈ is 0.6.
- No blocking difference between the evaluators.
- T_dev, the three single-sample jobs of the distilled model, is 45 to 75 seconds.
- Replies of the distilled model are as long as the base model's: 200 to 280 completion
  tokens on average, at most 3% cut off at 2,000.
