# Test evaluation predictions

Written on 2026-12-04 before the run. Not edited afterwards.

## Questions

The three hypotheses of design §1, read on the test split and nowhere else:

1. **H1.** On easy and medium problems, does distillation recover at least half of what
   sampling 8 gains: a(S2) − a(S0) ≥ ½ (a(S1) − a(S0))?
2. **H2.** Is a solved problem cheaper in GPU-seconds with S2 than with S1, so that the
   one-time cost is paid back after a finite number of queries N*?
3. **H3.** Does sampling 8 gain less on the distilled model than on the base model?

And one comparison outside the three: is the distilled model better than the control
trained on unfiltered replies to the same problems (A1)?

## Conditions

- Code and values at the commit tagged `frozen`; every value comes from
  `configs/frozen.yaml`. Run with `make eval-test SESSION=runs/2026-12-04-eval-test`, then
  `python -m nacre.analyze --session runs/2026-12-04-eval-test` builds `summary.md`.
- The 226 test problems (56 easy, 71 medium, 99 hard).
- Four served models: `base`, `distilled`, `ctrl` (A1) and `ctrl-swapped`. Two ways of
  sampling: 1 sample at temperature 0.2, and 8 samples at 0.6 with one chosen by the public
  tests. Seeds 1, 2, 3. That is 24 cells; `runs/test_registry.json` lets each run once.
- One server start with the three adapters, a KV cache of fixed size, 64 concurrent
  sequences for single-sample jobs and 256 for 8-sample jobs. The desktop shares the GPU.
- vLLM keeps one adapter loaded at a time (`max_loras` defaults to 1 and `max_cpu_loras` to
  `max_loras` in `vllm/config/lora.py`; `LRUCacheWorkerLoRAManager.add_adapter` in
  `vllm/lora/worker_manager.py`, version 0.34.0). So each job of an adapter begins with one
  load of its weights, inside the job's time; a base job has none. How long a load takes is
  not measured.
- Jobs run seed by seed; the order of the models is reversed for seed 2.
- Scoring starts after the last job is sampled: both evaluators on every sample, 12 workers.
- Latency mode and the HumanEval+/MBPP+ check are separate sessions.

## Departures from the design

- **A second control.** Design §4.4 has 18 cells. The dev diagnostic
  (`runs/2026-12-03-control-diagnostic`) showed that `ctrl` echoes the prompt's placeholder
  line and that one training example of 1,592 is enough to cause it. A1 stays `ctrl`, as
  planned. `ctrl-swapped`, the same data with that one example replaced, is run beside it as
  a result from outside the plan. This was decided before any test result existed.
- **The tag check.** Design §4.4 wants the current commit to carry the tag. `eval-test`
  instead refuses to run if any file under `configs/`, `nacre/`, `data/splits/` or
  `requirements.txt` differs from the tagged commit. Files added later are allowed, so the
  analysis code can be committed while the scoring runs.
- **Where single-sample cost comes from.** See "Cost" below.
- **The one-time cost** was measured before the serving condition changed: sampling and the
  dev check ran at 128 concurrent sequences with a cache that followed the desktop. C is
  what was spent. What sampling would cost under the frozen condition is not measured.
- Already on record: training with 1 sequence per step and 16 steps accumulated; no stop
  sequence; no 8-sample dev jobs for the control.
- Not done before the freeze: the 30-problem check of 4-bit against bf16 base weights
  (design §7.5). It reads dev problems only and is owed for the limitations section.

## Comparisons, thresholds and readings

a(S) is the share of problems whose delivered solution passes every test by the official
evaluator; a problem's value is its mean over the three seeds. Every interval is a paired
bootstrap over problems, 10,000 resamples with generator seed 0, 2.5% and 97.5% percentiles.

| Quantity | Supported | Refuted | Otherwise |
| --- | --- | --- | --- |
| Premise of H1: a(S1) − a(S0) on easy and medium | interval above 0: H1 can be tested | | H1 cannot be tested, and that is what is written |
| H1: D₁ = (a(S2) − a(S0)) − ½ (a(S1) − a(S0)) on easy and medium | interval above 0 | interval below 0 | cannot tell |
| H2: c(S1)/a(S1) − c(S2)/a(S2) in GPU-seconds | interval above 0, and N* is reported | interval below 0: "does not pay back" | cannot tell |
| H3: I = (a(S3) − a(S2)) − (a(S1) − a(S0)) | interval below 0 | interval above 0 | cannot tell |

If the premise does not hold, the row of H1 reads "not tested". If a strategy solves
nothing in a resample, its cost per solved problem is infinite there; a resample in which
both S1 and S2 solve nothing has no value for H2 and counts at both ends of its interval.
With 226 problems I expect no such resample.

These three are the registered tests; they are not corrected for being three. Everything
else in the summary is descriptive, including:

- **Break-even** for S2 against S1, S2 against S0 and S3 against S1, read together as design
  §10.1 says: a finite N* against S1 means little if S0 is as cheap per solved problem as S2.
- **A1:** a(S2) − a(A1). Interval above 0: choosing replies that pass their tests has value
  on the same problems. Interval inside ±3 points: no difference. Otherwise: cannot tell.
  The same reading is given for `ctrl-swapped`, labelled as outside the plan.
- H3's second clause, fewer distinct programs among the 8 after distillation, is reported
  with an interval but is not a registered test.

## Cost

c(S) is GPU-seconds of generation per query, the mean of the three seeds, with the lowest
and highest seed shown. For 8-sample strategies it comes from the scored jobs.

For one sample it does not come from the scored jobs. The timing repeat
(`runs/2026-12-04-timing-repeat`) found that a single-sample job of test size takes 1.43
times as long per request as a job eight times as long, more than the 10% the pilot
allowed. So for each model and seed a timing-only job sends the 226 test problems 8 times,
1,808 requests at 64 concurrent sequences, as many sequences as an 8-sample job. Its replies
are not scored, and its request seeds are not those of the scored job.

A cost is one number per strategy and does not change when problems are resampled, so an
interval for N* reflects the pass rates only. A job with preemptions or missed readings
stays in the tables and is named.

## Expected

Dev had 52 problems, and its easy and medium problems passed at 26.7% for S0, 43.3% for S1,
36.7% for S2 and 46.7% for S3 (a one-off count from the dev session's files, not in a
summary). Test has relatively more medium problems, so I expect lower rates.

- a(S0) is 11% to 18% and a(S1) is 18% to 27%. The premise of H1 holds.
- a(S2) − a(S0) is 0 to +4 points over all problems. Dev showed +5.8, from 5 problems of
  52, and I expect less here.
- **H1: cannot tell.** D₁ between −6 and +3 points with an interval that spans 0. I give
  "cannot tell" six chances in ten, "refuted" three, "supported" one.
- **H2: supported.** c(S0) is 0.10 to 0.12 GPU-seconds per query and c(S1) 0.35 to 0.41,
  as in the timing repeat. The adapters are applied at run time, so I expect c(S2) to be 5%
  to 30% above c(S0); this has not been measured. A solved problem then costs 1.4 to 2.1
  GPU-seconds with S1 and 0.6 to 1.1 with S2, and the interval of the difference is above 0.
  Nine chances in ten. N* for S2 against S1 is between 5,000 and 25,000 queries. Against
  S0 I expect no finite N* in at least a third of the resamples: S0 costs about the same
  per query and the gain of S2 is small. If so, the reading is the one design §10.1 warns
  of: one sample is already cheaper per solved problem than best-of-8, with or without
  distillation.
- **H3: cannot tell**, with I between −6 and +1 points. Dev gave −3.9 points; with 226
  problems I expect the interval to be about ±5 points wide. "Supported" one chance in three.
- A1: `ctrl` is 3 to 9 points below S2 and its interval is above 0. Between 5% and 12% of
  its single-sample replies are only the placeholder line. `ctrl-swapped` is within 4 points
  of S2 and reads "cannot tell".
- The distilled model's 8 candidates hold fewer distinct programs than the base model's.
- No blocking difference between the evaluators among about 24,400 samples; up to 10
  differences with a timeout on one side.
- Replies average 200 to 260 completion tokens; at most 2% are cut off at 2,000.
- No preemption in the 8-sample jobs. In the single-sample jobs I am less sure: the cache
  peaked near full at 64 in the timing sessions.
- Sampling takes under an hour. Scoring takes 13 to 20 hours, extrapolated from dev.
