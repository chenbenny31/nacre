# Timing repeat predictions

Written on 2026-12-04 before the run. Not edited afterwards.

## Questions

The timing session `runs/2026-12-04-timing` chose 64 concurrent sequences for single-sample
jobs and 256 for 8-sample jobs. It could not compare a short single-sample job with a long
one, because the two ran at different concurrencies. Nothing is scored here either.

1. Does a single-sample job of test size, 226 requests, cost the same per request as a job
   eight times as long at the same concurrency?
2. Do the two choices of concurrency repeat?
3. Does the server report the same cache size a third time?

## Conditions

- Code at commit `bfddeaa` plus the changes in `harness.patch` in this directory, run with
  `make timing SESSION=runs/2026-12-04-timing-repeat`.
- One server start, as in `runs/2026-12-04-timing`: vLLM 0.34.0, base model in bf16, LoRA
  enabled with the unused smoke adapter attached, prefix caching at its default and not reset
  between jobs, `--kv-cache-memory-bytes 2952790016`, `--gpu-memory-utilization 0.70`.
- The desktop shares the GPU. Nothing else uses it.

## Jobs

3 rounds with the order reversed in round 2, on the same 226 problems as before (the latest
113 of each style dated before 2024-11-07, which are in no split):

- `once-c48`, `once-c64`: 226 single-sample requests, one pass.
- `single-c48`, `single-c64`: the 226 problems eight times, 1,808 requests.
- `multi-c192`, `multi-c256`: 226 requests of 8 samples at temperature 0.6.

## Comparisons, thresholds and readings

| Quantity | Threshold | Reading |
| --- | --- | --- |
| Tokens per second, median of 3 rounds, for each kind of job | Highest median among points with no preemption in any round; a higher concurrency within 3% of it is taken instead | That concurrency is used for this kind of job on the test split. All four points had no preemption in the first session, so a point that has one here is dropped and the other point of its kind is used. Both points of a kind with a preemption: none is chosen and the sweep is repeated lower. |
| Seconds per request, median of 3 rounds: the one-pass job over the eight-pass job, both at the concurrency chosen for single-sample jobs | Ratio above 1.10 or below 1/1.10 | Outside: a job of test size does not keep the GPU as full as a long one, and single-sample cost on the test split comes from timing-only jobs with as many sequences as an 8-sample job. Inside: it comes from the scored jobs themselves. |
| KV cache size the server reports | 80,064 tokens | Different: the fixed size does not hold from start to start; find out why before the freeze. |

Two settings, one ratio and one check are read. Three rounds show the spread; they do not
support a claim of significance. A job that misses GPU or server readings stays in the
tables, and each outcome is given again without it.

## Expected

- The server reports 80,064 tokens.
- Single-sample jobs: no preemption at 48. At 64 the cache peaked at 0.94 in the first
  session, so I give three chances in four that it has none again. Medians of 2,100 to 2,220
  tokens per second at 48 and 2,200 to 2,330 at 64. Chosen: 64.
- 8-sample jobs: no preemption at either point. Medians of 4,450 to 4,750 at 192 and 4,600 to
  4,800 at 256. Chosen: 256.
- The eight-pass job at 64 takes 0.103 to 0.110 seconds per request, as before. The one-pass
  job at 64 takes 0.125 to 0.165: its last replies run with the GPU nearly idle, and one
  reply of 2,000 tokens can add ten seconds to a job of thirty. Ratio 1.15 to 1.55, outside
  the tolerance. I hold "outside" at about six chances in seven.
- No job misses a reading. The session takes 30 to 40 minutes.
