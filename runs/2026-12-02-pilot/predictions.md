# Pilot predictions

Written on 2026-12-02 before the run. Not edited afterwards.

## Questions

Design §12, with the base model only:

1. Is the single-sample pass rate on dev in a range where the strategies can be told apart?
2. What does best-of-8 deliver at temperatures 0.2, 0.6 and 1.0?
3. Do our test runner and the official evaluator agree on every scored sample?
4. How many concurrent sequences should a throughput job keep, for each kind of job?
5. Does a single-sample job of test size cost the same per request as a long one?
6. What do replies look like: length, cut-offs, missing code, the official stop sequence?

Not in this session: the APPS trial (§12 item 7) and anything with a distilled model.

## Conditions

- Code at commit `dc4700e`, run with `make pilot SESSION=runs/2026-12-02-pilot`.
- One server start for all timed jobs: vLLM 0.34.0, base model in bf16, LoRA enabled with the
  unused smoke adapter attached, `gpu_memory_utilization` 0.70, prefix caching at its default
  and not reset between jobs.
- **The desktop shares the GPU.** In five earlier server starts at this setting the KV cache
  held between 40,960 and 88,064 tokens, depending on what the desktop held at that moment.
  The answers to questions 4 and 5 therefore hold for this condition only. If the display
  moves off the card, the timing rounds are repeated in a new session.
- Nothing else uses the GPU. Scoring, which is CPU work, starts after the last timed job.

## Jobs

Scored, once each, seed 1, on the 52 dev problems, 128 concurrent sequences:

- `s0`: 1 sample, temperature 0.2.
- `s1-t0.2`, `s1-t0.6`, `s1-t1.0`: 8 samples.

Timing only, 3 rounds with the order reversed in round 2, on the latest 226 problems dated
before 2024-11-07 (113 of each style), which are in no split:

- `single-once`: 226 single-sample requests at 128 concurrent sequences.
- `single-c64`, `-c128`, `-c256`: the 226 problems eight times, 1,808 requests.
- `multi-c32` to `-c512`: 226 requests of 8 samples at temperature 0.6.

Departures from design §12 that are part of this plan: the sweep runs on these problems and
not on dev, it has points above 128 and none at 16, each kind of job gets its own
concurrency, and no stop sequence is sent.

## Comparisons, thresholds and readings

| Quantity | Threshold | Reading |
| --- | --- | --- |
| S0 pass rate by the official evaluator | 10% to 80% | Outside: stop and reconsider the problem set before any training. |
| S1 delivered pass rate at three temperatures | none | Descriptive. T₈ is chosen at eval-dev with both models. |
| Samples the two evaluators differ on, other than timing or unstable ones | 0 | Any: found and fixed before the freeze. |
| Tokens per second, median of 3 rounds, at each concurrency | Highest median among points with no preemption in any round; a higher concurrency within 3% of it is taken instead | That concurrency is used for this kind of job. No point without preemption: none is chosen and the sweep is repeated lower. |
| Seconds per request, `single-once` against the eight-pass job at the chosen concurrency, medians of 3 rounds | Ratio above 1.10 or below 1/1.10 | Beyond: single-sample cost on the test split comes from timing-only eight-pass jobs. Within: from the scored jobs. |
| Reply counts | none | Descriptive. |

Two settings and one threshold are read from the timing rounds. Three rounds show the
spread; they do not support a claim of significance. A job that misses GPU or server
readings stays in the tables, and each timing outcome is given again without it.

## Expected

- S0 passes 6 to 14 of the 52 problems (12% to 27%): about half of the easy ones, few of the
  hard ones.
- S1 delivers 1 to 6 problems more than S0 at each temperature, and most at 0.6 or 1.0.
  "Any candidate passes" grows with temperature.
- No blocking difference between the evaluators; under 1% of the samples in the timing row.
- 8-sample jobs: throughput rises up to 128 or 256 sequences and sequences wait at 512.
  Chosen: 256.
- Single-sample jobs: the cache cannot hold 256 separate prompts with their replies, so
  sequences wait or are preempted there. Chosen: 64 or 128.
- `single-once` costs at least 1.2 times as much per request as the eight-pass job, so the
  threshold is exceeded.
- Throughput at the chosen 8-sample point: 2,500 to 4,500 tokens per second.
- Replies: 200 to 330 completion tokens on average. Up to 5% cut off at 2,000 tokens at
  temperature 0.2 and under 2% above it. Under 1% without code apart from cut-off replies.
  Under 2% contain `###`, and under 0.5% would have their code changed by stopping there.
