# Timing predictions

Written on 2026-12-04 before the run. Not edited afterwards.

## Questions

The timing rounds of the pilot (`runs/2026-12-02-pilot`) are repeated with a KV cache of
fixed size. Nothing is scored.

1. How many concurrent sequences should a throughput job keep: an 8-sample job, and a
   single-sample job?
2. Does the server get the cache size it was asked for, the same as in the rehearsal start?

## Conditions

- Code at commit `6e30350` plus the changes in `harness.patch` in this directory, run with
  `make timing SESSION=runs/2026-12-04-timing`.
- One server start: vLLM 0.34.0, base model in bf16, LoRA enabled with the unused smoke
  adapter attached, prefix caching at its default and not reset between jobs.
- `--kv-cache-memory-bytes 2952790016` (2.75 GiB). The rehearsal start an hour before this
  run reported 80,064 tokens in 1,251 blocks. `--gpu-memory-utilization 0.70` is still
  passed: with a fixed cache vLLM sizes nothing from it and only checks at start that this
  share of the card is free (`request_memory` in `vllm/v1/worker/utils.py`).
- The desktop shares the GPU. The cache no longer follows what it holds; whether the desktop
  changes the speed of the card is not measured here.
- Nothing else uses the GPU.

## Jobs

3 rounds with the order reversed in round 2, on the latest 226 problems dated before
2024-11-07 (113 of each style), which are in no split:

- `single-once`: 226 single-sample requests at 128 concurrent sequences.
- `single-c32`, `-c48`, `-c64`, `-c96`: the 226 problems eight times, 1,808 requests.
- `multi-c64`, `-c128`, `-c192`, `-c256`: 226 requests of 8 samples at temperature 0.6.

## Comparisons, thresholds and readings

| Quantity | Threshold | Reading |
| --- | --- | --- |
| Tokens per second, median of 3 rounds, at each concurrency, for each kind of job | Highest median among points with no preemption in any round; a higher concurrency within 3% of it is taken instead | That concurrency is used for this kind of job on the test split. No point without preemption: none is chosen and the sweep is repeated lower. |
| KV cache size the server reports | 80,064 tokens | Different: the fixed size does not hold from start to start; find out why before the freeze. |
| Seconds per request, `single-once` against the eight-pass job at the chosen concurrency | none | Descriptive only, see below. |

Two settings and one check are read. Three rounds show the spread; they do not support a
claim of significance. A job that misses GPU or server readings stays in the tables, and
each outcome is given again without it.

Departure from the pilot's plan: the short-against-long comparison is not read. `single-once`
runs at 128 sequences and the eight-pass jobs at 32 to 96, so their ratio mixes concurrency
with job length. The summary script still prints the pilot's sentence about it; that sentence
is not a result of this session. Where single-sample cost on the test split comes from
(design decision 4) needs a `single-once` job at the chosen concurrency, in a later session.

## Expected

- The server reports 80,064 tokens.
- 8-sample jobs: no preemption at 64, 128 and 192; preemptions at 256, fewer than the 283
  of the pilot, whose cache held 65,536 tokens. Medians near 2,700 and 3,900 tokens per
  second at 64 and 128, as in the pilot, and 4,200 to 4,600 at 192. Chosen: 192.
- Single-sample jobs: no preemption at 32 and 48, preemptions at 96. At 64 I hold it at even
  odds: the pilot had 241 there with the smaller cache. Medians of 1,400 to 1,800 at 32,
  1,800 to 2,200 at 48 and 2,100 to 2,400 at 64. Chosen: 64 if it has no preemption,
  otherwise 48.
- `single-once` at 128 sequences has preemptions in every round and takes 0.14 to 0.17
  seconds per request, as in the pilot.
- No job misses a reading. The session takes 60 to 80 minutes.
