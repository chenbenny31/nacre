# Pilot summary

Built by `python -m nacre.pilot_summary` from the files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-04T18:20:53+00:00
commit: bfddeaaa6518dc5e22435a31cb4f6bacd973caaa
tracked_files_changed: 6
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3615 MiB
served_adapters: smoke
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
server: ./.venv/bin/vllm serve Qwen/Qwen2.5-Coder-3B-Instruct --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5 --served-model-name base --host 127.0.0.1 --port 8000 --dtype bfloat16 --generation-config vllm --gpu-memory-utilization 0.7 --kv-cache-memory-bytes 2952790016 --enable-lora --lora-modules smoke=./adapters/smoke --max-lora-rank 16
cache: {'enable_prefix_caching': 'True', 'gpu_memory_utilization': '0.7', 'kv_cache_size_tokens': '80064', 'num_gpu_blocks': '1251', 'block_size': '64'}
```

This session has timing jobs only; nothing was scored.

## Every job, in the order it ran

| Job | Requests x samples | Passes | Concurrent sequences | Generation s | s to 95% of tokens | s per request | Completion tokens | Tokens/s | KV cache peak | Preemptions | Sequences running, mean | Sequences waiting, mean | Prefix cache hits | GPU utilization % | Wh | Public tests s | Missed readings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1-once-c48 | 226 x 1 | 1 | 48 | 39.8 | 35 | 0.176 | 66611 | 1675 | 0.58 | 0 | 29 | 0 | 0% | 100 | 2.58 |  | 0 |
| r1-once-c64 | 226 x 1 | 1 | 64 | 37.1 | 33 | 0.164 | 60712 | 1635 | 0.74 | 0 | 33 | 1 | 1% | 100 | 2.41 |  | 0 |
| r1-single-c48 | 1808 x 1 | 8 | 48 | 203.1 | 184 | 0.112 | 440808 | 2171 | 0.71 | 0 | 44 | 0 | 4% | 99 | 14.34 |  | 0 |
| r1-single-c64 | 1808 x 1 | 8 | 64 | 202.3 | 184 | 0.112 | 449685 | 2223 | 0.90 | 0 | 58 | 0 | 6% | 99 | 13.71 |  | 0 |
| r1-multi-c192 | 226 x 8 | 1 | 192 | 85.4 | 67 | 0.378 | 390900 | 4578 | 0.66 | 0 | 92 | 0 | 82% | 100 | 6.38 |  | 0 |
| r1-multi-c256 | 226 x 8 | 1 | 256 | 90.2 | 71 | 0.399 | 390147 | 4323 | 0.86 | 0 | 127 | 1 | 82% | 99 | 6.37 |  | 0 |
| r2-multi-c256 | 226 x 8 | 1 | 256 | 85.7 | 69 | 0.379 | 400369 | 4670 | 0.84 | 0 | 125 | 1 | 82% | 100 | 6.35 |  | 0 |
| r2-multi-c192 | 226 x 8 | 1 | 192 | 105.2 | 85 | 0.465 | 405310 | 3854 | 0.69 | 0 | 87 | 0 | 82% | 99 | 7.02 |  | 0 |
| r2-single-c64 | 1808 x 1 | 8 | 64 | 211.1 | 188 | 0.117 | 424227 | 2009 | 0.87 | 0 | 57 | 0 | 5% | 99 | 13.58 |  | 0 |
| r2-single-c48 | 1808 x 1 | 8 | 48 | 222.2 | 201 | 0.123 | 431017 | 1940 | 0.66 | 0 | 44 | 0 | 4% | 99 | 14.70 |  | 0 |
| r2-once-c64 | 226 x 1 | 1 | 64 | 36.0 | 31 | 0.159 | 54352 | 1508 | 0.74 | 0 | 33 | 1 | 1% | 100 | 2.33 |  | 0 |
| r2-once-c48 | 226 x 1 | 1 | 48 | 37.0 | 32 | 0.164 | 51593 | 1393 | 0.56 | 0 | 26 | 0 | 1% | 100 | 2.42 |  | 0 |
| r3-once-c48 | 226 x 1 | 1 | 48 | 36.7 | 30 | 0.162 | 52391 | 1428 | 0.56 | 0 | 27 | 0 | 0% | 100 | 2.40 |  | 0 |
| r3-once-c64 | 226 x 1 | 1 | 64 | 35.5 | 29 | 0.157 | 54021 | 1521 | 0.73 | 0 | 33 | 1 | 1% | 100 | 2.31 |  | 0 |
| r3-single-c48 | 1808 x 1 | 8 | 48 | 194.2 | 174 | 0.107 | 409188 | 2107 | 0.68 | 0 | 44 | 0 | 4% | 99 | 13.76 |  | 0 |
| r3-single-c64 | 1808 x 1 | 8 | 64 | 188.5 | 170 | 0.104 | 418507 | 2220 | 0.86 | 0 | 58 | 0 | 5% | 99 | 13.00 |  | 0 |
| r3-multi-c192 | 226 x 8 | 1 | 192 | 82.7 | 66 | 0.366 | 386652 | 4677 | 0.68 | 0 | 96 | 0 | 82% | 99 | 6.21 |  | 0 |
| r3-multi-c256 | 226 x 8 | 1 | 256 | 82.4 | 66 | 0.365 | 389683 | 4727 | 0.85 | 0 | 130 | 1 | 82% | 99 | 6.15 |  | 0 |

## Concurrency of single-sample jobs

| Concurrent sequences | Round 1 | Round 2 | Round 3 | Median tokens/s | Preemptions, all rounds | KV cache peak |
| --- | --- | --- | --- | --- | --- | --- |
| 48 | 2171 | 1940 | 2107 | 2107 | 0 | 0.71 |
| 64 | 2223 | 2009 | 2220 | 2220 | 0 | 0.90 |

By the rule, single-sample jobs run with **64** concurrent sequences.

## Concurrency of 8-sample jobs

| Concurrent sequences | Round 1 | Round 2 | Round 3 | Median tokens/s | Preemptions, all rounds | KV cache peak |
| --- | --- | --- | --- | --- | --- | --- |
| 192 | 4578 | 3854 | 4677 | 4578 | 0 | 0.69 |
| 256 | 4323 | 4670 | 4727 | 4670 | 0 | 0.86 |

By the rule, 8-sample jobs run with **256** concurrent sequences.

## Does a short single-sample job cost the same per request as a long one?

Seconds per request with one pass over the problems: 0.164, 0.159, 0.157. With several passes at 64 concurrent sequences: 0.112, 0.117, 0.104. Ratio of the medians: **1.43**, more than the tolerance, so single-sample cost on the test split comes from timing-only jobs with as many sequences as an 8-sample job (tolerance 10%).

## Flags

No job missed a GPU or server reading.
