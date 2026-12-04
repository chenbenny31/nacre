# Pilot summary

Built by `python -m nacre.pilot_summary` from the files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-04T08:29:00+00:00
commit: 6e30350bdbff81810d73a02a3afaf1c34d105a08
tracked_files_changed: 6
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 2721 MiB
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
| r1-single-once | 226 x 1 | 1 | 128 | 36.2 | 33 | 0.160 | 66715 | 1844 | 1.00 | 20 | 50 | 10 | 0% | 100 | 2.39 |  | 0 |
| r1-single-c32 | 1808 x 1 | 8 | 32 | 237.2 | 216 | 0.131 | 439838 | 1854 | 0.52 | 0 | 30 | 0 | 3% | 99 | 16.35 |  | 0 |
| r1-single-c48 | 1808 x 1 | 8 | 48 | 200.9 | 181 | 0.111 | 434570 | 2164 | 0.67 | 0 | 44 | 0 | 4% | 99 | 14.18 |  | 0 |
| r1-single-c64 | 1808 x 1 | 8 | 64 | 195.3 | 177 | 0.108 | 445943 | 2284 | 0.94 | 0 | 58 | 0 | 6% | 99 | 13.38 |  | 0 |
| r1-single-c96 | 1808 x 1 | 8 | 96 | 188.3 | 171 | 0.104 | 444593 | 2361 | 1.00 | 305 | 79 | 7 | 6% | 99 | 13.67 |  | 0 |
| r1-multi-c64 | 226 x 8 | 1 | 64 | 135.4 | 115 | 0.599 | 379303 | 2802 | 0.25 | 0 | 34 | 0 | 82% | 99 | 8.98 |  | 0 |
| r1-multi-c128 | 226 x 8 | 1 | 128 | 99.2 | 80 | 0.439 | 383112 | 3864 | 0.46 | 0 | 63 | 0 | 82% | 100 | 7.17 |  | 0 |
| r1-multi-c192 | 226 x 8 | 1 | 192 | 84.5 | 66 | 0.374 | 389366 | 4608 | 0.67 | 0 | 91 | 0 | 82% | 99 | 6.29 |  | 0 |
| r1-multi-c256 | 226 x 8 | 1 | 256 | 82.9 | 65 | 0.367 | 386346 | 4662 | 0.82 | 0 | 124 | 1 | 82% | 99 | 6.14 |  | 0 |
| r2-multi-c256 | 226 x 8 | 1 | 256 | 85.3 | 68 | 0.378 | 401385 | 4703 | 0.84 | 0 | 119 | 1 | 82% | 99 | 6.32 |  | 0 |
| r2-multi-c192 | 226 x 8 | 1 | 192 | 93.2 | 75 | 0.413 | 415911 | 4461 | 0.74 | 0 | 89 | 0 | 82% | 100 | 6.90 |  | 0 |
| r2-multi-c128 | 226 x 8 | 1 | 128 | 110.7 | 91 | 0.490 | 403294 | 3644 | 0.53 | 0 | 59 | 0 | 82% | 100 | 7.78 |  | 0 |
| r2-multi-c64 | 226 x 8 | 1 | 64 | 149.7 | 133 | 0.663 | 401206 | 2679 | 0.30 | 0 | 32 | 0 | 82% | 100 | 9.92 |  | 0 |
| r2-single-c96 | 1808 x 1 | 8 | 96 | 186.6 | 168 | 0.103 | 432991 | 2320 | 1.00 | 290 | 79 | 7 | 7% | 99 | 13.51 |  | 0 |
| r2-single-c64 | 1808 x 1 | 8 | 64 | 195.1 | 177 | 0.108 | 442239 | 2267 | 0.89 | 0 | 58 | 0 | 6% | 99 | 13.31 |  | 0 |
| r2-single-c48 | 1808 x 1 | 8 | 48 | 201.2 | 181 | 0.111 | 434014 | 2157 | 0.67 | 0 | 44 | 0 | 4% | 99 | 14.20 |  | 0 |
| r2-single-c32 | 1808 x 1 | 8 | 32 | 231.6 | 209 | 0.128 | 422696 | 1825 | 0.49 | 0 | 30 | 0 | 3% | 99 | 15.96 |  | 0 |
| r2-single-once | 226 x 1 | 1 | 128 | 34.6 | 29 | 0.153 | 54651 | 1580 | 1.00 | 17 | 49 | 9 | 1% | 100 | 2.28 |  | 0 |
| r3-single-once | 226 x 1 | 1 | 128 | 34.2 | 29 | 0.151 | 51627 | 1511 | 1.00 | 16 | 48 | 9 | 2% | 100 | 2.24 |  | 0 |
| r3-single-c32 | 1808 x 1 | 8 | 32 | 227.1 | 205 | 0.126 | 409825 | 1804 | 0.47 | 0 | 30 | 0 | 3% | 99 | 15.67 |  | 0 |
| r3-single-c48 | 1808 x 1 | 8 | 48 | 199.0 | 179 | 0.110 | 426420 | 2143 | 0.71 | 0 | 44 | 0 | 4% | 99 | 14.06 |  | 0 |
| r3-single-c64 | 1808 x 1 | 8 | 64 | 189.3 | 171 | 0.105 | 419496 | 2216 | 0.87 | 0 | 58 | 0 | 4% | 99 | 12.95 |  | 0 |
| r3-single-c96 | 1808 x 1 | 8 | 96 | 181.6 | 163 | 0.100 | 418133 | 2302 | 1.00 | 310 | 80 | 6 | 7% | 99 | 13.13 |  | 0 |
| r3-multi-c64 | 226 x 8 | 1 | 64 | 137.0 | 122 | 0.606 | 387827 | 2831 | 0.25 | 0 | 34 | 0 | 82% | 99 | 9.14 |  | 0 |
| r3-multi-c128 | 226 x 8 | 1 | 128 | 99.8 | 82 | 0.442 | 387997 | 3887 | 0.48 | 0 | 63 | 0 | 82% | 100 | 7.24 |  | 0 |
| r3-multi-c192 | 226 x 8 | 1 | 192 | 81.2 | 64 | 0.359 | 381895 | 4701 | 0.66 | 0 | 98 | 0 | 82% | 99 | 6.08 |  | 0 |
| r3-multi-c256 | 226 x 8 | 1 | 256 | 81.0 | 64 | 0.358 | 381810 | 4715 | 0.84 | 0 | 133 | 1 | 82% | 99 | 5.99 |  | 0 |

## Concurrency of single-sample jobs

| Concurrent sequences | Round 1 | Round 2 | Round 3 | Median tokens/s | Preemptions, all rounds | KV cache peak |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 1854 | 1825 | 1804 | 1825 | 0 | 0.52 |
| 48 | 2164 | 2157 | 2143 | 2157 | 0 | 0.71 |
| 64 | 2284 | 2267 | 2216 | 2267 | 0 | 0.94 |
| 96 | 2361 | 2320 | 2302 | 2320 | 905 | 1.00 |

By the rule, single-sample jobs run with **64** concurrent sequences.

## Concurrency of 8-sample jobs

| Concurrent sequences | Round 1 | Round 2 | Round 3 | Median tokens/s | Preemptions, all rounds | KV cache peak |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 2802 | 2679 | 2831 | 2802 | 0 | 0.30 |
| 128 | 3864 | 3644 | 3887 | 3864 | 0 | 0.53 |
| 192 | 4608 | 4461 | 4701 | 4608 | 0 | 0.74 |
| 256 | 4662 | 4703 | 4715 | 4703 | 0 | 0.84 |

By the rule, 8-sample jobs run with **256** concurrent sequences.

## Does a short single-sample job cost the same per request as a long one?

Seconds per request with one pass over the problems: 0.160, 0.153, 0.151. With several passes at 64 concurrent sequences: 0.108, 0.108, 0.105. Ratio of the medians: **1.42**, more than the tolerance, so single-sample cost on the test split comes from timing-only jobs with as many sequences as an 8-sample job (tolerance 10%).

## Flags

No job missed a GPU or server reading.
