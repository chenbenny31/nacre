# Pilot summary

Built by `python -m nacre.pilot_summary` from the files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-03T07:16:52+00:00
commit: dc4700e11a66760ee1039ca8fd540f4e7e88d70e
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 4556 MiB
served_adapters: smoke
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
server: ./.venv/bin/vllm serve Qwen/Qwen2.5-Coder-3B-Instruct --revision 488639f1ff808d1d3d0ba301aef8c11461451ec5 --served-model-name base --host 127.0.0.1 --port 8000 --dtype bfloat16 --generation-config vllm --gpu-memory-utilization 0.7 --enable-lora --lora-modules smoke=./adapters/smoke --max-lora-rank 16
cache: {'enable_prefix_caching': 'True', 'gpu_memory_utilization': '0.7', 'kv_cache_size_tokens': '65536', 'num_gpu_blocks': '1024', 'block_size': '64'}
```

## Pass rates of the scored jobs

| Job | Problems | Delivered solution passes | Any candidate passes | easy | medium | hard | Samples that pass | all_pass / most_pass / none |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0 | 52 | 9 (17.3%) | 9 | 8 of 15 | 1 of 15 | 0 of 22 | 9 of 52 | 0 / 0 / 0 |
| s1-t0.2 | 52 | 12 (23.1%) | 13 | 9 of 15 | 3 of 15 | 0 of 22 | 66 of 416 | 20 / 32 / 0 |
| s1-t0.6 | 52 | 13 (25.0%) | 14 | 10 of 15 | 3 of 15 | 0 of 22 | 57 of 416 | 24 / 28 / 0 |
| s1-t1.0 | 52 | 12 (23.1%) | 13 | 9 of 15 | 3 of 15 | 0 of 22 | 43 of 416 | 21 / 31 / 0 |

The single-sample pass rate, 17.3%, is inside the readable range of 10% to 80%.

## Replies of the scored jobs

| Job | Samples | Without code | Cut off at max_tokens | Fence lines not two | Contain ### | Code changes if cut at ### | Completion tokens: mean / median / max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s0 | 52 | 1 | 1 | 1 | 0 | 0 | 234 / 183 / 2000 |
| s1-t0.2 | 416 | 13 | 13 | 13 | 0 | 0 | 269 / 196 / 2000 |
| s1-t0.6 | 416 | 2 | 2 | 2 | 0 | 0 | 222 / 193 / 2000 |
| s1-t1.0 | 416 | 1 | 1 | 1 | 4 | 2 | 242 / 202 / 2000 |

## Agreement of the two evaluators on the scored samples

| | Candidates |
| --- | --- |
| Compared | 1283 |
| Agree on the first run | 1283 |
| Agree after running alone | 1283 |
| Differ with a timeout on either side | 0 |
| Differ, and an evaluator contradicts its own first run | 0 |
| Differ otherwise (these block the freeze) | 0 |

| Ours | Official | Candidates |
| --- | --- | --- |
| pass | pass | 175 |
| runtime | runner_error | 2 |
| runtime | runtime | 226 |
| syntax | runtime | 3 |
| timeout | timeout | 59 |
| wrong_answer | wrong_answer | 818 |

## Every job, in the order it ran

| Job | Requests x samples | Passes | Concurrent sequences | Generation s | s to 95% of tokens | s per request | Completion tokens | Tokens/s | KV cache peak | Preemptions | Sequences running, mean | Sequences waiting, mean | Prefix cache hits | GPU utilization % | Wh | Public tests s | Missed readings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0 | 52 x 1 | 1 | 128 | 20.4 | 15 | 0.393 | 12143 | 594 | 0.54 | 0 | 9 | 1 | 1% | 100 | 1.30 |  | 0 |
| s1-t0.2 | 52 x 8 | 1 | 128 | 31.2 | 25 | 0.600 | 112105 | 3592 | 0.52 | 0 | 51 | 0 | 89% | 100 | 2.22 | 30 | 0 |
| s1-t0.6 | 52 x 8 | 1 | 128 | 29.7 | 18 | 0.572 | 92549 | 3112 | 0.46 | 0 | 50 | 0 | 85% | 100 | 2.04 | 28 | 0 |
| s1-t1.0 | 52 x 8 | 1 | 128 | 30.2 | 20 | 0.581 | 100712 | 3334 | 0.48 | 0 | 51 | 0 | 84% | 100 | 2.16 | 28 | 0 |
| r1-single-once | 226 x 1 | 1 | 128 | 37.2 | 33 | 0.164 | 62583 | 1685 | 1.00 | 34 | 44 | 14 | 0% | 100 | 2.50 |  | 0 |
| r1-single-c64 | 1808 x 1 | 8 | 64 | 203.6 | 181 | 0.113 | 436334 | 2144 | 1.00 | 74 | 57 | 1 | 5% | 99 | 13.89 |  | 0 |
| r1-single-c128 | 1808 x 1 | 8 | 128 | 222.4 | 203 | 0.123 | 443167 | 1993 | 1.00 | 522 | 67 | 48 | 5% | 99 | 15.19 |  | 0 |
| r1-single-c256 | 1808 x 1 | 8 | 256 | 207.7 | 189 | 0.115 | 446057 | 2148 | 1.00 | 544 | 66 | 155 | 5% | 99 | 14.66 |  | 0 |
| r1-multi-c32 | 226 x 8 | 1 | 32 | 246.6 | 223 | 1.091 | 389312 | 1579 | 0.20 | 0 | 16 | 0 | 82% | 100 | 15.74 |  | 0 |
| r1-multi-c64 | 226 x 8 | 1 | 64 | 138.9 | 119 | 0.615 | 384593 | 2769 | 0.30 | 0 | 34 | 0 | 82% | 99 | 9.40 |  | 0 |
| r1-multi-c128 | 226 x 8 | 1 | 128 | 97.6 | 78 | 0.432 | 380663 | 3899 | 0.57 | 0 | 66 | 0 | 82% | 100 | 7.11 |  | 0 |
| r1-multi-c256 | 226 x 8 | 1 | 256 | 81.4 | 64 | 0.360 | 377272 | 4634 | 0.99 | 26 | 134 | 1 | 82% | 99 | 5.97 |  | 0 |
| r1-multi-c512 | 226 x 8 | 1 | 512 | 103.2 | 85 | 0.457 | 382334 | 3706 | 1.00 | 857 | 167 | 141 | 82% | 99 | 7.40 |  | 0 |
| r2-multi-c512 | 226 x 8 | 1 | 512 | 108.4 | 92 | 0.480 | 404443 | 3731 | 1.00 | 1017 | 158 | 147 | 82% | 99 | 7.83 |  | 0 |
| r2-multi-c256 | 226 x 8 | 1 | 256 | 85.3 | 69 | 0.378 | 403226 | 4726 | 1.00 | 70 | 120 | 1 | 82% | 99 | 6.36 |  | 0 |
| r2-multi-c128 | 226 x 8 | 1 | 128 | 106.8 | 88 | 0.472 | 398206 | 3730 | 0.61 | 0 | 60 | 0 | 82% | 100 | 7.68 |  | 0 |
| r2-multi-c64 | 226 x 8 | 1 | 64 | 149.7 | 133 | 0.663 | 401206 | 2679 | 0.36 | 0 | 32 | 0 | 82% | 100 | 10.08 |  | 0 |
| r2-multi-c32 | 226 x 8 | 1 | 32 | 252.9 | 223 | 1.119 | 397239 | 1571 | 0.17 | 0 | 16 | 0 | 82% | 100 | 16.22 |  | 0 |
| r2-single-c256 | 1808 x 1 | 8 | 256 | 197.4 | 179 | 0.109 | 434231 | 2199 | 1.00 | 550 | 66 | 154 | 6% | 99 | 14.00 |  | 0 |
| r2-single-c128 | 1808 x 1 | 8 | 128 | 198.3 | 179 | 0.110 | 434524 | 2191 | 1.00 | 539 | 66 | 48 | 6% | 99 | 14.13 |  | 0 |
| r2-single-c64 | 1808 x 1 | 8 | 64 | 197.0 | 178 | 0.109 | 436871 | 2217 | 1.00 | 116 | 57 | 1 | 5% | 99 | 13.64 |  | 0 |
| r2-single-once | 226 x 1 | 1 | 128 | 35.6 | 30 | 0.157 | 54496 | 1531 | 1.00 | 32 | 43 | 15 | 1% | 100 | 2.36 |  | 0 |
| r3-single-once | 226 x 1 | 1 | 128 | 34.7 | 29 | 0.153 | 52111 | 1503 | 1.00 | 35 | 44 | 15 | 1% | 100 | 2.32 |  | 0 |
| r3-single-c64 | 1808 x 1 | 8 | 64 | 188.7 | 170 | 0.104 | 413217 | 2190 | 1.00 | 51 | 57 | 0 | 4% | 99 | 13.11 |  | 0 |
| r3-single-c128 | 1808 x 1 | 8 | 128 | 191.9 | 174 | 0.106 | 423097 | 2205 | 1.00 | 504 | 68 | 46 | 5% | 100 | 13.68 |  | 0 |
| r3-single-c256 | 1808 x 1 | 8 | 256 | 192.4 | 174 | 0.106 | 418461 | 2175 | 1.00 | 503 | 67 | 152 | 5% | 99 | 13.71 |  | 0 |
| r3-multi-c32 | 226 x 8 | 1 | 32 | 226.6 | 208 | 1.003 | 384135 | 1695 | 0.19 | 0 | 17 | 0 | 82% | 100 | 14.55 |  | 0 |
| r3-multi-c64 | 226 x 8 | 1 | 64 | 140.7 | 121 | 0.623 | 391180 | 2780 | 0.34 | 0 | 34 | 0 | 82% | 100 | 9.55 |  | 0 |
| r3-multi-c128 | 226 x 8 | 1 | 128 | 97.1 | 81 | 0.429 | 384847 | 3965 | 0.57 | 0 | 64 | 0 | 82% | 100 | 7.12 |  | 0 |
| r3-multi-c256 | 226 x 8 | 1 | 256 | 85.7 | 69 | 0.379 | 389106 | 4540 | 1.00 | 187 | 130 | 2 | 82% | 99 | 6.35 |  | 0 |
| r3-multi-c512 | 226 x 8 | 1 | 512 | 103.1 | 87 | 0.456 | 382637 | 3711 | 1.00 | 890 | 172 | 139 | 82% | 99 | 7.36 |  | 0 |

## Concurrency of single-sample jobs

| Concurrent sequences | Round 1 | Round 2 | Round 3 | Median tokens/s | Preemptions, all rounds | KV cache peak |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 2144 | 2217 | 2190 | 2190 | 241 | 1.00 |
| 128 | 1993 | 2191 | 2205 | 2191 | 1565 | 1.00 |
| 256 | 2148 | 2199 | 2175 | 2175 | 1597 | 1.00 |

Every concurrency tried for single-sample jobs had a preemption; none is chosen.

## Concurrency of 8-sample jobs

| Concurrent sequences | Round 1 | Round 2 | Round 3 | Median tokens/s | Preemptions, all rounds | KV cache peak |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 1579 | 1571 | 1695 | 1579 | 0 | 0.20 |
| 64 | 2769 | 2679 | 2780 | 2769 | 0 | 0.36 |
| 128 | 3899 | 3730 | 3965 | 3899 | 0 | 0.61 |
| 256 | 4634 | 4726 | 4540 | 4634 | 283 | 1.00 |
| 512 | 3706 | 3731 | 3711 | 3711 | 2764 | 1.00 |

By the rule, 8-sample jobs run with **128** concurrent sequences.

## Does a short single-sample job cost the same per request as a long one?

No concurrency is chosen for single-sample jobs, so the comparison is not made.

## Flags

No job missed a GPU or server reading.
