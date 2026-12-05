# Latency summary

Built by `python -m nacre.latency_summary` from the files of this session, of `2026-12-04-eval-test` and `configs/frozen.yaml`. Do not edit.

## Conditions

```text
time_utc: 2026-12-05T06:02:03+00:00
commit: 04549f28f4c58f4b7d169aabbe99eddc14846639
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3401 MiB
served_adapters: distilled, ctrl, ctrl-swapped
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
```

## Wait per query

| Strategy | Queries | Wait, mean s | p50 | p95 | Longest | Generation, mean s | Public tests, mean s | Completion tokens per query | Longest reply, mean tokens | Replies cut off at max_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | 100 | 2.32 | 1.76 | 4.50 | 18.25 | 2.32 |  | 260 | 260 | 3 |
| S1 | 100 | 5.47 | 3.09 | 18.93 | 26.21 | 4.19 | 1.28 | 1896 | 453 | 10 |
| S2 | 100 | 2.24 | 1.89 | 4.75 | 21.13 | 2.24 |  | 217 | 217 | 1 |
| S3 | 100 | 4.95 | 2.92 | 20.48 | 21.07 | 3.97 | 0.98 | 1731 | 379 | 6 |

A wait runs from the request to the delivered solution. With 8 samples it holds the public tests of the candidates and the choice; a single sample is delivered as it is. One query is in flight at a time.

## Eight samples against one

| Ratio | Mean wait | 95% interval | GPU-seconds per query, test session |
| --- | --- | --- | --- |
| S1 / S0 | 2.35 | 1.79 to 3.08 | 3.54 |
| S3 / S2 | 2.21 | 1.69 to 2.83 | 3.70 |
| S2 / S0 | 0.97 | 0.80 to 1.13 | 0.97 |
| S3 / S1 | 0.90 | 0.72 to 1.14 | 1.01 |

The interval resamples the problems of this session 10,000 times, paired across strategies. The last column is c(S) of the test session, where the GPU is kept full.

## The server's view

| Strategy | First tokens counted | Time to first token, mean ms | p95 lies in, ms | Between tokens, mean ms | p50 lies in, ms | p95 lies in, ms |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | 100 | 33.0 | 60 to 80 | 8.8 | 0 to 10 | 0 to 10 |
| S1 | 800 | 49.2 | 80 to 100 | 9.3 | 0 to 10 | 10 to 25 |
| S2 | 100 | 36.2 | 80 to 100 | 10.2 | 10 to 25 | 10 to 25 |
| S3 | 800 | 55.3 | 100 to 250 | 10.4 | 10 to 25 | 10 to 25 |

From the server's histograms, read before and after each query. A mean is the histogram's sum over its count. A percentile is given as the bucket it lies in: the server keeps nothing finer. The 8 samples of a query are counted one by one.

## Does the order of the strategies matter?

| Strategy | The query came | Queries | Prompt tokens found in the prefix cache | Time to first token, mean ms | Generation, mean s |
| --- | --- | --- | --- | --- | --- |
| S0 | first | 25 | 0.0% | 52.5 | 2.41 |
| S0 | after the other model | 25 | 0.0% | 48.4 | 2.49 |
| S0 | after the same model | 50 | 94.5% | 15.5 | 2.20 |
| S1 | first | 25 | 82.6% | 69.0 | 4.63 |
| S1 | after the other model | 25 | 82.8% | 64.5 | 4.36 |
| S1 | after the same model | 50 | 95.0% | 31.7 | 3.87 |
| S2 | first | 25 | 0.0% | 53.2 | 2.10 |
| S2 | after the other model | 25 | 0.0% | 57.8 | 2.79 |
| S2 | after the same model | 50 | 94.5% | 16.9 | 2.04 |
| S3 | first | 25 | 82.8% | 74.1 | 5.12 |
| S3 | after the other model | 25 | 82.6% | 76.4 | 3.09 |
| S3 | after the same model | 50 | 95.0% | 35.4 | 3.83 |

The four strategies answer a problem one after another, so a later one may find the prompt in the server's cache, which a user's new question would not. Each strategy is first on a quarter of the problems and follows its own model on half. The groups hold different problems, so their generation times differ for that reason too.

## Break-even in waiting time

One-time wait: 1322 GPU-seconds + 458 s of filtering = **1781** s. This is the wait of someone who prepares the model. Someone who is given the adapter has nothing to pay back: for them only the waits per solved problem compare.

| Pair | Wait per solved problem, first, s | second, s | N* queries | 95% interval where finite | Resamples with no finite N* | Days at 20 / 100 / 500 queries a day | N* in GPU-seconds, test session |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S2 against S1 | 13.7 | 23.8 | 1,079 | 793 to 1,738 | 0.0% | 54 / 11 / 2 | 7,557 |
| S2 against S0 | 13.7 | 14.4 | 14,442 | 3,386 to 173,121 | 23.2% | 722 / 144 / 29 | 238,637 |
| S3 against S1 | 22.2 | 23.8 | 5,106 | 2,842 to 21,821 | 0.9% | 255 / 51 / 10 | none |

Pass rates are those of the test session, all 226 problems and every seed; waits are the means of this session's 100 problems and stay fixed when problems are resampled.

## Flags

Queries whose server counters could not be read: 0.
Preemptions: 0.
GPU readings missed in the session: 0.
The session took 25 minutes; GPU utilization averaged 84%.
