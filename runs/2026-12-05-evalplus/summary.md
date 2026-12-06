# EvalPlus summary

Built by `python scripts/evalplus_summary.py` from EvalPlus's result files in this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-05T09:20:31+00:00
commit: e2e1c977ced6557abe7bb234cb7cee949a5f1590
tracked_files_changed: 2
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 2921 MiB
served_adapters: distilled, ctrl, ctrl-swapped
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
evalplus: 0.3.1
humaneval_plus: v0.1.10, 164 problems
mbpp_plus: v0.2.0, 378 problems
```

## Pass@1, greedy

| Benchmark | Tasks | Base model | Distilled model | Distilled minus base, points | 95% interval | Tasks where the two differ | Drop of more than 2 points |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HumanEval | 164 | 84.8% | 89.0% | +4.3 | +0.6 to +8.5 | 11 | no |
| HumanEval+ | 164 | 79.3% | 84.1% | +4.9 | +0.6 to +9.1 | 14 | no |
| MBPP | 378 | 74.1% | 74.6% | +0.5 | -2.1 to +3.2 | 26 | no |
| MBPP+ | 378 | 63.5% | 64.8% | +1.3 | -1.3 to +4.0 | 27 | no |

One greedy reply per task through EvalPlus's own pipeline: its prompt, its limit on new tokens, its sanitizer and its evaluator. A row without + counts the benchmark's original tests; a row with + also needs EvalPlus's extra tests. Tasks are resampled 10,000 times, paired across the two models. Design §4.3 names a drop of more than 2 points; the interval is beside it.
