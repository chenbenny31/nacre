# Nacre small repository benchmark

Eight functions for training and eight later functions for scoring. Each number in the table is the count of held-out functions that passed. A single function changes the score by 12.5 percentage points.

Each pair shows **one greedy answer / one answer chosen from three** using a public example. Auto tries the four configurations in order until a public example passes. Its answers are scored separately on the hidden checks.

| Model | Base | Base + retrieval | Adapter | Adapter + retrieval | Auto |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 1 / 1 | 1 / 2 | 1 / 1 | 1 / 1 | 2 |
| Qwen2.5-Coder-3B-Instruct | 2 / 2 | 1 / 1 | 2 / 3 | 2 / 3 | 2 |
| Qwen3-4B-Instruct-2507 | 3 / 3 | 3 / 3 | 3 / 3 | 2 / 2 | 3 |

These are diagnostic results from a single seed. The public example is deliberately weak. For example, a 3B model returned only 1 or 2 for a temperature-selection problem, passing the visible example but failing the actual choice among 0.2, 0.6 and 1.0.

## Cost on one RTX 5070 Ti

| Model | Training loop (s) | Four generation batches (s) | Peak PyTorch evaluation allocation (MiB) | Replies at token limit |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 3.5 | 71.4 | 4824 | 37 / 96 |
| Qwen2.5-Coder-3B-Instruct | 4.2 | 74.2 | 7123 | 6 / 96 |
| Qwen3-4B-Instruct-2507 | 4.6 | 103.8 | 9684 | 12 / 96 |

Training and generation timings exclude model loading and grading. Inference ran in Transformers with 384 new tokens, one greedy answer and two samples per task. The generation time includes both decoding calls per configuration. Training used rank-16 QLoRA for two epochs. Retrieval supplied one training example. Adapters were generated separately per model.

## Per-function results

A 1 means the answer passed the adapted repository assertions. A 0 means it failed.

### Qwen3-1.7B

| Task | Base | Base + retrieval | Adapter | Adapter + retrieval | Auto |
|---|---:|---:|---:|---:|---:|
| keeps | 0/0 | 0/1 | 1/1 | 1/1 | 1 |
| choose_temperature | 1/1 | 1/1 | 0/0 | 0/0 | 1 |
| verdict | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| equivalence | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| break_even | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| interval | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| scoring_in_progress | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| subset | 0/0 | 0/0 | 0/0 | 0/0 | 0 |

### Qwen2.5-Coder-3B-Instruct

| Task | Base | Base + retrieval | Adapter | Adapter + retrieval | Auto |
|---|---:|---:|---:|---:|---:|
| keeps | 1/1 | 1/1 | 1/1 | 1/1 | 1 |
| choose_temperature | 0/0 | 0/0 | 0/1 | 0/1 | 0 |
| verdict | 1/1 | 0/0 | 1/1 | 1/1 | 1 |
| equivalence | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| break_even | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| interval | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| scoring_in_progress | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| subset | 0/0 | 0/0 | 0/0 | 0/0 | 0 |

### Qwen3-4B-Instruct-2507

| Task | Base | Base + retrieval | Adapter | Adapter + retrieval | Auto |
|---|---:|---:|---:|---:|---:|
| keeps | 1/1 | 1/1 | 1/1 | 1/1 | 1 |
| choose_temperature | 1/1 | 1/1 | 1/1 | 0/0 | 1 |
| verdict | 0/0 | 1/1 | 1/1 | 1/1 | 0 |
| equivalence | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| break_even | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| interval | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| scoring_in_progress | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| subset | 1/1 | 0/0 | 0/0 | 0/0 | 1 |

## Limits

One repository, manually selected tasks, eight training examples, eight evaluation tasks, and no independent training repeats. This cannot establish model superiority, estimate p95 deployment latency or validate a two-point quality floor. Qwen4, gpt-oss, Gemma and Inkling were not available locally. No conclusions about those models follow from this run. See README.md for the full method.

## Changes on the same eight functions

Both sides below use the same prompt, decoding rule and held-out tasks. Gained counts a base failure corrected by the adapter. Lost counts the reverse.

| Model | Context | Answer rule | Gained | Lost | Unchanged |
|---|---|---|---:|---:|---:|
| Qwen3-1.7B | Plain | Greedy | 1 | 1 | 6 |
| Qwen3-1.7B | Plain | Selected | 1 | 1 | 6 |
| Qwen3-1.7B | Retrieval | Greedy | 1 | 1 | 6 |
| Qwen3-1.7B | Retrieval | Selected | 0 | 1 | 7 |
| Qwen2.5-Coder-3B-Instruct | Plain | Greedy | 0 | 0 | 8 |
| Qwen2.5-Coder-3B-Instruct | Plain | Selected | 1 | 0 | 7 |
| Qwen2.5-Coder-3B-Instruct | Retrieval | Greedy | 1 | 0 | 7 |
| Qwen2.5-Coder-3B-Instruct | Retrieval | Selected | 2 | 0 | 6 |
| Qwen3-4B-Instruct-2507 | Plain | Greedy | 1 | 1 | 6 |
| Qwen3-4B-Instruct-2507 | Plain | Selected | 1 | 1 | 6 |
| Qwen3-4B-Instruct-2507 | Retrieval | Greedy | 0 | 1 | 7 |
| Qwen3-4B-Instruct-2507 | Retrieval | Selected | 0 | 1 | 7 |
