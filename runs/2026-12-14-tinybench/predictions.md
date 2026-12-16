# Nacre code completion pilot

Use eight functions present at 0a24008 as training pairs and the only retrieval index. Evaluate eight functions in modules introduced later, from e48794a. Handwritten specifications accompany signatures. This is a small diagnostic on one repo. It cannot certify a two-point quality margin or establish a model ranking.

For each cached Qwen model, test plain, retrieval, adapter, and adapter plus retrieval. Score the greedy single reply and a best-of-three policy selecting the first to pass one visible example. Always keep the greedy reply first, and use it if all fail. No selection on hidden tests. Use the same hidden assertions and 384 generated token cap everywhere. Save predictions before private grading. Report all cells and skips. Predict that retrieval and training on just eight functions may help or hurt, with at least one problem solved by each base. A tie or isolated change is inconclusive.

Run offline, one GPU, train rank-16 NF4 QLoRA for two epochs with accumulation 2, evaluate BF16 weights with the adapter disabled and enabled. Use native chat templates, thinking off where supported, KV caching, SDPA and batched generation. No quantized serving comparison, external models, publication claims or recommendation changes. Discard failed output from interrupted attempts before recording a run.

## Additional exploratory policy

Before seeing any model scores, add a deterministic fallback using only the visible example. Try greedy answers from base, retrieval, adapter and adapter with retrieval in that order, followed by the extra samples in the same order. Stop at the first public pass, otherwise use the base greedy reply. Preserve those picks before computing any held-out scores. The trial generates the whole grid in batches, so the number of candidates checked represents simulated work. It is not a latency benchmark.
