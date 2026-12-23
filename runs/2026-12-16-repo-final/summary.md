# Repo final comparison: direct answer against answer plus retrieval (2026-12-16-repo-final)

Built by scripts/repo_final.py from replies.jsonl and results.csv. Held-out tasks only, Qwen4 at effort low, samples per task and arm: 3. Intervals are 95% percentile bootstraps over commits, drawn within each repo. First-token times come from the first sample only; later samples can hit the server's prompt cache.

| Arm | Replies | pass@1 [95% interval] | No code | Hit the output limit | Median prompt tokens | Median reply tokens | Median first token s | Median first answer s | p95 reply s | Median decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | 468 | 31.8% [21.7%, 41.9%] | 19.0% | 19.0% | 2405 | 3997 | 2.90 | 24 | 459 | 74 |
| retrieval | 468 | 33.1% [22.5%, 43.5%] | 17.3% | 16.9% | 4680 | 3807 | 3.85 | 31 | 458 | 74 |

Retrieval minus direct, per task averaged over samples:

| Scope | Tasks | Commits | Difference [95% interval] |
| --- | --- | --- | --- |
| pooled | 156 | 53 | +1.3% [-2.0%, +4.5%] |
| django | 7 | 6 | not enough tests to decide |
| nacre | 71 | 8 | +0.9% [-1.3%, +2.9%] |
| sympy | 78 | 39 | +2.1% [-4.2%, +8.4%] |

Tasks passed at least once, out of 156: direct 70, retrieval 67.

Generation: 41.0 hours for 936 replies.

Server peaks: GPU 11.78 GiB, host 8.49 GiB, host combined with mapped files 27.01 GiB.
