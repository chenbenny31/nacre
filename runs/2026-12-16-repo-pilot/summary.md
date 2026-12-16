# Repo pilot: direct answer against answer plus retrieval (2026-12-16-repo-pilot)

Built by scripts/repo_pilot.py from replies.jsonl and results.csv. Development tasks only, one sample per task and arm, Qwen4 at effort low. Descriptive; no test.

| Arm | Passed | No code | Hit the output limit | Median prompt tokens | Median reply tokens | Median s | Total s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| direct | 8 of 36 | 6 | 5 | 2436 | 2851 | 53 | 6635 |
| retrieval | 14 of 36 | 2 | 3 | 4871 | 1285 | 26 | 4913 |

| Repo | Tasks | Direct passed | Retrieval passed |
| --- | --- | --- | --- |
| django | 12 | 2 | 2 |
| nacre | 12 | 4 | 7 |
| sympy | 12 | 2 | 5 |

Paired by task, 36 tasks: both passed 7, direct only 1, retrieval only 7, neither 21.

Estimate for the final comparison, from this pilot and the audit:

- Held-out tasks in the audit: 156.
- GPU time at one sample per task and arm: about 13.9 hours (160 s mean per reply here).
- With the pilot's discordant share (22%), the smallest paired difference that n = 156 detects at 80% power is about 11% of tasks.

Server peaks: GPU 11.78 GiB, host combined 23.28 GiB.
