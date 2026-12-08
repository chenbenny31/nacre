# Official grading in batches: what changed

Built by `scripts/ssd_official_regrade.py` from `changes.csv`. Do not edit.

| Session | Cell | Replies | Pass, one job | Pass, in batches | Fail to pass | What the one job said of those | Pass to fail | What the batches say of those |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-07-ssd-budget | base-paper-4096 | 454 | 29.1% | 32.2% | 14 | runtime error 8, time limit 4, runner error 2 | 0 |  |
| 2026-12-07-ssd-budget | distilled-paper-4096 | 454 | 25.6% | 28.0% | 11 | runtime error 7, time limit 2, runner error 2 | 0 |  |
| 2026-12-07-ssd-budget | base-paper-8192 | 454 | 29.3% | 32.6% | 15 | runtime error 7, time limit 5, runner error 3 | 0 |  |
| 2026-12-07-ssd-budget | distilled-paper-8192 | 454 | 30.8% | 35.0% | 19 | runtime error 10, time limit 6, runner error 3 | 0 |  |
| 2026-12-07-ssd-budget | base-paper-12288 | 454 | 29.3% | 32.8% | 16 | runtime error 9, time limit 5, runner error 2 | 0 |  |
| 2026-12-07-ssd-budget | distilled-paper-12288 | 454 | 33.5% | 38.3% | 22 | runtime error 13, time limit 6, runner error 3 | 0 |  |
| 2026-12-06-ssd-check | base-paper | 908 | 28.9% | 31.1% | 20 | runtime error 9, time limit 8, runner error 3 | 0 |  |
| 2026-12-06-ssd-check | base-cold | 908 | 30.7% | 32.0% | 12 | runtime error 4, time limit 4, runner error 4 | 0 |  |
| 2026-12-06-ssd-check | distilled-paper | 908 | 27.0% | 28.4% | 13 | runtime error 5, time limit 3, runner error 5 | 0 |  |
| 2026-12-06-ssd-check | distilled-cold | 908 | 27.4% | 29.3% | 17 | runtime error 8, time limit 4, runner error 5 | 0 |  |
| 2026-12-07-ssd-recipe | base-cold | 1362 | 14.2% | 14.8% | 7 | runtime error 4, time limit 3 | 0 |  |
| 2026-12-07-ssd-recipe | base-warm | 1362 | 12.2% | 12.6% | 6 | runtime error 3, time limit 2, runner error 1 | 0 |  |
| 2026-12-07-ssd-recipe | base-hot | 1362 | 11.1% | 11.5% | 5 | runtime error 4, time limit 1 | 0 |  |
| 2026-12-07-ssd-recipe | recipe-18286-hot | 1362 | 11.5% | 11.7% | 3 | runtime error 1, time limit 1, runner error 1 | 0 |  |
| 2026-12-07-ssd-recipe | recipe-18286-cold | 1362 | 12.6% | 12.9% | 4 | runtime error 2, time limit 2 | 0 |  |
| 2026-12-07-ssd-recipe | recipe-9143-hot | 1362 | 11.0% | 11.2% | 3 | time limit 2, runner error 1 | 0 |  |
| 2026-12-07-ssd-recipe | recipe-9143-cold | 1362 | 13.1% | 13.4% | 4 | runtime error 2, time limit 1, runner error 1 | 0 |  |
| 2026-12-07-ssd-recipe | recipe-3184-hot | 1362 | 12.4% | 12.7% | 4 | runtime error 2, time limit 2 | 0 |  |
| 2026-12-07-ssd-recipe | recipe-3184-cold | 1362 | 12.7% | 13.1% | 5 | runtime error 3, time limit 1, runner error 1 | 0 |  |
| 2026-12-07-ssd-recipe | main-adapter-hot | 1362 | 12.9% | 13.4% | 6 | runtime error 4, time limit 2 | 0 |  |
| 2026-12-07-ssd-recipe | main-adapter-cold | 1362 | 13.3% | 13.7% | 5 | runtime error 2, time limit 3 | 0 |  |
| 2026-12-07-ssd-recipe | base-cold-main-prompt | 1362 | 13.8% | 14.1% | 4 | runtime error 2, time limit 2 | 0 |  |
| 2026-12-07-ssd-recipe | recipe-18286-cold-main-prompt | 1362 | 12.6% | 13.1% | 8 | runtime error 3, time limit 2, runner error 3 | 0 |  |

The same replies and the same last closed block, graded by the official evaluator twice: once with all problems of a session in one job, as the sessions ran, and once a few problems to a job. Each session's own tables, built again from the new grading, are in its directory here.
