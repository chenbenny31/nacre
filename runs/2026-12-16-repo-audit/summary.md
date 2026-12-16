# Repo task audit (2026-12-16-repo-audit)

Built by scripts/repo_audit.py from candidates.csv. A task is a function a commit changed, graded by the tests that commit changed: the commit's own code passes them twice, and a stubbed body and the previous version each fail one.

| Repo | Side | Commits with candidates | Candidates | Tasks | Commits with tasks |
| --- | --- | --- | --- | --- | --- |
| nacre | development | 9 | 201 | 66 | 9 |
| nacre | held-out | 8 | 90 | 71 | 8 |
| sympy | development | 52 | 121 | 99 | 50 |
| sympy | held-out | 69 | 209 | 78 | 39 |
| django | development | 16 | 21 | 14 | 12 |
| django | held-out | 15 | 46 | 7 | 6 |

Why candidates are not tasks:

| Repo | Side | Reason | Candidates |
| --- | --- | --- | --- |
| django | development | a stubbed body passes the tests | 1 |
| django | development | the commit's own code passes none of its changed tests twice | 1 |
| django | development | the tests did not run | 5 |
| django | held-out | its code existed on or before the release day | 39 |
| nacre | development | a stubbed body passes the tests | 135 |
| nacre | held-out | a stubbed body passes the tests | 19 |
| sympy | development | a stubbed body passes the tests | 2 |
| sympy | development | the commit's own code passes none of its changed tests twice | 1 |
| sympy | development | the previous version passes the tests | 19 |
| sympy | held-out | a stubbed body passes the tests | 9 |
| sympy | held-out | its code existed on or before the release day | 110 |
| sympy | held-out | the previous version passes the tests | 12 |

Tests whose two runs of the commit's own code disagreed: 0 (counted once per candidate that shares them).
