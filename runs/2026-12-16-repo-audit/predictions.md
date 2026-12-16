# Predictions: repo task audit for nacre, SymPy and Django

Written 2026-12-16 before the run. Not edited afterwards.

**Run.** `scripts/repo_audit.py`, CPU only, with no model involved:
- **Repos.** nacre at its HEAD when the run starts; SymPy at `42f95182`; Django at `7045038d`. Both public repos are cloned with history back to 2026-10-01.
- **Split.** For SymPy and Django, every first-parent commit that landed after 2026-12-04 is held out, and the same number of commits right before is for development. nacre splits its first-parent history in half.
- **Candidates.** A candidate is a function under the package directory that a commit added or changed, with at least 2 body statements, graded by the test functions that commit added or changed.
- **Leakage.** A held-out candidate is excluded if its code existed on or before 2026-12-04, if it copies a function in the development snapshot, or if it matches a development task. For SymPy, a squashed pull request is dated by its earliest commit, fetched from GitHub.
- **Task.** A remaining candidate becomes a task when, in the sandbox, the commit's own code passes its tests twice, and a stubbed body and the previous version each fail at least one of them.

**Rule, fixed now.**
- The final comparison reports a number for a repo only if that repo has at least 30 held-out tasks.
- It reports a pooled number only if the repos together have at least 30 held-out tasks from at least 15 distinct commits.
- If SymPy and Django together fall short of the pooled rule, pytest is added as the review proposed, before any model run.

| Quantity | Prediction |
| --- | --- |
| nacre development tasks | 20–60 |
| nacre held-out tasks | 25–55 |
| SymPy held-out candidates excluded as predating the release | 20–60% |
| SymPy held-out tasks | 10–40 |
| SymPy development tasks | 15–50 |
| Django held-out tasks | 3–15 |
| Django development tasks | 3–15 |
| Tests whose two runs disagree | 0–5 |
| Pooled rule met without pytest | yes, narrowly |

**Known gaps.**
- nacre's held-out tasks come from one young project, and many come from a few large feature commits. Its tasks are clustered by commit, which the commit count above accounts for.
- Tests that start a sandbox of their own may fail inside this sandbox and drop out as "own code fails".
