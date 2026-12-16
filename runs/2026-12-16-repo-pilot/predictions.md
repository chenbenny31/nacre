# Predictions: repo pilot, direct answer against answer plus retrieval

Written 2026-12-16 before the run, after a rehearsal on 2 Django tasks with a 2,048-token limit and a check that every pilot task's original function passes the grader (36 of 36). Not edited afterwards.

**Run.** `scripts/repo_pilot.py`:
- **Tasks.** 36 development tasks from `runs/2026-12-16-repo-audit`: 12 per repo, at most 2 per commit, drawn with seed 0. No held-out task is used.
- **Prompt.** Both arms show the task's file with the target's body removed, cut to 10,000 characters around the target. The retrieval arm adds up to 10,000 characters of other functions, ranked by BM25 over the package at the task's parent commit, which is what its author saw. The target is never retrieved, in any version.
- **Model.** Qwen4 Q4_K_M on llama.cpp, standard placement (12/32 GiB, experts of the first 22 layers on the host). Frozen effort `low` and output limit 32,768 tokens; the context grows to 40,960 tokens for the prompt. One sample per task and arm.
- **Grading.** The reply's function is put in place at the task's commit, and all of the task's tests must pass, in the sandbox.

**Rule, fixed now.** The pilot only sizes the final comparison and decides nothing about retrieval. If one sample per task and arm leaves a smallest detectable paired difference above 10 points on the 156 held-out tasks, the final comparison takes 3 samples per task and arm.

| Quantity | Direct | Retrieval |
| --- | --- | --- |
| Passed, of 36 | 12–24 | 12–26 |
| No code | 0–3 | 0–3 |
| Hit 32,768 tokens | 0–4 | 0–4 |
| Median prompt tokens | 2,000–3,500 | 4,000–6,000 |
| Median reply tokens | 400–3,000 | 400–3,000 |

| Quantity | Prediction |
| --- | --- |
| Tasks where the arms disagree | 4–12 of 36 |
| Generation time, both arms | 0.7–2.5 hours |
| GPU peak | at most 12 GiB, near the rehearsal's 11.77 |
| Smallest detectable difference at one sample | 7–12 points |
