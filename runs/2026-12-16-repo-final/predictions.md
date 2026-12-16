# Predictions: repo final comparison, direct answer against answer plus retrieval

Written 2026-12-16 before the run, after the pilot (`runs/2026-12-16-repo-pilot`) and a rehearsal of `scripts/repo_final.py` on 2 tasks with 2 samples and a 2,048-token limit. Not edited afterwards.

**Run.** `scripts/repo_final.py`:
- **Tasks.** All 156 held-out tasks from `runs/2026-12-16-repo-audit`: nacre 71 from 8 commits, SymPy 78 from 39, Django 7 from 6. 53 commits in all.
- **Prompt.** Same as the pilot: the task's file with the target's body removed, cut to 10,000 characters around it. The retrieval arm adds up to 10,000 characters of other functions, ranked by BM25. The index is fixed at each repo's development snapshot (the last development commit), not at the task's parent, so nothing written after the split can be retrieved. The target is never retrieved, in any version.
- **Model.** Qwen4 Q4_K_M on llama.cpp, standard placement (12/32 GiB, experts of the first 22 layers on the host). Frozen effort `low`, output limit 32,768 tokens, context 40,960 tokens.
- **Samples.** 3 per task and arm, as the pilot's rule requires: its discordant share (22%) left a smallest detectable paired difference of about 11 points at one sample. 936 replies. Requests go sample by sample, with a task's two arms next to each other, so a run stopped early is still paired.
- **Grading.** As in the pilot: the reply's function is put in place at the task's commit, and all of the task's tests must pass, in the sandbox. Before this run, every failed pilot reply with code was rerun: in each one the test runner itself reported failures or a crash.
- **Analysis.** Per task, the share of samples passed in each arm. The difference is retrieval minus direct, averaged over tasks. The 95% interval is a percentile bootstrap that draws whole commits within each repo, 10,000 draws, seed 0.

**Rule, fixed now.**
- The pooled difference is the one comparison that decides. A repo gets its own number only with at least 30 held-out tasks (nacre and SymPy); Django gets "not enough tests to decide". Per-repo numbers are descriptive.
- If the pooled 95% interval lies above 0, retrieval is the default arm for phase 3's quality checks and for `bench --repo`. If it lies below 0, the direct answer is. If it includes 0, the report says the comparison showed no difference, and phase 3 uses the direct answer because its prompt is shorter.
- If the run has to stop early, the comparison uses only the samples completed by both arms on every task: whole sample rounds, never part of one.

| Quantity | Direct | Retrieval |
| --- | --- | --- |
| pass@1, pooled | 15–35% | 25–50% |
| No code | 5–20% | 2–12% |
| Hit 32,768 tokens | 5–15% | 3–12% |
| Median prompt tokens | 2,000–3,500 | 4,000–6,000 |
| Median reply tokens | 1,500–4,000 | 800–2,500 |
| Median first token, first sample | 1–4 s | 2–6 s |
| Median decode speed | 55–70 tok/s | 55–70 tok/s |

| Quantity | Prediction |
| --- | --- |
| Pooled difference, retrieval minus direct | +3 to +20 points |
| Pooled 95% interval above 0 | yes |
| nacre difference | 0 to +25 points |
| SymPy difference | 0 to +20 points |
| Generation time | 30–50 hours (the pilot's 160 s mean per reply gives 41.6) |
| GPU peak | at most 12 GiB, near the pilot's 11.78 |

**Known gaps.**
- nacre's 71 tasks come from 8 commits, so its interval rests on 8 clusters and will be wide.
- Django's 7 tasks count in the pooled number but cannot carry one of their own.
- nacre's held-out code was written in this project with an AI assistant. It postdates Qwen4's release, so the model has not seen it, but its style may be more regular than a typical repo's.
- The pilot's development tasks passed less often than predicted (8 and 14 of 36 against 12–24 and 12–26), so the pass@1 ranges above are anchored on the pilot, not on the earlier guesses.
