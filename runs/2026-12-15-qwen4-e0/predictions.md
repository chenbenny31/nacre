# Predictions: E0, Qwen4 reply lengths at effort high on the LiveCodeBench dev split

Written 2026-12-15 before the run. Not edited afterwards.

**Run.** `scripts/qwen4_e0.py`:
- Build and engine: Qwen4 Q4_K_M on llama.cpp b13269, on the placement the profile run chose under the standard cap (12 GiB GPU, 32 GiB host).
- Workload: reasoning effort `high`, Qwen4's sampling defaults (temperature 1.0, top_p 0.95, top_k 20), up to 32,768 output tokens, a 36,864-token context.
- Problems: the 50 problems of the dev split (`data/splits/lcb_dev.json`), one sample each, seed = position.
- Grading: after the server stops, with the repo's sandbox and the frozen settings (6 s per test, 12 workers), on public and private tests together.

**Rule, fixed now.** The frozen output limit is the smallest of 8,192, 12,288, 16,384, 24,576 and 32,768 tokens at which at most 5% of dev replies would be cut. A reply counts as cut at a limit if it used that many tokens or more, or if it hit the 32,768-token cap. This limit becomes the workload for phases 2 and 3.

| Quantity | Prediction |
| --- | --- |
| Median reply tokens | 3,000–8,000 |
| 95th percentile reply tokens | 15,000–30,000 |
| Replies that hit 32,768 | 0–5 of 50 |
| Frozen limit | 24,576 or 32,768 |
| pass@1 | 27–38 of 50 (54–76%) |
| Median seconds per reply | 50–150 |
| Wall time for generation | 1.5–4 hours |

What would change the plan:
- If no limit up to 32,768 meets the 5% rule, `high` costs more tokens than the workbench can serve interactively. Then compare `low` before phase 2, as a new workload with its own plan, not a silent downgrade.
- One sample per problem gives a wide interval, so the pass@1 here is a first reading, not the reference for phase 3's −2-point bound.
