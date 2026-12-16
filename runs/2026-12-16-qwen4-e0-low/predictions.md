# Predictions: E0 at reasoning effort low, Qwen4 reply lengths on the LiveCodeBench dev split

Written 2026-12-16 before the run. Not edited afterwards.

**Why.** E0 at effort `high` (`runs/2026-12-15-qwen4-e0`) met no output limit: 11 of 52 replies hit 32,768 tokens, 21% even at the largest limit. Its predictions said to compare `low` next as a separate workload.

**Run.** `scripts/qwen4_e0.py --effort low`. Everything else is the same as E0 at `high`:
- Same build, engine and standard placement (experts of the first 22 layers on the host).
- Same sampling and limits: up to 32,768 output tokens, a 36,864-token context.
- Same 52 dev problems, seeds and grading.

**Rule, fixed now.** The same 5% truncation rule picks the frozen limit for `low`. Then:
- If `low` meets the rule at some limit, phases 2 and 3 use effort `low` at that limit. `high` stays a recorded workload with a 32,768 limit, for long offline runs only.
- If `low` also meets no limit, phases 2 and 3 use `low` at 32,768, and every phase 2 result reports its truncation share beside it.

| Quantity | Prediction |
| --- | --- |
| Median reply tokens | 400–1,500 |
| 95th percentile reply tokens | 6,000–20,000 |
| Replies that hit 32,768 | 0–3 of 52 |
| Frozen limit | 8,192, 12,288 or 16,384 |
| pass@1 | 22–31 of 52, at most `high`'s 31 |
| Median seconds per reply | 8–25 |
| Wall time for generation | 0.3–1.2 hours |

One sample per problem on both efforts, so a pass@1 gap of a few problems between `low` and `high` is within noise.
