# E0: Qwen4 reply lengths at effort high, LiveCodeBench dev (2026-12-15-qwen4-e0)

Built by scripts/qwen4_e0.py from replies.jsonl and results.csv. Placement: standard cap, experts of the first 22 layers on the host. One sample per problem; descriptive, no test.

- Problems: 52. Passed: 31 of 52.
- Stopped at the 32768-token limit: 11 of 52.
- Reply tokens: median 1518, 90th percentile 32768, 95th 32768, largest 32768.
- Median seconds per reply: 23; generation in all: 2.45 hours.

| Output limit | Replies that would be cut | Share | Passed replies that would be cut |
| --- | --- | --- | --- |
| 8192 | 19 of 52 | 37% | 5 |
| 12288 | 16 of 52 | 31% | 4 |
| 16384 | 15 of 52 | 29% | 4 |
| 24576 | 13 of 52 | 25% | 2 |
| 32768 | 11 of 52 | 21% | 0 |

Rule fixed before the run: freeze the smallest limit whose share is at most 5%. Result: no limit up to 32768 meets it.

| Difficulty | Problems | Passed | Median tokens |
| --- | --- | --- | --- |
| easy | 15 | 13 | 179 |
| medium | 15 | 10 | 1144 |
| hard | 22 | 8 | 27483 |
