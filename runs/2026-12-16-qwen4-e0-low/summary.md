# E0: Qwen4 reply lengths at effort low, LiveCodeBench dev (2026-12-16-qwen4-e0-low)

Built by scripts/qwen4_e0.py from replies.jsonl and results.csv. Placement: standard cap, experts of the first 22 layers on the host. One sample per problem; descriptive, no test.

- Problems: 52. Passed: 33 of 52.
- Stopped at the 32768-token limit: 8 of 52.
- Reply tokens: median 667, 90th percentile 32768, 95th 32768, largest 32768.
- Median seconds per reply: 11; generation in all: 1.66 hours.

| Output limit | Replies that would be cut | Share | Passed replies that would be cut |
| --- | --- | --- | --- |
| 8192 | 14 of 52 | 27% | 3 |
| 12288 | 12 of 52 | 23% | 2 |
| 16384 | 12 of 52 | 23% | 2 |
| 24576 | 12 of 52 | 23% | 2 |
| 32768 | 8 of 52 | 15% | 0 |

Rule fixed before the run: freeze the smallest limit whose share is at most 5%. Result: no limit up to 32768 meets it.

| Difficulty | Problems | Passed | Median tokens |
| --- | --- | --- | --- |
| easy | 15 | 14 | 151 |
| medium | 15 | 11 | 475 |
| hard | 22 | 8 | 24958 |
