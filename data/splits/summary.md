# Splits

Built by `make splits` from the revisions in `configs/pilot.yaml`. Do not edit.

## LiveCodeBench

Source: `livecodebench/code_generation_lite` at `0fe84c3912ea`, files test.jsonl, test2.jsonl, test3.jsonl, test4.jsonl, test5.jsonl, test6.jsonl.

|  | Problems |
| --- | --- |
| Rows read | 1055 |
| Dated 2024-11-07 or later | 278 |
| Dev | 52 |
| Test | 226 |
| Latency subset of test | 100 |

| Split | Contests | First contest | Last contest |
| --- | --- | --- | --- |
| dev | 13 | 2024-11-09 | 2024-12-07 |
| test | 52 | 2024-12-07 | 2025-04-06 |

| Split | easy | medium | hard | functional | stdin |
| --- | --- | --- | --- | --- | --- |
| dev | 15 | 15 | 22 | 17 | 35 |
| test | 56 | 71 | 99 | 91 | 135 |
| latency | 25 | 31 | 44 | 39 | 61 |

Problems named in lcb_runner's ERRATA.md, which stay in the lists: `arc189_a` (test).

## APPS

Source: `codeparrot/apps` at `21e74ddf8de1`, train.jsonl.

|  | Problems |
| --- | --- |
| Rows read | 5000 |
| With no test | 550 |
| With 3 or more tests | 2297 |
| With 5 or more tests | 1790 |
| Threshold used | 5 |
| Eligible | 1790 |
| Eligible with 10 or more tests (covered by the filter audit) | 751 |
| Eligible, functional | 1531 |
| Eligible, stdin | 259 |
| Eligible, functional, without starter code | 0 |

| Difficulty of eligible problems | Problems |
| --- | --- |
| introductory | 1488 |
| competition | 254 |
| interview | 48 |
