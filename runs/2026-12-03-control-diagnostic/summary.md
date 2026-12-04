# Control diagnostic summary

Built by `python scripts/diagnose_control.py summary` from this session, the dev evaluation session `2026-12-03-eval-dev`, the pilot session `2026-12-02-pilot` and the distillation session `2026-12-03-distill`. Do not edit.

This session is outside the design's plan. Its adapters are not used for A1.

## Conditions

```text
time_utc: 2026-12-04T07:39:42+00:00
commit: 6e30350bdbff81810d73a02a3afaf1c34d105a08
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3029 MiB
served_adapters: ctrl, ctrl-swapped, ctrl-repeat
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
```

## Training data

| File | Adapter | Examples | Placeholder-only replies |
| --- | --- | --- | --- |
| train_ctrl.jsonl | ctrl | 1592 | 1 |
| train_ctrl_swapped.jsonl | ctrl-swapped | 1592 | 0 |
| train_ctrl_repeat.jsonl | ctrl-repeat | 1592 | 1 |

- `2120`: sample 1 (placeholder only) replaced by sample 3, the next one the control's draw takes; that reply fails its tests.

## Training runs

| Adapter | Data | Seconds | Loss, first tenth | Loss, last tenth | Peak MiB | Adapter sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| ctrl | train_ctrl.jsonl | 723 | 0.130 | 0.087 | 7448 | c1af33afa901 |
| ctrl-swapped | train_ctrl_swapped.jsonl | 736 | 0.129 | 0.086 | 7448 | 5e7bc52b099a |
| ctrl-repeat | train_ctrl_repeat.jsonl | 736 | 0.130 | 0.087 | 7448 | 9d1b96a65ff0 |

## Dev, one sample, seeds 1 / 2 / 3

| Model | Sampled in | Placeholder-only replies | Total | Passing replies | Total | Cut off at max_tokens |
| --- | --- | --- | --- | --- | --- | --- |
| base | 2026-12-02-pilot, 2026-12-03-eval-dev | 0 / 0 / 0 | 0 of 156 | 9 / 8 / 7 | 24 of 156 | 1 / 0 / 1 |
| distilled | 2026-12-03-eval-dev | 0 / 0 / 0 | 0 of 156 | 11 / 11 / 11 | 33 of 156 | 0 / 0 / 0 |
| ctrl | 2026-12-03-eval-dev | 4 / 7 / 5 | 16 of 156 | 7 / 5 / 6 | 18 of 156 | 1 / 1 / 0 |
| ctrl, sampled again | this session | 3 / 7 / 4 | 14 of 156 | 8 / 5 / 5 | 18 of 156 | 1 / 0 / 0 |
| ctrl-swapped | this session | 0 / 0 / 0 | 0 of 156 | 10 / 9 / 8 | 27 of 156 | 1 / 0 / 0 |
| ctrl-repeat | this session | 4 / 6 / 4 | 14 of 156 | 6 / 6 / 5 | 17 of 156 | 1 / 1 / 0 |

## Reading

Fixed before the run: at most 2 placeholder-only replies is "gone", 8 or more is "remains".

- `ctrl, sampled again`: 14 of 156 replies are only the placeholder: **remains**.
- `ctrl-swapped`: 0 of 156 replies are only the placeholder: **gone**.
- `ctrl-repeat`: 14 of 156 replies are only the placeholder: **remains**.

## Problems where an adapter gave the placeholder

Each cell: placeholder-only replies / passing replies, out of 3 seeds.

| Problem | Difficulty | base | distilled | ctrl | ctrl, sampled again | ctrl-swapped | ctrl-repeat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| abc379_a | easy | 0 / 3 | 0 / 3 | 3 / 0 | 3 / 0 | 0 / 3 | 3 / 0 |
| abc379_b | easy | 0 / 3 | 0 / 3 | 3 / 0 | 1 / 1 | 0 / 2 | 3 / 0 |
| abc379_e | hard | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 | 0 / 0 | 1 / 0 |
| abc380_a | easy | 0 / 3 | 0 / 3 | 1 / 2 | 1 / 2 | 0 / 3 | 0 / 3 |
| abc382_a | easy | 0 / 0 | 0 / 3 | 3 / 0 | 3 / 0 | 0 / 1 | 3 / 0 |
| abc382_b | easy | 0 / 2 | 0 / 3 | 2 / 1 | 2 / 1 | 0 / 3 | 2 / 1 |
| abc383_a | easy | 0 / 0 | 0 / 0 | 3 / 0 | 3 / 0 | 0 / 0 | 2 / 0 |

## Passing replies on those 7 problems and on the others

| Model | On those problems | On the other problems |
| --- | --- | --- |
| base | 11 | 13 |
| distilled | 15 | 18 |
| ctrl | 3 | 15 |
| ctrl, sampled again | 4 | 14 |
| ctrl-swapped | 12 | 15 |
| ctrl-repeat | 4 | 13 |

## The same adapter and seeds in two sessions

Of the 156 replies of `ctrl` in the dev evaluation, 105 came back with the same text here.

## Agreement of the two evaluators

| | Candidates |
| --- | --- |
| Compared | 464 |
| Agree on the first run | 464 |
| Agree after running alone | 464 |
| Differ with a timeout on either side | 0 |
| Differ, and an evaluator contradicts its own first run | 0 |
| Differ otherwise (these block the freeze) | 0 |

| Ours | Official | Candidates |
| --- | --- | --- |
| pass | pass | 62 |
| runtime | runtime | 83 |
| syntax | runtime | 28 |
| timeout | timeout | 28 |
| wrong_answer | wrong_answer | 263 |
