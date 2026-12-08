# Self-distillation check summary

Built by `scripts/ssd_summary.py` from the CSV files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-07T16:33:27+00:00
commit: 07dbe309f0fe8231460f6caaceea8f43036818e1
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3230 MiB
served_adapters: none
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
```

## Cells

| Cell | Server | Model | Prompt | Temperature | top-k | top-p | Problems | Samples per problem | Cut off at max_tokens | Closed at the block limit | Replies without code | Code blocks per reply | Completion tokens, mean | Generation, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-cold | coder-3b | base | paper | 0.2 | none | 0.95 | 454 | 3 | 2.8% | 0.0% | 2.8% | 1.0 | 319 | 176.1 |
| base-warm | coder-3b | base | paper | 0.7 | 20 | 0.8 | 454 | 3 | 1.5% | 0.0% | 1.5% | 1.0 | 270 | 162.3 |
| base-hot | coder-3b | base | paper | 1.1 | 20 | 0.8 | 454 | 3 | 0.5% | 0.0% | 0.5% | 1.0 | 239 | 136.7 |
| recipe-18286-hot | coder-3b | recipe-18286 | paper | 1.1 | 20 | 0.8 | 454 | 3 | 0.4% | 0.0% | 0.4% | 1.0 | 232 | 137.2 |
| recipe-18286-cold | coder-3b | recipe-18286 | paper | 0.2 | none | 0.95 | 454 | 3 | 1.6% | 0.0% | 1.6% | 1.0 | 263 | 157.7 |
| recipe-9143-hot | coder-3b | recipe-9143 | paper | 1.1 | 20 | 0.8 | 454 | 3 | 0.5% | 0.0% | 0.5% | 1.0 | 230 | 153.0 |
| recipe-9143-cold | coder-3b | recipe-9143 | paper | 0.2 | none | 0.95 | 454 | 3 | 1.8% | 0.0% | 1.8% | 1.0 | 266 | 179.5 |
| recipe-3184-hot | coder-3b | recipe-3184 | paper | 1.1 | 20 | 0.8 | 454 | 3 | 0.4% | 0.0% | 0.4% | 1.0 | 229 | 149.9 |
| recipe-3184-cold | coder-3b | recipe-3184 | paper | 0.2 | none | 0.95 | 454 | 3 | 1.2% | 0.0% | 1.2% | 1.0 | 254 | 169.5 |
| main-adapter-hot | coder-3b | main-adapter | paper | 1.1 | 20 | 0.8 | 454 | 3 | 0.3% | 0.0% | 0.3% | 1.0 | 217 | 132.3 |
| main-adapter-cold | coder-3b | main-adapter | paper | 0.2 | none | 0.95 | 454 | 3 | 1.2% | 0.0% | 1.2% | 1.0 | 247 | 162.4 |
| base-cold-main-prompt | coder-3b | base | main | 0.2 | none | 0.95 | 454 | 3 | 2.5% | 0.0% | 2.5% | 1.0 | 301 | 173.8 |
| recipe-18286-cold-main-prompt | coder-3b | recipe-18286 | main | 0.2 | none | 0.95 | 454 | 3 | 0.9% | 0.0% | 0.9% | 1.0 | 230 | 161.7 |

## Pass rates, %

| Cell | v6 pass@1 | paper | v6 pass@5 | paper | v5 pass@1 | paper | v5 pass@5 | paper | All problems pass@1 | First block: v6 pass@1 | First block: v5 pass@1 | First block: all pass@1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base-cold | 18.1 |  |  |  | 14.7 |  |  |  | 14.8 | 18.1 | 14.7 | 14.8 |
| base-warm | 17.6 |  |  |  | 12.5 |  |  |  | 12.6 | 17.6 | 12.5 | 12.6 |
| base-hot | 14.0 |  |  |  | 11.2 |  |  |  | 11.5 | 14.0 | 11.2 | 11.5 |
| recipe-18286-hot | 14.8 |  |  |  | 11.6 |  |  |  | 11.7 | 14.8 | 11.6 | 11.7 |
| recipe-18286-cold | 14.0 |  |  |  | 13.3 |  |  |  | 12.9 | 14.0 | 13.3 | 12.9 |
| recipe-9143-hot | 13.2 |  |  |  | 11.2 |  |  |  | 11.2 | 13.2 | 11.2 | 11.2 |
| recipe-9143-cold | 14.5 |  |  |  | 13.5 |  |  |  | 13.4 | 14.5 | 13.5 | 13.4 |
| recipe-3184-hot | 13.5 |  |  |  | 13.0 |  |  |  | 12.7 | 13.5 | 13.0 | 12.7 |
| recipe-3184-cold | 14.2 |  |  |  | 13.6 |  |  |  | 13.1 | 14.2 | 13.6 | 13.1 |
| main-adapter-hot | 15.8 |  |  |  | 13.7 |  |  |  | 13.4 | 15.8 | 13.7 | 13.4 |
| main-adapter-cold | 15.0 |  |  |  | 14.2 |  |  |  | 13.7 | 15.0 | 14.2 | 13.7 |
| base-cold-main-prompt | 16.3 |  |  |  | 14.2 |  |  |  | 14.1 | 16.3 | 14.2 | 14.1 |
| recipe-18286-cold-main-prompt | 14.5 |  |  |  | 13.5 |  |  |  | 13.1 | 14.5 | 13.5 | 13.1 |

v6 is the 131 problems of February to May 2025 and v5 the 374 of August 2024 to February 2025, as in the paper; the two share February 2025. pass@1 is the mean over problems of the share of a problem's samples that pass every test, public and hidden, in the official evaluator. pass@5 is the chance that one of 5 of a problem's samples passes. The paper columns are its Table 2, where a cell stands for one of its rows. The code graded is the last closed fenced block of a reply, the paper's rule; the "first block" columns grade the first one instead, which differs when a reply repeats itself.

## Pass@1 by difficulty, %

| Cell | Split | Easy | Medium | Hard | Easy, n | Medium, n | Hard, n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-cold | v6 | 55.9 | 12.0 | 2.7 | 31 | 39 | 61 |
| base-cold | v5 | 47.8 | 6.0 | 2.4 | 92 | 116 | 166 |
| base-warm | v6 | 57.0 | 10.3 | 2.2 | 31 | 39 | 61 |
| base-warm | v5 | 43.1 | 4.6 | 1.0 | 92 | 116 | 166 |
| base-hot | v6 | 48.4 | 6.0 | 1.6 | 31 | 39 | 61 |
| base-hot | v5 | 39.1 | 4.0 | 0.8 | 92 | 116 | 166 |
| recipe-18286-hot | v6 | 48.4 | 7.7 | 2.2 | 31 | 39 | 61 |
| recipe-18286-hot | v5 | 39.5 | 4.9 | 0.8 | 92 | 116 | 166 |
| recipe-18286-cold | v6 | 48.4 | 7.7 | 0.5 | 31 | 39 | 61 |
| recipe-18286-cold | v5 | 43.1 | 5.7 | 2.0 | 92 | 116 | 166 |
| recipe-9143-hot | v6 | 45.2 | 5.1 | 2.2 | 31 | 39 | 61 |
| recipe-9143-hot | v5 | 38.4 | 4.3 | 1.0 | 92 | 116 | 166 |
| recipe-9143-cold | v6 | 48.4 | 8.5 | 1.1 | 31 | 39 | 61 |
| recipe-9143-cold | v5 | 46.0 | 4.9 | 1.6 | 92 | 116 | 166 |
| recipe-3184-hot | v6 | 47.3 | 5.1 | 1.6 | 31 | 39 | 61 |
| recipe-3184-hot | v5 | 42.8 | 4.9 | 2.2 | 92 | 116 | 166 |
| recipe-3184-cold | v6 | 50.5 | 6.0 | 1.1 | 31 | 39 | 61 |
| recipe-3184-cold | v5 | 44.6 | 6.0 | 1.8 | 92 | 116 | 166 |
| main-adapter-hot | v6 | 54.8 | 8.5 | 0.5 | 31 | 39 | 61 |
| main-adapter-hot | v5 | 44.6 | 6.0 | 2.0 | 92 | 116 | 166 |
| main-adapter-cold | v6 | 54.8 | 6.0 | 0.5 | 31 | 39 | 61 |
| main-adapter-cold | v5 | 45.3 | 6.0 | 2.6 | 92 | 116 | 166 |
| base-cold-main-prompt | v6 | 50.5 | 10.3 | 2.7 | 31 | 39 | 61 |
| base-cold-main-prompt | v5 | 46.4 | 6.0 | 2.0 | 92 | 116 | 166 |
| recipe-18286-cold-main-prompt | v6 | 46.2 | 11.1 | 0.5 | 31 | 39 | 61 |
| recipe-18286-cold-main-prompt | v5 | 44.2 | 6.0 | 1.6 | 92 | 116 | 166 |

## Differences, pass@1 points

| Comparison | Cells | Split | Problems | Estimate | 95% interval | Reading | Paper | First block: estimate | First block: 95% interval | First block: reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recipe after two epochs at 1.1, against the base at 0.2 | recipe-18286-hot minus base-cold | v6 | 131 | -3.3 | -5.9 to -1.0 | the first is lower |  | -3.3 | -5.9 to -1.0 | the first is lower |
| recipe after two epochs at 1.1, against the base at 0.2 | recipe-18286-hot minus base-cold | v5 | 374 | -3.1 | -5.0 to -1.3 | the first is lower |  | -3.1 | -5.0 to -1.3 | the first is lower |
| recipe after two epochs at 1.1, against the base at 0.2 | recipe-18286-hot minus base-cold | all | 454 | -3.1 | -4.7 to -1.5 | the first is lower |  | -3.1 | -4.7 to -1.5 | the first is lower |
| recipe after two epochs at 1.1, against the base at 0.7 | recipe-18286-hot minus base-warm | v6 | 131 | -2.8 | -5.1 to -0.8 | the first is lower |  | -2.8 | -5.1 to -0.8 | the first is lower |
| recipe after two epochs at 1.1, against the base at 0.7 | recipe-18286-hot minus base-warm | v5 | 374 | -0.9 | -2.2 to +0.4 | no difference |  | -0.9 | -2.2 to +0.4 | no difference |
| recipe after two epochs at 1.1, against the base at 0.7 | recipe-18286-hot minus base-warm | all | 454 | -1.0 | -2.1 to +0.2 | no difference |  | -1.0 | -2.1 to +0.2 | no difference |
| recipe after two epochs at 1.1, against the base at 1.1 | recipe-18286-hot minus base-hot | v6 | 131 | +0.8 | -1.8 to +3.3 | cannot tell |  | +0.8 | -1.8 to +3.3 | cannot tell |
| recipe after two epochs at 1.1, against the base at 1.1 | recipe-18286-hot minus base-hot | v5 | 374 | +0.4 | -0.9 to +1.6 | no difference |  | +0.4 | -0.9 to +1.6 | no difference |
| recipe after two epochs at 1.1, against the base at 1.1 | recipe-18286-hot minus base-hot | all | 454 | +0.2 | -1.0 to +1.4 | no difference |  | +0.2 | -1.0 to +1.4 | no difference |
| recipe after two epochs at 0.2, against the base at 0.2 | recipe-18286-cold minus base-cold | v6 | 131 | -4.1 | -7.6 to -1.0 | the first is lower |  | -4.1 | -7.6 to -1.0 | the first is lower |
| recipe after two epochs at 0.2, against the base at 0.2 | recipe-18286-cold minus base-cold | v5 | 374 | -1.4 | -2.7 to -0.2 | the first is lower |  | -1.4 | -2.7 to -0.2 | the first is lower |
| recipe after two epochs at 0.2, against the base at 0.2 | recipe-18286-cold minus base-cold | all | 454 | -1.8 | -3.2 to -0.6 | the first is lower |  | -1.8 | -3.2 to -0.6 | the first is lower |
| recipe after one epoch at 1.1, against the base at 1.1 | recipe-9143-hot minus base-hot | v6 | 131 | -0.8 | -3.3 to +1.8 | cannot tell |  | -0.8 | -3.3 to +1.8 | cannot tell |
| recipe after one epoch at 1.1, against the base at 1.1 | recipe-9143-hot minus base-hot | v5 | 374 | -0.0 | -1.2 to +1.2 | no difference |  | -0.0 | -1.2 to +1.2 | no difference |
| recipe after one epoch at 1.1, against the base at 1.1 | recipe-9143-hot minus base-hot | all | 454 | -0.2 | -1.4 to +1.0 | no difference |  | -0.2 | -1.4 to +1.0 | no difference |
| recipe after one epoch at 0.2, against the base at 0.2 | recipe-9143-cold minus base-cold | v6 | 131 | -3.6 | -6.4 to -1.0 | the first is lower |  | -3.6 | -6.4 to -1.0 | the first is lower |
| recipe after one epoch at 0.2, against the base at 0.2 | recipe-9143-cold minus base-cold | v5 | 374 | -1.2 | -2.6 to +0.2 | no difference |  | -1.2 | -2.6 to +0.2 | no difference |
| recipe after one epoch at 0.2, against the base at 0.2 | recipe-9143-cold minus base-cold | all | 454 | -1.4 | -2.8 to -0.1 | the first is lower |  | -1.4 | -2.8 to -0.1 | the first is lower |
| recipe after 3,184 sequences at 1.1, against the base at 1.1 | recipe-3184-hot minus base-hot | v6 | 131 | -0.5 | -2.8 to +1.5 | no difference |  | -0.5 | -2.8 to +1.5 | no difference |
| recipe after 3,184 sequences at 1.1, against the base at 1.1 | recipe-3184-hot minus base-hot | v5 | 374 | +1.8 | +0.5 to +3.1 | the first is higher |  | +1.8 | +0.5 to +3.1 | the first is higher |
| recipe after 3,184 sequences at 1.1, against the base at 1.1 | recipe-3184-hot minus base-hot | all | 454 | +1.2 | +0.1 to +2.4 | the first is higher |  | +1.2 | +0.1 to +2.4 | the first is higher |
| recipe after 3,184 sequences at 0.2, against the base at 0.2 | recipe-3184-cold minus base-cold | v6 | 131 | -3.8 | -7.1 to -0.8 | the first is lower |  | -3.8 | -7.1 to -0.8 | the first is lower |
| recipe after 3,184 sequences at 0.2, against the base at 0.2 | recipe-3184-cold minus base-cold | v5 | 374 | -1.1 | -2.5 to +0.3 | no difference |  | -1.1 | -2.5 to +0.3 | no difference |
| recipe after 3,184 sequences at 0.2, against the base at 0.2 | recipe-3184-cold minus base-cold | all | 454 | -1.7 | -3.2 to -0.4 | the first is lower |  | -1.7 | -3.2 to -0.4 | the first is lower |
| main study's adapter at 1.1, against the base at 1.1 | main-adapter-hot minus base-hot | v6 | 131 | +1.8 | -1.3 to +4.8 | cannot tell |  | +1.8 | -1.3 to +4.8 | cannot tell |
| main study's adapter at 1.1, against the base at 1.1 | main-adapter-hot minus base-hot | v5 | 374 | +2.5 | +1.0 to +4.0 | the first is higher |  | +2.5 | +1.0 to +4.0 | the first is higher |
| main study's adapter at 1.1, against the base at 1.1 | main-adapter-hot minus base-hot | all | 454 | +1.9 | +0.5 to +3.4 | the first is higher |  | +1.9 | +0.5 to +3.4 | the first is higher |
| main study's adapter at 0.2, against the base at 0.2 | main-adapter-cold minus base-cold | v6 | 131 | -3.1 | -6.4 to -0.0 | the first is lower |  | -3.1 | -6.4 to -0.0 | the first is lower |
| main study's adapter at 0.2, against the base at 0.2 | main-adapter-cold minus base-cold | v5 | 374 | -0.5 | -2.1 to +1.1 | no difference |  | -0.5 | -2.1 to +1.1 | no difference |
| main study's adapter at 0.2, against the base at 0.2 | main-adapter-cold minus base-cold | all | 454 | -1.1 | -2.6 to +0.4 | no difference |  | -1.1 | -2.6 to +0.4 | no difference |
| decoding alone, base model, 0.7 against 0.2 | base-warm minus base-cold | v6 | 131 | -0.5 | -2.5 to +1.3 | no difference |  | -0.5 | -2.5 to +1.3 | no difference |
| decoding alone, base model, 0.7 against 0.2 | base-warm minus base-cold | v5 | 374 | -2.2 | -3.8 to -0.8 | the first is lower |  | -2.2 | -3.8 to -0.8 | the first is lower |
| decoding alone, base model, 0.7 against 0.2 | base-warm minus base-cold | all | 454 | -2.1 | -3.5 to -0.9 | the first is lower |  | -2.1 | -3.5 to -0.9 | the first is lower |
| decoding alone, base model, 1.1 against 0.2 | base-hot minus base-cold | v6 | 131 | -4.1 | -7.6 to -1.0 | the first is lower |  | -4.1 | -7.6 to -1.0 | the first is lower |
| decoding alone, base model, 1.1 against 0.2 | base-hot minus base-cold | v5 | 374 | -3.5 | -5.4 to -1.7 | the first is lower |  | -3.5 | -5.4 to -1.7 | the first is lower |
| decoding alone, base model, 1.1 against 0.2 | base-hot minus base-cold | all | 454 | -3.3 | -5.1 to -1.6 | the first is lower |  | -3.3 | -5.1 to -1.6 | the first is lower |
| decoding alone, recipe after two epochs, 1.1 against 0.2 | recipe-18286-hot minus recipe-18286-cold | v6 | 131 | +0.8 | -2.3 to +3.8 | cannot tell |  | +0.8 | -2.3 to +3.8 | cannot tell |
| decoding alone, recipe after two epochs, 1.1 against 0.2 | recipe-18286-hot minus recipe-18286-cold | v5 | 374 | -1.7 | -3.5 to +0.0 | cannot tell |  | -1.7 | -3.5 to +0.0 | cannot tell |
| decoding alone, recipe after two epochs, 1.1 against 0.2 | recipe-18286-hot minus recipe-18286-cold | all | 454 | -1.2 | -2.9 to +0.4 | no difference |  | -1.2 | -2.9 to +0.4 | no difference |
| prompt alone, base model at 0.2, the paper's against the main study's | base-cold minus base-cold-main-prompt | v6 | 131 | +1.8 | -0.3 to +3.8 | cannot tell |  | +1.8 | -0.3 to +3.8 | cannot tell |
| prompt alone, base model at 0.2, the paper's against the main study's | base-cold minus base-cold-main-prompt | v5 | 374 | +0.5 | -0.7 to +1.8 | no difference |  | +0.5 | -0.7 to +1.8 | no difference |
| prompt alone, base model at 0.2, the paper's against the main study's | base-cold minus base-cold-main-prompt | all | 454 | +0.7 | -0.4 to +1.8 | no difference |  | +0.7 | -0.4 to +1.8 | no difference |
| recipe after two epochs against the base, main study's prompt, 0.2 | recipe-18286-cold-main-prompt minus base-cold-main-prompt | v6 | 131 | -1.8 | -4.6 to +0.8 | cannot tell |  | -1.8 | -4.6 to +0.8 | cannot tell |
| recipe after two epochs against the base, main study's prompt, 0.2 | recipe-18286-cold-main-prompt minus base-cold-main-prompt | v5 | 374 | -0.7 | -2.2 to +0.7 | no difference |  | -0.7 | -2.2 to +0.7 | no difference |
| recipe after two epochs against the base, main study's prompt, 0.2 | recipe-18286-cold-main-prompt minus base-cold-main-prompt | all | 454 | -1.0 | -2.3 to +0.4 | no difference |  | -1.0 | -2.3 to +0.4 | no difference |

Problems are resampled 10,000 times, paired across the two cells. "No difference" needs the whole interval inside ±3 points. The paper gives no intervals. 90 intervals are looked at: 45 rows under each of the two grading rules.

## Replies with and without code

| Cell | Replies | With code | Easy, with code | Medium, with code | Hard, with code | Pass rate of replies with code |
| --- | --- | --- | --- | --- | --- | --- |
| base-cold | 1362 | 97.2% | 99.7% | 99.1% | 94.6% | 15.2% |
| base-warm | 1362 | 98.5% | 99.7% | 99.3% | 97.2% | 12.8% |
| base-hot | 1362 | 99.5% | 100.0% | 100.0% | 98.9% | 11.5% |
| recipe-18286-hot | 1362 | 99.6% | 100.0% | 100.0% | 99.2% | 11.7% |
| recipe-18286-cold | 1362 | 98.4% | 100.0% | 99.5% | 96.7% | 13.1% |
| recipe-9143-hot | 1362 | 99.5% | 100.0% | 99.5% | 99.2% | 11.3% |
| recipe-9143-cold | 1362 | 98.2% | 99.7% | 98.6% | 97.2% | 13.6% |
| recipe-3184-hot | 1362 | 99.6% | 100.0% | 99.8% | 99.2% | 12.8% |
| recipe-3184-cold | 1362 | 98.8% | 100.0% | 99.8% | 97.4% | 13.2% |
| main-adapter-hot | 1362 | 99.7% | 99.7% | 99.8% | 99.7% | 13.4% |
| main-adapter-cold | 1362 | 98.8% | 100.0% | 99.5% | 97.7% | 13.8% |
| base-cold-main-prompt | 1362 | 97.5% | 100.0% | 98.3% | 95.6% | 14.5% |
| recipe-18286-cold-main-prompt | 1362 | 99.1% | 100.0% | 99.8% | 98.2% | 13.3% |

| Comparison | First, second | Pairs | Both hold code | First passes | Second passes | Only the second holds code | Second passes there | Only the first holds code | First passes there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recipe after two epochs at 1.1, against the base at 0.2 | recipe-18286-hot, base-cold | 1362 | 1319 | 12.1% | 15.2% | 5 | 0.0% | 38 | 0.0% |
| recipe after two epochs at 1.1, against the base at 0.7 | recipe-18286-hot, base-warm | 1362 | 1336 | 11.9% | 12.9% | 5 | 0.0% | 21 | 0.0% |
| recipe after two epochs at 1.1, against the base at 1.1 | recipe-18286-hot, base-hot | 1362 | 1351 | 11.8% | 11.5% | 4 | 0.0% | 6 | 0.0% |
| recipe after two epochs at 0.2, against the base at 0.2 | recipe-18286-cold, base-cold | 1362 | 1303 | 13.4% | 15.4% | 21 | 0.0% | 37 | 2.7% |
| recipe after one epoch at 1.1, against the base at 1.1 | recipe-9143-hot, base-hot | 1362 | 1349 | 11.3% | 11.6% | 6 | 0.0% | 6 | 0.0% |
| recipe after one epoch at 0.2, against the base at 0.2 | recipe-9143-cold, base-cold | 1362 | 1302 | 14.0% | 15.4% | 22 | 0.0% | 36 | 0.0% |
| recipe after 3,184 sequences at 1.1, against the base at 1.1 | recipe-3184-hot, base-hot | 1362 | 1351 | 12.8% | 11.5% | 4 | 0.0% | 5 | 0.0% |
| recipe after 3,184 sequences at 0.2, against the base at 0.2 | recipe-3184-cold, base-cold | 1362 | 1309 | 13.6% | 15.4% | 15 | 0.0% | 36 | 0.0% |
| main study's adapter at 1.1, against the base at 1.1 | main-adapter-hot, base-hot | 1362 | 1351 | 13.5% | 11.5% | 4 | 0.0% | 7 | 0.0% |
| main study's adapter at 0.2, against the base at 0.2 | main-adapter-cold, base-cold | 1362 | 1311 | 14.2% | 15.3% | 13 | 0.0% | 35 | 0.0% |
| decoding alone, base model, 0.7 against 0.2 | base-warm, base-cold | 1362 | 1308 | 13.1% | 15.4% | 16 | 0.0% | 33 | 0.0% |
| decoding alone, base model, 1.1 against 0.2 | base-hot, base-cold | 1362 | 1317 | 11.8% | 15.3% | 7 | 0.0% | 38 | 0.0% |
| decoding alone, recipe after two epochs, 1.1 against 0.2 | recipe-18286-hot, recipe-18286-cold | 1362 | 1336 | 11.9% | 13.2% | 4 | 0.0% | 21 | 0.0% |
| prompt alone, base model at 0.2, the paper's against the main study's | base-cold, base-cold-main-prompt | 1362 | 1302 | 15.4% | 14.7% | 26 | 0.0% | 22 | 4.5% |
| recipe after two epochs against the base, main study's prompt, 0.2 | recipe-18286-cold-main-prompt, base-cold-main-prompt | 1362 | 1317 | 13.6% | 14.6% | 11 | 0.0% | 33 | 0.0% |

A reply holds code when it has a closed fenced block inside the token limit. A pair is the same sample of the same problem in the two cells. These rows are not comparisons of the plan: the replies that reach their code are mostly the easier problems, so the rates show what the token limit cost a cell, not which model is better.

## Outcomes of the replies

| Cell | Replies | Passed | No code | Wrong answer | Runtime error | Time limit | Runner error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-cold | 1362 | 14.8% | 2.8% | 62.0% | 15.5% | 4.8% | 0.1% |
| base-warm | 1362 | 12.6% | 1.5% | 65.9% | 15.5% | 4.4% | 0.0% |
| base-hot | 1362 | 11.5% | 0.5% | 64.9% | 19.1% | 4.0% | 0.0% |
| recipe-18286-hot | 1362 | 11.7% | 0.4% | 63.1% | 20.5% | 4.3% | 0.1% |
| recipe-18286-cold | 1362 | 12.9% | 1.6% | 62.5% | 17.9% | 5.1% | 0.0% |
| recipe-9143-hot | 1362 | 11.2% | 0.5% | 62.4% | 21.7% | 4.2% | 0.0% |
| recipe-9143-cold | 1362 | 13.4% | 1.8% | 63.7% | 16.3% | 4.9% | 0.0% |
| recipe-3184-hot | 1362 | 12.7% | 0.4% | 63.2% | 18.9% | 4.7% | 0.0% |
| recipe-3184-cold | 1362 | 13.1% | 1.2% | 63.6% | 17.5% | 4.6% | 0.0% |
| main-adapter-hot | 1362 | 13.4% | 0.3% | 63.4% | 16.7% | 6.2% | 0.0% |
| main-adapter-cold | 1362 | 13.7% | 1.2% | 63.7% | 15.5% | 6.0% | 0.0% |
| base-cold-main-prompt | 1362 | 14.1% | 2.5% | 62.1% | 15.9% | 5.4% | 0.0% |
| recipe-18286-cold-main-prompt | 1362 | 13.1% | 0.9% | 63.6% | 17.8% | 4.6% | 0.0% |

The official evaluator stops at the first failing test and names its kind; these are shares of all replies of a cell. Not a comparison of the plan.
