# Weights check summary

Built by `python -m nacre.weights_check_summary` from the files of this session and of `2026-12-03-eval-dev`. Do not edit.

## Conditions

```text
time_utc: 2026-12-05T08:25:46+00:00
commit: e2e1c977ced6557abe7bb234cb7cee949a5f1590
tracked_files_changed: 2
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3943 MiB
served_adapters: distilled
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
peft: 0.22.0
bitsandbytes: 0.50.2
```

## Pass rates

| Base weights | Engine | Pass rate | Lowest to highest seed | Replies without code | Cut off at max_tokens | Completion tokens, mean |
| --- | --- | --- | --- | --- | --- | --- |
| 4-bit | transformers | 25.6% | 23.3% to 30.0% | 1 | 1 | 256 |
| bf16 | transformers | 26.7% | 26.7% to 26.7% | 0 | 0 | 208 |
| bf16 | vLLM | 26.7% | 26.7% to 26.7% | 0 | 0 | 213 |

30 problems: 13 easy, 6 medium, 11 hard. Every row is the distilled adapter with one sample per problem and seed, 3 seeds; a problem's value is its mean over the seeds. The vLLM row is read from the served jobs of `2026-12-03-eval-dev`; nothing was sampled again for it.

## Differences

| Difference, points | What differs | Estimate | 95% interval | Reading | Problems where the first passes in more / as many / fewer seeds |
| --- | --- | --- | --- | --- | --- |
| 4-bit, transformers minus bf16, vLLM | design §7.5: as trained against as served | -1.1 | -7.8 to +5.6 | cannot tell | 1 / 27 / 2 |
| 4-bit, transformers minus bf16, transformers | the base weights alone | -1.1 | -7.8 to +5.6 | cannot tell | 1 / 27 / 2 |
| bf16, transformers minus bf16, vLLM | the engine alone | +0.0 | +0.0 to +0.0 | no difference | 0 / 30 / 0 |

Problems are resampled 10,000 times, paired across the rows. "No difference" needs the whole interval inside ±3 points (design §9.4). The first row is the sum of the other two. The samples of the two engines are drawn independently, so a problem can differ between rows by chance.

## Prompts

Prompts with the same number of tokens in transformers and in vLLM: 30 of 30.

## Agreement of the two evaluators

| | Candidates |
| --- | --- |
| Compared | 179 |
| Agree on the first run | 179 |
| Agree after running alone | 179 |
| Differ with a timeout on either side | 0 |
| Differ, and an evaluator contradicts its own first run | 0 |
| Differ otherwise (unexplained) | 0 |

| Ours | Official | Candidates |
| --- | --- | --- |
| pass | pass | 47 |
| runtime | runtime | 26 |
| timeout | timeout | 12 |
| wrong_answer | wrong_answer | 94 |
