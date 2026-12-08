# Next-token distributions summary

Built by `scripts/ssd_tails.py summary` from the CSV files of this session. Do not edit.

## Conditions

```text
time_utc: 2026-12-07T17:16:40+00:00
commit: 07dbe309f0fe8231460f6caaceea8f43036818e1
tracked_files_changed: 0
python: 3.12.16
kernel: 7.3.6-300.fc45.x86_64
gpu: NVIDIA GeForce RTX 5070 Ti, 620.73.04, 16303 MiB, 3225 MiB
served_adapters: none
vllm: 0.34.0
torch: 2.14.0
transformers: 5.22.2
```

## Base against distilled, on the base model's own replies

| Pair | Positions | Problems | Share of positions | Measure | Base | Distilled | Distilled minus base, mean over problems | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| paper-4b | sure, base top-1 at least 0.9 | 441 | 77.3% | tail_mass | 9.105e-06 | 9.168e-06 | +1.491e-06 | -5.649e-07 to +4.514e-06 |
| paper-4b | sure, base top-1 at least 0.9 | 441 | 77.3% | entropy | 0.03535 | 0.03709 | +0.004159 | +0.00326 to +0.005069 |
| paper-4b | sure, base top-1 at least 0.9 | 441 | 77.3% | head_entropy | 0.03524 | 0.03699 | +0.004155 | +0.00326 to +0.005064 |
| paper-4b | sure, base top-1 at least 0.9 | 441 | 77.3% | nucleus_tokens | 1 | 1.022 | +0.02284 | +0.01757 to +0.0327 |
| paper-4b | between | 439 | 18.2% | tail_mass | 0.0004356 | 9.724e-05 | -0.0002262 | -0.0002463 to -0.0002049 |
| paper-4b | between | 439 | 18.2% | entropy | 0.7674 | 0.6639 | -0.1297 | -0.1357 to -0.1239 |
| paper-4b | between | 439 | 18.2% | head_entropy | 0.7633 | 0.663 | -0.1276 | -0.1336 to -0.1217 |
| paper-4b | between | 439 | 18.2% | nucleus_tokens | 1.776 | 1.712 | -0.1172 | -0.1295 to -0.1051 |
| paper-4b | open, base top-1 under 0.5 | 428 | 4.5% | tail_mass | 0.002627 | 0.0005793 | -0.001423 | -0.001535 to -0.001311 |
| paper-4b | open, base top-1 under 0.5 | 428 | 4.5% | entropy | 1.43 | 1.189 | -0.2885 | -0.2997 to -0.2778 |
| paper-4b | open, base top-1 under 0.5 | 428 | 4.5% | head_entropy | 1.411 | 1.185 | -0.278 | -0.2895 to -0.2671 |
| paper-4b | open, base top-1 under 0.5 | 428 | 4.5% | nucleus_tokens | 3.205 | 2.715 | -0.5787 | -0.6048 to -0.5538 |
| paper-4b | all positions | 441 | 100.0% | tail_mass | 0.0002046 | 5.088e-05 | -0.000115 | -0.0001274 to -0.000103 |
| paper-4b | all positions | 441 | 100.0% | entropy | 0.2314 | 0.2031 | -0.02371 | -0.02522 to -0.02222 |
| paper-4b | all positions | 441 | 100.0% | head_entropy | 0.2297 | 0.2026 | -0.02276 | -0.02422 to -0.02132 |
| paper-4b | all positions | 441 | 100.0% | nucleus_tokens | 1.241 | 1.224 | -0.01437 | -0.01902 to -0.00668 |
| main-adapter-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | tail_mass | 0.0001002 | 2.091e-06 | -0.0001105 | -0.0001171 to -0.0001039 |
| main-adapter-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | entropy | 0.03834 | 0.007282 | -0.03718 | -0.03821 to -0.03616 |
| main-adapter-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | head_entropy | 0.03706 | 0.00725 | -0.03578 | -0.03675 to -0.0348 |
| main-adapter-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | nucleus_tokens | 1 | 1 | +0 | +0 to +0 |
| main-adapter-3b | between | 454 | 15.4% | tail_mass | 0.003612 | 0.0002323 | -0.003041 | -0.003202 to -0.002885 |
| main-adapter-3b | between | 454 | 15.4% | entropy | 0.8206 | 0.463 | -0.3487 | -0.3544 to -0.3431 |
| main-adapter-3b | between | 454 | 15.4% | head_entropy | 0.7871 | 0.4604 | -0.3206 | -0.3254 to -0.3158 |
| main-adapter-3b | between | 454 | 15.4% | nucleus_tokens | 1.826 | 1.355 | -0.4593 | -0.4712 to -0.4473 |
| main-adapter-3b | open, base top-1 under 0.5 | 452 | 4.7% | tail_mass | 0.02244 | 0.003049 | -0.0172 | -0.0183 to -0.01616 |
| main-adapter-3b | open, base top-1 under 0.5 | 452 | 4.7% | entropy | 1.77 | 1.219 | -0.5393 | -0.5515 to -0.5273 |
| main-adapter-3b | open, base top-1 under 0.5 | 452 | 4.7% | head_entropy | 1.613 | 1.195 | -0.4201 | -0.4289 to -0.4112 |
| main-adapter-3b | open, base top-1 under 0.5 | 452 | 4.7% | nucleus_tokens | 4.299 | 2.669 | -1.531 | -1.611 to -1.454 |
| main-adapter-3b | all positions | 454 | 100.0% | tail_mass | 0.001681 | 0.0001795 | -0.001566 | -0.001662 to -0.00147 |
| main-adapter-3b | all positions | 454 | 100.0% | entropy | 0.2393 | 0.1338 | -0.1184 | -0.1221 to -0.1147 |
| main-adapter-3b | all positions | 454 | 100.0% | head_entropy | 0.2259 | 0.1323 | -0.1058 | -0.1089 to -0.1027 |
| main-adapter-3b | all positions | 454 | 100.0% | nucleus_tokens | 1.281 | 1.132 | -0.1622 | -0.1696 to -0.1549 |
| recipe-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | tail_mass | 0.0001002 | 2.294e-05 | -8.917e-05 | -9.415e-05 to -8.421e-05 |
| recipe-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | entropy | 0.03834 | 0.02957 | -0.01192 | -0.01241 to -0.0114 |
| recipe-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | head_entropy | 0.03706 | 0.0293 | -0.01076 | -0.01126 to -0.01024 |
| recipe-3b | sure, base top-1 at least 0.9 | 454 | 80.0% | nucleus_tokens | 1 | 1.002 | +0.002789 | +0.002295 to +0.003305 |
| recipe-3b | between | 454 | 15.4% | tail_mass | 0.003612 | 0.001165 | -0.002261 | -0.002372 to -0.002153 |
| recipe-3b | between | 454 | 15.4% | entropy | 0.8206 | 0.8019 | -0.02663 | -0.03088 to -0.02257 |
| recipe-3b | between | 454 | 15.4% | head_entropy | 0.7871 | 0.7913 | -0.005284 | -0.009735 to -0.001018 |
| recipe-3b | between | 454 | 15.4% | nucleus_tokens | 1.826 | 1.9 | +0.05618 | +0.04386 to +0.068 |
| recipe-3b | open, base top-1 under 0.5 | 452 | 4.7% | tail_mass | 0.02244 | 0.00767 | -0.01345 | -0.01433 to -0.01263 |
| recipe-3b | open, base top-1 under 0.5 | 452 | 4.7% | entropy | 1.77 | 1.59 | -0.1871 | -0.1952 to -0.1793 |
| recipe-3b | open, base top-1 under 0.5 | 452 | 4.7% | head_entropy | 1.613 | 1.536 | -0.09272 | -0.09924 to -0.0862 |
| recipe-3b | open, base top-1 under 0.5 | 452 | 4.7% | nucleus_tokens | 4.299 | 3.705 | -0.5831 | -0.6488 to -0.5236 |
| recipe-3b | all positions | 454 | 100.0% | tail_mass | 0.001681 | 0.0005549 | -0.0012 | -0.001272 to -0.001129 |
| recipe-3b | all positions | 454 | 100.0% | entropy | 0.2393 | 0.2211 | -0.02347 | -0.02455 to -0.02242 |
| recipe-3b | all positions | 454 | 100.0% | head_entropy | 0.2259 | 0.2167 | -0.01368 | -0.01471 to -0.01265 |
| recipe-3b | all positions | 454 | 100.0% | nucleus_tokens | 1.281 | 1.267 | -0.01758 | -0.02127 to -0.01406 |

Both models read the same text, a reply of the base model, at temperature 1. Tail mass is the probability outside the 20 likeliest tokens. Head entropy is the entropy, in nats, among those 20. Nucleus tokens is how many tokens sampling with top-p 0.8 would keep. The Base and Distilled columns are means over positions; the difference is the mean over problems of a problem's own mean, and problems are resampled 10,000 times.
