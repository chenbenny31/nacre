# Qwen4 Q4_K_M on llama.cpp: three caps (2026-12-15-qwen4-profiles)

Built by scripts/qwen4_profiles_summary.py from attempts.csv and requests.csv.
Descriptive only: no comparison between profiles is tested.

## Every server start

| Profile | Attempt | Start | Host layers | Cap GPU/host GiB | Outcome | Start s | Cache | GPU peak GiB | Within GPU cap | Host PSS peak | Mapped file peak | Combined peak | Disk reads GiB | Incomplete samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 0 | cold | 25 | 12.546/44.184 | served | 8.8 | cold | 10.303 | True | 1.341 | 10.603 | 11.944 | 20.024 | 0 |
| native | 1 | cold | 21 | 12.546/44.184 | served | 7.7 | cold | 11.990 | True | 1.339 | 10.485 | 10.727 | 20.036 | 0 |
| native | chosen | warm | 21 | 12.546/44.184 | served | 2.0 | partial | 11.990 | True | 1.339 | 11.210 | 11.452 | 0.000 | 1 |
| standard | 0 | cold | 26 | 12.000/32.000 | served | 7.8 | cold | 9.881 | True | 1.340 | 10.481 | 11.821 | 20.032 | 0 |
| standard | 1 | cold | 22 | 12.000/32.000 | served | 7.8 | cold | 11.568 | True | 1.340 | 9.094 | 10.418 | 20.035 | 0 |
| standard | chosen | warm | 22 | 12.000/32.000 | served | 2.1 | partial | 11.568 | True | 1.340 | 10.788 | 11.030 | 0.000 | 0 |
| constrained | 0 | cold | 36 | 8.000/16.000 | served | 8.8 | cold | 5.662 | True | 1.344 | 14.150 | 15.493 | 33.188 | 1 |
| constrained | 1 | cold | 32 | 8.000/16.000 | served | 8.9 | cold | 7.350 | True | 1.337 | 13.306 | 14.643 | 26.022 | 0 |
| constrained | chosen | warm | 32 | 8.000/16.000 | served | 2.1 | partial | 7.350 | True | 1.337 | 13.319 | 14.655 | 5.476 | 0 |

## Requests by profile and start

| Profile | Start | Requests | Errors | Median first token s | Median first answer token s | Median decode tok/s | Finish reasons |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | cold | 6 | 0 | 1.07 | 3.50 (5 answered) | 64.80 | length 1, stop 5 |
| native | warm | 3 | 0 | 0.97 | 2.12 (2 answered) | 72.32 | length 1, stop 2 |
| standard | cold | 6 | 0 | 1.07 | 3.79 (4 answered) | 63.82 | length 2, stop 4 |
| standard | warm | 3 | 0 | 0.88 | 2.72 (2 answered) | 67.11 | length 1, stop 2 |
| constrained | cold | 6 | 0 | 3.12 | 5.78 (4 answered) | 50.93 | length 2, stop 4 |
| constrained | warm | 3 | 0 | 1.40 | 2.42 (2 answered) | 53.97 | length 1, stop 2 |
