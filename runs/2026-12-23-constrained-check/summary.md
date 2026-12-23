# Constrained placement at the full workload (2026-12-23-constrained-check)

Built by scripts/qwen4_constrained_check.py from requests.csv. The pilot's requests that hit the output limit, sent in order to one server. Memory is the peak so far, so it only grows. Descriptive; no test.

Cap: GPU 8 GiB, host 16 GiB. Requests finished: 8 of 8. Server error: none.

| # | Request | Ended | Tokens | Minutes | First token s | Decode tok/s | Disk read GiB | GPU peak GiB | Host peak GiB | Host peak with mapped files GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | django:83f15ad66da6:BaseModelAdmin.lookup_allowed direct | stop | 27365 | 7.3 | 7.72 | 63.6 | 10.91 | 7.55 | 0.94 | 15.45 |
| 2 | django:83f15ad66da6:BaseModelAdmin.lookup_allowed retrieval | stop | 26583 | 7.1 | 6.15 | 63.5 | 1.5 | 7.55 | 1.84 | 16.01 |
| 3 | django:3a88a554a0f4:BaseModelAdmin.lookup_allowed direct | stop | 21245 | 6.1 | 13.42 | 60.5 | 6.19 | 7.55 | 2.77 | 16.01 |
| 4 | sympy:7302ca325f71:hypersimp direct | length | 32768 | 9.9 | 16.76 | 57.1 | 24.79 | 7.55 | 3.58 | 16.04 |
| 5 | sympy:0ffb2fb3f3a7:multiplicity direct | stop | 32264 | 13.0 | 28.15 | 42.9 | 84.11 | 7.55 | 4.68 | 16.07 |
| 6 | sympy:0ffb2fb3f3a7:multiplicity retrieval | stop | 23554 | 11.3 | 35.07 | 36.5 | 118.71 | 7.55 | 5.72 | 16.07 |
| 7 | sympy:8ad83882d2eb:_intervals_to_quadrants direct | length | 32768 | 17.7 | 52.03 | 32.4 | 223.94 | 7.55 | 6.68 | 16.07 |
| 8 | sympy:8ad83882d2eb:_intervals_to_quadrants retrieval | length | 32251 | 21.1 | 51.51 | 26.5 | 330.64 | 7.55 | 7.76 | 16.07 |
