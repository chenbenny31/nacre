# Predictions: Qwen4 Q4_K_M on llama.cpp under three caps

Written 2026-12-15 before the run, after a rehearsal with one prompt and 64 tokens per profile. Not edited afterwards.

**Run.** `scripts/qwen4_profiles.py`:
- Build and engine: the ggml-org Q4_K_M build pinned in `catalog/qwen4-35b-a3b-q4_k_m.json`, on llama.cpp b13269.
- Workload: 32,768-token context, one request at a time, reasoning effort `high`, Qwen4's sampling defaults (temperature 1.0, top_p 0.95, top_k 20), 2,048 output tokens at most.
- Prompts: the first 3 problems of the LiveCodeBench dev split.
- Each profile gets cold starts, with weights evicted from page cache, until the GPU placement settles, then one warm start of the chosen placement.
- Host memory is capped by a systemd scope with swap off.

The output limit is not E0's. Most hard problems will hit 2,048 tokens, so this run measures speed and memory, not quality. No comparison between profiles is tested; every number is descriptive.

| Quantity | Native (free VRAM − 1 GiB / available RAM − 1 GiB) | Standard 12/32 GiB | Constrained 8/16 GiB |
| --- | --- | --- | --- |
| Expert layers on the host, chosen | 21 | 22 | 32 |
| GPU peak within cap | yes | yes | yes |
| Cold start to healthy | 6–12 s | 6–12 s | 7–14 s |
| Warm start to healthy | 1.5–3 s | 1.5–3 s | 1.5–3 s |
| Median warm first token | 0.8–2 s | 0.8–2 s | 1.5–4 s |
| Median warm decode | 45–75 tok/s | 45–75 tok/s | 15–40 tok/s |
| Disk reads in a warm start with 3 requests | under 2 GiB | under 2 GiB | over 4 GiB |
| Combined host peak | under 16 GiB | under 16 GiB | under 16 GiB (enforced) |

Other expectations:
- At least one of the three requests per start ends with "stop" before 2,048 tokens. The first dev problem did so in 63 tokens in the rehearsal.
- No request errors, and no out-of-memory kill under the 16 GiB scope.
- The constrained profile is the only one whose speed drops as outputs get longer, because more of its experts fall out of page cache.
