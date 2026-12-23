# Predictions: the constrained 8/16 GiB placement at the full workload

Written 2026-12-23 before the run, after two rehearsals with 2 requests of 1,024 tokens. Not edited afterwards.

**Why.** Phase 1 measured this placement with replies of at most 2,048 tokens and a 32,768-token context. The frozen workload allows 32,768-token replies in a 40,960-token context. In the final comparison, on the standard placement, the server's own host memory grew to 8.49 GiB. Its log shows a prompt cache, 8,192 MiB by default, with entries of about 0.6 to 1.2 GiB. Under a 16 GiB cap that memory competes with the weights that are paged in from disk.

**Run.** `scripts/qwen4_constrained_check.py`: Qwen4 Q4_K_M on llama.cpp b13269, experts of the first 32 layers on the host, caps of 8 GiB GPU and 16 GiB host with swap off. It sends the 8 pilot requests (development tasks) that hit the output limit, in order, with their seeds, to one server. The start is cold: in the first rehearsal the weights were still in page cache from an earlier server, which Linux does not charge to the new cap, so the cap did not hold. In the second, cold rehearsal the kernel charged 16,383 of 16,384 MiB.

**Rule, fixed now.** The 8/16 cap counts as supporting the full workload only if all 8 requests finish without a server error, the GPU peak stays within 8 GiB, and the decode speed of the last two finished requests is at least half that of the first. If the requests finish but slow down more than that, the report says "runs, but slows down over a session". The run stops after 3 hours.

| Quantity | Prediction |
| --- | --- |
| Requests finished | 8 of 8 |
| Out-of-memory kill or server error | none |
| GPU peak | 7.5–7.8 GiB |
| Host peak, the server's own memory | 6–9 GiB, growing with each request |
| First request's decode speed | 50–66 tok/s |
| Last two requests' decode speed | 10–35 tok/s, so the half-speed rule fails |
| Disk reads after the first request | over 20 GiB in total, growing with each request |
| Total time | 1.3–3 hours |

**Known gaps.** One server, one order of requests, no repeat. If speed drops, this run alone does not prove that the prompt cache is the cause; that needs the same run with the cache off.
