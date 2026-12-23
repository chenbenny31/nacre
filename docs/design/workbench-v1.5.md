# Nacre workbench design v1.5

Part D · 2026-12-14 · Based on the v1.4 draft and the same day's milestone revision

**The first release answers two questions: what can this machine run, and is it any good on my repo?** The third question, whether it can do better through retrieval, training or inference tuning, moves to milestone 2. Milestone 1 uses only Qwen4, so it is a usable product even if training a large model on this machine turns out to be infeasible.

From this version on, design docs live in the repo under `docs/design/`. Earlier versions, v0.4 to v1.4, are not in the repo. Anything this document does not cover follows v1.3: the definition of a deployment plan, the split of work between the three backends, the seven steps of `init`, the model policy, the three resource caps, the workload, and the SGLang 16 GB recipe.

Status: phases 0 and 1 are done (see their results below). Phase 2's evaluation is done and runs as scripts; the `nacre bench --repo` command is still to be built.

## Three tiers of goals

| Tier | What the user gets | Status |
| --- | --- | --- |
| 1 | Coding on their own repo: one command sets up a local server, it plugs into an existing editor, it is evaluated with the repo's own tests, and training ships only when it beats retrieval | Milestones 1 and 2 |
| 2 | Learning while in use: update the index as the repo changes, retrain when it pays off, learn from test results and edit feedback; a larger model catalog | After tier 1 sees real use |
| 3 | Daily work: office apps, the browser, vision and cross-application tasks | A separate project |

Low-cost inference runs through all three tiers and is handled by the plan search from v1.3. Platform order: Linux with an NVIDIA card, then Windows through WSL2, then Mac.

## Milestone 1 · Deploy and evaluate Qwen4

```text
nacre init --model qwen4-35b-a3b
nacre serve
nacre bench --repo ./repo
```

It delivers an OpenAI-compatible endpoint that listens only on this machine, and a readable report:
- accuracy on repo tasks and on the LiveCodeBench development set, with denominators;
- time to the first answer token;
- p95 end-to-end latency;
- generation speed;
- peak VRAM and host memory;
- truncation rate.

| Phase | Delivers | Accepted when |
| --- | --- | --- |
| 0 · Foundation | Machine probe, backend interface, resource meters, artifact manifest. E0a pins the Qwen4 revision, the llama.cpp commit, the tokenizer and the chat template | The probe agrees with `nvidia-smi`, `/proc/meminfo` and the cgroup limits; the interface can start and stop the existing vLLM 3B server; all existing tests pass |
| 1 · Qwen4 end to end | llama.cpp with the ggml-org Q4_K_M build. E0 measures output length at `high` effort on the development set and freezes the output limit and the truncation threshold. Connect one existing editor client (one of Continue, Cline or aider) | Real requests complete under all three caps, or the report names the constraint that blocks them; the server works after a restart; the editor sends a request from a real repo and gets a usable edit back |
| 2 · Repo evaluation | `nacre bench --repo`: function tasks with tests drawn from the repo's history, comparing a direct answer with an answer plus retrieval | See the next section |
| 3 · Automatic tuning | Search builds, placement (storage and compute recorded separately), and the KV cache's encoding and size within the cap | Every candidate has quality numbers from phase 2 and the LiveCodeBench development set, filtered with v1.2's bound: the one-sided 95% lower bound on pass@1 relative to the reference is above −2 percentage points |
| 4 · Other engines | SGLang (cookbook §2.8 recipe, RadixArk NVFP4) and vLLM, as candidates where compatible | Same workload and evaluation as phase 3; incompatible or over-cap plans come with a reason |
| 5 · Automatic choice in init | `nacre init` with no arguments recommends the best measured plan | v1.3's I1 acceptance |

**Repo evaluation comes before automatic tuning.** Tuning needs a lower bound on quality. Without one it picks the fastest, smallest plan without knowing how much worse it got.

**Automatic tuning never changes the workload.** Context length, output limit, `reasoning_effort` and concurrency are the user's requirements. The KV cache's encoding and size may be tuned as long as the requested context still fits. A different workload is a different plan; nothing is silently downgraded.

**Placement.** Plans cover only VRAM and host memory. Memory-mapped weight files that the OS pages in on demand are still allowed, such as the lazily loaded n-gram table in llama.cpp's default mode. Their resident size and their cold and warm disk reads are recorded separately. There is no planned NVMe expert tier, and swap does not count as available memory.

**NVMe (decided 2026-12-14).** The 32.90 GB Qwen4 Q4_K_M build fits in VRAM plus RAM under the native and standard caps. The caching that helps it is between VRAM and RAM, which SGLang Paged Experts and llama.cpp offload already cover. The 8/16 cap has only 24 GiB, so there Qwen4 can only run by reading from disk through mmap. Milestone 1 adds two low-cost records:
- disk reads during 8/16 runs, as measured data for the disk tier;
- where the engine can export routing, which experts each token chose during `bench --repo`, to measure whether one repo reuses the same experts across sessions.

The NVMe tier reopens only if a literature check finds that reuse question still open, or if we decide to support models larger than RAM.

**Untested plans.** When a measured plan that passes exists, untested plans can only be chosen explicitly and never enter the automatic recommendation. On a machine with no measured plan at all, such as the first Mac, nacre shows an estimate labeled "untested" and probes it after the user confirms. A plan with a recorded failure cannot be relabeled as untested.

**Slow plans.** They are filtered out only when the user sets a latency cap. Otherwise their measured latency is shown as usual.

**Downloads.** Q4_K_M is 32.90 GB. RadixArk NVFP4 is 46.90 GB, pending the compatibility check. Each download is confirmed separately. v1.2's 69.27 GB of compression inputs are not part of milestone 1.

### Phase 0 results (2026-12-14)

- **Probe.** `nacre.machine.detect` agreed with `nvidia-smi` (13,296 MiB free = 12.98 GiB) and `/proc/meminfo` (about 46 GiB available). It also reads a container's limit at the cgroup namespace root.
- **Interface.** The vLLM backend started, streamed from and stopped the 3B server in seven live cycles. No process stayed behind, and free VRAM came back each time. Streams that report an error, stop before `[DONE]` or drop a sample now raise instead of counting as short replies.
- **Meters.** Peaks for the server's process group: GPU memory per process from `nvidia-smi`, host memory as PSS with mapped files apart, and block-device reads. Values that could not be read stay unknown and are never reported as zero.
- **Pins (E0a).** `catalog/qwen4-35b-a3b-q4_k_m.json`, built by `scripts/pin_qwen4.py` from public metadata:
  - the ggml-org Q4_K_M build, three shards, 32.90 GB, each with its sha256;
  - the official tokenizer, chat template and configs at the source commit the GGUF was converted from;
  - llama.cpp `b13269`, 300 commits after the `qwen4_moe` merge, with the sha256 of its CUDA 13.5 binary and runtime downloads.

  The digest of this file is what a plan records.
- **Tests.** 183 pass, up from 146.

**What did not hold.** vLLM's `--gpu-memory-utilization` bounds its steady state, not its startup:
- With an 8 GiB cap (share 0.5), the engine process peaked at 8,722 MiB (8.52 GiB) for about a second during startup.
- It then settled at 7,832 MiB (7.65 GiB).

So a plan counts as within its cap only if its measured peak is. Phase 3 must check plans against the meters, not against the engine's own setting.

**Facts for phase 1.**
- Qwen4's own sampling defaults are temperature 1.0, top_p 0.95 and top_k 20.
- The template accepts `reasoning_effort` of `xhigh`, `high`, `low` or `off`, and defaults to `high`.
- The GGUF repo also has MTP sidecars (Q8_0 2.01 GB, Q4_0 1.09 GB). They are not pinned yet; they become a plan option once a measured plan without them exists.

### Phase 1 results (2026-12-16)

Qwen4 Q4_K_M serves real requests under all three caps, an editor makes a working edit through it, and the output limit is fixed. The 5% truncation rule it was meant to satisfy failed at both efforts. Every number below comes from a run's `summary.md` or `result.json`, and each run's predictions were committed before it started.

**Three caps** (`runs/2026-12-15-qwen4-profiles`). llama.cpp b13269 with `--n-cpu-moe`, a 32,768-token context and effort `high`. Each profile took two cold starts and one warm start, with 3 dev problems per start, up to 2,048 tokens each. There were no request errors and no out-of-memory kills.

| Cap (GPU/host GiB) | Expert layers on the host | GPU peak GiB | Warm decode tok/s | Warm first token s | Warm-start disk reads GiB | Combined host peak GiB |
| --- | --- | --- | --- | --- | --- | --- |
| Native (12.55/44.18) | 21 | 11.99 | 72 | 0.97 | 0 | 11.45 |
| Standard (12/32) | 22 | 11.57 | 67 | 0.88 | 0 | 11.03 |
| Constrained (8/16) | 32 | 7.35 | 54 | 1.40 | 5.48 | 14.66 |

Cold starts took 7.7–8.9 s and warm starts 2.0–2.1 s. Under 8/16 the model only fits by paging weights from disk. A warm start with 3 requests still read 5.48 GiB, which is the first measured record for the disk tier.

**Editor** (`runs/2026-12-15-qwen4-editor`). aider 0.86.2 in diff mode ran against a clone of this repo, served on the standard placement. Asked to add `Layout.gpu_expert_bytes` with a test, it applied both edits in one pass in 26 s. The new test and the file's existing tests passed, 3 of 3. This is one acceptance check, not a success rate.

**E0, output length** (`runs/2026-12-15-qwen4-e0`, `runs/2026-12-16-qwen4-e0-low`). Both runs used all 52 dev problems on the standard placement, one sample each, with up to 32,768 tokens.

| Effort | pass@1 | Hit 32,768 | Median tokens | Median s per reply | Generation hours |
| --- | --- | --- | --- | --- | --- |
| `high` | 31 of 52 | 11 of 52 | 1,518 | 23 | 2.45 |
| `low` | 33 of 52 | 8 of 52 | 667 | 11 | 1.66 |

- **No limit met the 5% rule.** At 32,768 tokens, 21% of `high` replies and 15% of `low` replies were cut.
- **The cut replies are hard problems, not loops.** 18 of the 19 cut replies are hard and one is medium. The cut reasoning is mostly distinct lines. 7 of the 8 problems cut at `low` were also cut at `high`.
- **Frozen workload.** The rule fixed in the `low` predictions decides: phases 2 and 3 use effort `low` with a 32,768-token output limit, and every phase 2 result reports its truncation share beside it. `high` stays a recorded workload for long offline runs.
- **Effort.** Paired by problem, 26 passed at both efforts, 5 only at `high` and 7 only at `low`. With one sample each, this gap is noise. `low` halves median time per reply.

Comparisons looked at: three caps, described only; two efforts, with one paired pass@1 comparison; one check of speed against reply length.

**What did not hold.**
- **Constrained speed.** Predicted 15–40 tok/s decode and 1.5–4 s first token; measured 54 tok/s and 1.40 s.
- **Slowing with length.** The prediction said only the constrained profile would slow as outputs grew. Within warm starts, native also fell (76 to 68 tok/s) and standard did not. The first cold constrained start sped up (34 to 49 tok/s) as the page cache filled. Three requests per start cannot separate length from noise. On the standard placement, E0's replies of 16k–32k tokens kept a median of 69 tok/s end to end.
- **Reply length.** E0 `high` predicted a 3,000–8,000-token median, 0–5 replies at the cap, and a frozen limit of 24,576 or 32,768. Measured: a 1,518 median, 11 at the cap, and no limit. Replies split into short ones on easy and medium problems and very long ones on hard problems, with medians of 179 (easy), 1,144 (medium) and 27,483 (hard).
- **Low effort.** Predicted 0–3 replies at the cap, a frozen limit of 16,384 or less, and pass@1 at most `high`'s. Measured: 8 at the cap, no limit, and 33 of 52 against 31. Generation took 1.66 hours against 0.3–1.2 predicted.
- **Problem count.** The E0 predictions said 50 dev problems; the split has 52.

**Facts for phase 2 and phase 3.**
- One sample per problem is too few for phase 3's −2-point bound. The reference pass@1 needs several samples per problem at the frozen workload.
- Hard dev problems at 32,768 tokens take about 9 minutes each at 60 tok/s. Repo tasks should come with their own length check before they are used for tuning.

**Tests.** 205 pass, up from 183.

### Phase 2 results (2026-12-23)

Retrieval showed no gain. On 156 held-out tasks Qwen4 passed 31.8% with a direct answer and 33.1% with retrieval. The difference is +1.3 points, with a 95% interval from −2.0 to +4.5. By the rule fixed before the run, phase 3 uses the direct answer. Unless marked as a later check, every number below comes from a run's `summary.md`, and each run's predictions were committed before it started.

**Audit** (`runs/2026-12-16-repo-audit`, CPU only). A task is a function a commit changed, graded by the test functions that commit changed. The commit's own code must pass them twice, and a stubbed body and the previous version must each fail one.

| Repo | Split | Development tasks (commits) | Held-out tasks (commits) |
| --- | --- | --- | --- |
| nacre | first-parent history in half | 66 (9) | 71 (8) |
| SymPy | landed after 2026-12-04, same count before | 99 (50) | 78 (39) |
| Django | landed after 2026-12-04, same count before | 14 (12) | 7 (6) |

- **Release-day rule.** A held-out task's code must not exist on or before Qwen4's release. It removed 110 of 209 SymPy held-out candidates and 39 of 46 Django ones. A squashed SymPy pull request is dated by its earliest commit, fetched from GitHub.
- **Stability.** No test disagreed between its two runs.
- **Thresholds.** A repo gets its own number only with at least 30 held-out tasks: nacre and SymPy do, Django does not. The pooled number needs 30 tasks from 15 commits, which 156 tasks from 53 commits meet, so pytest was not added.
- **Django.** 5 GeoDjango development candidates could not run because GDAL is not installed.

**Pilot** (`runs/2026-12-16-repo-pilot`). 36 development tasks, 12 per repo and at most 2 per commit, one sample per task and arm. Both arms show the task's file with the target's body removed, cut to 10,000 characters. The retrieval arm adds up to 10,000 characters of other functions, ranked by BM25 at the task's parent commit. Standard placement, effort `low`, output limit 32,768 tokens, context 40,960 tokens.

| Arm | Passed | No code | Hit 32,768 | Median prompt tokens | Median reply tokens | Total hours |
| --- | --- | --- | --- | --- | --- | --- |
| Direct | 8 of 36 | 6 | 5 | 2,436 | 2,851 | 1.84 |
| Retrieval | 14 of 36 | 2 | 3 | 4,871 | 1,285 | 1.36 |

- **Paired by task.** Both arms passed 7 tasks, only direct passed 1, and only retrieval passed 7. The pilot was set up to size the final run, not to decide anything.
- **Sample count.** With 22% of tasks discordant, one sample per task and arm would leave about 11 points undetectable on 156 tasks. That is above the 10-point rule fixed before the pilot, so the final run takes 3 samples per task and arm.
- **Grader.** Each pilot task's original function passes the grader (36 of 36). Every failed reply that had code was rerun, 42 of them, and in each one the test runner itself reported failures or a crash. In 5 of them the Django parser could not match the test names, because sub-test errors print with their parameters, but the runner had reported them as failed.
- **No code.** 7 replies with no code were cut at the limit. One of the 8 cut replies stopped at 32,251 tokens because its context was full. One direct reply stopped after 68 reasoning tokens with an empty answer, on a task about end-of-turn tokens.
- **Memory.** GPU peak 11.78 GiB under the 12 GiB cap.

**Final comparison** (`runs/2026-12-16-repo-final`). All 156 held-out tasks, 3 samples per task and arm, 936 replies in 41.0 GPU hours. The setup is the pilot's, except that the index is fixed at each repo's development snapshot. Intervals are 95% bootstraps that draw whole commits within each repo.

| Arm | pass@1 | No code | Hit 32,768 | Median prompt tokens | Median reply tokens | Median first token s | p95 reply s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct | 31.8% [21.7, 41.9] | 19.0% | 19.0% | 2,405 | 3,997 | 2.90 | 459 |
| Retrieval | 33.1% [22.5, 43.5] | 17.3% | 16.9% | 4,680 | 3,807 | 3.85 | 458 |

| Scope | Tasks (commits) | Retrieval minus direct, points |
| --- | --- | --- |
| Pooled, the one that decides | 156 (53) | +1.3 [−2.0, +4.5] |
| nacre | 71 (8) | +0.9 [−1.3, +2.9] |
| SymPy | 78 (39) | +2.1 [−4.2, +8.4] |
| Django | 7 (6) | not enough tests to decide |

- **Decision.** The pooled interval includes 0, so the direct answer is the default for phase 3's quality checks. A gain above 4.5 points is unlikely for this kind of retrieval; a smaller one is still possible.
- **Per task.** 24 tasks did better with retrieval, 24 did worse and 108 came out the same. 76 were never solved in either arm.
- **Repos differ.** nacre passed 47–48% with no reply cut. SymPy passed 21–23% with 30–35% of replies cut. Django passed 1 of its 42 replies.
- **Grader, later check.** Each held-out task's original function passes the grader (156 of 156). 72 failed replies with code, drawn at random, were rerun and all failed again.
- **Frozen index, later check.** With the index at each task's parent commit, 41% of the functions shown for nacre would differ, but only 2% for SymPy. So on a repo that changes as fast as nacre, retrieval over the current code may do better than measured here. For SymPy the frozen index does not explain the missing gain.
- **Run history.** The run was stopped once on request, once by the end of a session, and resumed from the saved replies with the same settings. The memory peaks (GPU 11.78 GiB, host 8.49 GiB) cover only the last 129 replies. `answers.jsonl` holds the replies without their reasoning; the full file stays on this machine.

**Facts for phase 3.**
- **The −2-point bound is too fine for this bench.** In this comparison the standard error of the paired difference was 1.7 points. A plan exactly as good as the reference would clear the bound about one time in three. Reaching 80% needs about 4.3 times the evidence: some 175 GPU hours for the reference and the first plan, then about 90 for each further plan. Phase 3 needs a wider bound or a cheaper first filter before it starts.
- **Cut replies take half the time.** The 168 cut replies used 51% of generation time and none passed.
- **A lower flat limit costs passes.** Looked at after the run: cutting every reply at 16,384 tokens would have lost 35 of the 304 passes and brought 41.0 hours down to 26.7. An early stop has to tell hopeless replies from slow ones.
- **Training's bar.** Milestone 2 ships an adapter only when it beats retrieval. On these tasks that means beating 33.1%, which the direct answer nearly reaches already.

**Constrained memory check** (`runs/2026-12-23-constrained-check`). The 8/16 GiB placement runs the full workload, but slows down over a session, so it does not count as supported yet. The check sent the pilot's 8 requests that hit the limit to one server, started cold.

| Request | Decode tok/s | Server's own host memory, GiB | Read from disk, GiB |
| --- | --- | --- | --- |
| 1 | 63.6 | 0.94 | 10.9 |
| 4 | 57.1 | 3.58 | 24.8 |
| 6 | 36.5 | 5.72 | 118.7 |
| 8 | 26.5 | 7.76 | 330.6 |

- **Rule.** All 8 requests finished without a server error and the GPU peak was 7.55 GiB. The last two decoded at 32.4 and 26.5 tok/s, and the rule needed 31.8 from both. Every prediction for this run held.
- **Likely cause.** The server's own memory grew by about 1 GiB per request, which leaves less room for the weights under the cap, so more of them are read from disk again. The growth fits llama.cpp's prompt cache, which may take 8 GiB by default. This run does not prove it; the same run with the cache off would.
- **Not the length or the requests, later check.** The first request held 64 tok/s through 27,365 tokens. The last two ran at about 59 tok/s end to end on the standard placement in the pilot.
- **Context.** The last request has an 8,709-token prompt and filled the 40,960-token context after 32,251 tokens, here and in the pilot. No reply in the final comparison was cut that way.

**What did not hold.**
- **Retrieval.** Predicted a gain of 3–20 points with the interval above 0; measured +1.3 with 0 inside. The pilot's 7-to-1 split in retrieval's favor did not repeat.
- **Reply length.** Direct hit the limit in 19.0% of replies (5–15% predicted). Retrieval hit it in 16.9% (3–12%), gave no code in 17.3% (2–12%) and had a median of 3,807 tokens (800–2,500). Decoding ran at 74 tok/s in both arms (55–70).
- **Audit counts.** The audit found more tasks than predicted: nacre 66 development and 71 held-out (predicted 20–60 and 25–55), SymPy 99 and 78 (15–50 and 10–40). The pooled rule was met easily, not narrowly as predicted.
- **Pilot pass rates.** Direct passed 8 of 36 against 12–24 predicted. Retrieval's 14 was inside 12–26.
- **Pilot cost.** Direct had 6 replies with no code (0–3 predicted) and 5 cut at the limit (0–4). Generation took 3.21 hours against 0.7–2.5.
- **Command.** `nacre bench --repo` does not exist yet. The audit, pilot and final comparison run as scripts, as phases 0 and 1 did.

Comparisons looked at: one pooled difference that decides, two per-repo differences, the pilot's paired table, and the later checks marked above.

**Tests.** 222 pass, up from 205.

## Repo evaluation

- **Scope.** The first release handles Python repos only.
- **Tasks.** Functions with tests, drawn from the commit history. When a task is reviewed, the original implementation must pass, an empty implementation and representative wrong implementations must fail, and repeated runs must agree.
- **Split.** In commit order, the earlier half is history: it goes into the retrieval index and supplies development tasks. The later half is used only for the final comparison. Public repos have one more rule: held-out tasks must postdate the model's release (2026-12-04 for Qwen4), because the model may have trained on public code. Renamed, copied and near-duplicate implementations go on the same side or are excluded.
- **Leakage.** Each task records the snapshot it can see and the commit that grades it. The evaluation index is fixed at the early snapshot and excludes the target implementation, later diffs and hidden tests. The serving index may be updated to the current repo, but it is never used to re-score historical tasks.
- **Execution.** Generated code runs in a sandbox with the network off and only the files and dependencies the task needs. Credentials and ignored files are excluded by default. Indexes, samples and replies stay on the machine.
- **Comparison.** Direct answer against answer plus retrieval, with the same model, context budget and grader. Intervals are paired by task, and related tasks are resampled together by commit or feature family.
- **Not enough tests.** When there are fewer held-out tasks than a threshold fixed in advance, the report says "not enough tests to decide" and gives no number. Retrieval stays available.
- **Repos.** The user's own repo, plus 2–3 fixed public Python repos for development and regression.

## Milestone 2 · Local training

```text
nacre train --repo ./repo
nacre train --data ./dataset.jsonl
```

Before concluding that 16 GB cannot train Qwen4, try these approaches. Each starts with v1.2's E7 short probe: 12/32 GiB, micro-batch 1, 256 tokens, 10 steps.

| Approach | Priority |
| --- | --- |
| LoRA on attention and shared layers only, experts frozen | High |
| Frozen quantized weights offloaded to host memory | High |
| Streaming parameters in layer by layer | Medium |
| Adapting only some experts | Medium |
| Training a smaller model that fits this machine, or distilling into it | Fallback |

Each approach has to show three things: it fits in memory, training time is acceptable, and it beats retrieval on held-out tasks.

**When to switch the served model.** On the development set, pick one training plan and the strongest plan without training. Fix the versions, the workload and the comparison rule, then use the held-out set once.

- **Switch** when the training plan stays within the resource and latency limits and shows a reliable gain over both the strongest no-training plan and retrieval. The default rule is a corrected one-sided 95% lower bound above zero, fixed before the formal run. Keep the previous working plan and a rollback record.
- **Keep the current plan** when there is no evidence of a gain. Report whether quality measurably dropped or the sample was too small to tell.
- **Stop or roll back** when a plan exceeds its cap, training is unsupported, the adapter fails to load, or there are not enough tests. Give the reason and leave the existing server untouched.

Held-out tasks that have been used become a regression set, and the next formal acceptance uses new tasks.

Our own study is the warning here. On 226 LiveCodeBench problems, the 3B model scored 16.1% with one answer and 23.0% as best of eight, and 16.4% after training on its own answers that passed the tests. So beating retrieval and repeated sampling is a condition for shipping, not a side report.

## Research moved off the main line

Not on the path of milestones 1 and 2:
- E4a/E4b, swapping the table and re-encoding it locally;
- E5, the byte split between the table and the backbone;
- E1b → E8, training on sampled rows;
- a paper comparing engines;
- v1.3's three research questions.

Still out of scope: pruning, multiple GPUs or machines, our own inference engine, training recipes that remove safety behavior, and an NVMe third tier.

Catalog growth: test gpt-oss-20b first, then Gemma 4 26B-A4B; Inkling 2 Mini is deferred. A model is recommended only after it passes on measurement.

---

## Appendix: changes from the v1.4 draft

1. Training moves from the first release to milestone 2. Milestone 1 does deployment and evaluation only, with Qwen4 only (the 2026-12-14 revision).
2. The CLI is merged into `init`, `serve`, `bench --repo`, `train --repo` and `train --data`; `add-repo` and `tune` fold into these.
3. Repo evaluation comes before automatic tuning.
4. Held-out tasks from public repos must postdate the model's release.
5. Untested plans stay out of the automatic recommendation when a measured plan exists; an estimate is shown when none does.
6. Editor integration becomes part of phase 1's acceptance.

### Accepted on 2026-12-14

- Changes 3, 4 and 5 above.
- First-release completion no longer requires v1.2's "at least one cap passes E4b".
- Distilling into a smaller model is listed as a fallback.
- The NVMe tier stays out of the plan, with the two records added in milestone 1.
- Design docs are written in English.

### Still unverified

- How the §2.8 recipe behaves on a real 16 GB card with thinking on and a real coding workload.
- Which of the five training approaches works on Qwen4, and which engine can serve a Qwen4 adapter.
- Whether public repos have enough functions with tests added after 2026-12-04. SymPy does (78 held-out tasks); Django does not (7).
- The 16-task repo tinybench cited in the v1.4 draft has not been rechecked in this repo.
- Everything on WSL2 and Mac.
