# nacre

nacre asks where a fixed amount of local compute does the most good for a small code model: sampling more candidates each time it is asked, fine-tuning it once on its own verified solutions, or both. Everything runs on one 16 GB consumer GPU with a 3B model, and every strategy is scored on LiveCodeBench problems published after the model was.

*Nacre is mother-of-pearl: a lining the animal builds from its own material, one thin layer over the last.*

nacre is in early development and has no results yet; the [roadmap](#roadmap) shows what works today.

## The question

A local model can spend compute in two places. At inference time it can write eight solutions and keep the one that passes the examples it was given. At training time it can be fine-tuned once on solutions it wrote itself and that passed their tests. The first costs GPU time on every query. The second costs GPU time once, and then every query is as cheap as before.

Four strategies run on the same held-out problems:

| | Model | Samples per problem | Delivered solution |
| --- | --- | --- | --- |
| S0 | base | 1 | the only one |
| S1 | base | 8 | chosen by the public tests |
| S2 | self-distilled | 1 | the only one |
| S3 | self-distilled | 8 | chosen by the public tests |

Three hypotheses, each with a decision rule fixed before the test set is touched:

- **H1, how much training buys back.** On easy and medium problems, S2 recovers at least half of what S1 gains over S0.
- **H2, cost.** Counting the one-time training cost, there is a finite number of queries after which S2 costs less per solved problem than S1.
- **H3, the two do not add up.** Sampling eight gains less on the distilled model than on the base model, and the distilled model's eight samples are less varied.

Each test is a paired bootstrap over problems with a 95% interval. An interval that spans zero is reported as "cannot tell" and is not read in either direction.

## How it works

```text
APPS train problems ── 8 samples each ──► run each problem's own tests ──► keep passing ──► QLoRA ──► adapter
                                                                                                        │
LiveCodeBench problems dated 2024-11-07 or later                                                        ▼
   dev (earliest 50) ── choose T₈, keep or retrain ──► freeze ──► test: {base, distilled} × {1, 8 samples} × 3 seeds
```

**Model and serving.** The base model is `Qwen/Qwen2.5-Coder-3B-Instruct`, first published on 2024-11-06. One vLLM process serves the base weights in bf16 with the LoRA adapters attached, behind an OpenAI-compatible API. Its KV cache has a fixed size, so the cache does not change with what the desktop holds on the same card. A request for S0 or S1 names the base model and a request for S2 or S3 names the adapter; nothing else differs.

**Self-distillation.** The base model writes eight solutions to each APPS training problem that has enough tests. A solution is kept only if it passes all of that problem's tests. Kept solutions are deduplicated by their parsed form and capped at two per problem. The model is then fine-tuned once with QLoRA (4-bit NF4, rank 16) on its own full replies, explanation text included, so that a change in S2 cannot come from a change in output format.

**Choosing among eight.** Take the lowest-numbered candidate that passes every public test. If none does, take the one that passes the most, lowest number first. If none of the eight contains code, the problem counts as failed.

**Which tests are used where.** The selection step and the training filter must not see the tests that produce the final score.

| Stage | Tests used | Who sees the result | Never touched |
| --- | --- | --- | --- |
| Prompt | examples in the problem statement | the model, the same for all four strategies | — |
| Choosing among 8 candidates | LiveCodeBench public tests | the selection rule | hidden tests |
| Final score | all LiveCodeBench tests, public and hidden | the result tables only | — |
| Distillation filter | each APPS problem's own tests | decides which samples are trained on | any LiveCodeBench problem |
| Tuning (T₈, whether to retrain) | scores on the dev split | `configs/frozen.yaml` | any test-split result |
| Filter audit | the other half of an APPS problem's tests | the result tables only | — |

Three mechanisms keep these apart. The selection code takes only public-test results as input, and hidden tests run after the choice is saved. Training problems come from APPS and evaluation problems from contests held after the model's release, with a duplicate check on the problem statements. Each test cell (model × sampling × seed) runs once: a registry refuses to rerun a finished cell, and the test runs only while every frozen file matches the commit tagged `frozen`.

**Execution.** Generated code runs in a subprocess under `bwrap` with no network, a memory cap, a per-test timeout, and a temporary working directory. LiveCodeBench's own evaluator produces the final scores. It stops at a solution's first failing test, so a second runner with the same comparison rules runs every test wherever the full pass/fail record is needed: counting public tests passed, and comparing how candidates behave.

**Cost.** Each strategy has a cost per query, measured two ways: GPU-seconds with the GPU kept full, and seconds a single user waits. Distillation adds a one-time cost `C` for sampling, training, and the dev checks, including a failed training run if there is one.

```text
cost_per_solved(t, N) = (C + N × c(t)) / (N × a(t))        a = pass rate, c = cost per query
N*(t vs u)            = C / (a(t) × c(u) / a(u) − c(t))    no finite break-even when the denominator ≤ 0
```

Three pairs are reported together, S2 against S1, S2 against S0, and S3 against S1, because a break-even against best-of-8 means little if a single sample from the base model was already as cheap per solved problem.

## Usage

Working today:

```bash
make env      # Python 3.12 venv, pinned packages, vLLM's precompiled kernels
make fetch    # model, both datasets and lcb_runner at the pinned revisions (about 11 GB)
make smoke    # a few QLoRA steps, then serve the base model and that adapter and sample from both
make splits   # dev, test and APPS problem lists with their counts, under data/splits
make test     # unit tests
make rehearse-align  # run our test runner and the official evaluator on APPS solutions, compare
make rehearse-job    # sample, choose and score a few problems from before the cut-off date
make rehearse-pilot  # the whole pilot on a dozen such problems, with its summary
make pilot SESSION=runs/<date>-pilot        # S0 and S1 on dev, then timing rounds for concurrency
make timing SESSION=runs/<date>-timing      # the timing rounds alone, to repeat them after a serving change
make apps-trial SESSION=runs/<date>-trial   # 100 random APPS problems through sampling and the filter
make rehearse-distill  # sampling and the filter on a dozen APPS problems
make sample-train SESSION=runs/<date>-distill  # 8 samples for every eligible APPS problem
make filter SESSION=runs/<date>-distill        # run tests, deduplicate, cap, audit, build the control
make train SESSION=runs/<date>-distill         # QLoRA for the distilled model and for the control
make rehearse-eval-dev  # the dev evaluation on a dozen problems from before the cut-off date
make eval-dev SESSION=runs/<date>-eval-dev PILOT=runs/<date>-pilot  # keep-or-retrain check, choose T₈
make freeze PILOT=... EVAL_DEV=... TIMING=... DISTILL=... TRAINED=...  # write configs/frozen.yaml from those sessions
make rehearse-eval-test  # the test runner and its analysis on a dozen problems from before the cut-off date
make eval-test SESSION=runs/<date>-eval-test  # 4 models × 2 sampling modes × 3 seeds, each cell once
make analyze SESSION=runs/<date>-eval-test    # pass rates, the three registered tests, break-even
make rehearse-latency  # latency mode and its summary on a dozen problems from before the cut-off date
make latency SESSION=runs/<date>-latency  # S0 to S3, one query at a time, on a fixed 100-problem subset
make latency-summary SESSION=runs/<date>-latency TEST=runs/<date>-eval-test  # waits, break-even in waiting time
```

Planned, one target per stage:

```bash
make evalplus      # HumanEval+ and MBPP+ regression check
make figures       # break-even figures for the report
```

Needs: Linux, an NVIDIA GPU with 16 GB and a current driver, [`uv`](https://docs.astral.sh/uv/), `bwrap`, and about 30 GB of disk. Revisions of the model, the datasets and the evaluator are pinned in [configs/pilot.yaml](configs/pilot.yaml).

## Scope

In scope: one base model and one round of QLoRA self-distillation; single-file Python problems, both function-call and stdin/stdout; pass rate, GPU-seconds and wait time by difficulty; the break-even analysis; a regression check on HumanEval+ and MBPP+; and one control, a model trained on the same problems with replies drawn without looking at test results. A second control, outside the plan, is the same without one training example that made the first one echo the prompt.

nacre won't:

- Repair failed solutions, at inference or in training.
- Do full fine-tuning, pretraining, or reinforcement learning from test outcomes.
- Cover repository-level tasks or languages other than Python.
- Compare inference engines or route between models.
- Cluster candidates by their outputs. Selection is the one rule above.

## Roadmap

| Step | Delivers | Status |
| --- | --- | --- |
| 0 | Environment, pinned revisions, downloads, smoke checks for serving and QLoRA | Done |
| 1 | Dataset readers, dev and test splits | Done |
| 2 | Sandboxed test runner, agreement check against the official evaluator | Done |
| 3 | Prompts, vLLM client, code extraction, selection, cost recording | Done |
| 4 | Pilot on dev | Done; the timing rounds were repeated with a KV cache of fixed size |
| 5 | Sampling and filtering on APPS | Done |
| 6 | QLoRA training, dev evaluation | Done |
| **7** | **Freeze, test runs, latency runs, EvalPlus** | **Freeze, test runner and latency mode done; EvalPlus next** |
| 8 | Statistics, break-even, figures | Statistics and break-even done; figures planned |
| 9 | Report | Planned |

Departures from the plan so far: training uses one sequence per step with 16 steps accumulated, because four sequences of 2,048 tokens do not fit in 16 GB. No stop sequence is sent, where LiveCodeBench's own vLLM runner stops at `###`; the pilot counts the replies that this would have cut.

Open question: whether a single-sample job of test size keeps the GPU as full as a longer one. The timing rounds ran the short job at a different concurrency from the long ones, so it is measured again before the cost of a single sample is defined.

## License

The code is under Apache-2.0. The base model is under the `qwen-research` license, which is non-commercial; any adapter or training set published from this project carries the same restriction.
