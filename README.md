# nacre

nacre asks where a fixed amount of local compute does the most good for a small code model: sampling more candidates each time it is asked, fine-tuning it once on its own verified solutions, or both. Everything runs on one 16 GB consumer GPU with a 3B model, and every strategy is scored on LiveCodeBench problems published after the model was.

*Nacre is mother-of-pearl: a lining the animal builds from its own material, one thin layer over the last.*

The test runs are finished. Best of eight raised the pass rate from 16.1% to 23.0% of 226 problems, and one round of self-distillation left it at 16.4%. [Results](#results) has the numbers. A follow-up study asked why self-distillation added nothing when a recent paper reports large gains from it; [Why self-distillation did not help](#why-self-distillation-did-not-help) has the answer so far.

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

## Results

Sampling eight solves more problems than sampling one. Distilling once does not. The test split has 226 problems (56 easy, 71 medium, 99 hard), and every strategy ran with three seeds.

| | Pass rate | Easy | Medium | Hard | GPU-seconds per query | GPU-seconds per solved problem | Mean wait per query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0: base, 1 sample | 16.1% | 51.8% | 5.2% | 3.7% | 0.113 | 0.70 | 2.32 s |
| S1: base, best of 8 | 23.0% | 68.5% | 11.3% | 5.7% | 0.400 | 1.74 | 5.47 s |
| S2: distilled, 1 sample | 16.4% | 52.4% | 6.1% | 3.4% | 0.109 | 0.67 | 2.24 s |
| S3: distilled, best of 8 | 22.3% | 65.5% | 10.3% | 6.4% | 0.405 | 1.82 | 4.95 s |

The wait is measured on 100 of the test problems with one query in flight.

| Registered test | Estimate | 95% interval | Reading |
| --- | --- | --- | --- |
| Premise of H1: S1 minus S0, easy and medium | +10.8 points | +6.6 to +15.5 | holds |
| H1: gain of S2 minus half the gain of S1, easy and medium | −4.6 points | −8.3 to −1.3 | refuted |
| H2: GPU-seconds per solved problem, S1 minus S2 | +1.069 | +0.840 to +1.388 | supported |
| H3: gain from 8 samples, distilled minus base | −1.0 points | −3.4 to +1.2 | cannot tell |

**Sampling eight works and costs 3.54 times the GPU time.** The mean wait is 2.35 times as long (1.79 to 3.08). The public tests choose well: one of the eight candidates is correct on 24.3% of the problems, and the rule delivers a correct one on 23.0%. Most of the gain comes early: best of 2 passes 18.5% and best of 4 passes 21.4%.

**Distilling once left the pass rate where it was.** S2 passes 16.4% against 16.1% for S0, so H1 is refuted. The two controls read differently. The planned one, trained on replies drawn without looking at test results, passes 6.2%, which is 10.2 points below S2 (+6.5 to +14.2). 120 of its 678 single-sample replies were only the prompt's placeholder line, and its training data held one such reply among 1,592 examples. A second control, outside the plan, replaces that one example. It gives no placeholder replies and passes 15.9%: "no difference" from S2 (+0.4 points, −0.9 to +1.6). Read together, this run shows no gain from filtering the training replies by their tests.

**Distilling pays back only against best of 8.** The one-time cost is 1,322 GPU-seconds: 575 for sampling, 724 for training and 23 for the dev check.

| Pair | GPU-seconds per solved problem | Break-even, queries | 95% interval | Resamples with no break-even |
| --- | --- | --- | --- | --- |
| S2 against S1 | 0.67 against 1.74 | 7,557 | 6,052 to 10,228 | 0.0% |
| S2 against S0 | 0.67 against 0.70 | 238,637 | 52,502 to 2,807,923 | 24.9% |
| S3 against S1 | 1.82 against 1.74 | none | | 96.3% |

H2 is supported by its rule, but S0 already costs 0.70 GPU-seconds per solved problem with no training at all. S2 is cheaper than S1 because it samples once, and it solves fewer problems (16.4% against 23.0%). Counted in waiting time, S2 breaks even with S1 after 1,079 queries (793 to 1,738).

![GPU-seconds per solved problem against the number of queries answered, for the four strategies](runs/2026-12-04-eval-test/figures/break_even_gpu_seconds.svg)

**Whether the two add up is not settled.** Eight samples gain 1.0 points less on the distilled model, with an interval of −3.4 to +1.2, so H3 reads "cannot tell". Outside the registered test, the distilled model's eight candidates hold fewer distinct programs: 7.10 against 7.56 (−0.46, −0.59 to −0.34).

Three checks ran beside the test:

- **Ordinary tasks.** Distilling did no damage on EvalPlus, greedy pass@1: HumanEval+ 79.3% to 84.1% (+4.9 points, +0.6 to +9.1), MBPP+ 63.5% to 64.8% (+1.3, −1.3 to +4.0). Both benchmarks were published before the model, so this is a check for damage and not evidence of a gain on new problems.
- **4-bit against bf16.** The adapter is trained on 4-bit base weights and served on bf16 ones. On 30 dev problems it passes 25.6% and 26.7%: −1.1 points (−7.8 to +5.6), "cannot tell". Thirty problems cannot show a small difference.
- **Evaluators.** Our runner and LiveCodeBench's evaluator agree on all 24,160 candidates of the test session: 24,123 on the first run and the rest after running alone.

**What did not match the predictions.** Each session's `predictions.md` was written before its run. H1 was expected to read "cannot tell" and was refuted. The planned control was expected 3 to 9 points below S2 and came out 10.2 below. A query to the adapter was expected to cost 5% to 30% more than one to the base model; it cost 0.109 GPU-seconds against 0.113. The EvalPlus differences were expected within ±3 points on all four rows; HumanEval and HumanEval+ came out above that.

**Limits.** One model, one GPU, one training run per adapter and three sampling seeds. The three registered tests are not corrected for being three. Hard problems pass at 3.4% to 6.4% under every strategy, so the results speak mostly about easy and medium ones. Still open: reading by hand the candidates that pass every public test and fail a hidden one, 308 of 1,130 for the base model.

Every number above comes from a `summary.md` that a script builds from the run files: [test](runs/2026-12-04-eval-test/summary.md), [latency](runs/2026-12-05-latency/summary.md), [EvalPlus](runs/2026-12-05-evalplus/summary.md) and [weights check](runs/2026-12-05-weights-check/summary.md).

## Why self-distillation did not help

*Embarrassingly Simple Self-Distillation Improves Code Generation* (arXiv 2604.01193) fine-tunes models on their own unchecked samples and reports large gains on LiveCodeBench. A series of follow-up sessions asked why our verified version added nothing. Each has its own `predictions.md`, written before it ran.

| Question | What ran | Result |
| --- | --- | --- |
| Does the paper's gain reproduce? | The paper's released 4B checkpoint against its base model, at three token limits | −4.2 points at 4,096 tokens, +2.4 at 8,192, +5.5 at 12,288. With the paper's own evaluation code: +6.9 on v6, against +7.5 reported. The gain needs long replies. |
| Does the recipe work on our 3B model? | The paper's recipe, then six variants: reasoning, three temperatures, verified replies | No row reads "higher". Unchecked training costs about 2 points; verified training gives +0.4, "no difference". |
| Is it size or model type? | Qwen3-1.7B, a model built to think at length, gated on thinking against answering directly | +3.7, "cannot tell": only 24.8% of its replies finish thinking within the 8,192 tokens the card holds. Open. |
| Which training data moves the 3B model? | 5 training sets × 10 seeds, 50 adapters, 18 registered intervals | Its own rare verified successes: +1.5 points (+0.1 to +2.8) on 777 older problems, −2.4 (−5.7 to +0.4) on the 226 newer ones. Reference solutions: −12.2 points. |

Our reading: the paper's gain lives in long generations, which a 3B instruct coder does not write. What the 3B model learns from its own answers reweights problems it can already solve: up on older problems it may have seen, down on newer ones. The numbers come from the sessions' `summary.md` files: [token limits](runs/2026-12-07-ssd-official-fix/2026-12-07-ssd-budget/summary.md), [paper's code path](runs/2026-12-07-ssd-paper-protocol/summary.md), [recipe](runs/2026-12-07-ssd-official-fix/2026-12-07-ssd-recipe/summary.md), [1.7B gate](runs/2026-12-11-ssd-think-1p7b/summary.md), [training data study](runs/2026-12-12-ssd-supervision-3b/main/summary.md) and its [exploratory analyses](runs/2026-12-12-ssd-supervision-3b/exploratory/summary.md). [runs/2026-12-10-ssd-3b-record.md](runs/2026-12-10-ssd-3b-record.md) records stages 5 to 8 and the training data study.

## Code structure

| Path | What it holds |
| --- | --- |
| `nacre/data/` | Readers for LiveCodeBench and APPS, and the dev, test and practice splits |
| `nacre/execute.py`, `nacre/official.py` | The sandboxed test runner and the wrapper around LiveCodeBench's own evaluator |
| `nacre/serve.py`, `nacre/gen.py`, `nacre/prompts.py`, `nacre/extract.py` | The vLLM server, sampling client, prompts and code extraction |
| `nacre/select.py` | The best-of-8 rule: choose by the public tests |
| `nacre/distill/` | Sampling, test filtering and QLoRA training for self-distillation |
| `nacre/pilot.py`, `nacre/eval_dev.py`, `nacre/eval_test.py`, `nacre/latency.py` | One runner per stage of the main study, each with a `*_summary.py` that writes its `summary.md` |
| `nacre/analyze.py` | The test session's summary: pass rates, the registered tests, break-even points |
| `nacre/cost.py`, `nacre/freeze.py` | Timing of each job, and the frozen configuration the test split runs from |
| `scripts/` | Fetching, smoke checks, figures, and one runner and summary per follow-up session (`ssd_*`) |
| `configs/` | Pinned revisions and settings: `pilot.yaml`, `frozen.yaml`, one file per follow-up session |
| `runs/` | One directory per session: `predictions.md`, the plan, `env.txt`, per-cell sample files and `summary.md` |
| `tests/` | Unit tests, `make test` |

## Requirements

Python 3.12 and the pinned packages in [requirements.txt](requirements.txt), installed by `make env`:

| Package | Version | Used for |
| --- | --- | --- |
| vllm | 0.34.0 | serving the model and its adapters |
| torch | 2.14.0 | training and next-token measurements |
| transformers | 5.22.2 | models and tokenizers |
| peft | 0.22.0 | LoRA adapters |
| trl | 1.19.0 | supervised fine-tuning |
| bitsandbytes | 0.50.2 | 4-bit base weights for QLoRA |
| accelerate | 1.16.0 | training |
| datasets | 5.2.0 | LiveCodeBench and APPS |
| huggingface-hub | 2.5.0 | downloads at pinned revisions |
| openai | 3.62.2 | client for vLLM's OpenAI-compatible API |
| numpy | 2.3.5 | bootstrap intervals |
| pyyaml | 6.0.4 | plans and configs |
| pytest | 9.2.0 | unit tests |

EvalPlus 0.3.1 runs in a second environment ([requirements-evalplus.txt](requirements-evalplus.txt), `make evalplus-env`) because it needs other versions of the libraries. Outside Python: an NVIDIA GPU with 16 GB, `uv`, and `bwrap` for the sandbox.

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

One target per stage, in the order a study runs them:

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
make rehearse-weights-check  # the weights check on the problems of the test rehearsal
make weights-check SESSION=runs/<date>-weights-check EVAL_DEV=runs/<date>-eval-dev  # the adapter on 4-bit against bf16 base weights
make evalplus-env       # a second environment: EvalPlus needs other versions of the libraries
make rehearse-evalplus  # the EvalPlus check on a dozen tasks of each benchmark
make evalplus SESSION=runs/<date>-evalplus  # greedy pass@1 of the base and the distilled model on HumanEval+ and MBPP+
.venv/bin/python scripts/figures.py --test-session runs/<date>-eval-test --latency-session runs/<date>-latency  # the two break-even figures
```

Needs: Linux, an NVIDIA GPU with 16 GB and a current driver, [`uv`](https://docs.astral.sh/uv/), `bwrap`, and about 30 GB of disk. The server starts only while about 11 GB of the card is free. `inkscape` is optional and adds PDF copies of the figures. Revisions of the model, the datasets and the evaluator are pinned in [configs/pilot.yaml](configs/pilot.yaml).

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
| 7 | Freeze, test runs, latency runs, EvalPlus | Done |
| 8 | Statistics, break-even, figures | Done |
| 9 | Report | Drafted |
| 10 | Follow-up: why self-distillation did not help | Done; the size-or-type question is open |

Departures from the plan:

- Training uses one sequence per step with 16 steps accumulated, because four sequences of 2,048 tokens do not fit in 16 GB.
- No stop sequence is sent, where LiveCodeBench's own vLLM runner stops at `###`; the pilot counts the replies that this would have cut.
- The cost of a single sample comes from timing-only jobs that send the problems eight times. A job of test size took 1.43 times as long per request as a longer one, which is more than the 10% tolerance.
- The second control is outside the plan and is labelled so wherever it appears.
- EvalPlus's evaluator runs inside `bwrap` without network, not in the container image EvalPlus suggests.

After this study, nacre is meant to run the same measurements on other local models. The first step is a serving interface that does not assume vLLM; it is not started.

## License

The code is under Apache-2.0. The base model is under the `qwen-research` license, which is non-commercial; any adapter or training set published from this project carries the same restriction.
