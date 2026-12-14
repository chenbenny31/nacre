# nacre

nacre measures what actually makes a small code model better when everything runs on your own GPU. The first study puts two ideas side by side on one 16 GB card: sampling several answers each time you ask, or fine-tuning the model once on its own solutions that passed their tests. Every strategy is scored on LiveCodeBench problems published after the model was, so the model cannot have seen them during training.

*Nacre is mother-of-pearl: a lining the animal builds from its own material, one thin layer over the last.*

## What we found

**Sampling eight answers works; self-distillation does not.** On 226 new contest problems, `Qwen2.5-Coder-3B-Instruct` passes 16.1% with one answer. Writing eight answers and delivering one that passes the problem's public examples raises that to 23.0%, at 3.54 times the GPU time per query. Fine-tuning the model once on its own passing solutions leaves it at 16.4%.

| Strategy | Pass rate | Easy | Medium | Hard | GPU-seconds per query |
| --- | --- | --- | --- | --- | --- |
| Base model, 1 answer | 16.1% | 51.8% | 5.2% | 3.7% | 0.113 |
| Base model, best of 8 | 23.0% | 68.5% | 11.3% | 5.7% | 0.400 |
| Self-distilled, 1 answer | 16.4% | 52.4% | 6.1% | 3.4% | 0.109 |
| Self-distilled, best of 8 | 22.3% | 65.5% | 10.3% | 6.4% | 0.405 |

The one-time training cost pays back against best of 8 after 7,557 queries. That saving comes only from answering once, which the base model does just as cheaply without any training.

**Why self-distillation did not help here, when a paper says it should.** *Embarrassingly Simple Self-Distillation Improves Code Generation* (arXiv 2604.01193) reports large gains from training a model on its own unchecked samples. We followed that up in a series of sessions:

| Question | Result |
| --- | --- |
| Does the paper's gain reproduce? | Yes, with its own 4B checkpoint, but only when replies may run long: −4.2 points at 4,096 tokens, +2.4 at 8,192, +5.5 at 12,288. With the paper's evaluation code: +6.9 on its v6 split, against +7.5 reported. |
| Does its recipe help our 3B model? | No. The recipe and six variants (reasoning traces, three temperatures, verified replies) never came out higher than the base model. |
| Which training data moves the 3B model? | Little does. In 50 adapters across 5 training sets, the model's own rare successes gave +1.5 points on older problems it may have seen and −2.4 on newer ones. Reference solutions cost 12.2 points. |
| Is it model size or model type? | Still open. A 1.7B model built to think at length needs more context than a 16 GB card holds. |

Our reading: the paper's gain lives in long generations, and a small instruct coder doesn't write long ones. What the 3B model learns from its own answers mostly reweights problems it can already solve.

Every number above comes from a `summary.md` that a script builds from the run files: the [test run](runs/2026-12-04-eval-test/summary.md), [token limits](runs/2026-12-07-ssd-official-fix/2026-12-07-ssd-budget/summary.md), the [paper's evaluation code](runs/2026-12-07-ssd-paper-protocol/summary.md), the [training data study](runs/2026-12-12-ssd-supervision-3b/main/summary.md) and its [exploratory analyses](runs/2026-12-12-ssd-supervision-3b/exploratory/summary.md). [runs/2026-12-10-ssd-3b-record.md](runs/2026-12-10-ssd-3b-record.md) tells the follow-up in order.

![GPU-seconds per solved problem against the number of queries answered, for the four strategies](runs/2026-12-04-eval-test/figures/break_even_gpu_seconds.svg)

## Where nacre is going

The study is the first use of a bigger tool: **a local platform for running and training small models on your own machine**, aimed at people who are not ML engineers. Planned, not built yet:

- **You state a resource cap and a model; nacre does the rest.** `nacre init` proposes a model and a compression level, shows the memory and disk it will use, and sets up serving. Anything more detailed goes in a config file.
- **A short catalog of current small models**, not any checkpoint off the internet, so each one is tested before it is offered.
- **Training on your own material**, starting with code: your own data or a repository you point it at, always measured against a baseline with no training, because this study showed that tuning often doesn't help.
- **Serving engines behind one interface:** vLLM now, SGLang later, and llama.cpp for models too large for the card.
- **Platforms:** Linux with an NVIDIA card first, macOS on Apple Silicon second.

The measurement habits stay: predictions written before a run, held-out problems, and an interval on every claim.

## How the study is kept honest

- **Tests the model's choice never sees.** Choosing among eight answers uses only the public examples. The final score uses every test, public and hidden, run by LiveCodeBench's own evaluator after the choice is saved.
- **New problems only.** Training problems come from APPS. Test problems are from contests held after the model's release, and their statements are checked for duplicates against the training set.
- **Decided before the run.** Each session's `predictions.md` fixes the question, the comparisons and the expected values before any data. The test set ran once: a registry refuses to rerun a finished cell.
- **Readings with intervals.** Every difference is a paired bootstrap over problems with a 95% interval. "Higher" or "lower" needs the interval clear of zero, "no difference" needs it inside ±3 points, and anything else reads "cannot tell".
- **Generated code runs in a sandbox** (`bwrap`, no network, memory cap, per-test timeout).

## Usage

```bash
make env      # Python 3.12 venv with the pinned packages
make fetch    # model, datasets and the LiveCodeBench evaluator at pinned revisions (about 11 GB)
make smoke    # a few training steps, then serve and sample, to check the setup
make splits   # dev, test and APPS problem lists
make test     # unit tests
```

The main study runs one `make` target per stage: `pilot`, `sample-train`, `filter`, `train`, `eval-dev`, `freeze`, `eval-test`, `analyze`, `latency`. Each has a `rehearse-*` twin that runs the same code on a dozen problems first. The follow-up sessions each have a runner and a summary script in `scripts/ssd_*`.

## Code structure

| Path | What it holds |
| --- | --- |
| `nacre/data/` | LiveCodeBench and APPS readers, and the problem splits |
| `nacre/execute.py`, `nacre/official.py` | The sandboxed test runner, and the wrapper around LiveCodeBench's evaluator |
| `nacre/serve.py`, `nacre/gen.py`, `nacre/prompts.py`, `nacre/extract.py` | The vLLM server, sampling client, prompts and code extraction |
| `nacre/select.py` | Best of 8: choose by the public tests |
| `nacre/distill/` | Sampling, test filtering and QLoRA training |
| `nacre/pilot.py`, `nacre/eval_dev.py`, `nacre/eval_test.py`, `nacre/latency.py` | One runner per stage, each with a summary script |
| `nacre/analyze.py`, `nacre/cost.py` | Registered tests and break-even points, and timing of each job |
| `scripts/` | Downloads, smoke checks, figures, and the follow-up sessions (`ssd_*`) |
| `configs/` | Pinned revisions and settings for every session |
| `runs/` | One directory per session: predictions, plan, environment, samples and `summary.md` |
| `tests/` | Unit tests |

## Requirements

Linux, an NVIDIA GPU with 16 GB, [`uv`](https://docs.astral.sh/uv/), `bwrap`, and about 30 GB of disk. Python 3.12 with the versions pinned in [requirements.txt](requirements.txt): vllm 0.34.0, torch 2.14.0, transformers 5.22.2, peft 0.22.0, trl 1.19.0, bitsandbytes 0.50.2, accelerate 1.16.0, datasets 5.2.0, huggingface-hub 2.5.0, openai 3.62.2, numpy 2.3.5, pyyaml 6.0.4, pytest 9.2.0. EvalPlus 0.3.1 needs other library versions, so it gets its own environment ([requirements-evalplus.txt](requirements-evalplus.txt), `make evalplus-env`).

## License

The code is under Apache-2.0. The base model is under the `qwen-research` license, which is non-commercial; any adapter or training set published from this project carries the same restriction.
