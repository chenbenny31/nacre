<h1 align="center">
  <img src="assets/nacre-logo.svg" alt="Nacre" width="760">
</h1>

<p align="center">
  <strong>An open-source platform that automatically configures and runs local LLMs on your hardware.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#models-and-engines">Switching demo</a> ·
  <a href="#try-it-without-a-gpu">Try it without a GPU</a> ·
  <a href="#benchmarks--experiments">Benchmarks</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

## Overview

Type `nacre` to start a local assistant. Nacre checks available memory, tunes the CPU/GPU split within your hardware profile and starts the server. It saves preferences from your chats on your device.

**Switch the model, the inference engine, or both.** Qwen4-35B-A3B on llama.cpp is the default. Use `nacre chat` with any compatible pairing served locally. [Watch one preference follow you across two engines and two models.](#models-and-engines)

The [roadmap](#roadmap) includes automatic profile and engine selection, long-term memory and quiet background fine-tuning on local data.

## How it differs

Open a video editor and the next launch of `nacre` considers a different set of configurations. These simulations use the default model, a 16 GiB GPU, 60 of 64 GiB RAM available, the `balanced` profile and no saved timings.

| Simulated launch | Free VRAM | Nacre's VRAM budget | Layers with experts on the CPU |
| --- | ---: | ---: | --- |
| Idle desktop | 16 GiB | 12 GiB | 22, 25 or 28 of 40 |
| Video editor open | 10 GiB | 9.5 GiB | 28, 31 or 34 of 40 |

Nacre uses [precomputed weight sizes](runs/2026-12-15-qwen4-profiles/layout.json) to find splits that fit. With the editor open, two options drop out. Moving work to the CPU frees VRAM but can slow down replies.

For the default deployment, Nacre budgets both VRAM and RAM, times candidate splits and saves the results. It disables [llama.cpp's `--fit`](https://github.com/ggml-org/llama.cpp/blob/b13269/tools/server/README.md#common-params) to preserve the measured split. A head-to-head speed comparison is pending.

## Key Findings

- **vLLM delivered a median aggregate throughput of 4,670 output tokens/s.** On one RTX 5070 Ti, [all three runs](runs/2026-12-04-timing-repeat/summary.md#concurrency-of-8-sample-jobs) of Qwen2.5-Coder-3B-Instruct used a 256-sequence cap and recorded zero preemptions.
- **The 8 GiB VRAM budget retained 75% of the fastest configuration's speed.** In short tests on one RTX 5070 Ti, peak VRAM fell from 11.99 to 7.35 GiB and median generation speed from 72.3 to 54.0 tokens/s.
- **Generation slowed by 58% while peak VRAM held at 7.55 GiB.** In a separate run, disk reads rose from 10.91 to 330.64 GiB between the first and eighth requests.

## Architecture

<picture>
  <source media="(max-width: 680px)" srcset="assets/nacre-architecture-mobile.svg">
  <img src="assets/nacre-architecture.svg" width="900" alt="Nacre uses a hardware profile, free memory and local timings to configure managed inference. It applies personal preferences from local storage across compatible models and engines.">
</picture>

Your hardware profile guides automatic setup. Nacre includes your saved terms and style preferences in each new chat, even when you switch models or engines.

## Design Decisions

1. **Leave room for other apps.** The [planner](nacre/planning.py) defaults to `balanced` and recalculates usable memory at launch. On the example desktop, that allows up to 12 GiB VRAM and 40 GiB RAM.
2. **Measure the wait.** Without saved timings, Nacre can test up to three splits with three warm replies each. It [estimates the time for 128 tokens](nacre/tuning.py) including the wait for the first visible token.
3. **Save VRAM at similar speeds.** Among splits meeting the 30 tokens/s target, Nacre minimizes peak VRAM within 5% of the shortest estimated wait. If none qualify, it favors the fastest generation.

## Quick Start

### Start a local assistant

The default deployment was tested with Python 3.12, Linux x86-64, an NVIDIA GPU and a systemd user session.

```bash
git clone https://github.com/chenbenny31/nacre.git
cd nacre
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
nacre
```

On your first message, Nacre asks before downloading the [default weights and runtime](catalog/qwen4-35b-a3b-q4_k_m.json). The weights take 32.9 GB. Press Ctrl-D to stop the managed server. Already running a server? Skip the download with `nacre chat`.

Compare `nacre plan` with `nacre plan --profile minimal` to see how much memory each profile leaves for other apps. Neither command loads a model.

### Models and engines

Use `nacre chat --port 8230 --model qwen3` with a local OpenAI-compatible streaming server such as llama.cpp, vLLM or SGLang. Set `--port` to pick the server and `--model` to pick a model it serves.

**CPU demo.** We told Nacre once that Pearl was an orange bicycle. We switched Qwen2.5-Coder-3B-Instruct from Transformers to llama.cpp, then switched models to Qwen3-1.7B. Both answered “What color is Pearl?” in fresh chats.

<picture>
  <source media="(max-width: 680px)" srcset="assets/nacre-switch-mobile.gif">
  <img src="assets/nacre-switch.gif" width="900" alt="After the engine switch, Qwen2.5 answers Orange. Qwen3 answers Pearl is orange. With memory off, Qwen3 answers Pearl.">
</picture>

<details>
<summary>Run the demo and compare with memory off</summary>

Install the Transformers runner with `python -m pip install -e '.[local]'`. For llama.cpp, put GGUF copies of Qwen2.5-Coder-3B-Instruct and Qwen3-1.7B in `models/` as `coder-3b.gguf` and `qwen3.gguf`. Start the server in a separate terminal.

```bash
llama-server --models-dir ./models --models-max 1 --host 127.0.0.1 --port 8230 \
  --device none -ngl 0 --fit off --no-op-offload --no-webui --no-warmup \
  --ctx-size 1024 --parallel 1 --threads 2 --threads-batch 2 --reasoning off --temp 0 --jinja
```

Run the four chats in a subshell with a temporary preference store. The first chat uses Transformers and may prompt for a separate weight download.

```bash
(
  state=$(mktemp -d) || exit 1
  export XDG_STATE_HOME="$state" CUDA_VISIBLE_DEVICES=""
  nacre --model coder-3b --no-project 'By Pearl I mean my orange bicycle. Just say OK.'
  nacre chat --port 8230 --model coder-3b 'What color is Pearl? One word.'
  nacre chat --port 8230 --model qwen3 'What color is Pearl? One word.'
  nacre chat --port 8230 --model qwen3 --no-memory 'What color is Pearl? One word.'
)
```

We got `OK.`, `Orange`, `Pearl is orange.` and `Pearl.` Nacre supplied the saved term until we disabled memory for the last request. The replay skips loading logs and shortens pauses.

</details>

### Personalization and hardware profiles

Tell Nacre “I prefer short answers.” It saves that preference locally across chats. Run `nacre memory` to review preferences or add `--no-memory` to skip them for a session.

From `balanced`, enter `/feedback desktop-lag` in chat to save `minimal` for the next launch. Run `nacre memory set profile balanced` to switch back. Check response times with `nacre --stats`.

### Working in a project

In Python repositories, Nacre can retrieve committed functions and fetch public documentation for up to two standard library modules. This reveals the module names. Use `--no-project` to skip repository access or `--offline` to use cached assets without online lookups.

With `coder-3b`, Nacre can start [training a LoRA adapter](nacre/learning.py) after 30 seconds of idle chat. It yields to new messages and activates the adapter only if prediction loss falls on held-out code. Use `--no-training` to skip it.

### Try it without a GPU

From the checkout, replay 936 recorded replies across 156 Python tasks using only the Python 3.12 standard library.

```bash
python3.12 -m nacre bench --from-run runs/2026-12-16-repo-final --dedicated-gpu
```

The replay reads [saved outcomes](runs/2026-12-16-repo-final/results.csv) and downloads nothing. GPU time per pass assumes the original requests ran sequentially on one dedicated GPU.

<details>
<summary>Watch the offline replay</summary>

![Terminal replay showing pass rate, latency and estimated GPU time per pass with and without repository retrieval](assets/nacre-replay.gif)

</details>

## Benchmarks / Experiments

### How much GPU memory can you free?

The [placement study](runs/2026-12-15-qwen4-profiles/summary.md) tested one pairing, Qwen4 Q4_K_M on llama.cpp b13269, with a 32,768-token context and a 2,048-token output limit. Each row covers the same three warm prompts. Both memory limits changed between rows.

| VRAM / RAM limits | Layers with CPU experts | Peak VRAM | Median decode speed |
| --- | ---: | ---: | ---: |
| 12.55 / 44.18 GiB | 21 | 11.99 GiB | 72.3 tokens/s |
| 12 / 32 GiB | 22 | 11.57 GiB | 67.1 tokens/s |
| 8 / 16 GiB | 32 | 7.35 GiB | 54.0 tokens/s |

One [request](runs/2026-12-15-qwen4-profiles/requests.csv) per row reached the output limit before producing a visible answer. The [startup logs](runs/2026-12-15-qwen4-profiles/attempts.csv) flag one incomplete memory sample in the first row.

### What happens when the server stays up?

A [second experiment](runs/2026-12-23-constrained-check/summary.md) kept the 8/16 GiB split on one server and replayed eight previously truncated requests with a 40,960-token context and a 32,768-token output limit. Three still reached the limit.

| Request | Decode speed | Disk reads | Peak host memory excluding mapped files |
| --- | ---: | ---: | ---: |
| First | 63.6 tokens/s | 10.91 GiB | 0.94 GiB |
| Fourth | 57.1 tokens/s | 24.79 GiB | 3.58 GiB |
| Eighth | 26.5 tokens/s | 330.64 GiB | 7.76 GiB |

Growing host memory use may have left less RAM for mapped weights. The [request logs](runs/2026-12-23-constrained-check/requests.csv) cover one ordering, so the cause remains open. The experiment used llama.cpp's default prompt cache. Nacre disables it on the managed server.

## Limitations

- Automatic placement tuning currently targets the managed llama.cpp deployment. With `nacre chat`, you start the engine and serve a supported model. The stream must end with `[DONE]`. Our `transformers serve` test omitted that marker, so the demo uses Transformers in process.
- On the simulated 16 GiB GPU and 64 GiB desktop, `minimal` allows 16 GiB of RAM. With its startup reserve, the planner requires 16.5 GiB for the default model and rules out the split used in the [eight-request test](runs/2026-12-23-constrained-check/predictions.md).
- Nacre retries some CUDA startup failures. If the operating system kills the server to free memory, Nacre can try the same split again on restart.
- Background training currently supports only `coder-3b`. Lower prediction loss on a few examples doesn't establish better answers in chat.

## Roadmap

### Automatic deployment

- [x] Choose a CPU/GPU split within your profile using available memory and local timings.
- [x] Switch compatible models and engines through local servers while retaining personal preferences.
- [ ] Automatically select a precomputed profile for your hardware and workload, then validate it locally on PCs and Apple Silicon Macs.
- [ ] Automatically select and launch a compatible model, quantization, context size, KV cache configuration and inference engine.

### Adapting to changing workloads

- [x] Recheck memory at launch and retry a lighter split after GPU allocation failures.
- [ ] Detect sustained slowdowns and switch to a better measured configuration.
- [ ] Remember out-of-memory failures across restarts and recover with a safer profile.
- [ ] Use NVIDIA Nsight to trace stalls during long sessions.

### Personalization and background training

- [x] Learn preferences from chat and share them across models on the same device.
- [x] Train a project adapter during idle time with `coder-3b`.
- [ ] Add searchable long-term memory with separate personal and project histories you can review and delete.
- [ ] Automatically fine-tune more models on local data you select. Respect power limits, pause when the desktop gets busy and test updates before enabling them.

## Documentation

- [Backend interfaces](nacre/backends/) · [Local streaming client](nacre/backends/openai_compatible.py) · [Chat preferences](nacre/feedback.py) · [Project context](nacre/project.py)
- [Repository benchmark](nacre/repo_bench/) · [Retrieval results](runs/2026-12-16-repo-final/summary.md) · [Sampling versus fine-tuning](runs/2026-12-04-eval-test/summary.md)
- [vLLM KV cache sweep on a 3B model](runs/2026-12-04-timing/summary.md) · [Throughput and preemption results](runs/2026-12-04-timing-repeat/summary.md)
- [Apache 2.0 code license](LICENSE) · Model cards for [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen2.5 Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)
