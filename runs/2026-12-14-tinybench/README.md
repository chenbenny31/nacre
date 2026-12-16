# Nacre tiny repository benchmark

A review artifact for the local Nacre checkout at e48794a. No changes to the working tree are required.

## What the scores mean

* Eight training functions are from commit 0a24008. All eight evaluation functions come from modules absent at that revision and present by e48794a. This is a handpicked chronological split from one Python repository.
* The training side supplies both supervised pairs and the retrieval index. Retrieval picks one example by overlap of words of four or more letters with the task description and signature. It never retrieves the later code.
* Prompts contain a signature, written requirement, available imports and a public example. The grading file contains the original functions and adapted assertions from tests/test_eval_dev.py, test_analyze.py, test_latency.py and test_weights_check.py. Module qualifiers, fixtures and helper assertions are adapted to evaluate one function in isolation. The prompt generator and retrieval index exclude hidden tests and target bodies.
* Each model gets its own rank-16 QLoRA adapter on eight pairs, two epochs, eight updates. Greedy decoding and two sampled replies at temperature 0.6 run with the adapter disabled or enabled, with or without the retrieval example. We compare the one greedy answer with the first of three that passes the public example. When all three fail we fall back to the first. All candidate selection precedes hidden scoring.
* Auto simulates trying greedy answers across the four configurations in order, then first samples and second samples. It stops at the first visible pass. A small example can accept an incorrect answer. This is an exploratory check. All replies were generated in batches, so the simulated number of attempts cannot establish a speed improvement.
* Each task counts once. In results.csv, per-task entries show the greedy and selected indicators separated by a slash. Times are for a 24-reply batch configuration. Peak memory is reported via PyTorch maximum allocated CUDA bytes including the model and adapter, excluding other users, CUDA context and allocator reserves. It cannot certify a deployment memory cap.
* A single task changes a score by 12.5 points. This can find obvious problems, but cannot verify the two-point quality requirement in Nacre. The test set has now been used, so future tuning needs fresh held-out functions. Keep native workload latency, actual adapter compatibility, cutoffs and memory checks separate.

## Replay from the Nacre repository root

Use the original Linux environment, Bubblewrap and the Python 3.12 environment in .venv. Extract the zip outside the repo. Set T to the extracted tinybench directory. Keep outputs private. Only use known model servers.

    .venv/bin/python "$T/verify.py"
    .venv/bin/python "$T/grade.py" --audit
    .venv/bin/python "$T/grade.py"

The grader runs generated Python in a separate offline Bubblewrap namespace, with a temporary working directory and read-only runtime libraries. No project or home directory is mounted. The process must have access to user namespaces. The audit checks that references pass and stubs and representative incorrect implementations fail. The commands above require no model downloads or training.

To regenerate the split, run tasks.py with the same cwd and commit history. For a fresh GPU reproduction create a new empty directory and copy only the top-level Python scripts there. Run tasks.py, then run.py, then grade.py in that directory by file path while keeping the Nacre root as cwd. The driver uses the three locally cached Qwen checkpoints offline. It skips finished model directories. Adapter weights are intentionally omitted from this archive. Training logs and raw generations are included.

## Other models

serve_bench.py can query a model that is already running on localhost via the OpenAI-compatible chat endpoint. It never starts a server, changes the catalog or downloads weights. The served model ID must match the server configuration. A served adapter is optional. Only supply one trained on this exact training half. Example with shell variables for your existing server:

    .venv/bin/python "$T/serve_bench.py" --label trial1 --model "$MODEL_ID" --port 8000 --tokens 384
    .venv/bin/python "$T/grade.py"

This runs 48 requests for a model with no adapter, or 96 with --adapter ID. Use a fresh label per configuration. The runner assumes the server separates reasoning and answer text. Check that the server honors the requested template, seed, token limits, sampling and reasoning settings. For a thinking model, size the reply cap on separate development prompts first. Keep jobs with different limits, templates, decoding profiles and engines distinct. The localhost code path was tested with simulated responses only.

## Scope of automation

The pilot automatically runs all combinations of retrieval, supervised adaptation and public-test sampling described above. It uses BF16 evaluation, KV caching, SDPA and batching. It does not infer quality from the fastest decoding speed. It cannot search uninstalled engines, unsupported adapter formats or arbitrary quantizations. The larger deployment search belongs in Phase 0 and E1–E3. The benchmark never chooses a default from its hidden scores.
