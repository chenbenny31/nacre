"""Desktop chat with shared memory and isolated project context across local runtimes."""

import contextlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from nacre import learning, machine, memory, planning, project, qwen4
from nacre.repo_bench import retrieve

CODER = "Qwen/Qwen2.5-Coder-3B-Instruct"
REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
CONTEXT = 8192


def weights(offline):
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    required = ("config.json", "tokenizer.json", "tokenizer_config.json",
                "model.safetensors.index.json", "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors")
    paths = [try_to_load_from_cache(CODER, name, revision=REVISION) for name in required]
    if all(isinstance(path, str) and Path(path).is_file() for path in paths):
        return Path(paths[0]).parent
    if offline or not sys.stdin.isatty():
        raise RuntimeError("The local model is missing. Run nacre interactively once to download it.")
    try:
        consent = input("Download Qwen2.5 Coder 3B (about 6.2 GB) from Hugging Face? [y/N] ")
    except EOFError:
        consent = ""
    if consent.strip().lower() not in ("y", "yes"):
        raise RuntimeError("Download skipped.")
    return Path(snapshot_download(CODER, revision=REVISION, token=False,
                                  allow_patterns=["*.json", "*.txt", "*.safetensors", "LICENSE"]))


def placement(inventory, prefs):
    budget = planning.preview(inventory, prefs)
    chosen = budget["profiles"][budget["profile"]]
    host = chosen["host"]
    if not host:
        raise RuntimeError("Cannot measure available RAM. Check Linux memory limits.")
    # Estimated allowance for bfloat16 inference, a short KV cache and a small adapter.
    minimum = 9 * planning.GIB
    cards = sorted(chosen["gpus"], key=lambda g: -g["budget_bytes"])
    for card in cards:
        if card["budget_bytes"] >= minimum and host["budget_bytes"] >= 3 * planning.GIB:
            return card
    if host["budget_bytes"] >= minimum:
        return None
    raise RuntimeError("The local model needs about 9 GiB in a single memory pool. "
                       "Close other applications and try again.")


def generate(model, tokenizer, messages, max_tokens, show):
    import torch
    from transformers import TextStreamer

    class Stream(TextStreamer):
        first_token = first_answer = None

        def put(self, value):
            if not self.next_tokens_are_prompt and self.first_token is None:
                self.first_token = time.monotonic()
            super().put(value)

        def on_finalized_text(self, text, stream_end=False):
            if text:
                if self.first_answer is None:
                    self.first_answer = time.monotonic()
                show(text)

    start = time.monotonic()
    # Keep the current request intact. Remove oldest pairs only from the request copy.
    while True:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
        length = inputs.input_ids.shape[-1]
        if length + max_tokens <= CONTEXT or len(messages) <= 1:
            break
        messages = messages[2:]
    limit = min(max_tokens, CONTEXT - length)
    if limit < 1:
        raise ValueError("The current message exceeds the local context window.")
    stream = Stream(tokenizer, skip_prompt=True, skip_special_tokens=True)
    with torch.inference_mode():
        tokens = model.generate(**inputs.to(model.device), max_new_tokens=limit, do_sample=False,
                                streamer=stream, pad_token_id=tokenizer.eos_token_id)[0, length:]
    end = time.monotonic()
    answer = tokenizer.decode(tokens, skip_special_tokens=True)
    return answer, dict(finish_reason="length" if len(tokens) == limit else "stop",
                        first_token_seconds=stream.first_token - start if stream.first_token else None,
                        first_answer_seconds=stream.first_answer - start if stream.first_answer else None,
                        seconds=end - start, completion_tokens=len(tokens))


class Session:
    def __init__(self, args):
        self.args = args
        self.server = None
        self.worker = self.trial = self.index = self.model = None

    def _startup_coder(self, prefs):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            path = weights(self.args.offline)
        except ImportError as exc:
            raise RuntimeError("Install the local runtime once with pip install -e '.[local]' "
                               "or use nacre chat with a running server.") from exc
        torch.set_num_threads(min(2, torch.get_num_threads()))
        # A model download can take a while. Check live memory afterwards and respect
        # CUDA_VISIBLE_DEVICES even when nvidia-smi can see additional devices.
        inventory = machine.detect(Path.cwd())
        devices = {}
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            if props.major >= 8:
                devices[str(props.uuid).removeprefix("GPU-").lower()] = (i, props.total_memory)
        cards = tuple(g for g in inventory.gpus if g.uuid.removeprefix("GPU-").lower() in devices)
        card = placement(replace(inventory, gpus=cards), prefs)
        device = "cpu"
        if card:
            i, total = devices[card["uuid"].removeprefix("GPU-").lower()]
            device = f"cuda:{i}"
            torch.cuda.set_per_process_memory_fraction(min(1.0, card["budget_bytes"] / total), i)
        print(f"Loading {CODER} on {device}.", file=sys.stderr)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": device}, local_files_only=True,
            use_safetensors=True).eval()
        self.worker = learning.IdleWorker(card["uuid"] if card else None)

    def _start(self):
        prefs = {} if self.args.no_memory else memory.read()
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if self.args.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        snapshot = None
        if not (self.args.no_project or self.args.no_memory):
            try:
                snapshot = project.current(Path.cwd())
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(f"Skipping project context ({type(exc).__name__}).", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=1) as pool:
            docs = None
            if snapshot and snapshot.libraries and not self.args.offline:
                print("Checking public Python docs for " + ", ".join(snapshot.libraries) + ".",
                      file=sys.stderr)
                docs = pool.submit(project.references, snapshot)
            if self.args.model == "qwen4":
                self.server = qwen4.Desktop(auto_tune=not (self.args.no_memory or self.args.no_tune))
                self.server.start(prefs, self.args.offline, self.args.max_tokens)
            else:
                self._startup_coder(prefs)
            references = docs.result() if docs else []
        if snapshot:
            self.index = retrieve.Index(snapshot.chunks + references)
            print(f"Using {len(snapshot.chunks)} project functions at {snapshot.commit[:8]} "
                  f"and {len(references)} public references.", file=sys.stderr)
            if not self.args.no_training and not self.server:
                self._learn(snapshot, references)

    def _learn(self, snapshot, references):
        train, held_out = learning.examples(snapshot.chunks, references)
        if not train:
            print("Too few distinct functions for an adapter. Using retrieval.", file=sys.stderr)
            return
        try:
            self.trial = learning.Trial(self.model, self.tokenizer, train, held_out,
                                        snapshot.directory(REVISION))
        except (ImportError, ValueError, OSError, RuntimeError) as exc:
            print(f"Skipping adapter training ({type(exc).__name__}).", file=sys.stderr)
            return
        self.model = self.trial.model
        if self.trial.active:
            print("Loaded the saved project adapter.", file=sys.stderr)
        else:
            print("Project learning will run while idle.", file=sys.stderr)
            self.worker.start(self.trial.step)

    def context(self, prompt, content):
        if self.model is None and self.server is None:
            self._start()
        return project.augment(self.index, prompt, content) if self.index else content

    def complete(self, body, show):
        if self.server:
            return self.server.complete(body, show)
        with self.worker.foreground():
            with self.trial.for_chat() if self.trial else contextlib.nullcontext():
                return generate(self.model, self.tokenizer, body["messages"], body["max_tokens"], show)

    def close(self):
        if self.server:
            self.server.close()
        if self.worker:
            self.worker.close()
