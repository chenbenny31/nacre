"""A bounded, repo-specific LoRA trial on the same model used for foreground chat."""

import contextlib
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

IDLE_SECONDS = 30
MIN_GAP_SECONDS = 15
MAX_TOKENS = 128
MAX_STEPS = 8


def quiet(gpu: str | None) -> bool:
    """Require fresh telemetry before each GPU operation. Missing readings defer work."""
    if gpu is None:
        return True
    try:
        result = subprocess.run([
            "nvidia-smi", "-i", gpu, "--format=csv,noheader,nounits",
            "--query-gpu=temperature.gpu,utilization.gpu,power.draw,power.limit,memory.free",
        ], capture_output=True, text=True, timeout=2, check=True)
        temp, busy, watts, limit, free = map(float, result.stdout.strip().split(","))
        return (0 <= temp < 65 and 0 <= busy < 20 and 0 <= watts < limit * 0.4
                and free >= 2048)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


class IdleWorker:
    """One foreground turn can wait for at most one in-flight microstep."""

    def __init__(self, gpu: str | None):
        self.gpu = gpu
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.busy = threading.Event()
        self.deadline = time.monotonic() + IDLE_SECONDS
        self.thread = None

    @contextlib.contextmanager
    def foreground(self):
        self.busy.set()
        with self.lock:
            try:
                yield
            finally:
                self.deadline = time.monotonic() + IDLE_SECONDS
                self.busy.clear()

    def start(self, step):
        self.thread = threading.Thread(target=self._run, args=(step,), daemon=True)
        self.thread.start()

    def _run(self, step):
        try:
            while not self.stop.wait(max(0.1, self.deadline - time.monotonic())):
                if self.busy.is_set() or not quiet(self.gpu):
                    self.stop.wait(3)
                    continue
                with self.lock:
                    start = time.monotonic()
                    if self.stop.is_set() or self.busy.is_set() or start < self.deadline:
                        continue
                    if not step():
                        return
                    # Count wall time through GPU synchronization. Sleep at least 24 times
                    # that long for a target duty cycle of at most 4% over successive steps.
                    end = time.monotonic()
                    self.deadline = end + max(MIN_GAP_SECONDS, 24 * (end - start))
        except Exception as exc:
            print(f"Background training stopped ({type(exc).__name__}). Chat remains available.",
                  file=sys.stderr)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()


def examples(chunks, references):
    """Reserve two distinct code snippets for evaluation. Public docs appear only in training."""
    unique = sorted({c.text[:800] for c in chunks}, key=lambda s: hashlib.sha256(s.encode()).digest())
    if len(unique) < 6:
        return [], []
    docs = [doc.text for doc in references[:2]]
    return (unique[2:2 + MAX_STEPS - len(docs)] + docs, unique[:2])


class Trial:
    """Only a candidate with lower loss on held-out code participates in future turns."""

    def __init__(self, model, tokenizer, train, held_out, folder: Path):
        import torch
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file

        self.tokenizer = tokenizer
        self.train, self.held_out = list(train), held_out
        self.before, self.after = [], []
        self.model = get_peft_model(model, LoraConfig(
            r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
            layers_to_transform=[model.config.num_hidden_layers - 1], task_type="CAUSAL_LM"))
        self.model.eval()
        self.parameters = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=1e-4)
        digest = hashlib.sha256(("\0".join(["lora-v1", *train, *held_out])).encode()).hexdigest()
        self.path = folder / f"{digest}.safetensors"
        self.active = False
        if self.path.exists():
            from safetensors import SafetensorError
            try:
                weights = load_file(str(self.path))
            except SafetensorError as exc:
                raise ValueError("Unreadable project adapter") from exc
            expected = self._weights()
            if weights.keys() != expected.keys() or any(
                    weights[k].shape != expected[k].shape or not torch.isfinite(weights[k]).all()
                    for k in expected):
                raise ValueError("Incompatible saved project adapter")
            set_peft_model_state_dict(self.model, weights)
            self.active = True

    def _weights(self):
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self.model, save_embedding_layers=False)

    def for_chat(self):
        return contextlib.nullcontext() if self.active else self.model.disable_adapter()

    def _save(self):
        from safetensors.torch import save_file
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete_on_close=False) as tmp:
            tmp.close()
            save_file(self._weights(), tmp.name)
            os.chmod(tmp.name, 0o600)
            os.replace(tmp.name, self.path)

    def _loss(self, text, update):
        import torch
        ids = self.tokenizer.encode(text, add_special_tokens=False, truncation=True,
                                    max_length=MAX_TOKENS)
        if len(ids) < 2:
            raise ValueError("insufficient training tokens")
        tokens = torch.tensor([ids], device=self.model.device)
        self.model.train(update)
        try:
            with torch.set_grad_enabled(update):
                loss = self.model(input_ids=tokens, labels=tokens, use_cache=False).loss
                if not math.isfinite(loss.item()):
                    raise ValueError("non-finite adapter loss")
                if update:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
                    self.optimizer.step()
                    if tokens.is_cuda:
                        torch.cuda.synchronize(tokens.device)
                return loss.item()
        finally:
            self.model.eval()

    def step(self) -> bool:
        if self.active:
            return False
        if len(self.before) < len(self.held_out):
            self.before.append(self._loss(self.held_out[len(self.before)], False))
        elif self.train:
            self._loss(self.train.pop(0), True)
        elif len(self.after) < len(self.held_out):
            self.after.append(self._loss(self.held_out[len(self.after)], False))
            if len(self.after) == len(self.held_out):
                if sum(self.after) < sum(self.before):
                    self._save()
                    self.active = True
                    print("Project adapter enabled after a lower held-out loss.", file=sys.stderr)
                return False
        return True
