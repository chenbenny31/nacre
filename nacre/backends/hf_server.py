"""Shared lifecycle for single-GPU benchmark servers using Hugging Face weights."""

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from nacre import machine
from nacre.backends import (Allowance, Capabilities, Engine, Event, Meters, Plan, Workload,
                            meters, openai_compatible, process)


@lru_cache(maxsize=16)
def runtime_version(engine: Engine, executable: str) -> str:
    """Read package metadata without importing either inference engine or initializing CUDA."""
    path = shutil.which(executable)
    if path is None:
        raise FileNotFoundError(f"Missing {engine} executable: {executable}")
    directory = Path(path).absolute().parent
    if directory == Path(sys.executable).parent:
        return metadata.version(engine)
    # The engines often need separate Python environments.
    return subprocess.check_output(
        [str(directory / "python"), "-I", "-c",
         "import sys; from importlib.metadata import version; print(version(sys.argv[1]))", engine],
        text=True, timeout=10).strip()


def runtime_environment(executable: str) -> dict[str, str]:
    """Let workers and JIT compilers find the selected engine's virtual environment."""
    path = shutil.which(executable)
    if path is None:
        return {}
    directory = Path(path).absolute().parent
    root = directory.parent
    if not (root / "pyvenv.cfg").is_file():
        return {}
    env = {"VIRTUAL_ENV": str(root)}
    search = [str(directory)]
    # CUDA wheels can ship nvcc outside the venv's bin directory.
    if not (os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")):
        compilers = [p for p in root.glob("lib/python*/site-packages/nvidia/*/bin/nvcc")
                     if p.is_file() and os.access(p, os.X_OK)]
        if len(compilers) == 1:
            env["CUDA_HOME"] = str(compilers[0].parent.parent)
            search.append(str(compilers[0].parent))
    env["PATH"] = os.pathsep.join([*search, os.environ.get("PATH", os.defpath)])
    return env


class HFServer:
    engine: Engine
    text_tokenizer_flags: tuple[str, ...]
    lora = False
    offload_modes = ()
    environment = {}

    def __init__(self, repo: str, revision: str, port: int, log_path: Path,
                 served_name: str = "model", executable: str | None = None, *,
                 weights: Sequence[Path] = (), text_tokenizer: Path | None = None):
        self.repo = repo
        self.revision = revision
        # A maintainer can supply the pinned shards. Never scan the shared model cache.
        self.weights = tuple(weights)
        self.text_tokenizer = text_tokenizer
        self.port = port
        self.log_path = log_path
        self.served_name = served_name
        self.executable = executable or str(Path(sys.executable).parent / self.engine)
        self.base_url = f"http://127.0.0.1:{port}"
        self._server = process.ManagedServer(self.engine, self.base_url, log_path)
        self._workload = None

    def capabilities(self) -> Capabilities:
        return Capabilities(self.engine, runtime_version(self.engine, self.executable),
                            ("linux",), ("safetensors",), self.offload_modes, self.lora)

    def candidates(self, manifest_digest: str, machine_state: machine.Machine,
                   allowance: Allowance, workload: Workload) -> Sequence[Plan]:
        raise NotImplementedError("planning needs the artifact manifest")

    def start(self, plan: Plan) -> None:
        self.check(plan)
        if plan.allowance.unified or plan.allowance.host_bytes <= 0:
            raise ValueError("Expected separate GPU and host memory allowances.")
        devices = machine.gpus()
        visible = machine.visible_gpu_ids(gpu.uuid for gpu in devices)
        matches = [gpu for gpu in devices if gpu.uuid == plan.gpu_uuid and gpu.uuid in visible]
        if len(matches) != 1:
            raise RuntimeError(f"the plan's GPU {plan.gpu_uuid} is not visible on this machine")
        [gpu] = matches
        if not 0 < plan.allowance.gpu_bytes <= gpu.free_bytes:
            raise RuntimeError("The GPU memory allowance no longer fits.")
        environment = dict(
            os.environ,
            **runtime_environment(self.executable),
            CUDA_VISIBLE_DEVICES=plan.gpu_uuid,
            # Weights must already be local; downloads are a separate, confirmed step.
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            **self.environment,
            DO_NOT_TRACK="1",
        )
        # Use the same host cap and swap policy as the Linux llama.cpp adapter.
        scope = ["systemd-run", "--user", "--scope", "--quiet", "-p",
                 f"MemoryMax={plan.allowance.host_bytes}", "-p", "MemorySwapMax=0", "--"]
        arguments = self.command(self.executable, self.repo, self.revision, self.served_name,
                                 self.port, plan, gpu.total_bytes)
        # The benchmark's verified tokenizer directory has no vision processor.
        if self.text_tokenizer is not None:
            arguments.extend([*self.text_tokenizer_flags, str(self.text_tokenizer)])
        self._server.start(scope + arguments, environment, meters.cache_state(self.weights))
        self._workload = plan.workload

    def is_healthy(self) -> bool:
        return self._server.healthy()

    def generate(self, messages: Sequence[Mapping[str, str]], seed: int) -> Iterator[Event]:
        if self._workload is None:
            raise RuntimeError("the server has not been started")
        body = openai_compatible.request_body(self.served_name, messages, seed, self._workload)
        # Match the reference renderer even on servers whose effort enum excludes "off".
        if body.get("reasoning_effort") == "off":
            body["chat_template_kwargs"] = {"reasoning_effort": body.pop("reasoning_effort"),
                                            "enable_thinking": False}
        return openai_compatible.stream(self.base_url, body)

    def meters(self) -> Meters:
        return self._server.meters()

    def stop(self) -> None:
        self._server.stop()
        self._workload = None
