"""vLLM backend: one local server on one GPU, with weights and KV cache on the card."""

import json
import os
import sys
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from importlib import metadata
from pathlib import Path

from nacre import machine
from nacre.backends import (Allowance, Capabilities, Event, Meters, Plan, Workload,
                            openai_compatible, process)


def command(executable: str, repo: str, revision: str, served_name: str, port: int,
            plan: Plan, gpu_total_bytes: int) -> list[str]:
    workload = plan.workload
    # vLLM's share is of the card's total memory, so the allowance becomes that fraction.
    share = plan.allowance.gpu_bytes / gpu_total_bytes
    return [
        executable, "serve", repo,
        "--revision", revision,
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        # Otherwise the model's generation_config.json adds sampling defaults to every request.
        "--generation-config", "vllm",
        "--max-model-len", str(workload.context_tokens),
        "--max-num-seqs", str(workload.concurrency * workload.sampling.samples),
        "--gpu-memory-utilization", f"{share:.4f}",
    ]


def check(plan: Plan) -> None:
    """Refuse what this adapter cannot do yet rather than run something else."""
    if plan.engine != "vllm":
        raise ValueError(f"a {plan.engine} plan given to the vLLM backend")
    if plan.gpu_uuid is None:
        raise ValueError("a vLLM plan needs a GPU")
    if plan.mtp:
        raise ValueError("the vLLM backend does not run multi-token prediction yet")
    for placement in plan.placement:
        if (placement.storage, placement.compute) != ("gpu", "gpu"):
            raise ValueError(f"the vLLM backend keeps everything on the GPU: {placement}")


class VLLM:
    def __init__(self, repo: str, revision: str, port: int, log_path: Path,
                 served_name: str = "model", executable: str | None = None, *,
                 weights: Sequence[Path] = ()):
        self.repo = repo
        self.revision = revision
        # A maintainer can supply the pinned shards. Never scan the shared model cache.
        self.weights = tuple(weights)
        self.port = port
        self.log_path = log_path
        self.served_name = served_name
        self.executable = executable or str(Path(sys.executable).parent / "vllm")
        self.base_url = f"http://127.0.0.1:{port}"
        self._server = process.ManagedServer("vLLM", self.base_url, log_path)
        self._workload = None

    def capabilities(self) -> Capabilities:
        return Capabilities("vllm", metadata.version("vllm"), ("linux",), ("safetensors",),
                            offload_modes=(), lora=True)

    def candidates(self, manifest_digest: str, machine_state: machine.Machine,
                   allowance: Allowance, workload: Workload) -> Sequence[Plan]:
        raise NotImplementedError("planning needs the artifact manifest")

    def start(self, plan: Plan) -> None:
        check(plan)
        matches = [gpu for gpu in machine.gpus() if gpu.uuid == plan.gpu_uuid]
        if len(matches) != 1:
            raise RuntimeError(f"the plan's GPU {plan.gpu_uuid} is not on this machine")
        [gpu] = matches
        environment = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=plan.gpu_uuid,
            # Weights must already be local; downloads are a separate, confirmed step.
            HF_HUB_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            DO_NOT_TRACK="1",
        )
        arguments = command(self.executable, self.repo, self.revision, self.served_name,
                            self.port, plan, gpu.total_bytes)
        self._workload = plan.workload
        try:
            self._server.start(arguments, environment)
        except BaseException:
            self._workload = None
            raise

    def is_healthy(self) -> bool:
        return self._server.healthy()

    def effective_settings(self) -> Mapping[str, object]:
        with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=10) as response:
            [served] = json.load(response)["data"]
        with urllib.request.urlopen(f"{self.base_url}/version", timeout=10) as response:
            version = json.load(response)["version"]
        return {"served_name": served["id"], "model": served["root"],
                "max_model_len": served["max_model_len"], "engine_version": version}

    def generate(self, messages: Sequence[Mapping[str, str]], seed: int) -> Iterator[Event]:
        if self._workload is None:
            raise RuntimeError("the server has not been started")
        body = openai_compatible.request_body(self.served_name, messages, seed, self._workload)
        return openai_compatible.stream(self.base_url, body)

    def meters(self) -> Meters:
        return self._server.meters()

    def stop(self) -> None:
        self._server.stop()
        self._workload = None
