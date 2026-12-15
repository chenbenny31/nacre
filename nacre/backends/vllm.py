"""vLLM backend: one local server on one GPU, with weights and KV cache on the card."""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from importlib import metadata
from pathlib import Path

from nacre import machine
from nacre.backends import (Allowance, Capabilities, Event, Meters, Plan, Workload, meters,
                            openai_compatible)
from nacre.serve import is_healthy

STARTUP_TIMEOUT_SECONDS = 900
STOP_TIMEOUT_SECONDS = 60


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
                 served_name: str = "model", executable: str | None = None):
        self.repo = repo
        self.revision = revision
        self.port = port
        self.log_path = log_path
        self.served_name = served_name
        self.executable = executable or str(Path(sys.executable).parent / "vllm")
        self.base_url = f"http://127.0.0.1:{port}"
        self._process = None
        self._log_file = None
        self._workload = None
        self._sampler = None

    def capabilities(self) -> Capabilities:
        return Capabilities("vllm", metadata.version("vllm"), ("linux",), ("safetensors",),
                            offload_modes=(), lora=True)

    def candidates(self, manifest_digest: str, machine_state: machine.Machine,
                   allowance: Allowance, workload: Workload) -> Sequence[Plan]:
        raise NotImplementedError("planning needs the artifact manifest")

    def start(self, plan: Plan) -> None:
        check(plan)
        if is_healthy(self.base_url):
            # Its model and settings would be unknown.
            raise RuntimeError(f"another server already answers at {self.base_url}")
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
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._log_file = open(self.log_path, "w")
            # Its own session, so stop can reach the engine's worker processes too.
            self._process = subprocess.Popen(arguments, stdout=self._log_file,
                                             stderr=subprocess.STDOUT, env=environment,
                                             start_new_session=True)
            # Started before loading, so the peaks include it.
            self._sampler = meters.GroupSampler(self._process.pid)
            self._sampler.start()
            self._workload = plan.workload
            self._wait_until_healthy()
        except BaseException:
            self.stop()
            raise

    def _wait_until_healthy(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {self._process.returncode}; "
                                   f"see {self.log_path}")
            if is_healthy(self.base_url):
                return
            time.sleep(2)
        raise RuntimeError(f"vLLM did not become healthy in time; see {self.log_path}")

    def is_healthy(self) -> bool:
        running = self._process is not None and self._process.poll() is None
        return running and is_healthy(self.base_url)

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
        """Peaks since the last start; still readable after stop."""
        if self._sampler is None:
            return Meters(None, None, None, None, "unknown")
        return self._sampler.meters()

    def stop(self) -> None:
        if self._process is not None:
            # SIGINT to the leader alone is vLLM's own shutdown path, as in nacre.serve.
            if self._process.poll() is None:
                self._process.send_signal(signal.SIGINT)
                try:
                    self._process.wait(timeout=STOP_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
            # The session's group id is the leader's pid, and workers outlive a dead leader.
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._process.wait()
        if self._sampler is not None:
            self._sampler.stop()
        if self._log_file is not None:
            self._log_file.close()
        self._process = self._log_file = self._workload = None
