"""llama.cpp backend: a pinned llama-server, placement set explicitly, host memory capped."""

import hashlib
import json
import os
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from nacre import engines, machine, manifest
from nacre.backends import (Allowance, Capabilities, Event, Meters, Placement, Plan, Workload,
                            meters, openai_compatible, process)

COMPONENTS = ("dense", "experts", "ngram-embedding")


def placement_flags(placement: Sequence[Placement]) -> list[str]:
    """Every component is placed explicitly, so llama.cpp's own fitting is turned off."""
    by_component = {item.component: item for item in placement}
    if sorted(by_component) != sorted(COMPONENTS) or len(placement) != len(COMPONENTS):
        raise ValueError(f"a llama.cpp plan places exactly {COMPONENTS}")
    dense, experts, table = (by_component[name] for name in COMPONENTS)
    if (dense.storage, dense.compute) != ("gpu", "gpu"):
        raise ValueError("the llama.cpp backend keeps dense layers on the GPU")
    flags = ["--fit", "off", "--n-gpu-layers", "all"]
    if (experts.storage, experts.compute) == ("gpu", "gpu"):
        pass
    elif (experts.storage, experts.compute) == ("host", "cpu"):
        flags.append("--cpu-moe")
    elif experts.storage == "split" and experts.compute == "cpu" and experts.host_layers:
        flags += ["--n-cpu-moe", str(experts.host_layers)]
    else:
        raise ValueError(f"no llama.cpp placement for {experts}")
    # Lazy mode reads the table's rows from disk on demand (auto: tensors over 4 GiB, as the
    # GGUF's card runs it); off keeps the table resident.
    lazy = {("file", "cpu"): "auto", ("host", "cpu"): "off"}.get((table.storage, table.compute))
    if lazy is None:
        raise ValueError(f"no llama.cpp placement for {table}")
    return flags + ["--lazy-mode", lazy]


def command(server: Path, weights: Path, served_name: str, port: int, plan: Plan) -> list[str]:
    workload = plan.workload
    # A transient scope caps host memory, page cache included, with no swap to hide in.
    scope = ["systemd-run", "--user", "--scope", "--quiet",
             "-p", f"MemoryMax={plan.allowance.host_bytes}", "-p", "MemorySwapMax=0", "--"]
    return scope + [
        str(server),
        "--model", str(weights),
        "--alias", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
        "--ctx-size", str(workload.context_tokens * workload.concurrency),
        "--parallel", str(workload.concurrency),
        # Reasoning arrives as reasoning_content, apart from the answer.
        "--reasoning-format", "deepseek",
        *placement_flags(plan.placement),
    ]


def check(plan: Plan) -> None:
    if plan.engine != "llama.cpp":
        raise ValueError(f"a {plan.engine} plan given to the llama.cpp backend")
    if plan.gpu_uuid is None:
        raise ValueError("a llama.cpp plan needs a GPU")
    if plan.mtp:
        raise ValueError("the llama.cpp backend does not run multi-token prediction yet")
    if plan.workload.sampling.samples != 1:
        # llama-server answers one sample per request.
        raise ValueError("the llama.cpp backend takes one sample per request")
    placement_flags(plan.placement)


def request_body(served_name: str, messages: Sequence[Mapping[str, str]], seed: int,
                 workload: Workload) -> dict:
    body = openai_compatible.request_body(served_name, messages, seed, workload)
    # llama-server hands template options through chat_template_kwargs.
    effort = body.pop("reasoning_effort", None)
    if effort is not None:
        body["chat_template_kwargs"] = {"reasoning_effort": effort}
    if effort == "off":
        # llama-server turns thinking on by default; Qwen4's template refuses both at once.
        body["chat_template_kwargs"]["enable_thinking"] = False
    return body


class LlamaCpp:
    def __init__(self, pinned: manifest.Manifest, weights: Sequence[Path], port: int,
                 log_path: Path, served_name: str = "model", data: Path = engines.DATA,
                 *, cache_ram_mib: int | None = None):
        self.pinned = pinned
        self.weights = list(weights)
        self.port = port
        self.served_name = served_name
        self.cache_ram_mib = cache_ram_mib
        self.server = engines.llama_server(pinned.engine, data)
        self.base_url = f"http://127.0.0.1:{port}"
        self._server = process.ManagedServer("llama.cpp", self.base_url, log_path)
        self._workload = None

    def capabilities(self) -> Capabilities:
        return Capabilities("llama.cpp", self.pinned.engine.tag, ("linux",), ("gguf",),
                            offload_modes=("host-experts", "lazy-table"), lora=True)

    def candidates(self, manifest_digest: str, machine_state: machine.Machine,
                   allowance: Allowance, workload: Workload) -> Sequence[Plan]:
        raise NotImplementedError("plan search comes in phase 3")

    def start(self, plan: Plan, evict: bool = False) -> None:
        """With evict, the weights leave page cache first, for a cold start."""
        check(plan)
        if plan.manifest_digest != manifest.digest(self.pinned):
            raise ValueError("the plan names another manifest")
        if not any(gpu.uuid == plan.gpu_uuid for gpu in machine.gpus()):
            raise RuntimeError(f"the plan's GPU {plan.gpu_uuid} is not on this machine")
        if evict:
            meters.evict(self.weights)
        libraries = sorted({str(path.parent) for path in self.server.parent.parent.glob("*/*.so*")})
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=plan.gpu_uuid,
                           LD_LIBRARY_PATH=":".join(libraries))
        arguments = command(self.server, self.weights[0], self.served_name, self.port, plan)
        if self.cache_ram_mib is not None:
            arguments.extend(["--cache-ram", str(self.cache_ram_mib)])
        self._workload = plan.workload
        try:
            self._server.start(arguments, environment, meters.cache_state(self.weights))
        except BaseException:
            self._workload = None
            raise

    def is_healthy(self) -> bool:
        return self._server.healthy()

    def effective_settings(self) -> Mapping[str, object]:
        with urllib.request.urlopen(f"{self.base_url}/props", timeout=10) as response:
            properties = json.load(response)
        settings = properties.get("default_generation_settings", {})
        template = properties.get("chat_template", "")
        # The template's hash shows whether the GGUF's copy matches the official one.
        return {"served_name": self.served_name, "build_info": properties.get("build_info"),
                "context_per_slot": settings.get("n_ctx"),
                "slots": properties.get("total_slots"),
                "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest()}

    def generate(self, messages: Sequence[Mapping[str, str]], seed: int) -> Iterator[Event]:
        if self._workload is None:
            raise RuntimeError("the server has not been started")
        body = request_body(self.served_name, messages, seed, self._workload)
        return openai_compatible.stream(self.base_url, body)

    def meters(self) -> Meters:
        return self._server.meters()

    def stop(self) -> None:
        self._server.stop()
        self._workload = None
