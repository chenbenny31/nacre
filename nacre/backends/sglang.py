"""SGLang single-GPU benchmark adapter with optional host-backed MoE experts."""

import json
import urllib.request
from collections.abc import Mapping, Sequence

from nacre.backends import Placement, Plan
from nacre.backends.hf_server import HFServer


def placement_flags(placement: Sequence[Placement]) -> list[str]:
    parts = {p.component: p for p in placement}
    if len(parts) != len(placement) or set(parts) not in (
            {"model"}, {"dense"}, {"dense", "experts"}, {"dense", "experts", "ngram-embedding"}):
        raise ValueError("Invalid SGLang placement components")
    flags = []
    for p in placement:
        if p.component == "experts" and p.storage == "split":
            # SGLang fetches missing routed experts into GPU slots. Computation stays on GPU.
            count = p.gpu_experts_per_layer
            if (p.compute != "gpu" or p.host_layers is not None
                    or type(count) is not int or count <= 0):
                raise ValueError("SGLang paged experts need a positive GPU slot count per layer")
            flags.extend(["--enable-paged-experts", "--paged-experts-num-resident", str(count)])
        elif p == Placement("ngram-embedding", "host", "gpu"):
            flags.extend(["--ple-offload-embedding", "--ple-offload-backend", "pinned"])
        elif p != Placement(p.component, "gpu", "gpu"):
            raise ValueError(f"Unsupported SGLang placement: {p}")
    # Some models otherwise put the embedding on the host even for an all-GPU plan.
    if "ngram-embedding" not in parts or parts["ngram-embedding"].storage == "gpu":
        flags.append("--no-ple-offload-embedding")
    return flags


def check(plan: Plan) -> None:
    if plan.engine != "sglang" or not plan.gpu_uuid or plan.allowance.unified:
        raise ValueError("Expected a single discrete GPU SGLang plan")
    if plan.mtp:
        raise ValueError("The SGLang adapter does not enable multi-token prediction")
    if plan.workload.reasoning_effort not in (None, "off"):
        raise ValueError("SGLang reasoning requires a configured reasoning parser")
    placement_flags(plan.placement)


def command(executable: str, repo: str, revision: str, served_name: str, port: int,
            plan: Plan, gpu_total_bytes: int) -> list[str]:
    workload = plan.workload
    slots = workload.concurrency * workload.sampling.samples
    # Static allocation covers weights and KV. The session runner checks the sampled peak.
    share = plan.allowance.gpu_bytes / gpu_total_bytes
    return [
        executable, "serve", "--model-path", repo, "--revision", revision,
        "--load-format", "safetensors", "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--context-length", str(workload.context_tokens),
        "--max-running-requests", str(slots),
        "--max-total-tokens", str(workload.context_tokens * slots),
        "--mem-fraction-static", f"{share:.4f}",
        *placement_flags(plan.placement),
    ]


class SGLang(HFServer):
    engine = "sglang"
    text_tokenizer_flags = ("--disable-multimodal", "--tokenizer-path")
    offload_modes = ("paged-experts", "host-embedding")
    check = staticmethod(check)
    command = staticmethod(command)

    def effective_settings(self) -> Mapping[str, object]:
        with urllib.request.urlopen(f"{self.base_url}/server_info", timeout=10) as response:
            info = json.load(response)
        return {"served_name": info["served_model_name"], "model": info["model_path"],
                "max_model_len": info["context_length"], "engine_version": info["version"]}
