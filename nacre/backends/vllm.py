"""vLLM on one GPU with optional host-backed expert weights and n-gram embeddings."""

import json
import urllib.request
from collections.abc import Mapping

from nacre.backends import Placement, Plan
from nacre.backends.hf_server import HFServer


def placement_flags(plan: Plan) -> list[str]:
    parts = {p.component: p for p in plan.placement}
    if len(parts) != len(plan.placement) or set(parts) not in (
            {"model"}, {"dense"}, {"dense", "experts"}, {"dense", "experts", "ngram-embedding"}):
        raise ValueError("Invalid vLLM placement components")
    flags = []
    for p in plan.placement:
        if p.component == "experts" and p.storage == "split":
            mib = p.cpu_offload_mib
            if (type(mib) is not int or mib <= 0 or mib << 20 > plan.allowance.host_bytes
                    or p != Placement("experts", "split", "gpu", cpu_offload_mib=mib)):
                raise ValueError("vLLM expert offload needs a positive MiB budget within host RAM")
            # Only expert parameters are eligible. The budget is not a measured saving.
            flags.extend(["--offload-backend", "uva", "--cpu-offload-gb", str(mib / 1024),
                          "--cpu-offload-params", "experts"])
        elif p in (Placement("ngram-embedding", "host", "gpu"),
                   Placement("ngram-embedding", "gpu", "gpu")):
            # vLLM otherwise defaults to host storage, even for an all-GPU comparison.
            flags.extend(["--engram-config", json.dumps({"cpu_offload": p.storage == "host"})])
        elif p != Placement(p.component, "gpu", "gpu"):
            raise ValueError(f"Unsupported vLLM placement: {p}")
    return flags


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
        *placement_flags(plan),
    ]


def check(plan: Plan) -> None:
    """Refuse what this adapter cannot do yet rather than run something else."""
    if plan.engine != "vllm":
        raise ValueError(f"a {plan.engine} plan given to the vLLM backend")
    if plan.gpu_uuid is None:
        raise ValueError("a vLLM plan needs a GPU")
    if plan.mtp:
        raise ValueError("the vLLM backend does not run multi-token prediction yet")
    placement_flags(plan)


class VLLM(HFServer):
    engine = "vllm"
    text_tokenizer_flags = ("--language-model-only", "--tokenizer")
    lora = True
    offload_modes = ("uva-experts", "host-embedding")
    environment = {"VLLM_NO_USAGE_STATS": "1"}
    check = staticmethod(check)
    command = staticmethod(command)

    def effective_settings(self) -> Mapping[str, object]:
        with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=10) as response:
            [served] = json.load(response)["data"]
        with urllib.request.urlopen(f"{self.base_url}/version", timeout=10) as response:
            version = json.load(response)["version"]
        return {"served_name": served["id"], "model": served["root"],
                "max_model_len": served["max_model_len"], "engine_version": version}
