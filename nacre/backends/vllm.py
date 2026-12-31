"""vLLM backend: one local server on one GPU, with weights and KV cache on the card."""

import json
import urllib.request
from collections.abc import Mapping

from nacre.backends import Plan
from nacre.backends.hf_server import HFServer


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


class VLLM(HFServer):
    engine = "vllm"
    lora = True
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
