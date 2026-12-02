"""Start vLLM with the base model and one adapter, check sampling and metrics, then stop it."""

import argparse
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import yaml
from openai import OpenAI

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
STARTUP_TIMEOUT_SECONDS = 900
PROMPT = "Write a Python function that returns the n-th Fibonacci number."

# The names design §8.4 expects; the pinned version decides which of them exist.
EXPECTED_METRICS = [
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
    "vllm:num_preemptions",
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:time_to_first_token_seconds",
    "vllm:inter_token_latency_seconds",
    "vllm:generation_tokens",
]


def read_url(url: str) -> str:
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.read().decode()


def wait_until_healthy(server: subprocess.Popen, base_url: str) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < STARTUP_TIMEOUT_SECONDS:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with code {server.returncode} during startup")
        try:
            read_url(f"{base_url}/health")
            return time.perf_counter() - started
        except (urllib.error.URLError, ConnectionError):
            time.sleep(2)
    raise RuntimeError("server did not become healthy in time")


def gpu_memory_used_mebibytes() -> str:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def sample_eight(client: OpenAI, model_name: str, seed: int) -> tuple[list[str], int]:
    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": PROMPT}],
        n=8,
        temperature=0.8,
        top_p=0.95,
        max_tokens=128,
        seed=seed,
    )
    ordered = sorted(completion.choices, key=lambda choice: choice.index)
    return [choice.message.content for choice in ordered], completion.usage.completion_tokens


def metric_types(metrics_text: str) -> dict[str, str]:
    types = {}
    for line in metrics_text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split()
            types[name] = kind
    return types


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--adapter", required=True, help="directory of a PEFT adapter")
    parser.add_argument("--log-directory", default=str(REPO_ROOT / "runs" / "smoke"))
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    serving = config["serving"]
    base_url = f"http://127.0.0.1:{serving['port']}"
    log_directory = pathlib.Path(arguments.log_directory)
    log_directory.mkdir(parents=True, exist_ok=True)

    command = [
        str(pathlib.Path(sys.executable).parent / "vllm"),
        "serve",
        config["model"]["repo"],
        "--revision", config["model"]["revision"],
        "--served-model-name", "base",
        "--host", "127.0.0.1",
        "--port", str(serving["port"]),
        "--dtype", "bfloat16",
        # Otherwise the model's generation_config.json adds top_k and a repetition penalty.
        "--generation-config", "vllm",
        "--gpu-memory-utilization", str(serving["gpu_memory_utilization"]),
        "--enable-lora",
        "--lora-modules", f"smoke={pathlib.Path(arguments.adapter).resolve()}",
        "--max-lora-rank", str(config["training"]["lora"]["rank"]),
    ]
    # The weights are already in the local cache, so the server needs no network.
    environment = dict(os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    memory_before = gpu_memory_used_mebibytes()
    with open(log_directory / "serve.log", "w") as log_file:
        server = subprocess.Popen(
            command, stdout=log_file, stderr=subprocess.STDOUT, env=environment
        )
        try:
            startup_seconds = wait_until_healthy(server, base_url)
            client = OpenAI(base_url=f"{base_url}/v1", api_key="none")
            served = sorted(model.id for model in client.models.list())
            print(f"startup seconds             {startup_seconds:.0f}")
            print(f"served model names          {served}")
            for model_name in ("base", "smoke"):
                started = time.perf_counter()
                first, completion_tokens = sample_eight(client, model_name, seed=1_000_001)
                elapsed = time.perf_counter() - started
                again, _ = sample_eight(client, model_name, seed=1_000_001)
                other_seed, _ = sample_eight(client, model_name, seed=2_000_001)
                same_as_first = sum(left == right for left, right in zip(first, again))
                same_as_other = sum(left == right for left, right in zip(first, other_seed))
                print(f"[{model_name}] distinct among 8          {len(set(first))}")
                print(f"[{model_name}] same seed, identical      {same_as_first} of 8")
                print(f"[{model_name}] other seed, identical     {same_as_other} of 8")
                print(f"[{model_name}] tokens, seconds           {completion_tokens}, {elapsed:.2f}")
            metrics_text = read_url(f"{base_url}/metrics")
            (log_directory / "metrics.txt").write_text(metrics_text)
            types = metric_types(metrics_text)
            for name in EXPECTED_METRICS:
                # Prometheus counters are exposed with a _total suffix on the sample name.
                kind = types.get(name) or types.get(f"{name}_total") or "MISSING"
                print(f"metric {name:42s} {kind}")
            print(f"GPU memory before, serving  {memory_before}, {gpu_memory_used_mebibytes()} MiB")
        finally:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    time.sleep(2)
    print(f"GPU memory after stop       {gpu_memory_used_mebibytes()} MiB")
    print(f"server log                  {log_directory / 'serve.log'}")


if __name__ == "__main__":
    main()
