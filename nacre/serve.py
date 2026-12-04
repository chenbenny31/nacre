"""Start and stop the vLLM server that every job talks to (design §7.5)."""

import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from nacre import gen
from nacre.execute import REPO_ROOT

BASE_MODEL_NAME = "base"
STARTUP_TIMEOUT_SECONDS = 900
WARM_UP_MESSAGES = [{"role": "user", "content": "Write a Python function that adds two numbers."}]
WARM_UP_SAMPLING = gen.Sampling(samples=8, temperature=0.8, top_p=0.95, max_tokens=64)


def is_healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=10):
            return True
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


class Server:
    """vLLM in bf16 with the base model as "base" and each adapter under its own name."""

    def __init__(self, config: dict, adapters: dict[str, pathlib.Path], log_path: pathlib.Path):
        serving = config["serving"]
        self.base_url = f"http://127.0.0.1:{serving['port']}"
        self.model_names = [BASE_MODEL_NAME, *adapters]
        self.log_path = log_path
        self.command = [
            str(pathlib.Path(sys.executable).parent / "vllm"),
            "serve",
            config["model"]["repo"],
            "--revision", config["model"]["revision"],
            "--served-model-name", BASE_MODEL_NAME,
            "--host", "127.0.0.1",
            "--port", str(serving["port"]),
            "--dtype", "bfloat16",
            # Otherwise the model's generation_config.json adds top_k and a repetition penalty.
            "--generation-config", "vllm",
        ]
        # vLLM refuses to start unless this share of the card is free, whatever sizes the cache.
        self.command += ["--gpu-memory-utilization", str(serving["gpu_memory_utilization"])]
        if serving.get("kv_cache_memory_bytes"):
            # A cache of fixed size: it no longer follows what the desktop holds at start.
            self.command += ["--kv-cache-memory-bytes", str(serving["kv_cache_memory_bytes"])]
        if adapters:
            modules = [f"{name}={pathlib.Path(path).resolve()}" for name, path in adapters.items()]
            self.command += ["--enable-lora", "--lora-modules", *modules]
            self.command += ["--max-lora-rank", str(config["training"]["lora"]["rank"])]

    def recorded_command(self) -> list[str]:
        """The command for a run's records, without this machine's absolute paths."""
        home = str(pathlib.Path.home())
        return [part.replace(str(REPO_ROOT), ".").replace(home, "~") for part in self.command]

    def __enter__(self) -> "Server":
        if is_healthy(self.base_url):
            # Its model, adapters and sampling defaults would be unknown.
            raise RuntimeError(f"another server already answers at {self.base_url}")
        # The weights are in the local cache, so the server needs no network.
        environment = dict(
            os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1"
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w")
        self._process = subprocess.Popen(
            self.command, stdout=self._log_file, stderr=subprocess.STDOUT, env=environment
        )
        try:
            self._wait_until_healthy()
            # Design §8.1 times jobs after warm-up, so each served model answers once first.
            for model_name in self.model_names:
                gen.complete(self.base_url, model_name, WARM_UP_MESSAGES, 0, WARM_UP_SAMPLING)
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *exception) -> None:
        self._stop()

    def _wait_until_healthy(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"the server exited with code {self._process.returncode}; see {self.log_path}"
                )
            if is_healthy(self.base_url):
                return
            time.sleep(2)
        raise RuntimeError(f"the server did not become healthy in time; see {self.log_path}")

    def _stop(self) -> None:
        self._process.send_signal(signal.SIGINT)
        try:
            self._process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._log_file.close()
