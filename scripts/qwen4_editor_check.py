"""Phase 1 editor check: aider, served by local Qwen4, makes a small change in a clone of this
repo; the change counts as usable when the test it adds passes. Writes result.json."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from nacre import machine, manifest
from nacre.backends import Placement, Plan, Workload, llama_cpp
from nacre.gen import Sampling
from scripts.qwen4_e0 import chosen_placement
from scripts.qwen4_profiles import REPO_ROOT, shard_paths

AIDER = Path.home() / ".local/share/nacre/clients/aider/bin/aider"
PORT = 8220
TASK = (
    "In nacre/gguf_layout.py, add a method gpu_expert_bytes(self, host_layers: int) -> int to "
    "Layout. It returns the bytes of the experts that stay on the GPU when the experts of the "
    "first host_layers layers are kept on the host, the complement of host_expert_bytes. "
    "Add a test named test_gpu_expert_bytes_is_the_complement to tests/test_gguf_layout.py "
    "that checks it on a Layout built directly with three layers."
)
FILES = ["nacre/gguf_layout.py", "tests/test_gguf_layout.py"]
TEST = "tests/test_gguf_layout.py::test_gpu_expert_bytes_is_the_complement"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--profile", default="standard")
    session = parser.parse_args().session.resolve()
    if not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    # The clone and aider's home live outside the repo, so pytest here never collects the clone.
    with tempfile.TemporaryDirectory(prefix="nacre-editor-") as scratch:
        check(session, Path(scratch), parser.parse_args().profile)


def check(session: Path, scratch: Path, profile: str) -> None:
    work = scratch / "work"
    subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", str(REPO_ROOT), str(work)],
                   check=True)
    head = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    pinned = manifest.load(REPO_ROOT / "catalog/qwen4-35b-a3b-q4_k_m.json")
    host_layers, cap = chosen_placement(REPO_ROOT / "runs/2026-12-15-qwen4-profiles", profile)
    [gpu] = machine.gpus()
    # aider sends its own sampling; the server's context is what the workload fixes here.
    workload = Workload(32768, 1, None, Sampling(1, 1.0, 0.95, 8192), 20)
    plan = Plan(manifest.digest(pinned), "llama.cpp", pinned.engine.tag, gpu.uuid, cap, workload,
                (Placement("dense", "gpu", "gpu"),
                 Placement("experts", "split", "cpu", host_layers=host_layers),
                 Placement("ngram-embedding", "file", "cpu")), mtp=False)
    backend = llama_cpp.LlamaCpp(pinned, shard_paths(pinned), PORT, session / "serve.log")
    backend.start(plan)
    # No update checks, analytics, model-price lookups or browser: only the local server.
    environment = dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="True",
                       OPENAI_API_KEY="local", HOME=str(scratch), BROWSER="true")
    started = time.monotonic()
    try:
        with open(session / "aider.log", "w") as log:
            finished = subprocess.run(
                [str(AIDER), "--model", "openai/model",
                 "--openai-api-base", f"http://127.0.0.1:{PORT}/v1",
                 "--edit-format", "diff", "--yes-always", "--no-check-update",
                 "--no-auto-commits", "--no-gitignore", "--no-show-release-notes",
                 "--analytics-disable", "--no-show-model-warnings", "--no-pretty",
                 "--no-stream", "--map-tokens", "1024", "--message", TASK, *FILES],
                cwd=work, env=environment, stdout=log, stderr=subprocess.STDOUT,
                timeout=1800)
    finally:
        backend.stop()
    seconds = time.monotonic() - started
    diff = subprocess.run(["git", "-C", str(work), "diff", "--stat", head], capture_output=True,
                          text=True).stdout
    (session / "change.diff").write_text(subprocess.run(
        ["git", "-C", str(work), "diff", head], capture_output=True, text=True).stdout)
    test = subprocess.run([str(REPO_ROOT / ".venv/bin/python"), "-m", "pytest", "-q", TEST,
                           "tests/test_gguf_layout.py"],
                          cwd=work, env=dict(os.environ, PYTHONPATH=str(work)),
                          capture_output=True, text=True)
    result = {"aider_exit": finished.returncode, "seconds": round(seconds, 1),
              "diff_stat": diff.strip(), "test_exit": test.returncode,
              "test_tail": test.stdout.strip().splitlines()[-3:],
              "meters": backend.meters().__dict__}
    (session / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
