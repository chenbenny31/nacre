"""Phase 1: Qwen4 Q4_K_M on llama.cpp under the three caps, cold and warm, a few real requests.

Writes attempts.csv (one row per server start) and requests.csv (one row per request) into
the session folder, which must already hold predictions.md.
"""

import argparse
import csv
import dataclasses
import json
import math
import time
from pathlib import Path

import yaml
from huggingface_hub import try_to_load_from_cache

from nacre import gguf_layout, machine, manifest
from nacre.backends import Allowance, Placement, Plan, Workload, llama_cpp
from nacre.data import lcb
from nacre.gen import Sampling
from nacre.prompts import messages as problem_messages

REPO_ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
PORT = 8200
# Qwen4's own sampling defaults (generation_config.json at the pinned commit).
SAMPLING = Sampling(samples=1, temperature=1.0, top_p=0.95, max_tokens=2048)
WORKLOAD = Workload(context_tokens=32768, concurrency=1, reasoning_effort="high",
                    sampling=SAMPLING, top_k=20)
PROMPTS = 3
# Room on the GPU for the KV cache and compute buffers before the first measurement.
FIRST_RESERVE = 3 * GIB
ATTEMPTS = 4
# Native keeps this much of the free VRAM and available RAM for the desktop.
NATIVE_MARGIN = 1 * GIB
ATTEMPT_FIELDS = ["profile", "attempt", "start", "host_layers", "gpu_cap_gib", "host_cap_gib",
                  "outcome", "start_seconds", "cache_state", "gpu_peak_gib", "host_peak_gib",
                  "mapped_file_peak_gib", "host_combined_peak_gib", "device_read_gib",
                  "incomplete_samples", "within_gpu_cap", "settings"]
REQUEST_FIELDS = ["profile", "start", "problem_id", "first_token_seconds",
                  "first_answer_seconds", "finish_reason", "completion_tokens",
                  "decode_tokens_per_second", "reasoning_chars", "answer_chars", "error"]


def shard_paths(pinned: manifest.Manifest) -> list[Path]:
    paths = []
    for file in pinned.weights:
        local = try_to_load_from_cache(file.repo, file.path, revision=file.revision)
        if not isinstance(local, str):
            raise SystemExit(f"{file.path} is not downloaded; run the fetch first")
        if Path(local).stat().st_size != file.size_bytes:
            raise SystemExit(f"{file.path} has the wrong size")
        paths.append(Path(local))
    return paths


def first_host_layers(layout: gguf_layout.Layout, gpu_cap: int, reserve: int) -> int:
    """Fewest layers of experts on the host so dense weights, the rest and the reserve fit."""
    for host_layers in range(layout.layers + 1):
        on_gpu = layout.dense_bytes + sum(layout.expert_bytes_by_layer.values())
        on_gpu -= layout.host_expert_bytes(host_layers)
        if on_gpu + reserve <= gpu_cap:
            return host_layers
    raise SystemExit("even with every expert on the host the dense weights do not fit")


def plan_for(pinned, gpu, cap: Allowance, host_layers: int, layers: int) -> Plan:
    if host_layers >= layers:
        experts = Placement("experts", "host", "cpu")
    elif host_layers == 0:
        experts = Placement("experts", "gpu", "gpu")
    else:
        experts = Placement("experts", "split", "cpu", host_layers=host_layers)
    placement = (Placement("dense", "gpu", "gpu"), experts,
                 Placement("ngram-embedding", "file", "cpu"))
    return Plan(manifest.digest(pinned), "llama.cpp", pinned.engine.tag, gpu.uuid, cap,
                WORKLOAD, placement, mtp=False)


def run_request(backend, problem, seed: int) -> dict:
    row = {"problem_id": problem.problem_id, "error": ""}
    started = time.monotonic_ns()
    first = first_answer = finished = None
    reasoning = answer = 0
    try:
        for event in backend.generate(problem_messages(problem.content, problem.starter_code),
                                      seed):
            if event.kind in ("reasoning", "answer") and first is None:
                first = event.received_ns
            if event.kind == "reasoning":
                reasoning += len(event.text)
            elif event.kind == "answer":
                first_answer = first_answer or event.received_ns
                answer += len(event.text)
            else:
                finished = event
    except RuntimeError as error:
        row["error"] = str(error)[:300]
    end = finished.received_ns if finished else time.monotonic_ns()
    tokens = finished.completion_tokens if finished else None
    row.update(
        first_token_seconds=(first - started) / 1e9 if first else "",
        first_answer_seconds=(first_answer - started) / 1e9 if first_answer else "",
        finish_reason=finished.finish_reason if finished else "",
        completion_tokens=tokens if tokens is not None else "",
        # Tokens after the first, over the time after the first.
        decode_tokens_per_second=(tokens - 1) / ((end - first) / 1e9)
        if tokens and first and end > first else "",
        reasoning_chars=reasoning, answer_chars=answer,
    )
    return row


def gib(value) -> str:
    return "" if value is None else f"{value / GIB:.3f}"


def measure(profile, attempt, start_kind, host_layers, backend, plan, problems, attempts_csv,
            requests_csv):
    """One server start: returns its measured GPU peak, or None when it did not come up."""
    row = {"profile": profile, "attempt": attempt, "start": start_kind,
           "host_layers": host_layers, "gpu_cap_gib": gib(plan.allowance.gpu_bytes),
           "host_cap_gib": gib(plan.allowance.host_bytes)}
    began = time.monotonic()
    try:
        backend.start(plan, evict=start_kind == "cold")
    except RuntimeError as error:
        row["outcome"] = f"no start: {str(error)[:200]}"
    else:
        row["outcome"] = "served"
        row["start_seconds"] = f"{time.monotonic() - began:.1f}"
        row["settings"] = json.dumps(dict(backend.effective_settings()), sort_keys=True)
        for index, problem in enumerate(problems):
            request = run_request(backend, problem, seed=index)
            requests_csv.writerow({"profile": profile, "start": start_kind, **request})
            if request["error"]:
                row["outcome"] = "request failed"
                break
    finally:
        backend.stop()
    reading = backend.meters()
    row.update(cache_state=reading.cache_state, gpu_peak_gib=gib(reading.gpu_sampled_peak_bytes),
               host_peak_gib=gib(reading.host_peak_bytes),
               mapped_file_peak_gib=gib(reading.mapped_file_peak_bytes),
               host_combined_peak_gib=gib(reading.host_combined_peak_bytes),
               device_read_gib=gib(reading.device_read_bytes),
               incomplete_samples=reading.incomplete_samples)
    peak = reading.gpu_sampled_peak_bytes
    row["within_gpu_cap"] = "" if peak is None else peak <= plan.allowance.gpu_bytes
    attempts_csv.writerow(row)
    return peak if row["outcome"] == "served" else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--profiles", nargs="+", default=["native", "standard", "constrained"])
    # One prompt and 64 tokens per profile, to run every step once before the real run.
    parser.add_argument("--rehearse", action="store_true")
    arguments = parser.parse_args()
    session = arguments.session
    global WORKLOAD
    if arguments.rehearse:
        WORKLOAD = dataclasses.replace(
            WORKLOAD, sampling=dataclasses.replace(SAMPLING, max_tokens=64))
    if not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    pinned = manifest.load(REPO_ROOT / "catalog/qwen4-35b-a3b-q4_k_m.json")
    shards = shard_paths(pinned)
    layout = gguf_layout.layout(shards)
    files = yaml.safe_load((REPO_ROOT / "configs/frozen.yaml").read_text())["data"]["lcb"]["files"]
    # Dev problems: the latency list was cut from the test split.
    problems = lcb.read_split(REPO_ROOT / "data/splits", REPO_ROOT / "data/raw/lcb", files,
                              "dev")[:1 if arguments.rehearse else PROMPTS]
    detected = machine.detect(Path.home() / ".cache/huggingface")
    [gpu] = detected.gpus
    caps = {"constrained": Allowance(8 * GIB, 16 * GIB),
            "standard": Allowance(12 * GIB, 32 * GIB),
            "native": Allowance(gpu.free_bytes - NATIVE_MARGIN,
                                detected.host_available_bytes - NATIVE_MARGIN)}
    (session / "layout.json").write_text(json.dumps(
        {"dense_bytes": layout.dense_bytes, "table_bytes": layout.table_bytes,
         "expert_bytes_by_layer": layout.expert_bytes_by_layer,
         "caps": {name: dataclasses.asdict(cap) for name, cap in caps.items()},
         "machine_warnings": list(detected.warnings)}, indent=1) + "\n")
    with open(session / "attempts.csv", "a", newline="") as attempts_file, \
            open(session / "requests.csv", "a", newline="") as requests_file:
        attempts_csv = csv.DictWriter(attempts_file, ATTEMPT_FIELDS)
        requests_csv = csv.DictWriter(requests_file, REQUEST_FIELDS)
        if attempts_file.tell() == 0:
            attempts_csv.writeheader()
            requests_csv.writeheader()
        for profile in arguments.profiles:
            cap = caps[profile]
            backend = llama_cpp.LlamaCpp(pinned, shards, PORT, session / f"serve-{profile}.log")
            host_layers = first_host_layers(layout, cap.gpu_bytes, FIRST_RESERVE)
            per_layer = max(layout.expert_bytes_by_layer.values())
            tried, best = set(), None
            for attempt in range(ATTEMPTS):
                tried.add(host_layers)
                plan = plan_for(pinned, gpu, cap, host_layers, layout.layers)
                peak = measure(profile, attempt, "cold", host_layers, backend, plan, problems,
                               attempts_csv, requests_csv)
                attempts_file.flush()
                requests_file.flush()
                if peak is None:
                    break
                if peak <= cap.gpu_bytes:
                    best = host_layers
                    # Room for whole layers of experts on the GPU, keeping one layer spare.
                    room = math.floor((cap.gpu_bytes - peak) / per_layer) - 1
                    if room <= 0:
                        break
                    step = -room
                else:
                    step = math.ceil((peak - cap.gpu_bytes) / per_layer) + 1
                following = min(layout.layers, max(0, host_layers + step))
                if following in tried or following == host_layers:
                    break
                host_layers = following
            if best is not None:
                plan = plan_for(pinned, gpu, cap, best, layout.layers)
                measure(profile, "chosen", "warm", best, backend, plan, problems,
                        attempts_csv, requests_csv)
            attempts_file.flush()
            requests_file.flush()


if __name__ == "__main__":
    main()
