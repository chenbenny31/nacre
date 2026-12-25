"""Nacre's default desktop model, using the original-weight ggml-org Q4_K_M build."""

import os
import shutil
import socket
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

from nacre import engines, gguf_layout, machine, manifest, planning
from nacre.backends import Allowance, Placement, Plan, Workload, llama_cpp, openai_compatible
from nacre.gen import Sampling
from nacre.planning import GIB

CATALOG = "qwen4-35b-a3b-q4_k_m.json"
MODEL = "qwen4-35b-a3b"
# Measured headers from runs/2026-12-15-qwen4-profiles/layout.json. Re-read before launch.
LAYOUT = gguf_layout.Layout(None, 3247182336, 11520258048, dict.fromkeys(range(40), 452984832))
# For this 32K single-slot build, measured peak minus resident weights was about
# 0.93–1.16 GiB in the short desktop and long repo runs. Recheck on every launch.
GPU_RESERVE = 5 * GIB // 4
HOST_RESERVE = 3 * GIB  # runtime plus space for pages of the lazy embedding table
CONTEXT = 32768
ALTERNATIVE = "For the smaller model use nacre --model coder-3b."


def pinned():
    checkout = Path(__file__).resolve().parents[1] / "catalog" / CATALOG
    installed = Path(sysconfig.get_path("data")) / "share/nacre" / CATALOG
    return manifest.load(checkout if checkout.is_file() else installed)


def candidates(preview, layout=LAYOUT, *, minimum_layers=None):
    """Build up to three distinct feasible placements for each visible GPU."""
    chosen = preview["profiles"][preview["profile"]]
    host = chosen["host"]
    if not host or not chosen["gpus"]:
        raise ValueError("Qwen4 needs a visible NVIDIA GPU and known host headroom.")
    devices = chosen["gpus"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        allowed = {token.strip() for token in visible.split(",") if token.strip()}
        devices = [gpu for i, gpu in enumerate(devices)
                   if str(i) in allowed or gpu["uuid"] in allowed]
        if not devices:
            raise ValueError("Qwen4 needs a GPU visible through CUDA_VISIBLE_DEVICES.")

    dense_and_experts = layout.dense_bytes + sum(layout.expert_bytes_by_layer.values())
    choices = []
    minimum_host = None
    for gpu in devices:
        feasible = []
        start = (minimum_layers or {}).get(gpu["uuid"], 0)
        for layers in range(start, layout.layers + 1):
            moved = layout.host_expert_bytes(layers)
            resident = dense_and_experts - moved
            if resident + GPU_RESERVE > gpu["budget_bytes"]:
                continue
            needed = moved + HOST_RESERVE
            minimum_host = needed if minimum_host is None else min(needed, minimum_host)
            if needed > host["budget_bytes"]:
                break
            feasible.append(dict(
                model=MODEL, build="Q4_K_M", gpu_uuid=gpu["uuid"], gpu_name=gpu["name"],
                gpu_budget_bytes=gpu["budget_bytes"], host_budget_bytes=host["budget_bytes"],
                host_layers=layers, layers=layout.layers, gpu_weight_bytes=resident,
                gpu_estimate_bytes=resident + GPU_RESERVE, host_minimum_bytes=needed,
                host_expert_bytes=moved, lazy_table_bytes=layout.table_bytes,
                context_tokens=CONTEXT))
        if feasible:
            # One or two additional GiB of GPU headroom, rounded up to whole expert layers.
            # Preserve distinct fallbacks even when the available host RAM is tight.
            stride = max(1, -(-GIB // max(layout.expert_bytes_by_layer.values())))
            indices = {0, min(stride, len(feasible) // 2), min(2 * stride, len(feasible) - 1)}
            choices.extend(feasible[i] for i in sorted(indices))
    if not choices:
        if minimum_host is not None:
            raise ValueError(f"Qwen4 needs an estimated {minimum_host / GIB:.2f} GiB RAM for "
                             f"the best split. Available budget {host['budget_bytes']/GIB:.2f} GiB.")
        raise ValueError("Qwen4's dense weights and KV buffer do not fit the current VRAM budget.")
    return sorted(choices, key=lambda c: (c["host_layers"], -c["gpu_budget_bytes"]))


def estimate(preview, layout=LAYOUT):
    return candidates(preview, layout)[0]


def summary(split):
    return (f"Qwen4-35B-A3B Q4_K_M · {split['host_layers']}/{split['layers']} expert layers "
            f"on CPU · estimated VRAM {split['gpu_estimate_bytes']/GIB:.2f} GiB "
            f"of {split['gpu_budget_bytes']/GIB:.2f} GiB · "
            f"RAM budget {split['host_budget_bytes']/GIB:.2f} GiB")


def render_candidates(choices):
    lines = ["Qwen4-35B-A3B Q4_K_M · 32K context · estimated placements",
             "  CPU layers    VRAM incl. buffers    Min. RAM budget    GPU"]
    for i, item in enumerate(choices):
        mark = "*" if i == 0 else " "
        lines.append(f"{mark} {item['host_layers']:>3}/{item['layers']:<3} "
                     f"{item['gpu_estimate_bytes']/GIB:>15.2f} GiB "
                     f"{item['host_minimum_bytes']/GIB:>14.2f} GiB    {item['gpu_name']}")
    lines.append("* Fewest expert layers on CPU within both live budgets. "
                 "RAM shown includes a startup reserve. Actual use varies with mapped pages.")
    return "\n".join(lines)


def plan(pin, split, max_tokens):
    count = split["host_layers"]
    if count == 0:
        experts = Placement("experts", "gpu", "gpu")
    elif count == split["layers"]:
        experts = Placement("experts", "host", "cpu")
    else:
        experts = Placement("experts", "split", "cpu", host_layers=count)
    placement = (Placement("dense", "gpu", "gpu"), experts,
                 Placement("ngram-embedding", "file", "cpu"))
    workload = Workload(CONTEXT, 1, "off", Sampling(1, 0.7, 0.8, max_tokens), 20)
    allowance = Allowance(split["gpu_budget_bytes"], split["host_budget_bytes"])
    return Plan(manifest.digest(pin), "llama.cpp", pin.engine.tag, split["gpu_uuid"],
                allowance, workload, placement, mtp=False)


def _confirm(label):
    if not sys.stdin.isatty():
        raise RuntimeError(f"Missing {label}. Run nacre interactively once to download it.")
    try:
        accepted = input(f"Download {label}? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        accepted = False
    if not accepted:
        raise RuntimeError("Download skipped.")


def _assets(pin, offline):
    from huggingface_hub import constants, try_to_load_from_cache

    try:
        engines.llama_server(pin.engine)
        engine_missing = False
    except FileNotFoundError:
        engine_missing = True
    paths, missing = [], []
    for file in pin.weights:
        found = try_to_load_from_cache(file.repo, file.path, revision=file.revision)
        path = Path(found) if isinstance(found, str) else None
        if path is None or not path.is_file() or path.stat().st_size != file.size_bytes:
            missing.append(file)
            path = None
        paths.append(path)
    if (missing or engine_missing) and (offline or constants.HF_HUB_OFFLINE):
        raise RuntimeError("Qwen4 or its pinned llama.cpp runtime is missing in offline mode.")
    if missing:
        need = sum(file.size_bytes for file in missing)
        volume = Path(constants.HF_HUB_CACHE).expanduser().resolve()
        while not volume.exists():
            volume = volume.parent
        if shutil.disk_usage(volume).free < need + GIB:
            raise RuntimeError(f"Insufficient free disk for {need / 1e9:.2f} GB of Qwen4 weights.")
        _confirm(f"Qwen4-35B-A3B Q4_K_M from ggml-org ({need / 1e9:.2f} GB missing)")
    if engine_missing:
        _confirm(f"llama.cpp {pin.engine.tag} and CUDA runtime (about 0.7 GB)")
        engines.install(pin.engine)
    return [path if path is not None else manifest.download(file)
            for path, file in zip(paths, pin.weights, strict=True)]


def _live(prefs, layout=LAYOUT, minimum_layers=None):
    state = machine.detect(Path.cwd())
    if state.architecture != "x86_64" or not shutil.which("systemd-run"):
        raise RuntimeError("This Qwen4 runtime needs Linux x86-64 and user systemd scopes. "
                           + ALTERNATIVE)
    try:
        return candidates(planning.preview(state, prefs), layout, minimum_layers=minimum_layers)
    except ValueError as exc:
        raise RuntimeError(f"{exc} {ALTERNATIVE}") from exc


class VRAMExceeded(RuntimeError):
    """Retry with fewer expert weights on the affected card."""


class Desktop:
    """Own a private local llama.cpp process for the duration of one chat."""

    def __init__(self):
        self.backend = self.logs = None
        self.minimum_layers = {}
        self.last_stats = None

    def start(self, prefs, offline, max_tokens):
        if max_tokens >= CONTEXT:
            raise ValueError(f"Choose an output limit below the {CONTEXT} token context.")
        pin = pinned()
        _live(prefs)  # Check before offering a large download.
        shards = _assets(pin, offline)
        layout = gguf_layout.layout(shards)
        if (layout.dense_bytes != LAYOUT.dense_bytes or layout.table_bytes != LAYOUT.table_bytes
                or layout.expert_bytes_by_layer != LAYOUT.expert_bytes_by_layer):
            raise RuntimeError("The cached GGUF layout differs from the pinned Qwen4 build.")
        self.prefs, self.pin, self.shards = prefs, pin, shards
        self.layout, self.max_tokens = layout, max_tokens
        self.logs = tempfile.TemporaryDirectory(prefix="nacre-qwen4-")
        self._launch()

    def _launch(self):
        started = time.monotonic()
        for attempt in range(3):
            self.choices = _live(self.prefs, self.layout, self.minimum_layers)
            split = self.choices[0]
            self.plan = plan(self.pin, split, self.max_tokens)
            print(summary(split), file=sys.stderr)
            try:
                self._start_server()
                self._check_peak()
            except VRAMExceeded:
                self._back_off()
                if attempt == 2:
                    raise
                print("Retrying with a different placement after GPU memory pressure.", file=sys.stderr)
                continue
            self.startup_seconds = time.monotonic() - started
            return

    def _back_off(self):
        # Release the old process before sampling headroom for its replacement.
        self.backend.stop()
        self.backend = None
        previous = self.choices[0]
        gpu = previous["gpu_uuid"]
        self.minimum_layers[gpu] = next(
            (item["host_layers"] for item in self.choices[1:] if item["gpu_uuid"] == gpu),
            self.layout.layers + 1)

    def _start_server(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        logfile = Path(self.logs.name) / "server.log"
        self.backend = llama_cpp.LlamaCpp(self.pin, self.shards, port, logfile,
                                         served_name=MODEL, cache_ram_mib=0)
        try:
            self.backend.start(self.plan)
        except RuntimeError as exc:
            log = logfile.read_text(errors="replace").lower() if logfile.exists() else ""
            if any(word in log for word in ("cuda out of memory", "cuda error: out of memory",
                                            "cudamalloc failed", "failed to allocate cuda")):
                raise VRAMExceeded("CUDA could not allocate memory for Qwen4.") from exc
            raise RuntimeError("Could not start Qwen4. Check the NVIDIA driver, available "
                               "memory and systemd user session.") from exc

    def _check_peak(self):
        peak = self.backend.meters().gpu_sampled_peak_bytes
        if peak is not None and peak > self.plan.allowance.gpu_bytes:
            raise VRAMExceeded("Qwen4 exceeded the planned VRAM budget. Stopping this server.")

    def complete(self, body, show):
        if self.backend is None:
            self._launch()
        if not self.backend.is_healthy():
            raise RuntimeError("The Qwen4 server stopped. Check available system memory.")
        request = llama_cpp.request_body(MODEL, body["messages"], 0, self.plan.workload)
        request["presence_penalty"] = 1.5
        result = openai_compatible.local_completion(self.backend.port, request, on_answer=show)
        try:
            self._check_peak()
        except VRAMExceeded:
            # The answer has already streamed. Never replay a user's prompt.
            self.last_stats = self.stats()
            self._back_off()
            print("VRAM budget exceeded. The next turn will use a new placement.", file=sys.stderr)
        return result

    def stats(self):
        if self.backend is None:
            return self.last_stats
        meters = self.backend.meters()
        def gib(size):
            return f"{size / GIB:.2f} GiB" if size is not None else "unknown"

        return (f"{self.startup_seconds:.2f}s server startup | "
                f"sampled peaks {gib(meters.gpu_sampled_peak_bytes)} VRAM, "
                f"{gib(meters.host_combined_peak_bytes)} RAM including mapped files")

    def close(self):
        try:
            if self.backend:
                self.backend.stop()
        finally:
            if self.logs:
                self.logs.cleanup()
