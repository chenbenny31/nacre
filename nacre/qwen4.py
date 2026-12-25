"""Nacre's default desktop model, using the original-weight ggml-org Q4_K_M build."""

import http.client
import os
import shutil
import socket
import sys
import sysconfig
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from nacre import engines, gguf_layout, machine, manifest, planning, tuning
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
PROBES = (
    "List ten uses of the Python standard library.",
    "Explain in 100 words how a unit test can check a boundary condition.",
    "Write a Python function that merges two sorted lists. Include comments and tests.",
    "Give eight practical examples of how to make a command line tool easier to use.",
)
PROBE_TOKENS = 48


def pinned():
    checkout = Path(__file__).resolve().parents[1] / "catalog" / CATALOG
    installed = Path(sysconfig.get_path("data")) / "share/nacre" / CATALOG
    return manifest.load(checkout if checkout.is_file() else installed)


def _cache_path(preview, gpu_uuid):
    host = preview["profiles"][preview["profile"]]["host"]
    return tuning.cache_path(gpu_uuid, host["total_bytes"], manifest.digest(pinned()),
                             CONTEXT, preview["profile"])


def _shortlist(feasible, stride, data, target):
    """Use matching measured splits even if live headroom moved by a layer or two."""
    # Retain the original spacing when there are no usable measurements.
    indices = {0, min(stride, len(feasible) // 2), min(2 * stride, len(feasible) - 1)}
    defaults = [feasible[i] for i in sorted(indices)]
    # A run on a busy desktop may only have tested much slower, CPU-heavy placements.
    # Keep measurements in the range that today's planner would explore.
    tested = [item for item in feasible[:max(indices) + 1] if item["host_layers"] in data]
    if not tested:
        return defaults
    scores = [data[item["host_layers"]] for item in tested]
    winner = tuning.choose(scores, target)
    for item, score in zip(tested, scores, strict=True):
        item["measurement"] = asdict(score)
        item["target_met"] = score.decode_tps >= target
    tested.sort(key=lambda item: item["host_layers"] != winner.host_layers)
    return (tested + [item for item in defaults if item not in tested])[:3]


def candidates(preview, layout=LAYOUT, *, minimum_layers=None, use_cache=False):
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
    cards = []
    minimum_host = None
    excluded = False
    for gpu in devices:
        feasible = []
        data = tuning.load(_cache_path(preview, gpu["uuid"])) if use_cache else {}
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
            if layers in data and not data[layers].fits(gpu["budget_bytes"], host["budget_bytes"]):
                excluded = True
                continue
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
            shortlist = _shortlist(feasible, stride, data, preview["target_tps"])
            cards.append((feasible[0]["host_layers"], -gpu["budget_bytes"], shortlist))
    if not cards:
        if excluded:
            raise ValueError("Previously measured peaks exceed the current memory budgets.")
        if minimum_host is not None:
            raise ValueError(f"Qwen4 needs an estimated {minimum_host / GIB:.2f} GiB RAM for "
                             f"the best split. Available budget {host['budget_bytes']/GIB:.2f} GiB.")
        raise ValueError("Qwen4's dense weights and KV buffer do not fit the current VRAM budget.")
    # Select the GPU by memory fit, then compare placements on that same GPU.
    return [item for _, _, group in sorted(cards, key=lambda card: card[:2]) for item in group]


def estimate(preview, layout=LAYOUT):
    return candidates(preview, layout)[0]


def summary(split):
    note = ""
    if sample := split.get("measurement"):
        goal = "meets goal" if split["target_met"] else "below goal"
        note = f" · measured {sample['decode_tps']:.1f} tok/s ({goal})"
    return (f"Qwen4-35B-A3B Q4_K_M · {split['host_layers']}/{split['layers']} expert layers "
            f"on CPU · estimated VRAM {split['gpu_estimate_bytes']/GIB:.2f} GiB "
            f"of {split['gpu_budget_bytes']/GIB:.2f} GiB · "
            f"RAM budget {split['host_budget_bytes']/GIB:.2f} GiB{note}")


def render_candidates(choices):
    lines = ["Qwen4-35B-A3B Q4_K_M · 32K context · live placements",
             "  CPU layers    Est. VRAM    Min. RAM budget    Warm tok/s    GPU"]
    for i, item in enumerate(choices):
        mark = "*" if i == 0 else " "
        rate = f"{item['measurement']['decode_tps']:.1f}" if "measurement" in item else "—"
        lines.append(f"{mark} {item['host_layers']:>3}/{item['layers']:<3} "
                     f"{item['gpu_estimate_bytes']/GIB:>8.2f} GiB "
                     f"{item['host_minimum_bytes']/GIB:>14.2f} GiB "
                     f"{rate:>12}    {item['gpu_name']}")
    if "measurement" not in choices[0]:
        lines.append("* Fewest CPU expert layers within both live budgets.")
    elif choices[0]["target_met"]:
        lines.append(f"* Meets the speed goal. Lowest measured VRAM within {tuning.LATENCY_SLACK:.0%} "
                     f"of the best estimated {tuning.REPLY_TOKENS}-token wait among qualifying splits.")
    else:
        lines.append("* Fastest measured split on this GPU. All eligible measurements missed the goal.")
    lines.append("RAM includes a startup reserve. Actual use varies with mapped pages.")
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


def _preview(prefs):
    state = machine.detect(Path.cwd())
    if state.architecture != "x86_64" or not shutil.which("systemd-run"):
        raise RuntimeError("This Qwen4 runtime needs Linux x86-64 and user systemd scopes. "
                           + ALTERNATIVE)
    return planning.preview(state, prefs)


def _live(prefs, layout=LAYOUT, minimum_layers=None, *, use_cache=False):
    try:
        return candidates(_preview(prefs), layout, minimum_layers=minimum_layers, use_cache=use_cache)
    except ValueError as exc:
        raise RuntimeError(f"{exc} {ALTERNATIVE}") from exc


class VRAMExceeded(RuntimeError):
    """Retry with fewer expert weights on the affected card."""


class Desktop:
    """Own a private local llama.cpp process for the duration of one chat."""

    def __init__(self, *, auto_tune=False):
        self.backend = self.logs = None
        self.minimum_layers = {}
        self.last_stats = None
        self.auto_tune = auto_tune

    def start(self, prefs, offline, max_tokens):
        self._prepare(prefs, offline, max_tokens)
        if self.auto_tune:
            self._calibrate()
        self._launch()

    def tune(self, prefs, offline):
        """Explicitly refresh calibration and exit without running a chat."""
        self._prepare(prefs, offline, PROBE_TOKENS)
        self._calibrate(force=True)
        return _live(prefs, self.layout, self.minimum_layers, use_cache=True)

    def _prepare(self, prefs, offline, max_tokens):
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

    def _calibrate(self, *, force=False):
        preview = _preview(self.prefs)
        choices = candidates(preview, self.layout)
        gpu = choices[0]["gpu_uuid"]
        trials = [item for item in choices if item["gpu_uuid"] == gpu]
        path = _cache_path(preview, gpu)
        if not force and (len(trials) < 2 or tuning.load(path)):
            return
        print(f"Checking {len(trials)} local placements with short built-in prompts. "
              "Use --no-tune to skip automatic checks.", file=sys.stderr)
        results = []
        started = time.monotonic()
        for i, trial in enumerate(trials, 1):
            # A slow or busy machine shouldn't spend the whole session on calibration.
            if not force and time.monotonic() - started >= 30:
                print("Stopping automatic checks after 30 seconds.", file=sys.stderr)
                break
            layers = trial["host_layers"]
            # Each probe gets new allowances, with the previous server fully stopped.
            try:
                fresh = candidates(_preview(self.prefs), self.layout, minimum_layers={gpu: layers})
            except ValueError:
                # Other, less RAM-intensive splits may still fit when chat starts.
                fresh = []
            split = next((c for c in fresh if c["gpu_uuid"] == gpu and
                          c["host_layers"] == layers), None)
            if split is None:
                print(f"Skipping {layers} CPU layers after a change in available memory.",
                      file=sys.stderr)
                continue
            print(f"Checking {i}/{len(trials)} · {layers} expert layers on CPU.", file=sys.stderr)
            try:
                measurement = self._probe(split)
            except VRAMExceeded:
                self.minimum_layers[gpu] = layers + 1
                print("Skipping this split after GPU memory pressure.", file=sys.stderr)
                continue
            except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
                print(f"Stopping placement checks ({exc}).", file=sys.stderr)
                break
            finally:
                self._stop_server()
            results.append(measurement)
            print(f"  {measurement.decode_tps:.1f} tok/s · "
                  f"{measurement.first_answer_seconds:.2f}s to first answer · "
                  f"peaks {measurement.gpu_peak_bytes/GIB:.2f} GiB VRAM, "
                  f"{measurement.host_peak_bytes/GIB:.2f} GiB RAM", file=sys.stderr)
        if len(results) < min(2, len(trials)):
            if force:
                raise RuntimeError("Could not measure enough placements. Previous results kept.")
            print("Using current memory estimates for this launch.", file=sys.stderr)
            return
        try:
            tuning.save(path, results)
            print(f"Saved {len(results)} placement measurements "
                  f"after {time.monotonic() - started:.1f}s of calibration.", file=sys.stderr)
        except OSError as exc:
            if force:
                raise
            print(f"Could not save calibration ({exc}). Using memory estimates.", file=sys.stderr)

    def _probe(self, split):
        self.plan = plan(self.pin, split, PROBE_TOKENS)
        self._start_server()
        self._check_peak()
        timings = []
        for i, prompt in enumerate(PROBES):
            request = self._request([{"role": "user", "content": prompt}])
            if i == 0:
                request["max_tokens"] = 16  # Warm the runtime before timing replies.
            answer, timing = openai_compatible.local_completion(self.backend.port, request)
            self._check_peak()
            if not answer.strip():
                raise ValueError("Probe returned no visible answer.")
            if i:
                timings.append(timing)
        return tuning.measure(split["host_layers"], timings, self.backend.meters())

    def _launch(self):
        started = time.monotonic()
        for attempt in range(3):
            self.choices = _live(self.prefs, self.layout, self.minimum_layers, use_cache=self.auto_tune)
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
        self._stop_server()
        previous = self.choices[0]
        gpu = previous["gpu_uuid"]
        # The measured winner can already have more CPU layers than the first fallback.
        self.minimum_layers[gpu] = min(
            (item["host_layers"] for item in self.choices[1:] if item["gpu_uuid"] == gpu
             and item["host_layers"] > previous["host_layers"]),
            default=previous["host_layers"] + 1)

    def _stop_server(self):
        if self.backend:
            self.backend.stop()
            self.backend = None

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

    def _request(self, messages):
        request = llama_cpp.request_body(MODEL, messages, 0, self.plan.workload)
        request["presence_penalty"] = 1.5
        return request

    def complete(self, body, show):
        if self.backend is None:
            self._launch()
        if not self.backend.is_healthy():
            raise RuntimeError("The Qwen4 server stopped. Check available system memory.")
        request = self._request(body["messages"])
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
            self._stop_server()
        finally:
            if self.logs:
                self.logs.cleanup()
