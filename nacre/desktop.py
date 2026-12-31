"""Automatic desktop deployment for a cataloged GGUF build."""

import math
import shutil
import socket
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from nacre import catalog, engines, gguf_layout, machine, manifest, planning, runtime, tuning
from nacre.backends import Allowance, llama_cpp, openai_compatible
from nacre.planning import GIB


def _cache_path(preview, gpu_uuid, model=catalog.DEFAULT):
    host = preview["profiles"][preview["profile"]]["host"]
    # Auto can revisit the same split under a different budget on the next launch.
    scope = planning.AUTO if preview["automatic"] else preview["profile"]
    return tuning.cache_path(gpu_uuid, host["total_bytes"], model.fingerprint, model.context, scope)


def _shortlist(feasible, data, target):
    """Use matching measured splits even if live headroom moved by a layer or two."""
    count = min(len(feasible), planning.POLICY.selection.shortlist_size)
    step = planning.POLICY.selection.offload_step_mib << 20
    defaults = []
    for item in feasible:
        # With mixed quantization, equal layer counts can move very different byte totals.
        if not defaults or item["host_expert_bytes"] - defaults[-1]["host_expert_bytes"] >= step:
            defaults.append(item)
            if len(defaults) == count:
                break
    if len(defaults) < count:
        # Too little room for the requested step. Spread picks over the feasible rows.
        defaults = [feasible[math.ceil(i * (len(feasible) - 1) / (count - 1))]
                    for i in range(count)]
    tested = [item for item in feasible if item["host_layers"] in data]
    if not tested:
        return defaults
    scores = [data[item["host_layers"]] for item in tested]
    winner = tuning.choose(scores, target)
    tested.sort(key=lambda item: (item["host_layers"] != winner.host_layers,
                                  data[item["host_layers"]].reply_seconds))
    return (tested + [item for item in defaults if item not in tested])[:count]


def _adapt(choices, history, measurements, target):
    """Reconsider a slow split among already feasible alternatives on this card."""
    original = choices[0]["host_layers"]
    slowdown = runtime.load(history, original)
    if slowdown is None:
        return
    minimum_speed = slowdown.recent_tps * (1 + planning.POLICY.selection.min_switch_gain)
    alternatives = []
    for item in choices[1:]:
        layers = item["host_layers"]
        score = measurements.get(layers)
        if not score or score.decode_tps < minimum_speed:
            continue
        # Moving more expert weights to the host could aggravate memory pressure.
        if (slowdown.high_ram or slowdown.heavy_reads) and layers >= original:
            continue
        if runtime.load(history, layers) is None:
            alternatives.append(score)
    if alternatives:
        selected = tuning.choose(alternatives, target).host_layers
        choices.sort(key=lambda item: item["host_layers"] != selected)
    choices[0]["runtime_decision"] = dict(previous_host_layers=original,
                                          changed=bool(alternatives), slowdown=asdict(slowdown))


def _decision_text(decision):
    conditions = runtime.Slowdown(**decision["slowdown"])
    action = ("Trying a different measured split." if decision["changed"]
              else "Keeping this split. No suitable measured alternative fits.")
    return (f"Previous session with {decision['previous_host_layers']} CPU layers slowed from "
            f"{conditions.describe()}. {action}")


@dataclass
class PlacementSearch:
    shortlist: list[dict]
    feasible: list[dict]
    blocked: list[str]


def search(preview, model=catalog.DEFAULT, *, minimum_layers=None, use_cache=False):
    """Rank a small subset per GPU and retain the feasible set for inspection."""
    simulated = preview["simulated"]
    chosen = preview["profiles"][preview["profile"]]
    host = chosen["host"]
    budgets = {gpu["uuid"]: gpu["budget_bytes"] for gpu in chosen["gpus"]}
    names = {gpu["uuid"]: gpu["name"] for gpu in chosen["gpus"]}
    groups = llama_cpp.placements(model, preview["system"], preview["architecture"],
                                 budgets, host["budget_bytes"] if host else None,
                                 minimum_layers=minimum_layers, simulated=simulated)
    if not groups:
        raise ValueError(f"{model.title} needs a visible NVIDIA GPU. Check CUDA_VISIBLE_DEVICES.")
    # The same weights use a different pinned runtime on Apple Silicon.
    fingerprint = (model.for_metal() if preview["unified_memory"] else model).fingerprint
    cards = []
    blocked = []
    for group in groups:
        gpu, allowance = group.uuid, group.allowance
        name = "Apple Silicon" if allowance.unified else names[gpu]
        if group.unavailable:
            blocked.append(f"{name} · {group.unavailable}")
            continue
        history = (_cache_path(preview, gpu, model)
                   if use_cache and not simulated and not allowance.unified else None)
        data = tuning.reference(preview, gpu, fingerprint) if history else {}
        feasible = []
        for split in group.splits:
            layers = split["host_layers"]
            item = dict(
                profile=preview["profile"], model=model.pin.model, build=model.quantization,
                label=model.label,
                build_fingerprint=fingerprint,
                unified_memory=allowance.unified, simulated=simulated, gpu_uuid=gpu, gpu_name=name,
                gpu_budget_bytes=allowance.gpu_bytes, host_budget_bytes=allowance.host_bytes,
                context_tokens=model.context, **split)
            if score := data.get(layers):
                if not score.fits(allowance.gpu_bytes, allowance.host_bytes):
                    continue
                item.update(measurement=asdict(score), measurement_source=tuning.BENCHMARK,
                            target_met=score.decode_tps >= preview["target_tps"])
            feasible.append(item)
        if not feasible:
            blocked.append(f"{name} · Previously measured peaks exceed the current memory budgets.")
            continue
        shortlist = _shortlist(feasible, data, preview["target_tps"])
        if history:
            _adapt(shortlist, history, data, preview["target_tps"])
        priority = (feasible[0]["host_layers"], -allowance.gpu_bytes)
        cards.append((priority, shortlist, feasible))
    if not cards:
        raise ValueError(" ".join(blocked))
    # Select the GPU by memory fit, then compare placements on that same GPU.
    cards.sort(key=lambda card: card[0])
    shortlist = [item for _, ranked, _ in cards for item in ranked]
    # Keep the selected placement first in either view, even after runtime adaptation.
    feasible = [shortlist[0]]
    feasible.extend(item for _, _, rows in cards for item in rows if item is not shortlist[0])
    return PlacementSearch(shortlist, feasible, blocked)


def select(preview, model=catalog.DEFAULT, *, minimum_layers=None, use_cache=False):
    """Resolve the same profile for chat and plan, before starting any server."""
    if not preview["automatic"]:
        return search(preview, model, minimum_layers=minimum_layers, use_cache=use_cache)
    results = {}
    failures = []
    for name in preview["profiles"]:
        tier = dict(preview, profile=name)
        try:
            results[name] = search(tier, model, minimum_layers=minimum_layers, use_cache=use_cache)
        except ValueError as exc:
            failures.append(str(exc))
    if not results:
        raise ValueError(failures[-1])

    # Compare measured winners across budgets. Identical placements keep the
    # smallest envelope that covers both measured peaks and today's free memory.
    measured = {}
    for name, result in results.items():
        pick = result.shortlist[0]
        if "measurement" in pick:
            measured[name] = tuning.Measurement(**pick["measurement"])
    if measured:
        winner = tuning.choose(list(measured.values()), preview["target_tps"])
        selected = next(name for name, score in measured.items() if score == winner)
        reason = "Automatic selection used maintainer timings for matching hardware."
    else:
        # Without timings, avoid spending extra memory for a speculative speedup.
        # Widen the default budget only if no placement fits it.
        preferred = results.get(planning.DEFAULT_PROFILE) or next(iter(results.values()))
        best = preferred.shortlist[0]
        selected = next(name for name, result in results.items()
                        if (result.shortlist[0]["gpu_uuid"], result.shortlist[0]["host_layers"])
                        == (best["gpu_uuid"], best["host_layers"]))
        reason = "Automatic selection used the published memory estimates."
    preview.update(profile=selected, selection_reason=reason)
    return results[selected]


def candidates(preview, model=catalog.DEFAULT, *, minimum_layers=None, use_cache=False):
    """Return the selected split and bounded fallbacks for each visible GPU."""
    return search(preview, model, minimum_layers=minimum_layers, use_cache=use_cache).shortlist


def estimate(preview, model=catalog.DEFAULT):
    return candidates(preview, model)[0]


def summary(split):
    if split.get("unified_memory"):
        return (f"{split['label']} · Metal · {split['context_tokens']:,} context · "
                f"estimated {split['host_minimum_bytes']/GIB:.2f} GiB of "
                f"{split['host_budget_bytes']/GIB:.2f} GiB unified memory. "
                "Sampled RSS checks only, no OS-enforced cap.")
    note = ""
    if sample := split.get("measurement"):
        goal = "meets goal" if split["target_met"] else "below goal"
        note = f" · maintainer reference {sample['decode_tps']:.1f} tok/s ({goal})"
    if decision := split.get("runtime_decision"):
        note += "\n" + _decision_text(decision)
    return (f"{split['label']} · {split['host_layers']}/{split['layers']} expert layers "
            f"on CPU · estimated VRAM {split['gpu_estimate_bytes']/GIB:.2f} GiB "
            f"of {split['gpu_budget_bytes']/GIB:.2f} GiB · "
            f"RAM budget {split['host_budget_bytes']/GIB:.2f} GiB{note}")


def render_candidates(choices, *, total=None):
    first = choices[0]
    if first.get("unified_memory"):
        return summary(first)
    lines = [f"{first['label']} · {first['context_tokens']:,} context · placement estimates"]
    if total is not None:
        suffix = " Add --all to see every split." if total > len(choices) else ""
        lines.append(f"Showing {len(choices)} of {total} feasible placements.{suffix}")
    lines.append("  CPU layers    Est. VRAM    Min. RAM budget    Ref. tok/s    GPU")
    for i, item in enumerate(choices):
        mark = "*" if i == 0 else " "
        rate = f"{item['measurement']['decode_tps']:.1f}" if "measurement" in item else "—"
        lines.append(f"{mark} {item['host_layers']:>3}/{item['layers']:<3} "
                     f"{item['gpu_estimate_bytes']/GIB:>8.2f} GiB "
                     f"{item['host_minimum_bytes']/GIB:>14.2f} GiB "
                     f"{rate:>12}    {item['gpu_name']}")
    if decision := choices[0].get("runtime_decision"):
        lines.append("* " + _decision_text(decision))
    elif "measurement" not in choices[0]:
        lines.append("* Fewest CPU expert layers within both memory budgets.")
    elif choices[0]["target_met"]:
        lines.append(f"* Meets the speed goal. Lowest measured VRAM within {tuning.LATENCY_SLACK:.0%} "
                     f"of the best estimated {tuning.REPLY_TOKENS}-token wait among qualifying splits.")
    else:
        lines.append("* Fastest measured split on this GPU. All eligible measurements missed the goal.")
    lines.append("RAM includes a startup reserve. Actual use varies with mapped pages.")
    return "\n".join(lines)


def plan(model, split, max_tokens):
    if split.get("simulated"):
        raise ValueError("Simulated hardware is for estimates only.")
    unified = split.get("unified_memory", False)
    if unified:
        model = model.for_metal()
    if split.get("build_fingerprint") != model.fingerprint:
        raise ValueError("This placement belongs to a different build. Run nacre plan again.")
    allowance = Allowance(split["gpu_budget_bytes"], split["host_budget_bytes"], unified)
    return llama_cpp.deployment(model, split["gpu_uuid"], allowance, split["host_layers"],
                                model.workload(max_tokens))


def _confirm(label):
    if not sys.stdin.isatty():
        raise RuntimeError(f"Missing {label}. Run nacre interactively once to download it.")
    try:
        accepted = input(f"Download {label}? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        accepted = False
    if not accepted:
        raise RuntimeError("Download skipped.")


def _assets(model, offline):
    pin = model.pin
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
        raise RuntimeError(f"{model.label} or its pinned llama.cpp runtime is missing in offline mode.")
    if missing:
        need = sum(file.size_bytes for file in missing)
        volume = Path(constants.HF_HUB_CACHE).expanduser().resolve()
        while not volume.exists():
            volume = volume.parent
        if shutil.disk_usage(volume).free < need + GIB:
            raise RuntimeError(f"Insufficient free disk for {need / 1e9:.2f} GB of {model.label} weights.")
        _confirm(f"{model.label} from {pin.weights[0].repo} ({need / 1e9:.2f} GB missing)")
    if engine_missing:
        build = ("for Apple Silicon (Metal)" if model.macos_arm64 in pin.engine.assets
                 else "and CUDA runtime (about 0.7 GB)")
        _confirm(f"llama.cpp {pin.engine.tag} {build}")
        engines.install(pin.engine)
    return [path if path is not None else manifest.download(file)
            for path, file in zip(paths, pin.weights, strict=True)]


def _preview(prefs):
    state = machine.detect(Path.cwd())
    if not state.unified_memory and (state.system != "Linux" or state.architecture != "x86_64"
                                     or not shutil.which("systemd-run")):
        raise RuntimeError("Use native Apple Silicon or Linux x86-64 with systemd user scopes.")
    return planning.preview(state, prefs)


def _live(preview, model, minimum_layers=None, *, use_cache=False):
    try:
        return select(preview, model, minimum_layers=minimum_layers, use_cache=use_cache).shortlist
    except ValueError as exc:
        raise RuntimeError(f"{exc}{catalog.MODELS.suggestion(model.alias)}") from exc


class VRAMExceeded(RuntimeError):
    """Retry with fewer expert weights on the affected card."""


class Desktop:
    """Own a private local llama.cpp process for the duration of one chat."""

    def __init__(self, model=catalog.DEFAULT, *, adapt=False):
        self.model = model
        self.backend = self.logs = None
        self.minimum_layers = {}
        self.last_stats = None
        self.adapt = adapt
        self.monitor = None
        self.reply_reads = self.reply_ram = None

    def start(self, prefs, offline, max_tokens):
        self._prepare(prefs, offline, max_tokens)
        self._launch()

    def _prepare(self, prefs, offline, max_tokens):
        self.model.workload(max_tokens)
        preview = _preview(prefs)
        _live(preview, self.model, use_cache=self.adapt)  # Check before offering a download.
        if preview["unified_memory"]:
            self.model = self.model.for_metal()
            self.adapt = False
        shards = _assets(self.model, offline)
        layout = gguf_layout.layout(shards)
        expected = self.model.layout
        if (layout.dense_bytes != expected.dense_bytes or layout.table_bytes != expected.table_bytes
                or layout.expert_bytes_by_layer != expected.expert_bytes_by_layer):
            raise RuntimeError("The cached GGUF layout differs from the catalog build.")
        self.prefs, self.shards, self.max_tokens = prefs, shards, max_tokens
        self.logs = tempfile.TemporaryDirectory(prefix="nacre-desktop-")

    def _launch(self):
        started = time.monotonic()
        attempts = planning.POLICY.selection.launch_attempts
        for attempt in range(attempts):
            preview = _preview(self.prefs)
            self.choices = _live(preview, self.model, self.minimum_layers, use_cache=self.adapt)
            split = self.choices[0]
            self.plan = plan(self.model, split, self.max_tokens)
            mode = "automatic" if preview["automatic"] else "pinned"
            print(f"Profile {split['profile']} ({mode}) · {summary(split)}", file=sys.stderr)
            try:
                self._start_server()
                self._check_peak()
            except VRAMExceeded:
                self._back_off()
                if attempt + 1 == attempts:
                    raise
                print("Retrying with a different placement after GPU memory pressure.", file=sys.stderr)
                continue
            self.startup_seconds = time.monotonic() - started
            if self.adapt:
                self.history = _cache_path(preview, split["gpu_uuid"], self.model)
                self.monitor = runtime.Monitor(split["host_budget_bytes"],
                                               runtime.load(self.history, split["host_layers"]))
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
        self.backend = llama_cpp.LlamaCpp(self.model.pin, self.shards, port, logfile,
                                         served_name=self.model.pin.model, cache_ram_mib=0)
        try:
            self.backend.start(self.plan)
        except RuntimeError as exc:
            if self.plan.allowance.unified:
                raise RuntimeError("Could not start llama.cpp on Metal. Check available "
                                   "unified memory and the macOS runtime.") from exc
            log = logfile.read_text(errors="replace").lower() if logfile.exists() else ""
            if any(word in log for word in ("cuda out of memory", "cuda error: out of memory",
                                            "cudamalloc failed", "failed to allocate cuda")):
                raise VRAMExceeded("CUDA could not allocate memory for this build.") from exc
            raise RuntimeError("Could not start llama.cpp. Check the NVIDIA driver, available "
                               "memory and systemd user session.") from exc

    def _check_peak(self):
        readings = self.backend.meters()
        if self.plan.allowance.unified:
            peak = readings.host_combined_peak_bytes
            if peak is not None and peak > self.plan.allowance.host_bytes:
                self._stop_server()
                raise RuntimeError("Sampled server RSS exceeded the unified memory budget. "
                                   "Stopped the server.")
            return
        peak = readings.gpu_sampled_peak_bytes
        if peak is not None and peak > self.plan.allowance.gpu_bytes:
            raise VRAMExceeded("The model exceeded the planned VRAM budget. Stopping this server.")

    def _request(self, messages):
        request = llama_cpp.request_body(self.model.pin.model, messages, 0, self.plan.workload)
        request["presence_penalty"] = self.model.presence_penalty
        return request

    def _observe(self, timing):
        if not self.monitor.observe(timing, self.reply_ram, self.reply_reads):
            return
        slowdown = self.monitor.slowdown
        try:
            runtime.save(self.history, self.choices[0]["host_layers"], slowdown)
        except OSError:
            print("Could not save runtime measurements. Continuing this chat.", file=sys.stderr)
            return
        if slowdown:
            print(f"Generation slowed from {slowdown.describe()}. "
                  "Nacre will reconsider placement on the next launch.", file=sys.stderr)
        else:
            print("Generation speed recovered. Cleared the slowdown for this split.", file=sys.stderr)

    def complete(self, body, show):
        if self.backend is None:
            self._launch()
        if not self.backend.is_healthy():
            raise RuntimeError("The local server stopped. Check available system memory.")
        request = self._request(body["messages"])
        before = self.backend.meters()
        result = openai_compatible.local_completion(self.backend.port, request, on_answer=show)
        after = self.backend.meters()
        self.reply_reads = after.reads_since(before)
        self.reply_ram = after.host_current_bytes if after.samples > before.samples else None
        try:
            self._check_peak()
        except VRAMExceeded:
            # The answer has already streamed. Never replay a user's prompt.
            self.last_stats = self.stats()
            self._back_off()
            print("VRAM budget exceeded. The next turn will use a new placement.", file=sys.stderr)
        else:
            if self.monitor is not None:
                self._observe(result[1])
        return result

    def stats(self):
        if self.backend is None:
            return self.last_stats
        meters = self.backend.meters()
        def gib(size):
            return f"{size / GIB:.2f} GiB" if size is not None else "unknown"

        if self.plan.allowance.unified:
            return (f"{self.startup_seconds:.2f}s server startup | Metal | "
                    f"sampled peak server RSS {gib(meters.host_combined_peak_bytes)}")
        return (f"{self.startup_seconds:.2f}s server startup | "
                f"sampled peaks {gib(meters.gpu_sampled_peak_bytes)} VRAM, "
                f"{gib(meters.host_combined_peak_bytes)} RAM including mapped files | "
                f"last reply sampled {gib(self.reply_reads)} disk reads, "
                f"{gib(self.reply_ram)} RAM at last sample")

    def close(self):
        try:
            self._stop_server()
        finally:
            if self.logs:
                self.logs.cleanup()
