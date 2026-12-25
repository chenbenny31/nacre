"""Short local desktop measurements and placement selection."""

import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from nacre import memory

MAX_AGE_SECONDS = 30 * 24 * 3600
REPLY_TOKENS = 128
LATENCY_SLACK = 0.05


@dataclass(frozen=True)
class Measurement:
    host_layers: int
    decode_tps: float
    first_answer_seconds: float
    gpu_peak_bytes: int
    host_peak_bytes: int

    def __post_init__(self):
        if type(self.host_layers) is not int or self.host_layers < 0:
            raise ValueError("Invalid layer count.")
        for size in (self.gpu_peak_bytes, self.host_peak_bytes):
            if type(size) is not int or size <= 0:
                raise ValueError("Missing memory measurement.")
        for value in (self.decode_tps, self.first_answer_seconds):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid timing.")

    @property
    def reply_seconds(self):
        """Estimate one warm reply, including the wait for the first visible token."""
        return self.first_answer_seconds + (REPLY_TOKENS - 1) / self.decode_tps

    def fits(self, gpu_budget, host_budget):
        return self.gpu_peak_bytes <= gpu_budget and self.host_peak_bytes <= host_budget


def measure(host_layers, timings, meters):
    """Summarize three warm replies. Reject partial or unmeasurable runs."""
    if len(timings) != 3:
        raise ValueError("Expected three timed replies.")
    speeds, waits = [], []
    for row in timings:
        first, visible = row.get("first_token_seconds"), row.get("first_answer_seconds")
        total, tokens = row.get("seconds"), row.get("completion_tokens")
        if (first is None or visible is None or total is None or not 0 < first <= visible <= total
                or total <= first or not math.isfinite(total) or type(tokens) is not int or tokens < 16):
            raise ValueError("Missing timing or too few generated tokens.")
        speeds.append((tokens - 1) / (total - first))
        waits.append(visible)
    return Measurement(host_layers, median(speeds), median(waits),
                       meters.gpu_sampled_peak_bytes, meters.host_combined_peak_bytes)


def choose(measurements, target_tps):
    """Rank only measurements for placements that still fit both live budgets."""
    qualified = [m for m in measurements if m.decode_tps >= target_tps]
    if not qualified:
        return min(measurements, key=lambda m: (-m.decode_tps, m.reply_seconds, m.gpu_peak_bytes))
    limit = min(m.reply_seconds for m in qualified) * (1 + LATENCY_SLACK)
    return min((m for m in qualified if m.reply_seconds <= limit),
               key=lambda m: (m.gpu_peak_bytes, m.reply_seconds, m.host_peak_bytes))


def cache_path(gpu_uuid, host_total, model_digest, context, profile):
    """Key on stable hardware and runtime details, excluding transient free memory."""
    try:
        driver = Path("/proc/driver/nvidia/version").read_text()
    except OSError:
        driver = ""
    try:
        cpu = next((line for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), "")
    except OSError:
        cpu = ""
    # Bump the probe version when its prompts or inference settings change.
    key = [1, gpu_uuid, driver, cpu, os.cpu_count(), host_total, model_digest, context, profile]
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    return memory.location().parent / "tuning" / f"{digest}.json"


def load(path):
    """An absent, expired or damaged cache must never prevent local chat."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not 0 <= time.time() - payload["measured_at"] < MAX_AGE_SECONDS:
            return {}
        rows = payload["measurements"]
        results = [Measurement(**row) for row in rows]
        by_layer = {m.host_layers: m for m in results}
        return by_layer if len(by_layer) == len(results) else {}
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return {}


def save(path, measurements):
    """Replace a single calibration atomically. Never store prompts or responses."""
    # Calibration may be the first operation to create Nacre's preferences directory.
    path.parent.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    payload = dict(measured_at=time.time(), measurements=[asdict(m) for m in measurements])
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     delete_on_close=False) as tmp:
        json.dump(payload, tmp, allow_nan=False)
        tmp.close()
        os.replace(tmp.name, path)
