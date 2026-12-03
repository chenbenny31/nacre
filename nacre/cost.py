"""Time a job and record what the GPU and the server did meanwhile (design §8)."""

import http.client
import json
import math
import pathlib
import re
import subprocess
import threading
import time
import urllib.request

SAMPLE_INTERVAL_SECONDS = 1.0
# What a failed reading of the server or of nvidia-smi raises.
READ_ERRORS = (OSError, http.client.HTTPException, subprocess.SubprocessError, ValueError)
# Names as vLLM 0.34 exposes them; counters carry Prometheus's _total suffix.
COUNTERS = {
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
    "server_prompt_tokens": "vllm:prompt_tokens_total",
    "server_generation_tokens": "vllm:generation_tokens_total",
}
GAUGES = {
    "kv_cache_usage": "vllm:kv_cache_usage_perc",
    "requests_running": "vllm:num_requests_running",
    "requests_waiting": "vllm:num_requests_waiting",
}
# Counters that are also read every second, as running totals.
SERIES_COUNTERS = {"server_generation_tokens": "vllm:generation_tokens_total"}
HISTOGRAMS = {
    "time_to_first_token": "vllm:time_to_first_token_seconds",
    "inter_token_latency": "vllm:inter_token_latency_seconds",
}
CACHE_CONFIG_LABELS = [
    "enable_prefix_caching",
    "gpu_memory_utilization",
    "kv_cache_size_tokens",
    "num_gpu_blocks",
    "block_size",
]
_SAMPLE_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)$")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"')


def read_metrics(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as response:
        return response.read().decode()


def metric_values(metrics_text: str) -> dict[tuple[str, str | None], float]:
    """Values keyed by (name, histogram bound), summed over every other label."""
    values = {}
    for line in metrics_text.splitlines():
        matched = _SAMPLE_LINE.match(line)
        if matched is None or line.startswith("#"):
            continue
        name, labels, value = matched.groups()
        bound = dict(_LABEL.findall(labels or "")).get("le")
        values[(name, bound)] = values.get((name, bound), 0.0) + float(value)
    return values


def cache_config(metrics_text: str) -> dict[str, str]:
    """The server's own report of its KV cache, prefix caching included (design §7.5)."""
    for line in metrics_text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            labels = dict(_LABEL.findall(line))
            return {name: labels.get(name) for name in CACHE_CONFIG_LABELS}
    return {}


def quantile(bucket_counts: dict[str, float], fraction: float) -> float | None:
    """Prometheus's histogram_quantile over cumulative bucket counts keyed by upper bound."""
    buckets = sorted((float(bound), count) for bound, count in bucket_counts.items())
    if not buckets or buckets[-1][1] <= 0:
        return None
    rank = fraction * buckets[-1][1]
    lower_bound, lower_count = 0.0, 0.0
    for upper_bound, count in buckets:
        if count >= rank:
            if math.isinf(upper_bound):
                return lower_bound
            share = (rank - lower_count) / (count - lower_count) if count > lower_count else 1.0
            return lower_bound + (upper_bound - lower_bound) * share
        lower_bound, lower_count = upper_bound, count
    return lower_bound


def read_gpu() -> dict[str, float]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    utilization, memory, power = (float(field) for field in completed.stdout.strip().split(","))
    return {
        "gpu_utilization_percent": utilization,
        "gpu_memory_mebibytes": memory,
        "gpu_power_watts": power,
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class Meter:
    """Times the block it wraps and samples the GPU and the server's gauges once a second."""

    def __init__(self, base_url: str, series_path: pathlib.Path):
        self.base_url = base_url
        self.series_path = series_path
        self.rows = []
        self.missed_samples = 0
        self.seconds = None
        self._stop = threading.Event()
        self._sampler = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self) -> "Meter":
        self._before = metric_values(read_metrics(self.base_url))
        self._started = time.perf_counter()
        self._sampler.start()
        return self

    def __exit__(self, *exception) -> None:
        self.seconds = time.perf_counter() - self._started
        self._stop.set()
        self._sampler.join()
        try:
            self._after = metric_values(read_metrics(self.base_url))
        except READ_ERRORS:
            # The replies are not saved yet; a failed reading must not cost them.
            self._after = None

    def _sample(self) -> None:
        ticks = 0
        with open(self.series_path, "w") as series_file:
            while True:
                try:
                    gauges = metric_values(read_metrics(self.base_url))
                    row = {"seconds": round(time.perf_counter() - self._started, 3), **read_gpu()}
                except READ_ERRORS:
                    self.missed_samples += 1
                else:
                    names = {**GAUGES, **SERIES_COUNTERS}
                    row.update({field: gauges.get((name, None)) for field, name in names.items()})
                    self.rows.append(row)
                    series_file.write(json.dumps(row) + "\n")
                    series_file.flush()
                ticks += 1
                next_sample = self._started + ticks * SAMPLE_INTERVAL_SECONDS
                if self._stop.wait(max(0.0, next_sample - time.perf_counter())):
                    return

    def record(self) -> dict:
        """The measured part of a costs.jsonl row."""

        def series(field: str) -> list[float]:
            return [row[field] for row in self.rows if row[field] is not None]

        # Each power reading stands for the time until the next one, the first from the start.
        times = [0.0, *(row["seconds"] for row in self.rows[1:]), self.seconds]
        joules = sum(
            row["gpu_power_watts"] * (following - reading_time)
            for row, reading_time, following in zip(self.rows, times, times[1:])
        )
        record = {
            "gpu_utilization_mean_percent": _mean(series("gpu_utilization_percent")),
            "gpu_memory_peak_mebibytes": max(series("gpu_memory_mebibytes"), default=None),
            "energy_watt_hours": joules / 3600 if self.rows else None,
            "kv_cache_usage_peak": max(series("kv_cache_usage"), default=None),
            "kv_cache_usage_mean": _mean(series("kv_cache_usage")),
            # vLLM counts every sample of a request here, so these are sequences.
            "requests_running_mean": _mean(series("requests_running")),
            "requests_waiting_mean": _mean(series("requests_waiting")),
            "missed_samples": self.missed_samples,
        }
        after = self._after or {}
        for field, name in COUNTERS.items():
            grown = after.get((name, None), 0.0) - self._before.get((name, None), 0.0)
            record[field] = grown if self._after is not None else None
        for field, name in HISTOGRAMS.items():
            grown = {
                bound: count - self._before.get((sample_name, bound), 0.0)
                for (sample_name, bound), count in after.items()
                if sample_name == f"{name}_bucket"
            }
            record[f"{field}_p50_seconds"] = quantile(grown, 0.50)
            record[f"{field}_p95_seconds"] = quantile(grown, 0.95)
        return record
