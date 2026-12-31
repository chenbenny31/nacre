"""Resource recovery and file-cache controls for maintainer benchmarks only."""

import math
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nacre import machine
from nacre.backends import Plan, meters


@dataclass(frozen=True)
class Policy:
    cache_mode: str
    cold_residency_max: float
    warm_residency_min: float
    vram_recovery_tolerance_mib: int
    ram_recovery_tolerance_mib: int
    ram_reserve_mib: int
    recovery_timeout_seconds: float
    stable_samples: int
    sample_interval_seconds: float

    def __post_init__(self):
        if self.cache_mode not in ("cold", "warm", "natural"):
            raise ValueError("Expected cold, warm or natural cache_mode")
        if (any(type(n) not in (int, float) or not math.isfinite(n) or n <= 0
                for n in (self.cold_residency_max, self.warm_residency_min,
                          self.recovery_timeout_seconds, self.sample_interval_seconds))
                or not self.cold_residency_max < 0.5 < self.warm_residency_min < 1):
            raise ValueError("Invalid isolation residency thresholds or polling times")
        if (any(type(n) is not int or n < 0
                for n in (self.vram_recovery_tolerance_mib, self.ram_recovery_tolerance_mib,
                          self.ram_reserve_mib))
                or type(self.stable_samples) is not int or self.stable_samples < 1
                or (self.stable_samples - 1) * self.sample_interval_seconds >= self.recovery_timeout_seconds):
            raise ValueError("Invalid recovery tolerances, RAM reserve or stable sample count")

    def required_ram(self, cap: int) -> int:
        return cap + (self.ram_reserve_mib << 20)


class IsolationError(RuntimeError):
    """Safe to record without exposing file paths or hardware identifiers."""


@dataclass(frozen=True)
class Memory:
    available_ram_bytes: int | None
    free_vram_bytes: int | None


def snapshot(plan: Plan) -> Memory:
    host = machine.detect(Path.cwd())
    if host.simulated or host.unified_memory != plan.allowance.unified:
        raise IsolationError("Expected live hardware with the planned memory architecture")
    free = None
    if not host.unified_memory:
        visible = machine.visible_gpu_ids(g.uuid for g in host.gpus)
        free = next((g.free_bytes for g in host.gpus
                     if g.uuid == plan.gpu_uuid and g.uuid in visible), None)
    return Memory(host.host_available_bytes, free)


def _ready(samples, baseline, cap, policy):
    """Require stable headroom, with the first session as a fixed floor for all later ones."""
    def enough(values, minimum, previous, tolerance_mib):
        if None in values:
            return False
        tolerance = tolerance_mib << 20
        low = min(values)
        return (low >= minimum and max(values) - low <= tolerance
                and (previous is None or low >= previous - tolerance))

    if not enough([s.available_ram_bytes for s in samples], policy.required_ram(cap.host_bytes),
                  baseline.available_ram_bytes if baseline else None, policy.ram_recovery_tolerance_mib):
        return False
    return cap.unified or enough([s.free_vram_bytes for s in samples], cap.gpu_bytes,
                                 baseline.free_vram_bytes if baseline else None,
                                 policy.vram_recovery_tolerance_mib)


def wait_for_recovery(plan: Plan, policy: Policy, baseline: Memory | None) -> Memory:
    deadline = time.monotonic() + policy.recovery_timeout_seconds
    samples = deque(maxlen=policy.stable_samples)
    while time.monotonic() < deadline:
        samples.append(snapshot(plan))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if len(samples) == policy.stable_samples and _ready(samples, baseline, plan.allowance, policy):
            return samples[-1]
        time.sleep(min(remaining, policy.sample_interval_seconds))
    last = samples[-1] if samples else None
    required = policy.required_ram(plan.allowance.host_bytes)
    if last and last.available_ram_bytes is not None and last.available_ram_bytes < required:
        raise IsolationError(
            f"Timed out waiting for {required / 2**30:g} GiB available RAM "
            f"({plan.allowance.host_bytes / 2**30:g} GiB cap + "
            f"{policy.ram_reserve_mib / 1024:g} GiB reserve). "
            f"Last reading {last.available_ram_bytes / 2**30:.2f} GiB")
    raise IsolationError(f"Timed out waiting for stable RAM and VRAM headroom. Last reading {last}")


@dataclass(frozen=True)
class Cache:
    state: str
    resident_share: float | None

    def check_start(self, reported: str, policy: Policy):
        """Some adapters observe residency again using the legacy thresholds at startup."""
        if policy.cache_mode == "natural" or reported in ("unknown", self.state):
            return
        if reported == "partial":
            # A looser configured threshold can legitimately accept a partial cache.
            if self.state == "cold" and policy.cold_residency_max > meters.COLD_SHARE:
                return
            if self.state == "warm" and policy.warm_residency_min < 1 - meters.COLD_SHARE:
                return
        raise IsolationError(f"Prepared {self.state} cache, backend observed {reported} at launch")


def prepare_cache(paths: Sequence[Path], policy: Policy) -> Cache:
    """Only act on the target adapter's files, once before a server start."""
    mode = policy.cache_mode
    if sys.platform != "linux" or not paths:
        if mode == "natural":
            return Cache("unsupported" if sys.platform != "linux" else "unknown", None)
        raise IsolationError("Controlled caching requires Linux and explicit weight files. Use natural mode.")

    def observe():
        share = meters.resident_share(paths)
        if share is None:
            return Cache("unknown", None)
        if share < policy.cold_residency_max:
            return Cache("cold", share)
        if share > policy.warm_residency_min:
            return Cache("warm", share)
        return Cache("partial", share)

    if mode == "natural":
        return observe()
    if not all(path.is_file() for path in paths):
        raise IsolationError("Controlled caching requires regular weight files")
    before = observe()
    if before.state == "unknown":
        raise IsolationError("Cannot verify all weight shards with fincore")
    try:
        if mode == "cold":
            meters.evict(paths)
        elif before.state != "warm":
            meters.warm(paths)
    except (OSError, AttributeError) as exc:
        raise IsolationError(f"Cannot prepare {mode} weight cache") from exc
    result = observe()
    if result.state != mode:
        raise IsolationError(f"Requested {mode} weight cache, observed {result.state} "
                             f"(resident share {result.resident_share})")
    return result


@dataclass(frozen=True)
class Preparation:
    recovered: Memory
    recovery_seconds: float
    cache: Cache
    temperature_c: int | None
    at_launch: Memory


def prepare(plan: Plan, paths: Sequence[Path], policy: Policy, baseline: Memory | None) -> Preparation:
    """Leave cache preparation and resource polling outside the startup timer."""
    started = time.monotonic()
    recovered = wait_for_recovery(plan, policy, baseline)
    waited = time.monotonic() - started
    cache = prepare_cache(paths, policy)
    temperature = None if plan.allowance.unified else meters.gpu_temperature(plan.gpu_uuid)
    latest = snapshot(plan)
    if not _ready([latest], baseline or recovered, plan.allowance, policy):
        raise IsolationError(f"Headroom lost during cache preparation. Last reading {latest}")
    return Preparation(recovered, waited, cache, temperature, latest)
