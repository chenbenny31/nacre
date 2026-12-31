"""Workbench contracts. A backend owns one server and its process tree."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from nacre.gen import Sampling
from nacre.machine import Machine

Engine = Literal["vllm", "sglang", "llama.cpp"]


@dataclass(frozen=True)
class Capabilities:
    engine: Engine
    version: str
    platforms: tuple[str, ...]
    formats: tuple[str, ...]
    offload_modes: tuple[str, ...]
    lora: bool


@dataclass(frozen=True)
class Allowance:
    gpu_bytes: int
    host_bytes: int
    # For shared memory, host_bytes is the entire budget and gpu_bytes is zero.
    unified: bool = False


@dataclass(frozen=True)
class Workload:
    context_tokens: int
    concurrency: int
    reasoning_effort: str | None
    sampling: Sampling
    top_k: int | None = None


@dataclass(frozen=True)
class Placement:
    """A split requests GPU expert slots, host layers, or an offload budget in MiB.
    Storage "file" is a memory-mapped weight that the OS pages in from disk."""

    component: str
    storage: Literal["gpu", "host", "split", "file"]
    compute: Literal["gpu", "cpu"]
    gpu_experts_per_layer: int | None = None
    host_layers: int | None = None
    cpu_offload_mib: int | None = None


@dataclass(frozen=True)
class Plan:
    """Pin the component manifest, engine, workload and per-component placement."""

    manifest_digest: str
    engine: Engine
    version: str
    gpu_uuid: str | None
    allowance: Allowance
    workload: Workload
    placement: tuple[Placement, ...]
    mtp: bool


@dataclass(frozen=True)
class Event:
    """Timestamp each received chunk on the client with time.monotonic_ns()."""

    received_ns: int
    sample_index: int
    kind: Literal["reasoning", "answer", "finish"]
    text: str = ""
    finish_reason: str | None = None
    completion_tokens: int | None = None
    # One prompt serves every sample of a request, so each finish event carries its count.
    prompt_tokens: int | None = None


@dataclass(frozen=True)
class Meters:
    """Server tree since start. Unknown observations must remain None."""

    gpu_sampled_peak_bytes: int | None
    host_peak_bytes: int | None
    mapped_file_peak_bytes: int | None
    device_read_bytes: int | None
    cache_state: Literal["cold", "partial", "warm", "unknown"]
    # Anonymous, shared and mapped-file PSS at the same instant, at its largest.
    host_combined_peak_bytes: int | None = None
    # Samples in which some member could not be read, e.g. it exited mid-sample.
    incomplete_samples: int = 0
    # The last sample may be incomplete even if earlier peaks are known.
    host_current_bytes: int | None = None
    samples: int = 0

    def reads_since(self, previous: "Meters") -> int | None:
        """Sampled disk reads between snapshots of the same running server."""
        if (self.samples <= previous.samples
                or self.incomplete_samples != previous.incomplete_samples
                or self.host_current_bytes is None or previous.host_current_bytes is None
                or self.device_read_bytes is None or previous.device_read_bytes is None
                or self.device_read_bytes < previous.device_read_bytes):
            return None
        return self.device_read_bytes - previous.device_read_bytes


class Backend(Protocol):
    @property
    def weights(self) -> Sequence[Path]:
        """Exact local shards for this deployment. Empty if the adapter cannot identify them."""
        ...

    def capabilities(self) -> Capabilities: ...

    def candidates(
        self, manifest_digest: str, machine: Machine, allowance: Allowance, workload: Workload
    ) -> Sequence[Plan]:
        """Enumerate compatible plans from local metadata without fetching weights."""
        ...

    def start(self, plan: Plan) -> None: ...

    def is_healthy(self) -> bool: ...

    def effective_settings(self) -> Mapping[str, object]:
        """Report observed settings separately from what the plan requested."""
        ...

    def generate(
        self, messages: Sequence[Mapping[str, str]], seed: int
    ) -> Iterator[Event]:
        """Stream one request using the current plan's sampling settings."""
        ...

    def meters(self) -> Meters: ...

    def stop(self) -> None:
        """Release owned resources, including after a partial or failed start."""
        ...
