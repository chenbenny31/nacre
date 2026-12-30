"""Read-only hardware inventory. Apple Silicon has a single shared memory pool."""

import csv
import os
import platform
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class GPU:
    uuid: str
    name: str
    total_bytes: int
    free_bytes: int


@dataclass(frozen=True)
class Machine:
    system: str
    architecture: str
    gpus: tuple[GPU, ...]
    host_total_bytes: int | None
    host_available_bytes: int | None
    cache_disk_free_bytes: int | None
    runtimes: Mapping[str, str]
    warnings: tuple[str, ...]
    cpu_count: int | None = None
    simulated: bool = False

    @property
    def unified_memory(self):
        return self.system == "Darwin" and self.architecture == "arm64"


def is_apple_silicon():
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def simulate(spec: str) -> Machine:
    """An idle machine for memory estimates only. Never inspect the current host."""
    def gib(value):
        if not value.isascii() or not value.isdecimal() or not 0 < (int(value) << 30) < 2**63:
            raise ValueError("Use whole positive GiB, e.g. 16/64, 16,32/128 or mac:48.")
        return int(value) << 30

    if spec.lower().startswith("mac:"):
        ram = gib(spec[4:])
        return Machine("Darwin", "arm64", (), ram, ram, None, {}, (), simulated=True)
    graphics, _, system = spec.partition("/")
    ram = gib(system)
    sizes = [gib(value) for value in graphics.split(",")]
    cards = tuple(GPU(f"simulated-{i}", f"GPU {i}", size, size) for i, size in enumerate(sizes))
    return Machine("Linux", "x86_64", cards, ram, ram, None, {}, (), simulated=True)


def _cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count()


def _mac_memory():
    import psutil

    snapshot = psutil.virtual_memory()
    return snapshot.total, snapshot.available


def visible_gpu_ids(identifiers: Iterable[str]) -> tuple[str, ...]:
    """Apply the process CUDA mask to the original NVIDIA inventory, in mask order."""
    ids = tuple(identifiers)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return ids
    visible = []
    for field in mask.split(","):
        token = field.strip()
        if token.isascii() and token.isdecimal() and int(token) < len(ids):
            uuid = ids[int(token)]
        elif token in ids:
            uuid = token
        elif token.startswith("GPU-") and len(token) > 4:
            matches = [uuid for uuid in ids if uuid.startswith(token)]
            if len(matches) != 1:
                break
            uuid = matches[0]
        else:
            # CUDA stops enumerating at an invalid index, including -1.
            break
        if uuid not in visible:
            visible.append(uuid)
    return tuple(visible)


def gpus() -> tuple[GPU, ...]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=5,
    )
    devices = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        uuid, name, total, free = (item.strip() for item in row)
        if not uuid or not name or not 0 <= int(free) <= int(total):
            raise ValueError("invalid GPU inventory")
        devices.append(GPU(uuid, name, int(total) << 20, int(free) << 20))
    return tuple(devices)


def _ram(proc: Path) -> tuple[int, int]:
    fields = {}
    for line in (proc / "meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            count, unit = value.split()
            if unit != "kB":
                raise ValueError("unexpected /proc/meminfo units")
            fields[key] = int(count) * 1024
    total, available = fields["MemTotal"], fields["MemAvailable"]
    if not 0 <= available <= total:
        raise ValueError("invalid memory snapshot")
    return total, available


def _headroom(proc: Path, root: Path, available: int) -> int:
    """Allow room up to each cgroup's throttle or hard limit. Exclude swap."""
    groups = (proc / "self/cgroup").read_text().splitlines()
    path = next((line[3:] for line in groups if line.startswith("0::/")), None)
    if path is None or ".." in Path(path).parts or not (root / "cgroup.controllers").exists():
        raise ValueError("cannot locate unified cgroup")
    group = root / path.lstrip("/")
    while True:
        # Levels without the memory controller enabled carry no limit file.
        for name in ("memory.high", "memory.max"):
            limit_file = group / name
            limit = limit_file.read_text().strip() if limit_file.exists() else "max"
            if limit != "max":
                used = int((group / "memory.current").read_text())
                available = min(available, max(0, int(limit) - used))
        # The root is checked too: inside a container's cgroup namespace it holds the limit.
        if group == root:
            return available
        group = group.parent


def _runtimes(commands: Mapping[str, str]) -> dict[str, str]:
    """Evidence of installation, not compatibility. Commands cover other venvs or Docker."""
    found = {}
    for package in ("vllm", "sglang"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    server = shutil.which("llama-server")
    if server:
        found["llama.cpp"] = server
    for engine, command in commands.items():
        resolved = shutil.which(command)
        if resolved:
            found[engine] = resolved
    return found


def detect(cache: Path, *, commands: Mapping[str, str] = MappingProxyType({}),
           proc: Path = Path("/proc"), cgroup: Path = Path("/sys/fs/cgroup")) -> Machine:
    """Snapshot the current process environment. Recheck before launch."""
    system, arch = platform.system(), platform.machine()
    volume = cache.expanduser().resolve()
    while not volume.exists():
        volume = volume.parent
    free = shutil.disk_usage(volume).free
    if system == "Darwin" and arch == "arm64":
        try:
            total, available = _mac_memory()
        except ImportError as exc:
            raise RuntimeError("Install psutil to measure Apple Silicon memory.") from exc
        return Machine(system, arch, (), total, available, free,
                       MappingProxyType(_runtimes(commands)), (), _cpu_count())
    if system != "Linux":
        raise RuntimeError("Automatic deployment requires Linux or native Apple Silicon Python.")
    warnings = []
    try:
        devices = gpus()
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError) as error:
        warnings.append(f"NVIDIA inventory unavailable ({type(error).__name__})")
        devices = ()
    total = available = None
    try:
        total, physical = _ram(proc)
        available = _headroom(proc, cgroup, physical)
    except (OSError, KeyError, ValueError) as error:
        warnings.append(f"Host headroom unknown ({type(error).__name__})")
    return Machine(system, arch, devices, total, available, free,
                   MappingProxyType(_runtimes(commands)), tuple(warnings), _cpu_count())
