"""Read-only inventory for workbench planning. Sizes are bytes, never pooled."""

import csv
import platform
import shutil
import subprocess
from collections.abc import Mapping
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
    cache_disk_free_bytes: int
    runtimes: Mapping[str, str]
    warnings: tuple[str, ...]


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
    """Snapshot the current Linux process environment. Recheck before launch."""
    if platform.system() != "Linux":
        raise NotImplementedError("workbench detection currently supports Linux")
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
    # A first run may have no cache directory yet. Do not create it during discovery.
    volume = cache.expanduser().resolve()
    while not volume.exists():
        volume = volume.parent
    return Machine("Linux", platform.machine(), devices, total, available,
                   shutil.disk_usage(volume).free,
                   MappingProxyType(_runtimes(commands)), tuple(warnings))
