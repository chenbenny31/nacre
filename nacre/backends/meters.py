"""Peaks of one server's process group from /proc and nvidia-smi, sampled since start.
Host memory is PSS so shared pages count once; mapped files such as weights count apart."""

import csv
import os
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from nacre.backends import Meters

SAMPLE_SECONDS = 0.5
# Below this share of the weights in page cache a start is cold, above its complement warm.
COLD_SHARE = 0.05


def resident_share(paths: Sequence[Path]) -> float | None:
    """Share of the files' bytes in page cache, from util-linux fincore."""
    if not paths:
        return None
    try:
        result = subprocess.run(
            ["fincore", "--bytes", "--noheadings", "--raw", "--output", "RES,SIZE",
             "--", *map(str, paths)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        lines = result.stdout.splitlines()
        if len(lines) != len(paths):
            return None
        resident = total = 0
        for line in lines:
            cached, size = map(int, line.split())
            if cached < 0 or size <= 0:
                return None
            # Residency counts whole pages and can exceed the last file byte.
            resident += min(cached, size)
            total += size
        return resident / total
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def cache_state(paths: Sequence[Path]) -> str:
    share = resident_share(paths)
    if share is None:
        return "unknown"
    if share < COLD_SHARE:
        return "cold"
    return "warm" if share > 1 - COLD_SHARE else "partial"


def evict(paths: Sequence[Path]) -> None:
    """Drop the files' clean pages from page cache, for a cold start without root."""
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)


def warm(paths: Sequence[Path]) -> None:
    """Read only the supplied weights with a bounded buffer. Verify residency separately."""
    buffer = bytearray(1 << 20)
    for path in paths:
        with path.open("rb", buffering=0) as source:
            while source.readinto(buffer):
                pass


def gpu_temperature(uuid: str) -> int | None:
    """Best-effort reading in Celsius for the selected card."""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--id={uuid}", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def group_members(leader: int, proc: Path) -> dict[int, int]:
    """Processes in the leader's group, which the backend started in its own session,
    mapped to their parent."""
    members = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # The command name may hold spaces or parentheses, so fields start after the last ")".
        fields = stat[stat.rindex(")") + 2:].split()
        if int(fields[2]) == leader:
            members[int(entry.name)] = int(fields[1])
    return members


def host_memory(pid: int, proc: Path) -> tuple[int, int]:
    """Anonymous plus shared-memory PSS, and file-backed PSS, in bytes."""
    fields = {}
    for line in (proc / str(pid) / "smaps_rollup").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("Pss_Anon", "Pss_Shmem", "Pss_File"):
            count, unit = value.split()
            if unit != "kB":
                raise ValueError("unexpected smaps_rollup units")
            fields[key] = int(count) * 1024
    return fields["Pss_Anon"] + fields["Pss_Shmem"], fields["Pss_File"]


def device_reads(pid: int, proc: Path) -> int:
    for line in (proc / str(pid) / "io").read_text().splitlines():
        key, _, value = line.partition(":")
        if key == "read_bytes":
            return int(value)
    raise ValueError("no read_bytes in /proc io")


def gpu_memory_by_pid() -> Mapping[int, int]:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=5,
    )
    used = {}
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        pid, memory = (item.strip() for item in row)
        # Some drivers, such as under WSL, report "[N/A]" per process.
        used[int(pid)] = int(memory) << 20
    return used


class GroupSampler:
    """Peaks stay None until one sample of that kind succeeds, so unknown is never zero."""

    def __init__(self, leader: int, proc: Path = Path("/proc"),
                 gpu_query: Callable[[], Mapping[int, int]] = gpu_memory_by_pid,
                 interval: float = SAMPLE_SECONDS, cache_state: str = "unknown"):
        self.leader = leader
        self.cache_state = cache_state
        self.proc = proc
        self.gpu_query = gpu_query
        self.interval = interval
        self._gpu_peak = None
        self._host_peak = None
        self._file_peak = None
        self._combined_peak = None
        self._host_current = None
        self._samples = 0
        self._incomplete = 0
        # Last read counter and parent of each member seen in the previous sample.
        self._last = {}
        self._retired_reads = 0
        self._reads_known = False
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._thread = None

    def sample(self) -> None:
        members = group_members(self.leader, self.proc)
        host = file_backed = 0
        host_known, complete = False, True
        reads = {}
        for pid in members:
            try:
                reads[pid] = device_reads(pid, self.proc)
            except (OSError, ValueError):
                complete = False
            try:
                anonymous, mapped = host_memory(pid, self.proc)
                host += anonymous
                file_backed += mapped
                host_known = True
            except (OSError, ValueError, KeyError):
                # Usually the process exited between listing and reading.
                complete = False
        try:
            used = self.gpu_query()
            gpu = sum(used.get(pid, 0) for pid in members)
        except (OSError, ValueError, subprocess.SubprocessError):
            gpu = None
        with self._lock:
            self._samples += 1
            self._host_current = host + file_backed if complete and host_known else None
            if gpu is not None:
                self._gpu_peak = max(self._gpu_peak or 0, gpu)
            if not complete:
                self._incomplete += 1
            if host_known:
                self._host_peak = max(self._host_peak or 0, host)
                self._file_peak = max(self._file_peak or 0, file_backed)
                self._combined_peak = max(self._combined_peak or 0, host + file_backed)
            self._account_reads(members, reads)

    def _account_reads(self, members: Mapping[int, int], reads: Mapping[int, int]) -> None:
        """Linux adds a reaped child's reads to its parent's counter. So a member that is
        gone keeps its count only if its parent was outside the group."""
        for pid, (count, parent) in self._last.items():
            if pid not in members and parent not in self._last:
                self._retired_reads += count
        current = {}
        for pid, parent in members.items():
            # A counter that could not be read this time keeps its last value.
            count = reads.get(pid, self._last.get(pid, (0, parent))[0])
            current[pid] = (count, parent)
        self._last = current
        self._reads_known = self._reads_known or bool(reads)

    def _run(self) -> None:
        # At least one sample, even when stop comes right after start.
        while True:
            self.sample()
            if self._stopping.wait(self.interval):
                return

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="nacre-meters", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join()

    def meters(self) -> Meters:
        """The cache state is the weights' page-cache residency at start, from the backend."""
        with self._lock:
            reads = None
            if self._reads_known:
                reads = self._retired_reads + sum(count for count, _ in self._last.values())
            return Meters(self._gpu_peak, self._host_peak, self._file_peak, reads, self.cache_state,
                          self._combined_peak, self._incomplete, self._host_current, self._samples)


class MacSampler(GroupSampler):
    """Resident bytes for the single llama-server process. Metal has no separate VRAM peak."""

    def sample(self):
        import psutil

        try:
            current = psutil.Process(self.leader).memory_info().rss
        except (OSError, psutil.Error):
            current = None
        with self._lock:
            self._samples += 1
            self._host_current = current
            if current is None:
                self._incomplete += 1
            else:
                self._combined_peak = max(self._combined_peak or 0, current)
