"""Peaks of one server's process group from /proc and nvidia-smi, sampled since start.
Host memory is PSS so shared pages count once; mapped files such as weights count apart."""

import csv
import subprocess
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

from nacre.backends import Meters

SAMPLE_SECONDS = 0.5


def group_members(leader: int, proc: Path) -> list[int]:
    """Processes in the leader's group, which the backend started in its own session."""
    members = []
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
            members.append(int(entry.name))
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
                 interval: float = SAMPLE_SECONDS):
        self.leader = leader
        self.proc = proc
        self.gpu_query = gpu_query
        self.interval = interval
        self._gpu_peak = None
        self._host_peak = None
        self._file_peak = None
        # Read counters per pid, so a worker that exits keeps its last count.
        self._reads = {}
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._thread = None

    def sample(self) -> None:
        members = group_members(self.leader, self.proc)
        host = file_backed = 0
        host_known = False
        reads = {}
        for pid in members:
            try:
                anonymous, mapped = host_memory(pid, self.proc)
                host += anonymous
                file_backed += mapped
                host_known = True
                reads[pid] = device_reads(pid, self.proc)
            except (OSError, ValueError, KeyError):
                # The process exited between listing and reading.
                continue
        try:
            used = self.gpu_query()
            gpu = sum(used.get(pid, 0) for pid in members)
        except (OSError, ValueError, subprocess.SubprocessError):
            gpu = None
        with self._lock:
            if gpu is not None:
                self._gpu_peak = max(self._gpu_peak or 0, gpu)
            if host_known:
                self._host_peak = max(self._host_peak or 0, host)
                self._file_peak = max(self._file_peak or 0, file_backed)
            for pid, count in reads.items():
                self._reads[pid] = max(self._reads.get(pid, 0), count)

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
        """Cold or warm needs the weights' size from the manifest, so it stays unknown here."""
        with self._lock:
            reads = sum(self._reads.values()) if self._reads else None
            return Meters(self._gpu_peak, self._host_peak, self._file_peak, reads, "unknown")
