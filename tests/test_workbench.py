import subprocess

import pytest

from nacre import machine
from nacre.backends import Allowance, Event, Meters, Placement, Plan, Workload
from nacre.gen import Sampling


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(machine.platform, "system", lambda: "Linux")
    proc, root = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal: 128 kB\nMemAvailable: 80 kB\nSwapFree: 99 kB\n")
    (proc / "self/cgroup").write_text("0::/user/server\n")
    (root / "user/server").mkdir(parents=True)
    (root / "cgroup.controllers").write_text("memory\n")
    (root / "user/server/memory.max").write_text("max\n")
    (root / "user/memory.max").write_text("81920\n")
    (root / "user/memory.current").write_text("4096\n")
    monkeypatch.setattr(machine, "_runtimes", lambda commands: {})
    return {"cache": tmp_path / "missing/cache", "proc": proc, "cgroup": root}


def test_detect_counts_parent_limit_and_separate_cards(inventory, monkeypatch):
    def query(args, **kwargs):
        assert args[0] == "nvidia-smi" and kwargs["timeout"] > 0
        rows = 'GPU-a, "Card, A", 16000, 12000\nGPU-b, B, 8000, 0\n'
        return subprocess.CompletedProcess(args, 0, rows)

    monkeypatch.setattr(subprocess, "run", query)
    result = machine.detect(**inventory)
    assert not result.warnings
    assert result.host_total_bytes == 128 * 1024
    assert result.host_available_bytes == 76 * 1024
    assert result.gpus[0] == machine.GPU("GPU-a", "Card, A", 16000 << 20, 12000 << 20)
    assert result.gpus[1].free_bytes == 0
    assert not inventory["cache"].parent.exists()


@pytest.mark.parametrize("limit,used,expected", [("max", 0, 80 * 1024), ("10", 11, 0)])
def test_host_limits(inventory, monkeypatch, limit, used, expected):
    monkeypatch.setattr(machine, "gpus", lambda: ())
    parent = inventory["cgroup"] / "user"
    (parent / "memory.max").write_text(limit)
    (parent / "memory.current").write_text(str(used))
    assert machine.detect(**inventory).host_available_bytes == expected


def test_a_container_limit_on_the_namespace_root_counts(inventory, monkeypatch):
    monkeypatch.setattr(machine, "gpus", lambda: ())
    (inventory["proc"] / "self/cgroup").write_text("0::/\n")
    (inventory["cgroup"] / "memory.max").write_text("40960\n")
    (inventory["cgroup"] / "memory.current").write_text("8192\n")
    assert machine.detect(**inventory).host_available_bytes == 32 * 1024


def test_planning_stays_below_ancestor_memory_throttling(inventory, monkeypatch):
    monkeypatch.setattr(machine, "gpus", lambda: ())
    (inventory["cgroup"] / "user/memory.high").write_text("32768")
    assert machine.detect(**inventory).host_available_bytes == 28 * 1024


def test_level_without_memory_controller_is_skipped(inventory, monkeypatch):
    monkeypatch.setattr(machine, "gpus", lambda: ())
    (inventory["cgroup"] / "user/server/memory.max").unlink()
    result = machine.detect(**inventory)
    assert not result.warnings
    assert result.host_available_bytes == 76 * 1024


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 5),
                                   subprocess.CalledProcessError(1, "nvidia-smi"), ValueError()])
def test_unavailable_probe_does_not_invent_capacity(inventory, monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", fail)
    (inventory["cgroup"] / "user/memory.current").unlink()
    result = machine.detect(**inventory)
    assert result.gpus == ()
    assert result.host_available_bytes is None
    assert len(result.warnings) == 2


def test_runtime_discovery_uses_metadata_and_path(monkeypatch):
    def version(package):
        if package == "sglang":
            raise machine.metadata.PackageNotFoundError(package)
        return "0.1"

    monkeypatch.setattr(machine.metadata, "version", version)
    monkeypatch.setattr(machine.shutil, "which", lambda name: "/bin/" + name)
    assert machine._runtimes({}) == {"vllm": "0.1", "llama.cpp": "/bin/llama-server"}


def test_configured_command_counts_only_when_found(monkeypatch):
    installed = {"docker": "/usr/bin/docker"}
    monkeypatch.setattr(machine.shutil, "which", installed.get)
    monkeypatch.setattr(machine.metadata, "version", _missing_package)
    found = machine._runtimes({"sglang": "docker", "vllm": "/opt/vllm/bin/vllm"})
    assert found == {"sglang": "/usr/bin/docker"}


def _missing_package(package):
    raise machine.metadata.PackageNotFoundError(package)


def test_plan_records_mtp_and_event_kinds():
    workload = Workload(8192, 1, "high", Sampling(1, 1.0, 0.95, 2048))
    experts = Placement("experts", "split", "gpu", gpu_experts_per_layer=32)
    table = Placement("ngram-embedding", "file", "cpu")
    plan = Plan("digest", "sglang", "rev", "GPU-a", Allowance(12 << 30, 32 << 30),
                workload, (experts, Placement("attention", "gpu", "gpu"), table), False)
    assert plan.placement[2].storage == "file"
    assert plan.placement[0].gpu_experts_per_layer == 32
    assert plan.workload.sampling.max_tokens == 2048 and not plan.mtp
    assert Event(10, 0, "reasoning") != Event(10, 0, "answer")
    assert Meters(None, 0, None, 0, "cold").gpu_sampled_peak_bytes is None
