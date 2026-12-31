from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre import machine
from nacre.backends import Allowance, meters
from nacre.resources import data_file
from scripts import benchmark_isolation as isolation
from scripts import benchmark_protocol as protocol

GIB = 1 << 30
PLAN = SimpleNamespace(gpu_uuid="GPU-target", allowance=Allowance(12 * GIB, 40 * GIB))
IDLE = isolation.Memory(60 * GIB, 15 * GIB)


@pytest.fixture
def policy():
    return protocol.load()[0]


@pytest.mark.parametrize("old,new", [
    ('"cold"', '"drop-all"'), ("cold_residency_max = 0.05", "cold_residency_max = nan"),
    ("warm_residency_min = 0.95", "warm_residency_min = 0.4"),
    ("stable_samples = 3", "stable_samples = true"), ("stable_samples = 3", "stable_samples = 80"),
    ("sample_interval_seconds = 1", "sample_interval_seconds = 0"),
    ("vram_recovery_tolerance_mib = 256", "vram_recovery_tolerance_mib = -1"),
    ("ram_reserve_mib = 4096", "ram_reserve_mib = -1"),
    ("ram_reserve_mib = 4096", "ram_reserve_mib = true"),
    ("recovery_timeout_seconds", "typo"),
])
def test_invalid_policy_rejected_by_offline_preview(tmp_path, old, new):
    path = tmp_path / "benchmark.toml"
    path.write_text(data_file("benchmark.toml").read_text().replace(old, new))
    with pytest.raises(ValueError):
        protocol.trials(path)


def samples(monkeypatch, readings):
    clock = SimpleNamespace(now=0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda n: setattr(clock, "now", clock.now + n)
    monkeypatch.setattr(isolation, "time", clock)
    monkeypatch.setattr(isolation, "snapshot", lambda plan: next(readings))
    return clock


def test_wait_requires_consecutive_recovered_samples(monkeypatch, policy):
    low_ram = replace(IDLE, available_ram_bytes=58 * GIB)
    low_gpu = replace(IDLE, free_vram_bytes=14 * GIB)
    readings = iter([low_ram, IDLE, IDLE, low_gpu, IDLE, IDLE, IDLE])
    clock = samples(monkeypatch, readings)
    assert isolation.wait_for_recovery(PLAN, policy, IDLE) == IDLE
    assert clock.now == 6


def test_reserve_blocks_tight_desktop_before_cache_or_launch(monkeypatch, policy):
    # Replay the available RAM at the start of a session that suffered a global OOM.
    tight = isolation.Memory(43_035_377_664, 15 * GIB)
    samples(monkeypatch, iter([tight] * 4))
    monkeypatch.setattr(isolation, "prepare_cache", lambda *_: pytest.fail("touched cache"))
    with pytest.raises(isolation.IsolationError, match=r"44 GiB.*4 GiB reserve.*40.08 GiB"):
        isolation.prepare(PLAN, [], replace(policy, recovery_timeout_seconds=3.5), None)


def test_old_protocol_keeps_its_trials_and_inherits_catalog_reserve(tmp_path):
    config = tmp_path / "old.toml"
    config.write_text(data_file("benchmark.toml").read_text().replace("ram_reserve_mib = 4096", ""))
    assert protocol.load(config) == protocol.load()


def test_alternate_reserve_is_checked_again_after_cache_work(tmp_path, monkeypatch):
    config = tmp_path / "study.toml"
    config.write_text(data_file("benchmark.toml").read_text().replace(
        "ram_reserve_mib = 4096", "ram_reserve_mib = 1536"))
    policy, _ = protocol.load(config)
    edge = replace(IDLE, available_ram_bytes=40 * GIB + (1536 << 20))
    below = replace(edge, available_ram_bytes=edge.available_ram_bytes - 1)
    samples(monkeypatch, iter([edge] * 3 + [below]))
    monkeypatch.setattr(meters, "gpu_temperature", lambda *_: None)
    with pytest.raises(isolation.IsolationError, match="Headroom lost"):
        isolation.prepare(PLAN, [], replace(policy, cache_mode="natural"), None)


@pytest.mark.parametrize("reading", [
    isolation.Memory(39 * GIB, 15 * GIB), isolation.Memory(60 * GIB, 11 * GIB),
    isolation.Memory(None, 15 * GIB), isolation.Memory(60 * GIB, None),
])
def test_deadline_respects_actual_budget_even_with_slack(monkeypatch, policy, reading):
    clock = samples(monkeypatch, iter([reading] * 4))
    policy = replace(policy, recovery_timeout_seconds=3.5)
    with pytest.raises(isolation.IsolationError, match="Timed out"):
        isolation.wait_for_recovery(PLAN, policy, None)
    assert clock.now == 3.5


def test_snapshot_matches_visible_uuid(monkeypatch):
    host = machine.simulate("24,16/64")
    gpu = replace(host.gpus[1], uuid=PLAN.gpu_uuid, free_bytes=13 * GIB)
    host = replace(host, gpus=(host.gpus[0], gpu), simulated=False)
    monkeypatch.setattr(machine, "detect", lambda path: host)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert isolation.snapshot(PLAN).free_vram_bytes == 13 * GIB
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert isolation.snapshot(PLAN).free_vram_bytes is None


@pytest.mark.parametrize("mode,before,after", [("cold", 1, 0.02), ("warm", 0, 0.98)])
def test_only_target_shards_are_touched(tmp_path, monkeypatch, policy, mode, before, after):
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    paths = [tmp_path / "one", tmp_path / "two"]
    for path in paths:
        path.write_bytes(b"test")
    readings = iter([before, after])
    calls = []
    monkeypatch.setattr(meters, "resident_share", lambda files: next(readings))
    monkeypatch.setattr(meters, "warm", lambda files: calls.append(("warm", files)))
    monkeypatch.setattr(meters, "evict", lambda files: calls.append(("cold", files)))
    assert isolation.prepare_cache(paths, replace(policy, cache_mode=mode)) == isolation.Cache(mode, after)
    assert calls == [(mode, paths)]


def test_residency_must_be_verified_after_eviction(monkeypatch, policy, tmp_path):
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    target = tmp_path / "shard"
    target.write_bytes(b"test")
    monkeypatch.setattr(meters, "resident_share", lambda files: 0.05)
    monkeypatch.setattr(meters, "evict", lambda files: None)
    with pytest.raises(isolation.IsolationError, match="partial"):
        isolation.prepare_cache([target], policy)
    relaxed = replace(policy, cold_residency_max=0.1)
    result = isolation.prepare_cache([target], relaxed)
    assert result.state == "cold"
    result.check_start("partial", relaxed)


def test_unified_memory_needs_only_ram_and_natural_mode(monkeypatch, policy):
    monkeypatch.setattr(isolation.sys, "platform", "darwin")
    monkeypatch.setattr(meters, "gpu_temperature", lambda *a: pytest.fail("GPU probe"))
    monkeypatch.setattr(meters, "resident_share", lambda *a: pytest.fail("cache probe"))
    with pytest.raises(isolation.IsolationError, match="natural"):
        isolation.prepare_cache([], policy)
    plan = SimpleNamespace(gpu_uuid="metal:0", allowance=Allowance(0, 24 * GIB, True))
    reading = isolation.Memory(30 * GIB, None)
    samples(monkeypatch, iter([reading] * 4))
    result = isolation.prepare(plan, [], replace(policy, cache_mode="natural"), None)
    assert result.cache.state == "unsupported" and result.temperature_c is None
    assert result.at_launch == reading and result.recovery_seconds == 2


def test_recheck_after_cache_work(monkeypatch, policy):
    samples(monkeypatch, iter([IDLE] * 3 + [isolation.Memory(30 * GIB, 15 * GIB)]))
    monkeypatch.setattr(meters, "gpu_temperature", lambda uuid: None)
    with pytest.raises(isolation.IsolationError, match="Headroom lost"):
        isolation.prepare(PLAN, [], replace(policy, cache_mode="natural"), None)


@pytest.mark.parametrize("text", ["0 5\n", "0 5\ninvalid\n", "-1 5\n0 5\n", "0 5\n0 0\n"])
def test_partial_fincore_readings_are_unknown(monkeypatch, text):
    monkeypatch.setattr(meters.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=text))
    assert meters.resident_share(["file1", "file2"]) is None


@pytest.mark.parametrize("text,expected", [("57\n", 57), ("[N/A]", None), ("42\n50\n", None)])
def test_temperature_is_optional_and_device_specific(monkeypatch, text, expected):
    def read(args, **kwargs):
        assert "--id=GPU-target" in args
        return SimpleNamespace(stdout=text)

    monkeypatch.setattr(meters.subprocess, "run", read)
    assert meters.gpu_temperature(PLAN.gpu_uuid) == expected
