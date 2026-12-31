import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre.backends import Allowance, Event, Meters, Plan, meters, vllm
from nacre.resources import data_file
from scripts import benchmark_isolation as isolation
from scripts import benchmark_report
from scripts import benchmark_sessions as sessions
from tests.test_benchmark_prompts import Reference


class Server:
    weights = ()

    def __init__(self, engine, calls, failure=None):
        self.engine, self.calls, self.failure = engine, calls, failure
        self.step = self.samples = 0

    def capabilities(self):
        return SimpleNamespace(engine=self.engine, version="test")

    def start(self, plan):
        self.calls.append(("start", self.engine))
        if self.failure == "start":
            raise RuntimeError("failed to start")

    def generate(self, messages, seed):
        self.calls.append(("generate", seed))
        self.step += 1
        if self.step == 2 and self.failure == "interrupt":
            raise KeyboardInterrupt
        if self.step == 2 and self.failure == "stream":
            raise RuntimeError("private server error")
        inputs = sum(len(m["content"].split()) + 1 for m in messages) + 1
        if self.failure == "template":
            inputs += 1
        text = "ready" if self.step == 1 else " ".join(["answer"] * 128)
        yield Event(time.monotonic_ns(), 0, "answer", text)
        yield Event(time.monotonic_ns(), 0, "finish", finish_reason="stop",
                    prompt_tokens=inputs, completion_tokens=len(text.split()))

    def meters(self):
        self.samples += 1
        return Meters(13 if self.failure == "memory" else 11, 20, 4, 10,
                      "unknown", 24, 0, 24, self.samples)

    def stop(self):
        self.calls.append(("stop", self.engine))


@pytest.fixture(autouse=True)
def desktop(monkeypatch, tmp_path):
    shard = tmp_path / "fixture"
    shard.write_bytes(b"weight")
    monkeypatch.setattr(Server, "weights", (shard,))
    state = SimpleNamespace(seconds=0, share=1.0, evictions=[], memory=isolation.Memory(60 << 30, 16))
    clock = SimpleNamespace(monotonic=lambda: state.seconds,
                            sleep=lambda n: setattr(state, "seconds", state.seconds + n))
    monkeypatch.setattr(isolation, "time", clock)
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(isolation, "snapshot", lambda plan: state.memory)
    monkeypatch.setattr(meters, "gpu_temperature", lambda uuid: None)
    monkeypatch.setattr(meters, "resident_share", lambda paths: state.share)

    def evict(paths):
        state.evictions.append(paths)
        state.share = 0.0

    monkeypatch.setattr(meters, "evict", evict)
    monkeypatch.setattr(meters, "warm", lambda paths: pytest.fail("unexpected warm cache"))
    return state


def candidate(engine, calls, *, failure=None, budget=12):
    def build(workload, log_path):
        plan = Plan("pin", engine, "test", "private-uuid", Allowance(budget, 40), workload, (), False)
        return Server(engine, calls, failure), plan
    return build


def rows(root, name):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def test_vllm_requires_explicit_shards_for_controlled_cache(tmp_path):
    args = ("local", "revision", 8000, tmp_path / "server.log")
    policy, _ = sessions.protocol.load()
    with pytest.raises(isolation.IsolationError, match="explicit weight files"):
        isolation.prepare_cache(vllm.VLLM(*args).weights, policy)
    weights = [tmp_path / "a", tmp_path / "b"]
    backend = vllm.VLLM(*args, weights=weights)
    weights.clear()
    assert backend.weights == (tmp_path / "a", tmp_path / "b")


def test_paired_sessions_keep_server_hot_and_rotate_order(tmp_path, capsys, desktop):
    calls = []
    options = {key: candidate(engine, calls) for key, engine in
               zip("ABC", ("llama.cpp", "vllm", "sglang"))}
    sessions.main(["--candidates", *options, "--case", "latency.quick"])
    assert "B -> C -> A" in capsys.readouterr().out
    assert not desktop.evictions and desktop.seconds == 0
    output = tmp_path / "results"
    sessions.run(options, Reference(), output, case="latency.quick")
    assert desktop.evictions == [Server.weights] * 9
    assert desktop.seconds == 20  # Nine preflights and one final recovery, three samples each.
    assert [a for a, _ in calls] == ["start", *(["generate"] * 10), "stop"] * 9
    assert [r["candidate"] for r in rows(output, "warmups")] == list("ABCBCACAB")
    measured = rows(output, "measurements")
    assert len(measured) == 81 and not rows(output, "responses")
    assert {r["phase"] for r in measured} == {"warm", "sustained"}
    assert all(r["status"] == "complete" and r["target_seconds"] for r in measured)
    assert all(r["cache_state"] == "cold" and r["resident_share"] == 0 for r in measured)
    prepared = [r for r in rows(output, "sessions") if r["event"] == "prepared"]
    assert len(prepared) == 9 and prepared[0]["temperature_c"] is None
    for step in range(1, 10):
        paired = [r for r in measured if r["step"] == step and r["trial"]["round"] == 1]
        assert len({(r["prompt_sha256"], r["trial"]["seed"]) for r in paired}) == 1
    assert rows(output, "sessions")[-1] == dict(event="complete", sessions=9)
    with pytest.raises(FileExistsError):
        sessions.run(options, Reference(), output, case="latency.quick")
    assert len(calls) == 108


def test_quality_replies_stay_separate(tmp_path):
    output = tmp_path / "results"
    sessions.run({"X": candidate("sglang", [])}, Reference(), output, case="quality.task")
    measurements = rows(output, "measurements")
    assert len(measurements) == len(rows(output, "responses")) == 3
    assert rows(output, "responses")[0]["answer"].startswith("answer ")
    assert "answer answer" not in str(measurements) and "private-uuid" not in str(measurements)


@pytest.mark.parametrize("failure", ["start", "interrupt", "memory", "stream", "template"])
def test_failure_stops_server_and_leaves_partial_run_identifiable(tmp_path, failure):
    calls, output = [], tmp_path / "partial"
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else RuntimeError):
        sessions.run({"X": candidate("vllm", calls, failure=failure)}, Reference(), output,
                     case="latency.chat")
    assert calls[-1] == ("stop", "vllm")
    assert rows(output, "sessions")[-1]["event"] == "aborted"
    if failure == "stream":
        assert rows(output, "measurements")[0]["status"] == "failed"
    else:
        assert not rows(output, "measurements")


def test_different_budgets_fail_before_either_server_starts(tmp_path):
    calls = []
    options = {"a": candidate("vllm", calls), "b": candidate("sglang", calls, budget=14)}
    with pytest.raises(ValueError, match="budget"):
        sessions.run(options, Reference(), tmp_path / "mixed", case="latency.quick")
    assert not calls


def test_budget_sweep_checks_largest_cap_but_runs_each_requested_plan(tmp_path, desktop):
    calls = []
    options = {"a": candidate("vllm", calls), "b": candidate("vllm", calls, budget=14)}
    desktop.memory = isolation.Memory(60 << 30, 13)
    with pytest.raises(isolation.IsolationError, match="Timed out"):
        sessions.run(options, Reference(), tmp_path / "busy", case="latency.quick", budget_sweep=True)
    assert not calls and not desktop.evictions

    desktop.memory = isolation.Memory(60 << 30, 16)
    output = tmp_path / "sweep"
    sessions.run(options, Reference(), output, case="latency.quick", budget_sweep=True)
    with pytest.raises(ValueError, match="budget sweep"):
        benchmark_report.report(output)
    _, budgets, _, groups = benchmark_report.paired(output, budget_sweep=True)
    assert {name: cap["gpu_bytes"] for name, cap in budgets.items()} == {"a": 12, "b": 14}
    assert len(groups["latency.quick", "sustained"]["a"]) == 24
    assert "private-uuid" not in str(rows(output, "sessions"))


@pytest.mark.parametrize("changes", [
    {"manifest_digest": "other"}, {"engine": "sglang"}, {"gpu_uuid": "another"},
    {"mtp": True}, {"allowance": Allowance(14, 48)}, {"allowance": Allowance(12, 40)},
    {"allowance": Allowance(0, 40, True)}, {"allowance": Allowance(-1, 40)}, {"weights": ()},
])
def test_sweep_requires_one_resource_on_one_device_and_build(tmp_path, changes):
    calls = []

    def alternative(workload, log_path):
        server, plan = candidate("vllm", calls, budget=14)(workload, log_path)
        server.engine = changes.get("engine", plan.engine)
        if "weights" in changes:
            server.weights = changes["weights"]
            return server, plan
        return server, replace(plan, **changes)

    with pytest.raises(ValueError):
        sessions.run({"a": candidate("vllm", calls), "b": alternative}, Reference(),
                     tmp_path / "invalid", case="latency.quick", budget_sweep=True)
    assert not calls and not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("change", ["manifest", "weights"])
def test_candidate_cannot_change_between_rounds(tmp_path, change):
    calls = []
    build = candidate("vllm", calls)
    pins = iter(["original", "original", "other"])

    def changing(workload, log_path):
        backend, plan = build(workload, log_path)
        pin = next(pins)
        if change == "manifest":
            return backend, replace(plan, manifest_digest=pin)
        backend.weights = (tmp_path / pin,)
        return backend, plan

    with pytest.raises(ValueError, match="changed its deployment"):
        sessions.run({"A": changing}, Reference(), tmp_path / "drift", case="latency.quick")
    assert not calls


def test_alternate_natural_policy_never_changes_cache(tmp_path, desktop):
    config = tmp_path / "custom.toml"
    config.write_text(data_file("benchmark.toml").read_text()
                      .replace('"cold"', '"natural"').replace("stable_samples = 3", "stable_samples = 1"))
    output = tmp_path / "natural"
    desktop.share = 0.3
    sessions.run({"X": candidate("sglang", [])}, Reference(), output, config=config, case="quality.task")
    assert not desktop.evictions and desktop.seconds == 0
    for row in rows(output, "measurements"):
        assert row["cache_mode"] == "natural" and row["cache_state"] == "partial"


def test_unverified_cold_start_is_logged_before_launch(tmp_path, monkeypatch):
    calls, output = [], tmp_path / "unverified"
    monkeypatch.setattr(meters, "evict", lambda paths: None)
    with pytest.raises(isolation.IsolationError, match="observed warm"):
        sessions.run({"X": candidate("vllm", calls)}, Reference(), output, case="latency.quick")
    aborted = rows(output, "sessions")[-1]
    assert aborted["event"] == "aborted" and "observed warm" in aborted["reason"]
    assert not calls and not rows(output, "measurements")


def test_contradictory_backend_reading_disqualifies_start(tmp_path, monkeypatch):
    calls, output = [], tmp_path / "drift"
    original = Server.meters
    monkeypatch.setattr(Server, "meters", lambda self: replace(original(self), cache_state="warm"))
    with pytest.raises(isolation.IsolationError, match="backend observed warm"):
        sessions.run({"X": candidate("llama.cpp", calls)}, Reference(), output, case="latency.quick")
    assert calls == [("start", "llama.cpp"), ("stop", "llama.cpp")]
    assert not rows(output, "warmups") and rows(output, "sessions")[-1]["event"] == "aborted"


@pytest.mark.parametrize("leak_after", [1, 3])
def test_stuck_memory_blocks_next_launch_or_final_completion(tmp_path, desktop, monkeypatch, leak_after):
    calls, output = [], tmp_path / "blocked"
    stop = Server.stop

    def leak(server):
        stop(server)
        if len(desktop.evictions) == leak_after:
            desktop.memory = isolation.Memory(60 << 30, 9)

    monkeypatch.setattr(Server, "stop", leak)
    with pytest.raises(isolation.IsolationError, match="Timed out"):
        sessions.run({"X": candidate("vllm", calls)}, Reference(), output, case="quality.task")
    assert len(desktop.evictions) == leak_after and desktop.seconds == 2 * leak_after + 60
    assert calls[-1][0] == "stop" and sum(call[0] == "start" for call in calls) == leak_after
    assert rows(output, "sessions")[-1]["event"] == "aborted"
