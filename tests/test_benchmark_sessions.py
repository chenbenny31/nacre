import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre.backends import Allowance, Event, Meters, Plan
from scripts import benchmark_sessions as sessions
from tests.test_benchmark_prompts import Reference


class Server:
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
                      "warm", 24, 0, 24, self.samples)

    def stop(self):
        self.calls.append(("stop", self.engine))


def candidate(engine, calls, *, failure=None, budget=12):
    def build(workload, log_path):
        plan = Plan("pin", engine, "test", "private-uuid", Allowance(budget, 40), workload, (), False)
        return Server(engine, calls, failure), plan
    return build


def rows(root, name):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def test_paired_sessions_keep_server_hot_and_rotate_order(tmp_path, capsys):
    calls = []
    options = {key: candidate(engine, calls) for key, engine in
               zip("ABC", ("llama.cpp", "vllm", "sglang"))}
    sessions.main(["--candidates", *options, "--case", "latency.quick"])
    assert "B -> C -> A" in capsys.readouterr().out
    output = tmp_path / "results"
    sessions.run(options, Reference(), output, case="latency.quick")
    assert [a for a, _ in calls] == ["start", *(["generate"] * 10), "stop"] * 9
    assert [r["candidate"] for r in rows(output, "warmups")] == list("ABCBCACAB")
    measured = rows(output, "measurements")
    assert len(measured) == 81 and not rows(output, "responses")
    assert {r["phase"] for r in measured} == {"warm", "sustained"}
    assert all(r["status"] == "complete" and r["target_seconds"] for r in measured)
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


def test_candidate_cannot_change_between_rounds(tmp_path):
    calls = []
    build = candidate("vllm", calls)
    pins = iter(["original", "original", "other"])

    def changing(workload, log_path):
        backend, plan = build(workload, log_path)
        return backend, replace(plan, manifest_digest=next(pins))

    with pytest.raises(ValueError, match="changed its deployment"):
        sessions.run({"A": changing}, Reference(), tmp_path / "drift", case="latency.quick")
    assert not calls
