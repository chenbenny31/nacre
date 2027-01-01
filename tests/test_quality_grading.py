import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre import execute
from nacre.backends import Allowance, Event, Meters, Plan
from scripts import benchmark_protocol as protocol, quality_grading as grading
from scripts.benchmark_prompts import Request
from tests.test_benchmark_protocol import Words


MESSAGES = [{"role": "user", "content": "A question"}]


@pytest.mark.parametrize("value,expected", [
    ('{"b":[true],"a":3}', "correct"),
    ('{"a":3,"b":[1]}', "wrong_answer"),
    ('{"a":3,"a":3,"b":[true]}', "malformed"),
    ('{"a":NaN}', "malformed"),
    ('{"a":1e9999}', "malformed"),
    ('Here is the JSON', "malformed"),
])
def test_json_values(value, expected):
    task = grading.Task("data", "json", MESSAGES, '{"a":3,"b":[true]}')
    assert grading.grade(task, value) == expected


def test_code_must_pass_an_isolated_worker(monkeypatch):
    tests = (execute.Test("stdin", "1", "1"),)
    task = grading.Task("code", "python", MESSAGES, tests=tests, timeout_seconds=2)
    monkeypatch.setattr(execute, "run_tests", lambda *a, **kw: [execute.failed("timeout")])
    assert grading.grade(task, "print(1)") == "timeout"
    monkeypatch.setattr(execute, "run_tests", lambda *a, **kw: [])
    with pytest.raises(RuntimeError, match="Incomplete"):
        grading.grade(task, "print(1)")
    with pytest.raises(ValueError):
        replace(task, tests=())


def run(monkeypatch, parts, finish="stop", elapsed=90):
    base = next(t for t in protocol.trials() if t.case == "quality.task")
    work = replace(base.workload, reasoning_effort="high")
    trial = replace(base, workload=work, case="lookup", input_tokens=4)
    study = SimpleNamespace(trial=trial, deadline_seconds=90, late_seconds=180)
    task = grading.Task(trial.case, "exact", MESSAGES, "42")
    request = Request(trial, task.name, MESSAGES)
    plan = Plan("pin", "sglang", "rev", "gpu", Allowance(10, 20), work, (), False)
    steps = [Event(i, 0, kind, text) for i, (kind, text) in enumerate(parts, 1)]
    steps.append(Event(5_000_000_000, 0, "finish", finish_reason=finish,
                       completion_tokens=20, prompt_tokens=4))
    before = Meters(4, 5, 0, 0, "cold", 5, 0, 5, 1)
    snapshots = iter([before, replace(before, samples=2)])
    server = SimpleNamespace(capabilities=lambda: plan, generate=lambda *_: iter(steps),
                             meters=lambda: next(snapshots))
    stamps = iter([0, 0, 6_000_000_000, int(elapsed * 1e9)])
    monkeypatch.setattr(grading.time, "monotonic_ns", lambda: next(stamps))
    row, answer = grading.measure(study, task, server, plan, request,
                                   tokenizer=Words, tokenizer_id="test")
    assert "private" not in json.dumps(row) and "private" not in answer
    return row, answer


@pytest.mark.parametrize("seconds,timely,late", [
    (90, True, True), (90.1, False, True), (180, False, True), (181, False, False)])
def test_deadlines_include_grading(monkeypatch, seconds, timely, late):
    row, answer = run(monkeypatch, [("reasoning", "private"), ("answer", "42")], elapsed=seconds)
    assert row["seconds"] == 5 and row["graded_seconds"] == seconds
    assert row["correct"] and answer == "42"
    assert row["timely"] is timely and row["by_late_deadline"] is late


@pytest.mark.parametrize("parts,finish,status,verdict", [
    ([("answer", "42")], "stop", "missing", "unverified_reasoning"),
    ([("reasoning", "private")], "length", "reasoning_only", "no_answer"),
    ([("answer", "42"), ("reasoning", "private")], "stop", "interleaved", "unverified_reasoning"),
    ([("answer", "<thi"), ("answer", "nk>private</think>42")], "stop", "markup", "unverified_reasoning"),
    ([("reasoning", "private"), ("answer", "42")], "length", "separated", "truncated"),
])
def test_unusable_answers_do_not_reach_a_grader(monkeypatch, parts, finish, status, verdict):
    monkeypatch.setattr(grading, "grade", lambda *_: pytest.fail("unexpected grading"))
    row, answer = run(monkeypatch, parts, finish)
    assert row["reasoning_status"] == status and row["verdict"] == verdict
    assert not row["correct"] and not row["timely"]
    assert answer == ("42" if status == "separated" else "")
