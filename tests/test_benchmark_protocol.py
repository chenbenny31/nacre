import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre import machine
from nacre.backends import Allowance, Meters, Plan, openai_compatible
from nacre.resources import data_file
from scripts import benchmark_protocol as protocol


def test_preview_is_offline_and_uses_paired_rounds(monkeypatch, capsys):
    monkeypatch.setattr(machine, "detect", lambda: pytest.fail("hardware probe"))
    protocol.main([])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 21
    for case in {row["case"] for row in rows}:
        assert [r["seed"] for r in rows if r["case"] == case] == [17, 43, 71]
    assert all(r["workload"]["concurrency"] == 1 for r in rows)


def alternate(tmp_path, old, new):
    path = tmp_path / "custom.toml"
    path.write_text(data_file("benchmark.toml").read_text().replace(old, new))
    return protocol.trials(path)


def test_case_names_and_targets_come_from_toml(tmp_path):
    rows = alternate(tmp_path, 'visible_tokens = 128', 'visible_tokens = 16')
    assert rows[0].visible_target == 16 and rows[6].visible_target is None
    rows = alternate(tmp_path, 'quick =', 'custom =')
    assert rows[0].case == "latency.custom"


@pytest.mark.parametrize("old,new", [
    ("[17, 43, 71]", "[3, 3]"), ("temperature = 0.0", "temperature = nan"),
    ("visible_tokens = 128", "visible_tokens = 129"), ("input_tokens = 128,", "input_tokens = true,"),
    ("context_tokens = 32768", "context_tokens = 13000"), ("input_tokens", "typo"),
    ("first_answer_seconds", "unsupported_metric"),
])
def test_invalid_workloads_fail_before_launch(tmp_path, old, new):
    with pytest.raises(ValueError):
        alternate(tmp_path, old, new)


def chunk(delta, reason=None):
    choice = dict(index=0, delta=delta, finish_reason=reason)
    return b"data: " + json.dumps({"choices": [choice]}).encode()


class Words:
    padding = truncation = None

    @staticmethod
    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(offsets=[m.span() for m in re.finditer(r"\S+", text)])


def run(monkeypatch, *, engine="vllm", case="latency.chat", reason="stop", done=True,
        inputs=512, count=132, repeat=127, gpu=10, unified=False, incomplete=0, samples=2,
        version="rev", empty=False):
    trial = next(row for row in protocol.trials() if row.case == case)
    allowance = Allowance(0 if unified else 12, 40, unified)
    plan = Plan("pin", engine, "rev", "private-id", allowance, trial.workload, (), False)
    messages = [{"role": "user", "content": "private question"}]
    before = Meters(gpu, 20, 3, 100, "warm", 23, 0, 23, 1)
    snapshots = iter([before, replace(before, device_read_bytes=140, samples=samples,
                                      incomplete_samples=incomplete)])
    monkeypatch.setattr(protocol.time, "monotonic_ns", lambda: 0)

    def generate(sent, seed):
        assert sent == messages and seed == trial.seed
        field = "reasoning" if engine == "vllm" else "reasoning_content"
        lines = [chunk({field: "private reasoning"}), chunk({"content": " "})]
        if not empty:
            lines.extend([chunk({"content": "é " * repeat + "wor"}), chunk({"content": "d end"})])
        usage = dict(prompt_tokens=inputs, completion_tokens=count)
        lines.extend([chunk({}, reason), b"data: " + json.dumps(dict(usage=usage)).encode()])
        if done:
            lines.append(b"data: [DONE]")
        clock = iter(range(10**9, 9 * 10**9, 10**9))
        return openai_compatible.events(lines, 1, clock=lambda: next(clock))

    backend = SimpleNamespace(generate=generate, meters=lambda: next(snapshots),
                              capabilities=lambda: SimpleNamespace(engine=engine, version=version))
    return protocol.measure(backend, plan, trial, messages, tokenizer=Words,
                            tokenizer_id="words-v1", phase="warm")


@pytest.mark.parametrize("engine", ["llama.cpp", "vllm", "sglang"])
def test_same_visible_token_timing_across_stream_formats(engine, monkeypatch):
    row, answer = run(monkeypatch, engine=engine)
    assert row["status"] == "complete" and row["engine"] == engine
    assert row["first_token_seconds"] == 1 and row["first_answer_seconds"] == 3
    # Token 128 starts in one chunk and finishes in the next.
    assert row["visible_tokens"] == 129 and row["target_seconds"] == 4
    assert row["seconds"] == 5 and row["decode_tps"] == 131 / 4
    assert row["memory_status"] == "within_samples" and row["device_read_bytes"] == 40
    assert "private" not in json.dumps(row) and answer.endswith("word end")
    assert answer not in json.dumps(row)


@pytest.mark.parametrize("options,status", [
    (dict(done=False), "failed"), (dict(inputs=510), "token_mismatch"),
    (dict(empty=True), "no_answer"), (dict(count=513), "token_mismatch"),
    (dict(count=None), "missing_usage"), (dict(repeat=2), "short"),
    (dict(reason="length"), "complete"),
    (dict(case="quality.task", reason="length"), "truncated"),
    (dict(case="quality.task", repeat=2), "complete"),
])
def test_early_or_invalid_stops_remain_in_records(monkeypatch, options, status):
    row, answer = run(monkeypatch, **options)
    assert row["status"] == status
    if status == "failed":
        assert not answer and row["target_seconds"] is None and row["decode_tps"] is None
    if status == "short" or options.get("case") == "quality.task":
        assert row["target_seconds"] is None


def test_observed_budget_is_separate_from_request_completion(monkeypatch):
    assert run(monkeypatch, gpu=13)[0]["memory_status"] == "over_budget"
    assert run(monkeypatch, gpu=None)[0]["memory_status"] == "unknown"
    assert run(monkeypatch, gpu=None, unified=True)[0]["memory_status"] == "within_samples"
    for options in (dict(incomplete=1), dict(samples=1)):
        row, _ = run(monkeypatch, **options)
        assert row["memory_status"] == "unknown" and row["device_read_bytes"] is None


def test_refuse_mislabeled_measurements(monkeypatch):
    with pytest.raises(ValueError, match="engine and version"):
        run(monkeypatch, version="wrong")
    monkeypatch.setattr(Words, "padding", {"length": 128})
    with pytest.raises(ValueError, match="padding"):
        run(monkeypatch)
