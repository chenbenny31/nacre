import json

import pytest

from nacre.resources import data_file
from scripts import benchmark_report as report
from scripts import benchmark_sessions as sessions
from tests.test_benchmark_sessions import Reference, candidate, desktop, rows


def write(root, name, records):
    (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


@pytest.fixture
def run(tmp_path, desktop):
    output = tmp_path / "paired"
    candidates = {"A": candidate("llama.cpp", []), "B": candidate("vllm", [])}
    sessions.run(candidates, Reference(), output, case="latency.quick")
    measurements = rows(output, "measurements")
    for row in measurements:
        seconds = {"A": [1, 10, 100], "B": [8, 12, 7]}[row["candidate"]][row["trial"]["round"] - 1]
        if row["phase"] == "sustained":
            seconds = row["step"] * (2 if row["candidate"] == "A" else 1)
        row.update(first_answer_seconds=0.5, target_seconds=seconds, seconds=seconds + 1,
                   device_read_bytes=row["step"])
    write(output, "measurements", reversed(measurements))
    return output


def test_compare_by_seed_and_step_even_if_records_are_shuffled(run, capsys):
    report.main([str(run), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["baseline"] == "A" and data["cache_mode"] == "cold"
    assert data["deployments"]["B"]["engine"] == "vllm"
    a, b, sustained_a, sustained_b = data["results"]
    assert (a["target_median_s"], b["target_median_s"], b["target_p95_s"]) == (10, 8, 12)
    # A ratio of medians says -20%. The three paired ratios are 8, 1.2 and .07.
    assert b["paired_change"] == pytest.approx(0.2)
    assert sustained_b["paired_change"] == -0.5
    assert sustained_b["requests"] == 24 and sustained_a["device_read_bytes"] == 3 * sum(range(2, 10))
    report.main([str(run), "--baseline", "B"])
    text = capsys.readouterr().out
    assert "Baseline B" in text and "+100.0%" in text and "24/24" in text
    with pytest.raises(ValueError, match="Unknown baseline"):
        report.report(run, baseline="Z")


@pytest.mark.parametrize("update", [
    {"status": "short", "target_seconds": None}, {"status": "no_answer", "target_seconds": None},
    {"memory_status": "unknown", "device_read_bytes": None},
])
def test_incomplete_pair_keeps_denominator_and_withholds_change(run, update):
    measurements = rows(run, "measurements")
    next(r for r in measurements if r["phase"] == "warm" and r["candidate"] == "A").update(update)
    write(run, "measurements", measurements)
    a, b, _, sustained = report.report(run)["results"]
    assert a["requests"] == b["requests"] == 3
    assert a["paired_change"] is None and b["paired_change"] is None
    assert sustained["paired_change"] == -0.5
    if "status" in update:
        assert a["completed"] == 2 and a["target_median_s"] is None and a["target_p95_s"] is None
    else:
        assert a["memory_unverified"] == 1 and a["device_read_bytes"] is None


@pytest.mark.parametrize("update", [
    {"prompt_sha256": "other"}, {"tokenizer": "changed"}, {"allowance": {}}, {"cache_state": "warm"},
    {"version": "changed"}, {"phase": "warmup"}, {"target_seconds": float("nan")},
    {"prompt_tokens": 17}, {"visible_tokens": 127},
])
def test_reject_changed_measurement(run, update):
    measurements = rows(run, "measurements")
    measurements[0].update(update)
    write(run, "measurements", measurements)
    with pytest.raises(ValueError):
        report.report(run)


@pytest.mark.parametrize("name,operation", [
    ("sessions", "remove"), ("measurements", "remove"), ("measurements", "duplicate"),
])
def test_incomplete_or_duplicate_results_are_rejected(run, name, operation):
    records = rows(run, name)
    write(run, name, records[:-1] if operation == "remove" else records + records[:1])
    with pytest.raises(ValueError):
        report.report(run)


def test_custom_protocol_and_quality_do_not_require_private_replies(tmp_path, desktop, capsys):
    config, prompts = tmp_path / "config.toml", tmp_path / "prompts.toml"
    config.write_text(data_file("benchmark.toml").read_text()
                      .replace("quick =", "alternate =").replace("visible_tokens = 128", "visible_tokens = 64"))
    prompts.write_text(data_file("benchmark_prompts.toml").read_text()
                       .replace("latency.quick", "latency.alternate").replace("requests = 8", "requests = 2"))
    output = tmp_path / "all"
    sessions.run({"custom": candidate("sglang", [])}, Reference(), output, config=config, dataset=prompts)
    (output / "responses.jsonl").unlink()
    (output / "warmups.jsonl").unlink()
    report.main([str(output), "--config", str(config), "--dataset", str(prompts), "--json"])
    summary = json.loads(capsys.readouterr().out)["results"]
    assert summary[0]["case"] == "latency.alternate" and summary[0]["visible_target"] == 64
    assert summary[1]["requests"] == 6
    quality = summary[-1]
    assert quality["phase"] == "quality" and quality["completed"] == 3
    assert quality["paired_change"] is None and quality["target_median_s"] is None
