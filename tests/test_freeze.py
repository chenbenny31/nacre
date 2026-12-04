import datetime
import hashlib
import json

import pytest
import yaml

from nacre import align, eval_dev_summary, freeze

TIMING = {"single": 64, "multi": 256, "fill_ratio": 1.3, "missed_readings": 0}


def decisions(distilled_rate=0.21):
    return eval_dev_summary.Decisions(
        base_rate=0.15,
        distilled_rate=distilled_rate,
        control_rate=0.12,
        base_by_temperature={0.2: 0.23, 0.6: 0.25, 1.0: 0.23},
        distilled_by_temperature={0.2: 0.21, 0.6: 0.27, 1.0: 0.21},
        dev_seconds=23.0,
    )


def test_the_dev_and_timing_sessions_fix_t8_the_concurrency_and_where_cost_comes_from():
    chosen = freeze.choices(decisions(), TIMING, {"pilot": 0, "eval-dev": 0})
    assert chosen == {
        "multi_temperature": 0.6,
        "concurrent_sequences": {"single": 64, "multi": 256},
        "single_cost": "timing",
    }
    as_full = freeze.choices(decisions(), {**TIMING, "fill_ratio": 1.05}, {})
    assert as_full["single_cost"] == "scored"


@pytest.mark.parametrize(
    "found, timing, blocking",
    [
        (decisions(distilled_rate=0.10), TIMING, {}),
        (decisions(), TIMING, {"eval-dev": 1}),
        (decisions(), {**TIMING, "single": None}, {}),
        (decisions(), {**TIMING, "fill_ratio": None}, {}),
        (decisions(), {**TIMING, "missed_readings": 2}, {}),
    ],
)
def test_nothing_is_frozen_while_a_gate_is_open(found, timing, blocking):
    with pytest.raises(SystemExit):
        freeze.choices(found, timing, blocking)


def test_only_a_difference_that_nothing_explains_blocks_the_freeze():
    rows = [{"verdict": verdict} for verdict in ("agree", "timing", "unstable", "mismatch")]
    assert align.blocking(rows) == 1


def test_an_adapter_is_frozen_only_as_the_file_its_training_session_recorded(tmp_path):
    weights = tmp_path / "adapters" / "ctrl" / "adapter_model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    session = tmp_path / "2026-01-01-distill"
    record = {
        "adapter_sha256": hashlib.sha256(b"weights").hexdigest(),
        "data": "train_ctrl.jsonl",
        "train_seconds": 7.0,
        "training": {"epochs": 2},
    }
    (session / "train-ctrl").mkdir(parents=True)
    (session / "train-ctrl" / "train.json").write_text(json.dumps(record))
    other = tmp_path / "other-session"
    frozen = freeze.adapter_record("ctrl", "A1", [session, other], tmp_path / "adapters")
    assert frozen["sha256"] == record["adapter_sha256"]
    assert (frozen["role"], frozen["trained_in"]) == ("A1", "2026-01-01-distill")
    assert frozen["training"] == {"epochs": 2}

    weights.write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="not the adapter"):
        freeze.adapter_record("ctrl", "A1", [session], tmp_path / "adapters")
    with pytest.raises(SystemExit, match="0 training records"):
        freeze.adapter_record("ctrl", "A1", [other], tmp_path / "adapters")


def test_the_frozen_file_says_it_is_written_by_the_script_and_reads_back():
    values = {"sampling": {"multi": {"temperature": 0.6}}, "test": {"models": ["base", "ctrl"]}}
    text = freeze.render(values, datetime.date(2026, 1, 2))
    assert text.startswith("# Written by `python -m nacre.freeze` on 2026-01-02. Do not edit.")
    assert yaml.safe_load(text) == values
