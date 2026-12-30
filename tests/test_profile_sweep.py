import json
import tomllib

import pytest

from nacre import machine, planning
from nacre.planning import GIB
from scripts import profile_sweep as sweep


def test_grid_uses_the_policy_and_keeps_the_two_limits_independent(monkeypatch, capsys):
    monkeypatch.setattr(machine, "detect", lambda *_: pytest.fail("live hardware probe"))
    policy = sweep.load_sweep()
    assert policy.grid("16/64") == [
        (v, r) for v in (8, 10, 12, 14) for r in (16, 24, 32, 40, 48)
    ]
    large = policy.grid("24/96")
    assert large[0] == (12, 24) and large[-1] == (21, 72)
    assert (18, 64) in large
    sweep.main(["--simulate", "16/64"])
    report = capsys.readouterr().out
    assert "20 budgets" in report
    assert ["12/40", "10/40", "12/32"] in [line.split() for line in report.splitlines()]
    pairs = [(high, low) for high, gpu, ram in policy.neighbors("16/64", {})
             for low in (gpu, ram) if low]
    assert len(pairs) == 31
    assert all((a.vram_gib == b.vram_gib) != (a.ram_gib == b.ram_gib) for a, b in pairs)
    assert list(planning.PROFILES) == ["minimal", "balanced", "maximum"]


def test_only_changing_toml_changes_the_plan_and_sweep(tmp_path, capsys):
    path = tmp_path / "alternate.toml"
    source = (planning.PROFILE_PATH.read_text()
              .replace("balanced", "daily")
              .replace("target_tps = 30", "target_tps = 42")
              .replace("max_reserve_fraction = 0.25", "max_reserve_fraction = 0.125")
              .replace("vram_fraction = 0.875", "vram_fraction = 0.8125")
              .replace("vram_step_gib = 2", "vram_step_gib = 1")
              .replace("min_latency_drop = 0.10", "min_latency_drop = 0.20"))
    path.write_text(source)
    alternate = sweep.load_sweep(path)
    policy = alternate.policy
    assert policy.default == "daily" and policy.target_tps == 42
    limits = planning.budgets(machine.simulate("16/64"), {}, policy.profiles, policy.max_reserve_fraction)
    assert limits["minimal"]["gpus"][0]["reserve_bytes"] == 2 * GIB
    sweep.main(["--config", str(path), "--simulate", "16/64", "--toml"])
    dataset = tomllib.loads(capsys.readouterr().out)
    assert dataset["platform"] == "linux_nvidia" and dataset["capacity_gib"] == "16/64"
    assert dataset["validated"] is False
    assert dataset["budgets"] == [{"vram_gib": v, "ram_gib": r}
                                  for v in range(8, 14) for r in range(16, 49, 8)]
    rows = [trial(32, i) for i in (1, 2, 3)] + [trial(40, i, sustained=9) for i in (1, 2, 3)]
    assert "12/32 -> 12/40  insufficient" in review(tmp_path, capsys, rows, "--config", str(path))
    assert "12/32 -> 12/40  gain" in review(tmp_path, capsys, rows)
    assert len(sweep.load_sweep().grid("16/64")) == 20


@pytest.mark.parametrize("field,value", [
    ("target_tps = 30", "true"), ("target_tps = 30", "0"),
    ("max_reserve_fraction = 0.25", "-0.1"), ("max_reserve_fraction = 0.25", "nan"),
])
def test_invalid_toml_limits_are_rejected(tmp_path, field, value):
    path = tmp_path / "invalid.toml"
    key = field.split()[0]
    path.write_text(planning.PROFILE_PATH.read_text().replace(field, f"{key} = {value}"))
    with pytest.raises(ValueError, match=key):
        sweep.load_sweep(path)


@pytest.mark.parametrize("capacity", ["mac:48", "16,24/64", "1/1"])
def test_grid_requires_one_discrete_card_and_usable_limits(capacity):
    with pytest.raises(ValueError):
        sweep.load_sweep().grid(capacity)


def trial(ram, number, warm=10, sustained=10, *, vram=12):
    def score(seconds):
        # One second to the first visible token, then 127 more tokens.
        return dict(host_layers=22 if vram == 12 else 27, first_answer_seconds=1,
                    decode_tps=127 / (seconds - 1), gpu_peak_bytes=(vram - 1) * GIB,
                    host_peak_bytes=20 * GIB)

    key = dict(benchmark="fixture", build_fingerprint="test", gpu="card", gpu_gib=16,
               cpu="cpu", cpu_count=12, ram_gib=64)
    return dict(key=key, vram_gib=vram, ram_gib=ram, round=number,
                warm=score(warm), sustained=score(sustained))


def review(tmp_path, capsys, rows, *options):
    path = tmp_path / "trials.json"
    path.write_text(json.dumps(rows))
    sweep.main(["--review", str(path), *options])
    return capsys.readouterr().out


def test_only_repeated_material_improvement_earns_a_finer_step(tmp_path, capsys):
    base = [trial(32, i) for i in (1, 2, 3)]
    better = [trial(40, i, sustained=9) for i in (3, 1, 2)]
    assert "12/32 -> 12/40  pending" in review(tmp_path, capsys, base + better[:2])
    assert "12/32 -> 12/40  pending" in review(tmp_path, capsys, base + better[:2] + [trial(40, 4)])
    report = review(tmp_path, capsys, base + better)
    assert "12/32 -> 12/40  gain (+0.0%, -10.0%)" in report and "12/40  test 12/36" in report
    refined = review(tmp_path, capsys, base + better + [trial(36, i, sustained=9) for i in (1, 2, 3)])
    assert "12/32 -> 12/36  gain" in refined and "12/36 -> 12/40  insufficient" in refined
    assert "10/36 -> 12/36  pending" in refined


def test_shortlist_requires_both_cheaper_controls(tmp_path, capsys):
    rows = [trial(32, i) for i in (1, 2, 3)] + [trial(36, i, warm=8) for i in (1, 2, 3)]
    assert "12/36  awaiting measurements" in review(tmp_path, capsys, rows)
    tied = rows + [trial(36, i, warm=8, vram=10) for i in (1, 2, 3)]
    assert "12/36  insufficient benefit" in review(tmp_path, capsys, tied)
    slower = rows + [trial(36, i, vram=10) for i in (1, 2, 3)]
    assert "12/36  shortlist" in review(tmp_path, capsys, slower)


@pytest.mark.parametrize("warm,late", [([9.8] * 3, 10), ([8, 8, 11], 10), ([8] * 3, 12)])
def test_small_noisy_or_short_lived_gains_are_insufficient(tmp_path, capsys, warm, late):
    rows = [trial(32, i) for i in (1, 2, 3)]
    rows.extend(trial(40, i, seconds, late) for i, seconds in enumerate(warm, 1))
    report = review(tmp_path, capsys, rows)
    assert "12/32 -> 12/40  insufficient" in report
    assert "test 12/36" not in report


@pytest.mark.parametrize("field,update", [
    ("key", {"gpu": "different"}), ("key", {"build_fingerprint": "different"}),
    ("key", {"benchmark": "different"}), ("warm", {"host_layers": 21}),
    ("warm", {"gpu_peak_bytes": 13 * GIB}), ("sustained", {"host_peak_bytes": 33 * GIB}),
    (None, {"round": 1}), (None, {"ram_gib": 29}),
])
def test_reject_incomparable_trials(tmp_path, capsys, field, update):
    rows = [trial(32, 1), trial(32, 2)]
    (rows[1][field] if field else rows[1]).update(update)
    with pytest.raises(SystemExit) as exc:
        review(tmp_path, capsys, rows)
    assert exc.value.code == 2
