import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre import tuning


def sample(layers=22, speed=55, wait=0.2, gpu=12000):
    return tuning.Measurement(layers, speed, wait, gpu, 9000)


def test_prefer_lower_vram_only_for_similar_reply_times_above_goal():
    heavy = sample()
    middle = sample(25, 54, gpu=10500)
    light = sample(28, 47, gpu=9000)
    assert tuning.choose([heavy, middle, light], 30) == middle
    assert tuning.choose([heavy, replace(middle, first_answer_seconds=1), light], 30) == heavy
    assert tuning.choose([heavy, middle, light], 55) == heavy
    assert tuning.choose([middle, light, heavy], 60) == heavy
    assert middle.fits(10500, 9000)
    assert not middle.fits(10499, 9000)
    assert not middle.fits(10500, 8999)


def test_warm_measurement_uses_medians_and_requires_both_peaks():
    peaks = SimpleNamespace(gpu_sampled_peak_bytes=12000, host_combined_peak_bytes=9000)
    replies = [dict(first_token_seconds=0.1, first_answer_seconds=t, seconds=seconds,
                    completion_tokens=51) for t, seconds in [(0.2, 1.1), (0.1, 0.9), (1.1, 20)]]
    assert tuning.measure(22, replies, peaks) == sample(speed=50)
    with pytest.raises(ValueError):
        tuning.measure(22, replies[:2], peaks)
    for key, value in (("completion_tokens", None), ("completion_tokens", 2),
                       ("first_answer_seconds", None), ("seconds", float("inf"))):
        with pytest.raises(ValueError):
            tuning.measure(22, [dict(replies[0], **{key: value}), *replies[1:]], peaks)
    peaks.gpu_sampled_peak_bytes = None
    with pytest.raises(ValueError):
        tuning.measure(22, replies, peaks)


def test_private_cache_separates_hardware_runtime_and_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    key = ["GPU-unique", 64, "model-and-engine", 32768, "balanced"]
    path = tuning.cache_path(*key)
    assert not path.exists() and not tuning.load(path)
    for index, change in enumerate(["GPU-other", 32, "different", 8192, "minimal"]):
        other = key.copy()
        other[index] = change
        assert tuning.cache_path(*other) != path
    tuning.save(path, [sample()])
    assert tuning.load(path) == {22: sample()}
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.parent.stat().st_mode & 0o777 == 0o700
    assert "GPU-unique" not in str(path) + path.read_text()
    assert set(json.loads(path.read_text())) == {"measured_at", "measurements"}
    tuning.save(path, [sample(25)])
    assert tuning.load(path) == {25: sample(25)}
    now = tuning.time.time()
    monkeypatch.setattr(tuning.time, "time", lambda: now + tuning.MAX_AGE_SECONDS)
    assert tuning.load(path) == {}


def test_bad_calibration_is_ignored(tmp_path):
    path = tmp_path / "measurements.json"
    path.write_text("{broken")
    assert not tuning.load(path)
    tuning.save(path, [sample(), sample()])
    assert not tuning.load(path)
    for key, bad in (("decode_tps", float("nan")), ("gpu_peak_bytes", None),
                     ("host_peak_bytes", -1), ("host_layers", True)):
        tuning.save(path, [sample()])
        payload = json.loads(path.read_text())
        payload["measurements"][0][key] = bad
        path.write_text(json.dumps(payload))
        assert not tuning.load(path)
