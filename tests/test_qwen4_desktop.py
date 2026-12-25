import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre import cli, local, machine, manifest, memory, planning, qwen4, tuning
from nacre.backends import llama_cpp
from nacre.planning import GIB


@pytest.fixture(autouse=True)
def desktop(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    card = machine.GPU("GPU-a", "desktop", 16 * GIB, 16 * GIB)
    host = machine.Machine("Linux", "x86_64", (card,), 32 * GIB, 32 * GIB, 0, {}, ())
    monkeypatch.setattr(machine, "detect", lambda cache: host)
    return host


def test_pinned_split_fits_two_distinct_limits(desktop, capsys):
    pin = qwen4.pinned()
    assert pin.model == qwen4.MODEL
    assert pin.engine.tag == "b13269"
    assert len(pin.weights) == 3
    assert {w.repo for w in pin.weights} == {"ggml-org/Qwen4-35B-A3B-GGUF"}
    assert 32.89e9 < manifest.weight_bytes(pin) < 32.91e9
    assert cli.main(["plan", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    split = report["qwen4"]
    assert split == report["qwen4_candidates"][0]
    assert [c["host_layers"] for c in report["qwen4_candidates"]] == [22, 25, 28]
    assert split["layers"] == 40
    assert split["gpu_weight_bytes"] + qwen4.GPU_RESERVE <= 12 * GIB
    assert split["host_expert_bytes"] + qwen4.HOST_RESERVE <= 16 * GIB
    assert split["gpu_weight_bytes"] + qwen4.GPU_RESERVE + 452984832 > 12 * GIB
    assert split["lazy_table_bytes"] > 10 * GIB
    chosen = qwen4.plan(pin, split, 1024)
    flags = llama_cpp.placement_flags(chosen.placement)
    assert flags[flags.index("--n-cpu-moe") + 1] == "22"
    assert flags[flags.index("--lazy-mode") + 1] == "auto"
    assert chosen.workload.context_tokens == 32768


def test_plan_accounts_for_existing_users_and_limited_visibility(desktop, monkeypatch):
    result = planning.preview(desktop, {})
    devices = result["profiles"]["balanced"]["gpus"]
    devices.append(dict(devices[0], uuid="GPU-b", budget_bytes=24 * GIB))
    assert qwen4.estimate(result)["host_layers"] == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    assert qwen4.estimate(result)["host_layers"] == 22
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="visible"):
        qwen4.estimate(result)


@pytest.mark.parametrize("free_gpu,expected", [(16, 22), (12, 23), (11, 26), (10, 28)])
def test_generate_adapts_to_gpu_usage_without_changing_workload(desktop, free_gpu, expected):
    card = replace(desktop.gpus[0], free_bytes=free_gpu * GIB)
    machine_now = replace(desktop, gpus=(card,), host_total_bytes=64*GIB,
                          host_available_bytes=48*GIB)
    choices = qwen4.candidates(planning.preview(machine_now, {}))
    assert len(choices) == 3 and choices[0]["host_layers"] == expected
    assert len({c["gpu_weight_bytes"] for c in choices}) == 3
    for choice in choices:
        assert choice["gpu_estimate_bytes"] <= choice["gpu_budget_bytes"] <= 12*GIB
        assert choice["host_minimum_bytes"] <= choice["host_budget_bytes"] == 40*GIB
        assert choice["context_tokens"] == 32768


def test_preview_omits_fallbacks_that_would_need_too_much_ram(desktop):
    preview = planning.preview(desktop, {"ram-gib": "13"})
    assert [c["host_layers"] for c in qwen4.candidates(preview)] == [22, 23]


@pytest.fixture
def launches(monkeypatch):
    calls = []
    events = []
    monkeypatch.setattr(qwen4, "_assets", lambda *a: [])
    monkeypatch.setattr(qwen4.gguf_layout, "layout", lambda _: qwen4.LAYOUT)
    monkeypatch.setattr(qwen4.shutil, "which", lambda _: "/bin/systemd-run")
    sock = SimpleNamespace(bind=lambda _: None, getsockname=lambda: ("127.0.0.1", 8123))
    monkeypatch.setattr(qwen4, "socket", SimpleNamespace(socket=lambda: nullcontext(sock)))

    class Server:
        def __init__(self, pin, shards, port, log, **kw):
            self.log = log
            self.port = port
            self.peak = 0

        def start(self, plan):
            self.layers = plan.placement[1].host_layers
            calls.append(("start", self.layers))
            event = events.pop(0)
            if isinstance(event, str):
                self.log.write_text(event)
                raise RuntimeError("server failed")
            self.peak = event

        def is_healthy(self):
            return True

        def meters(self):
            return SimpleNamespace(gpu_sampled_peak_bytes=self.peak,
                                   host_combined_peak_bytes=5 * GIB)

        def stop(self):
            calls.append(("stop", self.layers))

    monkeypatch.setattr(qwen4.llama_cpp, "LlamaCpp", Server)
    return events, calls


def _saved_splits(desktop):
    path = qwen4._cache_path(planning.preview(desktop, {}), "GPU-a")
    tuning.save(path, [tuning.Measurement(22, 55, 0.2, 12 * GIB, 10 * GIB),
                       tuning.Measurement(25, 54, 0.2, 11 * GIB, 11 * GIB),
                       tuning.Measurement(28, 47, 0.2, 10 * GIB, 12 * GIB)])
    return path


def test_plan_reuses_measurements_and_reranks_on_feedback(desktop, capsys):
    _saved_splits(desktop)

    def plan(*options):
        assert cli.main(["plan", "--json", *options]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["qwen4"] == result["qwen4_candidates"][0]
        return result["qwen4"]

    assert plan()["host_layers"] == 25
    assert plan()["measurement"]["decode_tps"] == 54
    for option in ("--no-tune", "--no-memory"):
        split = plan(option)
        assert split["host_layers"] == 22 and "measurement" not in split
    assert plan("--target-tps", "55")["host_layers"] == 22
    assert not plan("--target-tps", "60")["target_met"]
    memory.change("set", "target-tps", "60")
    assert cli.main(["plan"]) == 0
    assert "missed the goal" in capsys.readouterr().out


def test_cache_never_relaxes_live_limits_or_moves_to_another_gpu(desktop):
    path = _saved_splits(desktop)
    # The memory-only list has shifted to 23, 26 and 29. Split 25 still fits.
    busy = replace(desktop, gpus=(replace(desktop.gpus[0], free_bytes=12 * GIB),))
    choices = qwen4.candidates(planning.preview(busy, {}), use_cache=True)
    assert choices[0]["host_layers"] == 25 and len(choices) == 3
    assert all(item["host_layers"] != 22 for item in choices)
    # Both estimated sizes fit, but prior peaks rule out 22 (RAM) and 25 (VRAM).
    tuning.save(path, [tuning.Measurement(22, 90, 0.1, 11 * GIB, 17 * GIB),
                       tuning.Measurement(25, 85, 0.1, 13 * GIB, 12 * GIB)])
    choices = qwen4.candidates(planning.preview(desktop, {}), use_cache=True)
    assert choices[0]["host_layers"] == 23
    assert all(item["host_layers"] not in (22, 25) for item in choices)
    other = replace(desktop, gpus=(replace(desktop.gpus[0], uuid="GPU-b"),))
    assert qwen4.candidates(planning.preview(other, {}), use_cache=True)[0]["host_layers"] == 22


def test_first_launch_probes_only_builtins_then_reuses_selection(launches, monkeypatch, capsys):
    events, calls = launches
    events.extend([12 * GIB, 11 * GIB, 10 * GIB, 11 * GIB, 11 * GIB])
    sent = []

    def complete(port, body, on_answer=None):
        assert len(body["messages"]) == 1
        text = body["messages"][0]["content"]
        sent.append((text, body["max_tokens"]))
        if on_answer:
            on_answer("user reply")
        rate = {22: 55, 25: 54, 28: 47}[calls[-1][1]]
        return "reply", dict(first_token_seconds=0.1, first_answer_seconds=0.2,
                             seconds=0.1 + 47/rate, completion_tokens=48, finish_reason="stop")

    monkeypatch.setattr(qwen4.openai_compatible, "local_completion", complete)
    for text in ("first private message", "second private message"):
        assert cli.main(["--offline", "--no-project", "--max-tokens", "90", text]) == 0
        assert capsys.readouterr().out.strip() == "user reply"
    assert sent[:-2] == list(zip(qwen4.PROBES, (16, 48, 48, 48), strict=True)) * 3
    assert sent[-2:] == [("first private message", 90), ("second private message", 90)]
    assert calls == [(action, layers) for layers in (22, 25, 28, 25, 25)
                     for action in ("start", "stop")]
    path, = (memory.location().parent / "tuning").glob("*.json")
    assert "message" not in path.read_text() and "reply" not in path.read_text()


@pytest.mark.parametrize("option", ["--no-memory", "--no-tune"])
def test_bypass_avoids_reading_or_writing_tuning_data(option, launches, monkeypatch):
    events, calls = launches
    events.append(11 * GIB)
    monkeypatch.setattr(qwen4, "_cache_path", lambda *a: pytest.fail("opened tuning cache"))
    monkeypatch.setattr(qwen4.openai_compatible, "local_completion",
                        lambda *a, **k: ("answer", {"finish_reason": "stop"}))
    assert cli.main(["--offline", "--no-project", option, "hello"]) == 0
    assert calls == [("start", 22), ("stop", 22)]


def test_cached_winner_backs_off_toward_lower_vram_only(desktop, launches):
    events, calls = launches
    _saved_splits(desktop)
    events.extend([13 * GIB, 9 * GIB])
    client = qwen4.Desktop(auto_tune=True)
    try:
        client.start({}, True, 128)
        assert calls == [("start", 25), ("stop", 25), ("start", 28)]
    finally:
        client.close()


def test_refresh_keeps_prior_cache_and_stops_server_on_interrupt(desktop, launches, monkeypatch):
    path = _saved_splits(desktop)
    before = path.read_bytes()
    events, calls = launches
    events.extend([11 * GIB, 11 * GIB])

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(qwen4.openai_compatible, "local_completion", interrupt)
    assert cli.main(["tune", "--offline"]) == 130
    assert calls == [("start", 22), ("stop", 22)]
    monkeypatch.setattr(qwen4.openai_compatible, "local_completion", lambda *a: ("", {}))
    assert cli.main(["tune", "--offline"]) == 1
    assert path.read_bytes() == before
    assert calls[-1] == ("stop", 22)


def test_less_available_ram_during_checks_keeps_feasible_chat(desktop, launches, monkeypatch):
    events, calls = launches
    events.extend([11 * GIB, 11 * GIB])
    # At 13 GiB of live RAM budget only the first two adjacent splits would fit.
    busy = replace(desktop, host_available_bytes=15 * GIB)
    monkeypatch.setattr(machine, "detect", lambda _: busy if calls else desktop)
    monkeypatch.setattr(qwen4.openai_compatible, "local_completion",
                        lambda *a: ("ok", dict(first_token_seconds=0.1, first_answer_seconds=0.2,
                                              seconds=1.0, completion_tokens=48)))
    client = qwen4.Desktop(auto_tune=True)
    try:
        client.start({}, True, 128)
        assert calls == [("start", 22), ("stop", 22), ("start", 22)]
        assert client.plan.allowance.host_bytes == 13 * GIB
        assert not tuning.load(qwen4._cache_path(planning.preview(desktop, {}), "GPU-a"))
    finally:
        client.close()


def test_probe_oom_cannot_reselect_failed_split(desktop, launches, monkeypatch):
    events, calls = launches
    events.extend(["CUDA error: out of memory", 11 * GIB, 10 * GIB, 10 * GIB])
    monkeypatch.setattr(qwen4.openai_compatible, "local_completion",
                        lambda *a: ("ok", dict(first_token_seconds=0.1, first_answer_seconds=0.2,
                                              seconds=1.0, completion_tokens=48)))
    client = qwen4.Desktop(auto_tune=True)
    try:
        client.start({}, True, 128)
        assert calls[-1] == ("start", 28)
        assert calls.count(("start", 22)) == 1
        assert set(tuning.load(qwen4._cache_path(planning.preview(desktop, {}), "GPU-a"))) == {25, 28}
    finally:
        client.close()


@pytest.mark.parametrize("problem", [13 * GIB, "CUDA error: out of memory"])
def test_releases_failed_server_and_checks_live_headroom_again(desktop, launches, monkeypatch, problem):
    events, calls = launches
    events.extend([problem, 9 * GIB])
    busy = replace(desktop, gpus=(replace(desktop.gpus[0], free_bytes=10 * GIB),))
    monkeypatch.setattr(machine, "detect", lambda _: busy if calls else desktop)
    client = qwen4.Desktop()
    try:
        client.start({}, True, 128)
        assert calls == [("start", 22), ("stop", 22), ("start", 28)]
        assert client.plan.workload.sampling.max_tokens == 128
        assert client.plan.allowance.gpu_bytes == 9 * GIB + GIB // 2
    finally:
        client.close()


def test_unknown_start_errors_are_not_treated_as_gpu_pressure(launches):
    events, calls = launches
    events.append("missing driver")
    client = qwen4.Desktop()
    try:
        with pytest.raises(RuntimeError, match="Could not start"):
            client.start({}, True, 128)
    finally:
        client.close()
    assert calls == [("start", 22), ("stop", 22)]


def test_gpu_retries_are_bounded_and_do_not_leak_servers(launches):
    events, calls = launches
    events.extend([13 * GIB] * 3)
    client = qwen4.Desktop()
    try:
        with pytest.raises(qwen4.VRAMExceeded):
            client.start({}, True, 128)
    finally:
        client.close()
    assert calls == [(op, layers) for layers in (22, 25, 28) for op in ("start", "stop")]


def test_late_peak_replans_only_on_next_request(launches, monkeypatch):
    events, calls = launches
    events.extend([10 * GIB, 9 * GIB])
    sent = []

    def complete(port, body, on_answer):
        sent.append(body["messages"])
        return "answer", {}

    monkeypatch.setattr(qwen4.openai_compatible, "local_completion", complete)
    client = qwen4.Desktop()
    try:
        client.start({}, True, 128)
        client.backend.peak = 13 * GIB
        first = [{"role": "user", "content": "first"}]
        second = [{"role": "user", "content": "second"}]
        assert client.complete({"messages": first}, None)[0] == "answer"
        assert calls == [("start", 22), ("stop", 22)]
        assert "13.00 GiB" in client.stats()
        client.complete({"messages": second}, None)
        assert calls[-1] == ("start", 25)
        assert sent == [first, second]
    finally:
        client.close()


@pytest.mark.parametrize("limits", [{"vram-gib": "4"}, {"ram-gib": "6"},
                                    {"vram-gib": "8", "ram-gib": "16"}])
def test_cannot_trade_away_headroom(desktop, limits):
    with pytest.raises(ValueError):
        qwen4.estimate(planning.preview(desktop, limits))


def test_offline_never_fetches_missing_assets(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *a, **kw: None)
    monkeypatch.setattr(qwen4, "_confirm", lambda _: pytest.fail("asked for download"))
    monkeypatch.setattr(manifest, "download", lambda _: pytest.fail("network used offline"))
    with pytest.raises(RuntimeError, match="offline"):
        qwen4._assets(qwen4.pinned(), True)


def test_default_picks_qwen4_keeps_memory_and_owns_server_lifecycle(monkeypatch):
    events = []
    memory.change("set", "language", "Spanish")

    class Server:
        def __init__(self, *, auto_tune):
            assert auto_tune

        def start(self, prefs, offline, max_tokens):
            events.append(("start", offline, max_tokens))

        def complete(self, body, show):
            events.append(body)
            return "ready", {"finish_reason": "stop"}

        def close(self):
            events.append("closed")

    monkeypatch.setattr(qwen4, "Desktop", Server)
    monkeypatch.setattr(local.Session, "_startup_coder", lambda *a: pytest.fail("loaded 3B"))
    monkeypatch.setattr(local.Session, "_learn", lambda *a: pytest.fail("trained wrong adapter"))
    monkeypatch.setattr(local.project, "current", lambda cwd: SimpleNamespace(
        libraries=(), chunks=[], commit="12345678"))
    assert cli.main(["--offline", "--max-tokens", "100", "Test"]) == 0
    assert events[0] == ("start", True, 100) and events[-1] == "closed"
    assert "Spanish" in events[1]["messages"][-1]["content"]
    assert cli.main(["start", "--model", "qwen4", "Test"]) == 0


def test_no_silent_downgrade_when_startup_fails(monkeypatch):
    events = []

    def fail(*args):
        raise RuntimeError("insufficient memory")

    monkeypatch.setattr(qwen4.Desktop, "start", fail)
    monkeypatch.setattr(qwen4.Desktop, "close", lambda self: events.append("closed"))
    monkeypatch.setattr(local.Session, "_startup_coder", lambda *a: pytest.fail("loaded 3B"))
    assert cli.main(["--no-memory", "hello"]) == 1
    assert events == ["closed"]


def test_coder_remains_opt_in(monkeypatch):
    events = []
    monkeypatch.setattr(local.Session, "_startup_coder", lambda *a: events.append("3B"))
    monkeypatch.setattr(local.Session, "complete",
                        lambda *a: ("ready", {"finish_reason": "stop"}))
    assert cli.main(["--model", "coder-3b", "--no-memory", "Test"]) == 0
    assert events == ["3B"]


def test_server_uses_thinking_off_and_detects_overrun(desktop, monkeypatch):
    client = qwen4.Desktop()
    split = qwen4.estimate(planning.preview(desktop, {}))
    client.plan = qwen4.plan(qwen4.pinned(), split, 32)
    meters = SimpleNamespace(gpu_sampled_peak_bytes=9 * GIB)
    client.backend = SimpleNamespace(is_healthy=lambda: True, meters=lambda: meters, port=8123)
    monkeypatch.setattr(qwen4.openai_compatible, "local_completion", lambda port, body, on_answer: body)
    request = client.complete({"messages": [{"role": "user", "content": "hello"}]}, None)
    assert request["model"] == "qwen4-35b-a3b"
    assert request["chat_template_kwargs"]["enable_thinking"] is False
    assert request["max_tokens"] == 32
    meters.gpu_sampled_peak_bytes = 13 * GIB
    with pytest.raises(RuntimeError, match="VRAM budget"):
        client._check_peak()
