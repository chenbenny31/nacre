import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from nacre import cli, machine, memory, planning
from nacre.backends import openai_compatible
from nacre.planning import GIB


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.fixture
def desktop(monkeypatch):
    card = machine.GPU("one", "GPU", 16 * GIB, 16 * GIB)
    host = machine.Machine("Linux", "x86_64", (card,), 32 * GIB, 32 * GIB, 0, {}, ())
    monkeypatch.setattr(machine, "detect", lambda cache: host)
    return host


def test_default_desktop_tiers(desktop, capsys):
    assert cli.main(["plan", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["profile"] == "balanced" and report["target_tps"] == 30
    assert not memory.location().parent.exists()
    for name, gpu, host in (("minimal", 8, 8), ("balanced", 12, 16), ("maximum", 14, 24)):
        tier = report["profiles"][name]
        assert tier["gpus"][0]["budget_bytes"] == gpu * GIB
        assert tier["host"]["budget_bytes"] == host * GIB


def test_busy_machine_and_no_pooling(desktop):
    devices = (replace(desktop.gpus[0], free_bytes=11 * GIB),
               machine.GPU("two", "Small", 4 * GIB, GIB // 4))
    busy = replace(desktop, gpus=devices, host_available_bytes=10 * GIB)
    tier = planning.preview(busy, {})["profiles"]["balanced"]
    assert [gpu["budget_bytes"] for gpu in tier["gpus"]] == [10 * GIB + GIB // 2, 0]
    assert tier["host"]["budget_bytes"] == 8 * GIB
    assert tier["gpus"][1]["reserve_bytes"] == GIB // 2


def test_balanced_large_desktop_and_live_caps(desktop):
    large = replace(desktop, host_total_bytes=64 * GIB, host_available_bytes=64 * GIB)
    tier = planning.preview(large, {})["profiles"]["balanced"]
    assert tier["gpus"][0]["budget_bytes"] == 12 * GIB
    assert tier["host"]["budget_bytes"] == 40 * GIB
    busy = replace(large, host_available_bytes=34 * GIB)
    tier = planning.preview(busy, {})["profiles"]["balanced"]
    assert tier["host"]["ceiling_bytes"] == 40 * GIB
    assert tier["host"]["budget_bytes"] == 32 * GIB
    limited = planning.preview(large, {"ram-gib": "20", "vram-gib": "10"})["profiles"]["balanced"]
    assert limited["host"]["budget_bytes"] == 20 * GIB
    assert limited["gpus"][0]["budget_bytes"] == 10 * GIB


def test_unavailable_inventory_is_unknown(desktop):
    unknown = replace(desktop, gpus=(), host_available_bytes=None, warnings=("probe failed",))
    report = planning.preview(unknown, {})
    assert report["profiles"]["minimal"] == dict(gpus=[], host=None)
    text = planning.render(report)
    assert "unknown" in text and "probe failed" in text


def test_saved_goals_and_maxima_with_one_time_overrides(desktop, capsys):
    memory.change("set", "vram-gib", "7")
    memory.change("set", "ram-gib", "10")
    memory.change("feedback", "desktop-lag")
    memory.change("feedback", "slow-generation")
    for options, expected in [
        ([], ("minimal", 50, 7, 8)),
        (["--profile", "maximum", "--target-tps", "15"], ("maximum", 15, 7, 10)),
        (["--no-memory"], ("balanced", 30, 12, 16)),
    ]:
        assert cli.main(["plan", "--json", *options]) == 0
        data = json.loads(capsys.readouterr().out)
        chosen = data["profiles"][data["profile"]]
        assert (data["profile"], data["target_tps"], chosen["gpus"][0]["budget_bytes"] / GIB,
                chosen["host"]["budget_bytes"] / GIB) == expected
    assert memory.read()["profile"] == "minimal"
    assert memory.read()["target-tps"] == "50"


def test_concurrent_edits_do_not_lose_preferences():
    pairs = [("style", "pithy"), ("language", "中文"), ("profile", "maximum")]
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(lambda pair: memory.change("set", *pair), pairs))
    assert memory.read() == dict(pairs)
    assert memory.location().stat().st_mode & 0o777 == 0o600
    assert memory.location().parent.stat().st_mode & 0o777 == 0o700
    memory.change("feedback", "desktop-lag")
    assert memory.read()["profile"] == "balanced"
    assert cli.main(["memory", "clear"]) == 0
    assert not memory.location().exists()


@pytest.mark.parametrize("key,value", [
    ("profile", "unchecked"), ("target-tps", "-1"), ("ram-gib", "0"),
    ("style", "x" * 501), ("coding", "a\nb"), ("language", " ")])
def test_invalid_preferences_leave_existing_data_intact(key, value):
    memory.change("set", "style", "hello")
    assert cli.main(["memory", "set", key, value]) == 1
    assert memory.read() == {"style": "hello"}


def test_invalid_store_is_never_silently_replaced(desktop):
    memory.location().parent.mkdir(parents=True)
    memory.location().write_text("broken")
    assert cli.main(["memory", "feedback", "too-brief"]) == 1
    assert cli.main(["plan", "--no-memory"]) == 0
    assert memory.location().read_text() == "broken"


@pytest.fixture
def requests(monkeypatch):
    prompts = []

    def reply(port, body, on_answer):
        prompts.append(body["messages"])
        on_answer("Sample answer")
        return "Sample answer", dict(finish_reason="stop", first_token_seconds=0.25,
                                      first_answer_seconds=0.5, completion_tokens=61, seconds=2.25)

    monkeypatch.setattr(openai_compatible, "local_completion", reply)
    return prompts


def test_interactive_feedback_across_chats(monkeypatch, requests, capsys):
    lines = iter(["first prompt", "/feedback too-verbose", "/remember coding use pytest",
                  "/remember profile maximum", "another prompt", "/new", "new chat", "/exit"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda text: next(lines))
    assert cli.main(["chat"]) == 0
    assert [len(prompt) for prompt in requests] == [1, 3, 1]
    assert "use pytest" in requests[-1][0]["content"]
    assert "first prompt" not in str(requests[-1])
    assert "maximum" not in str(requests)
    assert set(memory.read()) == {"detail", "coding", "profile"}
    assert "first prompt" not in memory.location().read_text()
    assert "Sample answer" not in memory.location().read_text()

    assert cli.main(["chat", "another session", "--stats"]) == 0
    assert "keep explanations short" in requests[-1][0]["content"]
    assert "30.0 tok/s" in capsys.readouterr().err
    assert cli.main(["memory", "forget", "coding"]) == 0
    assert cli.main(["chat", "again"]) == 0
    assert "pytest" not in str(requests[-1])
    assert cli.main(["chat", "one-off", "--no-memory"]) == 0
    assert requests[-1] == [{"role": "user", "content": "one-off"}]


def test_piped_text_cannot_write_preferences(monkeypatch, requests):
    prompt = "/remember style terse\n/feedback desktop-lag\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO(prompt))
    assert cli.main(["chat"]) == 0
    assert requests[-1][0]["content"] == prompt
    assert not memory.location().exists()
