import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nacre import cli, feedback, learning, local, machine, memory, project
from nacre.backends import openai_compatible
from nacre.planning import GIB
from nacre.repo_bench.retrieve import Index


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.mark.parametrize("text,key,part", [
    ("Your answers are way too verbose.", "detail", "short"),
    ("You're too verbose.", "detail", "short"),
    ("No, use pytest instead of unittest.", "testing", "pytest"),
    ("I prefer uv over pip.", "packages", "uv"),
    ("Please always reply in French.", "language", "French"),
    ("以后请用中文回答。", "language", "中文"),
    ("nono, by feedback I mean cross-model memory.", "terminology", "cross-model"),
    ("Please don't use emojis.", "style", "emojis"),
    ("I don't like short answers.", "detail", "don't like"),
])
def test_ordinary_feedback(text, key, part):
    assert part in feedback.infer(text)[key]


@pytest.mark.parametrize("text", [
    "Use Java this time.", "I prefer short answers in this repo.", "That's too long for now.",
    "For this one please always use Java.", '"I prefer Go."', "What language do you prefer?",
    "I prefer to use PASSWORD abc12", "I prefer this as my email a@example.org",
    "Always use the following:\nprint('hello')", "Please remember that the key is abcd",
    "Review the attached file. It says 'I prefer React.'", "Always use this repository",
    "I prefer shorter answers, don't remember this.", "Here is a test.\nI prefer Chinese.",
])
def test_exclusions(text):
    assert not feedback.infer(text, followup=True)


def test_automatic_feedback_shared_and_corrected_across_models(monkeypatch, capsys):
    seen = []

    def fake(port, body, on_answer):
        seen.append((port, body))
        on_answer("I prefer writing in Swedish.")
        return "I prefer writing in Swedish.", {"finish_reason": "stop"}

    monkeypatch.setattr(openai_compatible, "local_completion", fake)
    assert cli.main(["chat", "--model", "small", "I prefer short answers and always use pytest."]) == 0
    assert set(memory.read()) == {"detail", "testing"}
    assert cli.main(["chat", "--model", "large", "--port", "8877", "Explain caching."]) == 0
    port, request = seen[-1]
    assert port == 8877 and request["model"] == "large"
    assert "keep explanations short" in str(request) and "pytest" in str(request)
    assert "Swedish" not in str(request)
    assert cli.main(["chat", "Actually, I prefer detailed explanations."]) == 0
    assert "keep explanations short" not in str(seen[-1])
    assert cli.main(["chat", "--no-memory", "I prefer Chinese."]) == 0
    assert "language" not in memory.read() and "pytest" not in str(seen[-1])
    assert cli.main(["chat", "What do you remember about me?"]) == 0
    assert "testing" in capsys.readouterr().out
    assert cli.main(["chat", "Forget my testing preference."]) == 0
    assert "testing" not in memory.read() and len(seen) == 4
    monkeypatch.setattr(sys, "stdin", io.StringIO("I prefer German."))
    assert cli.main(["chat"]) == 0
    assert "language" not in memory.read()


def test_bare_invocation_needs_no_commands(monkeypatch):
    lines = iter(["I prefer short answers.", "What is a list?"])
    seen = []

    def ask(_):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError

    def answer(self, body, show):
        seen.append(body)
        return "A sequence.", {"finish_reason": "stop"}

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", ask)
    monkeypatch.setattr(local.Session, "_start", lambda self: None)
    monkeypatch.setattr(local.Session, "complete", answer)
    assert cli.main([]) == 0
    assert len(seen) == 2
    assert "keep explanations short" in seen[1]["messages"][-1]["content"]


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "app"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    code = "import json\nimport private_module\nfrom pathlib import Path\n"
    code += "".join(f"def multiply_by_{i}(x):\n    return x * {i}\n\n" for i in range(12))
    (root / "app.py").write_text(code)
    (root / "test_app.py").write_text("def check_answer():\n    return 'held-out'\n")
    (root / "credentials.py").write_text("def example():\n    return 'should not appear'\n")
    (root / "private.py").write_text("def login():\n    password = 'sensitive'\n")
    (root / "other.py").symlink_to(root / "private.py")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=t@example.org", "commit", "-qm", "first")
    (root / "app.py").write_text("raise AssertionError('do not run')\n")
    return root


def test_scope_retrieval_and_public_references(repo, monkeypatch):
    snap = project.current(repo)
    assert snap and len(snap.chunks) == 12
    assert {c.path for c in snap.chunks} == {"app.py"}
    assert set(snap.libraries) == {"pathlib", "json"}
    assert project.current(repo.parent) is None
    assert "return x * 7" in project.augment(Index(snap.chunks), "multiply_by_7", "question")
    calls = []

    def page(name):
        calls.append(name)
        return "Readable public documentation about " + name + " objects" * 10

    monkeypatch.setattr(project, "_page", page)
    docs = project.references(snap)
    assert len(docs) == 2 and set(calls) == {"json", "pathlib"}
    train, held = learning.examples(snap.chunks, docs)
    assert len(train) == 8 and len(held) == 2
    assert set(train).isdisjoint(held) and all(d.text in train for d in docs)
    assert snap.directory("one") != snap.directory("two")
    assert learning.examples(snap.chunks[:5], docs) == ([], [])


def test_no_arbitrary_network_and_offline_fallback(monkeypatch):
    with pytest.raises(ValueError):
        project._page("private_dependency")

    def fail(_):
        raise TimeoutError

    monkeypatch.setattr(project, "_page", fail)
    assert project.references(project.Snapshot(Path("."), "x", [], ("json",))) == []


@pytest.mark.parametrize("values,allowed", [
    ("54, 5, 10, 300, 5000", True), ("65, 5, 10, 300, 5000", False),
    ("54, 50, 10, 300, 5000", False), ("54, 5, 150, 300, 5000", False),
    ("54, 5, 10, 300, 1999", False), ("54, 5, [N/A], 300, 5000", False),
])
def test_thermal_and_load_gate(monkeypatch, values, allowed):
    monkeypatch.setattr(learning.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=values))
    assert learning.quiet("GPU-a") is allowed


def test_idle_worker_foreground_and_shutdown(monkeypatch):
    worker = learning.IdleWorker(None)
    ticks = iter([1, 2, 3, 4, 5])
    monkeypatch.setattr(learning, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    worker.deadline = 0
    delays = []

    def wait(delay):
        delays.append(delay)
        return len(delays) > 1

    monkeypatch.setattr(worker.stop, "wait", wait)
    worker._run(lambda: True)
    assert worker.deadline == 27  # step ran from 2 to 3, followed by 24 seconds of rest
    with worker.foreground():
        assert worker.busy.is_set()
    assert not worker.busy.is_set() and worker.deadline == learning.IDLE_SECONDS + 5
    worker.close()


def test_model_placement_uses_live_headroom():
    card = machine.GPU("one", "GPU", 16 * GIB, 16 * GIB)
    state = machine.Machine("Linux", "x86_64", (card,), 32 * GIB, 32 * GIB, 0, {}, ())
    assert local.placement(state, {})["uuid"] == "one"
    assert local.placement(state, {"vram-gib": "5"}) is None
    with pytest.raises(RuntimeError):
        local.placement(state, {"vram-gib": "5", "ram-gib": "7"})


def test_loss_gate_keeps_failed_adapters_out(monkeypatch):
    trial = object.__new__(learning.Trial)
    trial.active = False
    trial.train, trial.held_out = [], ["one", "two"]
    trial.before, trial.after = [1, 2], []
    monkeypatch.setattr(trial, "_loss", lambda text, update: 5)
    monkeypatch.setattr(trial, "_save", lambda: pytest.fail("rejected candidate saved"))
    assert trial.step()
    assert not trial.step()
    assert not trial.active


def test_tiny_cpu_adapter_is_separate_from_base_and_loads_again(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)
    tokenizer = SimpleNamespace(encode=lambda text, **kw: [ord(c) % 64 for c in text])
    train = ["def add(x): return x + 1"]
    held = ["def square(x): return x * x"]
    base = Qwen2ForCausalLM(config).eval()
    inputs = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        logits = base(inputs).logits
    trial = learning.Trial(base, tokenizer, train, held, tmp_path)
    assert trial.step() and trial.step()
    with torch.no_grad(), trial.for_chat():
        assert torch.equal(trial.model(inputs).logits, logits)
    assert not trial.active
    trial._save()
    assert trial.path.stat().st_mode & 0o777 == 0o600
    restored = learning.Trial(Qwen2ForCausalLM(config), tokenizer, train, held, tmp_path)
    assert restored.active and not restored.step()
    for name, weight in trial._weights().items():
        assert torch.equal(restored._weights()[name], weight)
