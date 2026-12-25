import csv
import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from nacre import cli, memory
from nacre.repo_bench import bench, report


def row(sample, seconds=1, passed=True):
    return dict(task="pkg:abc:test", repo="pkg", arm="direct", commit="abc",
                sample=sample, passed=passed, has_code=passed,
                finish_reason="stop" if passed else "length",
                prompt_tokens=8, completion_tokens=5, seconds=seconds,
                first_token_seconds=0.25, first_answer_seconds=0.5 if passed else None,
                grading_seconds=1)


def test_dedicated_time_includes_failed_requests_and_excludes_grading():
    rows = [row(0, 1), row(1, 9, False), row(2, 2)]
    result = report.summarize(rows, {}, True)
    m = result["arms"]["direct"]
    assert not result["enough_tests"] and m["pass_at_1"] is None
    assert m["gpu_seconds_per_request"] == 4
    assert m["gpu_seconds_per_pass"] == 6
    assert m["median_seconds"] == 2 and m["p95_seconds"] == 9
    assert m["no_code"] == m["truncated"] == 1
    assert m["grading_seconds"] == 3
    assert "not enough tests" in report.render(result)


def test_unknowns_stay_unknown_and_json_is_finite():
    r = row(0, passed=False)
    r.update(first_token_seconds=None, completion_tokens=None)
    result = report.summarize([r], {})
    m = result["arms"]["direct"]
    assert m["gpu_seconds_per_request"] is m["seconds_per_pass"] is None
    assert m["mean_output_tokens"] is m["median_decode_tokens_per_second"] is None
    assert "n/a" in report.render(result)
    json.dumps(result, allow_nan=False)


def test_replay_the_recorded_936_requests_without_a_server(capsys):
    path = Path(__file__).resolve().parents[1] / "runs/2026-12-16-repo-final"
    assert cli.main(["bench", "--from-run", str(path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["tasks"] == 156 and result["commits"] == 53 and result["samples"] == 3
    assert result["arms"]["direct"]["passed"] == 149
    assert result["arms"]["retrieval"]["passed"] == 155
    assert result["arms"]["direct"]["gpu_seconds_per_pass"] is None
    assert result["arms"]["direct"]["seconds_per_pass"] == pytest.approx(513.4053)
    assert result["arms"]["direct"]["grading_seconds"] is None
    assert result["retrieval_minus_direct"]["estimate"] == pytest.approx(6/468)
    assert result["meters"]["gpu_sampled_peak_bytes"] > 0


@pytest.mark.parametrize("rows", [[row(0), row(0)], [row(1)], [row(0), row(2)], []])
def test_incomplete_or_duplicated_rounds_are_rejected(rows):
    with pytest.raises(ValueError):
        report.summarize(rows, {"samples": 2})


def test_invalid_timing_rejected(tmp_path, capsys):
    with (tmp_path / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, report.FIELDS)
        writer.writeheader()
        writer.writerow(row(0, seconds=float("nan")))
    assert cli.main(["bench", "--from-run", str(tmp_path)]) == 1
    assert "results.csv:2" in capsys.readouterr().err


def test_offline_mode_rejects_live_options(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["bench", "--from-run", str(tmp_path), "--samples", "2"])


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    pkg = root / "src/geometry"
    pkg.mkdir(parents=True)
    (root / "tests").mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "Example")
    git("config", "user.email", "test@example.org")
    (pkg / "__init__.py").write_text("")
    (pkg / "helpers.py").write_text("def area_hint(width):\n    return abs(width)\n")
    (pkg / "area.py").write_text("def area(w, h):\n    w = abs(w)\n    return w * h\n")
    test = root / "tests/test_area.py"
    test.write_text("from geometry.area import area\n\ndef test_area():\n    assert area(3, 4) == 12\n")
    git("add", ".")
    git("commit", "-qm", "start")
    (pkg / "area.py").write_text(
        "def area(w, h):\n    real_answer = abs(w * h)\n    return real_answer\n")
    test.write_text("import os\nfrom geometry.area import area\n\ndef test_area():\n"
                    "    assert area(-4, -3) == 12\n"
                    "    assert 'NACRE_TEST_PRIVATE' not in os.environ\n")
    git("commit", "-qam", "fix")
    (pkg / "area.py").write_text("uncommitted edit")
    return root


@pytest.fixture
def local_server():
    bodies = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            parts = [
                {"index": 0, "delta": {"reasoning": "private reasoning"}},
                {"index": 0, "delta": {"content": "```python\ndef area(w,h):\n"
                                                 "    return abs(w*h)\n```"}},
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ]
            for part in parts:
                self.wfile.write(b"data: " + json.dumps({"choices": [part]}).encode() + b"\n\n")
            if len(bodies) != 2:  # simulate an interrupted second request
                self.wfile.write(b'data: {"usage":{"prompt_tokens":10,"completion_tokens":6}}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")

    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, bodies
        finally:
            server.shutdown()
            thread.join()


def test_chat_sends_only_answer_preferences_to_loopback(tmp_path, local_server, monkeypatch, capsys):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    memory.change("set", "language", "Chinese")
    memory.change("set", "profile", "minimal")
    port, bodies = local_server
    assert cli.main(["chat", "hello", "--port", str(port), "--stats"]) == 0
    output = capsys.readouterr()
    assert "def area" in output.out and "private reasoning" not in output.out
    assert "first answer" in output.err
    assert "Chinese" in str(bodies) and "minimal" not in str(bodies)


def test_feedback_survives_separate_cli_processes(tmp_path, local_server, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    port, bodies = local_server

    def call(*args):
        return subprocess.run([sys.executable, "-m", "nacre", *args],
                              check=True, capture_output=True, text=True)

    call("memory", "feedback", "too-brief")
    call("chat", "--port", str(port), "Explain typing in Python")
    assert "concrete example" in bodies[0]["messages"][0]["content"]
    assert "Explain typing" not in call("memory").stdout
    call("memory", "forget", "detail")
    assert memory.read() == {}


def test_audit_and_live_resume_with_real_git_pytest_and_streams(
        project, tmp_path, local_server, capsys, monkeypatch):
    monkeypatch.setenv("NACRE_TEST_PRIVATE", "hidden")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    memory.change("set", "coding", "NACRE_TEST_PRIVATE")
    port, bodies = local_server
    args = ["bench", "--repo", str(project), "--port", str(port), "--json"]
    assert cli.main([*args, "--audit-only"]) == 0
    assert json.loads(capsys.readouterr().out)["tasks"] == 1
    assert not bodies

    output = tmp_path / "report"
    args += ["--compare-retrieval", "--output", str(output), "--max-tokens", "100"]
    assert cli.main(args) == 1
    assert "before [DONE]" in capsys.readouterr().err
    assert len(report.read_rows(output / "results.csv")) == 1
    assert cli.main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert len(bodies) == 3
    for arm in ("direct", "retrieval"):
        metrics = summary["arms"][arm]
        assert metrics["passed"] == 1 and metrics["mean_output_tokens"] == 6
        assert metrics["median_first_answer_seconds"] >= metrics["median_first_token_seconds"]
    assert report.from_run(output) == summary
    assert bodies[1] == bodies[2]
    assert bodies[0]["seed"] == bodies[1]["seed"]
    assert "area_hint" not in str(bodies[0]) and "area_hint" in str(bodies[1])
    for text in ("uncommitted edit", "real_answer", "test_area", "NACRE_TEST_PRIVATE"):
        assert text not in str(bodies)
    assert (project / "src/geometry/area.py").read_text() == "uncommitted edit"
    assert not any("private reasoning" in p.read_text() or "abs(w*h)" in p.read_text()
                   for p in output.iterdir())
    assert cli.main([*args, "--model", "changed"]) == 1
    assert "different run" in capsys.readouterr().err
    assert len(bodies) == 3


def test_no_usable_history_is_actionable(tmp_path):
    with pytest.raises(ValueError, match="Git checkout"):
        bench.repository(tmp_path, None)
