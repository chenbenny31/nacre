from dataclasses import replace

import pytest

from nacre import execute
from scripts import benchmark_protocol, quality_formats as formats, quality_grading as grading


NUMBER = grading.Task("count", "exact", [{"role": "user", "content": "How many?"}], "19")
OBJECT = replace(NUMBER, kind="json", expected='{"n":19}')
PROGRAM = replace(NUMBER, kind="python", expected="", timeout_seconds=2,
                  tests=(execute.Test("stdin", "", "19"),))


def saved(task, answer, verdict):
    return dict(phase=task.name, prompt_sha256=benchmark_protocol.prompt_sha256(task.messages),
                status="complete", reasoning_status="separated", answer=answer,
                verdict=verdict, timely=False, graded_seconds=93.2)


@pytest.mark.parametrize("answer,valid,mode,content", [
    ("19\n", True, "raw", "correct"),
    ("-10", True, "raw", "wrong_answer"),
    ("**19**\n\nExplanation", False, "first_line", "correct"),
    ("18\n\nExplanation mentioning 19", False, "first_line", "wrong_answer"),
    ("19\n**20**", False, None, None),
    ("Answer is 19", False, None, None),
    ("019", False, None, None),
    ("１９", False, None, None),
    ("**19", False, None, None),
])
def test_only_the_first_unambiguous_integer_counts(answer, valid, mode, content):
    row = saved(NUMBER, answer, grading.grade(NUMBER, answer))
    before = row.copy()
    assert formats.diagnose(NUMBER, row) == formats.Diagnostic(valid, mode, content)
    assert row == before


@pytest.mark.parametrize("answer,valid,mode,content", [
    ('{"n":18}', True, "raw", "wrong_answer"),
    ('[19]', False, None, None),
    ('{"n":0,"n":19}', False, None, None),
    ('```json\n{"n":19}\n```', False, "single_fence", "correct"),
    ('```json\n{"n":0,"n":19}\n```', False, "single_fence", "malformed"),
])
def test_json_stays_strict_after_extraction(answer, valid, mode, content):
    row = saved(OBJECT, answer, grading.grade(OBJECT, answer))
    assert formats.diagnose(OBJECT, row) == formats.Diagnostic(valid, mode, content)


def test_only_one_closed_fence_can_reach_the_isolated_grader(monkeypatch):
    calls = []

    def worker(code, tests, timeout, *, stop_at_first_failure):
        calls.append((code, tests, timeout, stop_at_first_failure))
        return [execute.TestResult(True, None)]

    monkeypatch.setattr(execute, "run_tests", worker)
    block = "```python\nprint(19)\n```"
    row = saved(PROGRAM, block, "syntax")
    assert formats.diagnose(PROGRAM, row) == formats.Diagnostic(False, "single_fence", "correct")
    assert row["verdict"] == "syntax" and not row["timely"]
    for invalid in (block + "\n" + block, block[:-3], block + " extra", "Here\n" + block,
                    block.replace("python", "bash"), "```\n\n```"):
        assert formats.diagnose(PROGRAM, dict(row, answer=invalid)).extraction is None
    for verdict in ("correct", "timeout", "runtime", "wrong_answer"):
        raw = saved(PROGRAM, "print(19)", verdict)
        assert formats.diagnose(PROGRAM, raw) == formats.Diagnostic(True, "raw", verdict)
    for change in (dict(status="truncated"), dict(reasoning_status="interleaved")):
        assert formats.diagnose(PROGRAM, row | change) == formats.Diagnostic(None, None, None)
    assert calls == [("print(19)", list(PROGRAM.tests), 2, True)]


def test_reject_different_request():
    row = saved(NUMBER, "19", "correct")
    for change in (dict(phase="other"), dict(prompt_sha256="changed")):
        with pytest.raises(ValueError, match="different"):
            formats.diagnose(NUMBER, row | change)
