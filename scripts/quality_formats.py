"""Diagnose a saved final answer after the timed, strict grade is complete."""

import re
from dataclasses import dataclass

from scripts import benchmark_protocol, quality_grading


@dataclass(frozen=True)
class Diagnostic:
    # None means the stream did not supply a usable final answer.
    format_ok: bool | None
    extraction: str | None
    content_verdict: str | None


def integer(text):
    return re.fullmatch(r"0|-?[1-9][0-9]*", text) is not None


def _number(line):
    if line.startswith("**") and line.endswith("**"):
        line = line[2:-2]
    return line if integer(line) else None


def _fenced(text, kind):
    labels = {"json": ("", "json"), "python": ("", "py", "python")}
    lines = text.splitlines()
    if (len(lines) < 3 or lines[-1] != "```" or text.count("```") != 2
            or lines[0] not in {"```" + label for label in labels[kind]}):
        return None
    body = "\n".join(lines[1:-1])
    return body if body.strip() else None


def diagnose(task, row):
    """Keep format distinct from content. Never change a score or try a second answer."""
    if (task.name != row["phase"]
            or benchmark_protocol.prompt_sha256(task.messages) != row["prompt_sha256"]):
        raise ValueError("Saved reply belongs to a different quality task")
    if row["status"] != "complete" or row["reasoning_status"] != "separated":
        return Diagnostic(None, None, None)
    text = row["answer"].strip()
    verdict = row["verdict"]
    if not text:
        return Diagnostic(None, None, None)

    if task.kind == "exact":
        if not integer(task.expected):
            raise ValueError("Expected an integer reference for this diagnostic")
        if integer(text):
            return Diagnostic(True, "raw", verdict)
        lines = text.splitlines()
        value = _number(lines[0])
        if value is None or any(_number(line.strip()) is not None for line in lines[1:]):
            return Diagnostic(False, None, None)
        return Diagnostic(False, "first_line", quality_grading.grade(task, value))

    # The suite requests a JSON object or a program accepted by the isolated
    # compiler. Either can be in the right format and still fail the task.
    if task.kind == "json":
        valid = verdict != "malformed" and text.startswith("{")
    else:
        valid = verdict != "syntax"
    if valid:
        return Diagnostic(True, "raw", verdict)
    body = _fenced(text, task.kind)
    if body is None:
        return Diagnostic(False, None, None)
    return Diagnostic(False, "single_fence", quality_grading.grade(task, body))
