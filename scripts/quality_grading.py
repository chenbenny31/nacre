"""Grade a single pilot request, counting grading time in both deadlines."""

import json
import time
from dataclasses import dataclass

from nacre import execute
from scripts import benchmark_protocol as protocol


@dataclass(frozen=True)
class Task:
    """A short exact answer, a JSON value, or a set of isolated Python tests."""

    name: str
    kind: str
    messages: list[dict[str, str]]
    expected: str = ""
    tests: tuple[execute.Test, ...] = ()
    timeout_seconds: int | None = None

    def __post_init__(self):
        if not self.name.strip() or not self.messages or self.kind not in ("exact", "json", "python"):
            raise ValueError("Invalid quality task")
        if self.kind == "python":
            if (self.expected or not self.tests or type(self.timeout_seconds) is not int
                    or self.timeout_seconds <= 0):
                raise ValueError("Code tasks require isolated tests and a timeout")
        elif self.tests or self.timeout_seconds is not None or not self.expected.strip():
            raise ValueError("Text tasks require one reference answer")
        if self.kind == "json":
            _canonical(self.expected)


def _canonical(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result

    value = json.loads(text, object_pairs_hook=unique)
    # Compare serialized values to keep true distinct from 1, including inside lists.
    return json.dumps(value, sort_keys=True, allow_nan=False)


def grade(task, answer):
    if task.kind == "exact":
        return "correct" if answer.strip() == task.expected.strip() else "wrong_answer"
    if task.kind == "json":
        try:
            actual = _canonical(answer)
        except (ValueError, RecursionError):
            return "malformed"
        return "correct" if actual == _canonical(task.expected) else "wrong_answer"
    # Only the existing isolated worker may execute a candidate. A broken sandbox
    # must surface as an infrastructure error, not a wrong answer.
    results = execute.run_tests(answer, list(task.tests), task.timeout_seconds,
                                stop_at_first_failure=True)
    failure = execute.first_failure(results)
    if failure:
        return failure[1]
    if len(results) != len(task.tests):
        raise RuntimeError("Incomplete code test results")
    return "correct"


def measure(study, task, backend, plan, request, *, tokenizer, tokenizer_id):
    """Return a measurement and the separated final answer. Never retry a task."""
    if (request.phase != task.name or request.messages != task.messages
            or request.trial.workload != study.trial.workload
            or request.trial.seed != study.trial.seed or request.trial.visible_target is not None):
        raise ValueError("Quality request differs from its task or study")
    started = time.monotonic_ns()
    row, answer = protocol.measure(backend, plan, request.trial, request.messages,
                                   tokenizer=tokenizer, tokenizer_id=tokenizer_id, phase=task.name)
    grading_started = time.monotonic_ns()
    if row["reasoning_status"] != "separated":
        answer = ""
    if row["status"] != "complete":
        verdict = row["status"]
    elif not answer:
        verdict = "unverified_reasoning"
    else:
        verdict = grade(task, answer)
    graded = time.monotonic_ns()
    elapsed = (graded - started) / 1e9
    row.update(verdict=verdict, grading_seconds=(graded - grading_started) / 1e9,
               graded_seconds=elapsed, correct=verdict == "correct",
               timely=verdict == "correct" and elapsed <= study.deadline_seconds,
               by_late_deadline=verdict == "correct" and elapsed <= study.late_seconds)
    return row, answer
