"""Compare our runner with the official evaluator, candidate by candidate (design §6)."""

import collections
import dataclasses

from nacre import execute, official
from nacre.execute import Test, TestResult
from nacre.official import OfficialResult


@dataclasses.dataclass(frozen=True)
class Item:
    identifier: str
    code: str
    tests: tuple[Test, ...]


def compare(ours: list[TestResult], theirs: OfficialResult) -> str:
    official_failure = None if theirs.passed else (theirs.first_failure_index, theirs.failure)
    return verdict_of(execute.first_failure(ours), official_failure)


def verdict_of(our_failure, official_failure) -> str:
    """ "agree", "timing" when a timeout is involved on either side, otherwise "mismatch".

    Each argument is an evaluator's first failure, (test index, class), or None for a pass.
    """
    if our_failure is None and official_failure is None:
        return "agree"
    if our_failure is not None and official_failure is not None:
        index, failure = our_failure
        official_index, official_class = official_failure
        # The official evaluator has no syntax class, and after a dead process it names no test.
        if official_class == "runner_error":
            return "agree"
        our_class = "runtime" if failure == "syntax" else failure
        if (index, our_class) == (official_index, official_class):
            return "agree"
    classes = (our_failure and our_failure[1], official_failure and official_failure[1])
    return "timing" if "timeout" in classes else "mismatch"


def sample_identifier(sample: dict) -> str:
    return f"{sample['run_id']} {sample['problem_id']} {sample['sample_index']}"


def saved_rows(samples: list[dict]) -> list[dict]:
    """First-run rows for check() from samples.jsonl, where a job has run both evaluators."""
    rows = []
    for sample in samples:
        if sample["code"] is None:
            continue
        ours = None
        if "0" in sample["test_vector"]:
            ours = [sample["test_vector"].index("0"), sample["failure_type"]]
        rows.append(
            {
                "identifier": sample_identifier(sample),
                "verdict": verdict_of(ours, sample["official_first_failure"]),
                "ours": ours,
                "official": sample["official_first_failure"],
            }
        )
    return rows


def _evaluate(items: list[Item], timeout_seconds: int, workers: int) -> list[dict]:
    ours = execute.run_tests_many(
        [(item.code, list(item.tests)) for item in items], timeout_seconds, workers
    )
    theirs = official.official_results(
        [([item.code], list(item.tests)) for item in items], timeout_seconds, workers
    )
    rows = []
    for item, our_results, [their_result] in zip(items, ours, theirs):
        our_failure = execute.first_failure(our_results)
        rows.append(
            {
                "identifier": item.identifier,
                "verdict": compare(our_results, their_result),
                "ours": list(our_failure) if our_failure else None,
                "official": [their_result.first_failure_index, their_result.failure]
                if not their_result.passed
                else None,
            }
        )
    return rows


def check(
    items: list[Item], timeout_seconds: int, workers: int, first_run: list[dict] | None = None
) -> list[dict]:
    """Both evaluators on every item; an item that disagrees runs once more, alone.

    first_run, one row per item, stands for the first run when a job has already made it.
    """
    rows = _evaluate(items, timeout_seconds, workers) if first_run is None else first_run
    for row, item in zip(rows, items):
        row["first_verdict"] = row["verdict"]
        row["first_ours"], row["first_official"] = row["ours"], row["official"]
        if row["verdict"] == "agree":
            continue
        row.update(_evaluate([item], timeout_seconds, workers=1)[0])
        # An evaluator that contradicts its own first run saw a candidate that is not deterministic.
        changed = (row["first_ours"], row["first_official"]) != (row["ours"], row["official"])
        if row["verdict"] == "mismatch" and changed:
            row["verdict"] = "unstable"
    return rows


def blocking(rows: list[dict]) -> int:
    """Differences that neither a timeout nor an unstable candidate explains."""
    return sum(row["verdict"] == "mismatch" for row in rows)


def summary(rows: list[dict], unexplained: str = "these block the freeze") -> str:
    """The numbers the freeze gate reads: only the last kind of difference blocks it."""
    final = collections.Counter(row["verdict"] for row in rows)
    first = collections.Counter(row["first_verdict"] for row in rows)
    classes = collections.Counter(
        (
            row["ours"][1] if row["ours"] else "pass",
            row["official"][1] if row["official"] else "pass",
        )
        for row in rows
    )
    lines = [
        "| | Candidates |",
        "| --- | --- |",
        f"| Compared | {len(rows)} |",
        f"| Agree on the first run | {first['agree']} |",
        f"| Agree after running alone | {final['agree']} |",
        f"| Differ with a timeout on either side | {final['timing']} |",
        f"| Differ, and an evaluator contradicts its own first run | {final['unstable']} |",
        f"| Differ otherwise ({unexplained}) | {final['mismatch']} |",
        "",
        "| Ours | Official | Candidates |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| {ours} | {theirs} | {count} |" for (ours, theirs), count in sorted(classes.items())
    ]
    differing = [row for row in rows if row["verdict"] != "agree"]
    if differing:
        lines += [
            "",
            "| Candidate | Verdict | Ours | Official | Ours, first run | Official, first run |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {row['identifier']} | {row['verdict']} | {row['ours']} | {row['official']} "
            f"| {row['first_ours']} | {row['first_official']} |"
            for row in differing
        ]
    return "\n".join(lines) + "\n"
