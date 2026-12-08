"""Grade the saved replies of finished sessions again with the official evaluator, a few problems
to a job. With all 454 problems in one job the evaluator's process held 4 GB of tests, its test
processes began above our 4 GiB address-space limit, and programs that asked for memory failed.
Each source session becomes a session under the new one, in the form scripts/ssd_summary.py
reads; changes.csv and summary.md set the old result of every cell beside the new one.

    .venv/bin/python scripts/ssd_official_regrade.py --plan configs/ssd_official_regrade.yaml \
        --session runs/<date>-<what>
"""

import argparse
import collections
import csv
import json
import pathlib
import shutil
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402

from nacre import official, pilot  # noqa: E402

REHEARSAL_PROBLEMS = 12
FAILURE_NAMES = {
    "wrong_answer": "wrong answer",
    "runtime": "runtime error",
    "timeout": "time limit",
    "runner_error": "runner error",
}


def official_in_batches(
    jobs, batch_bytes: int, timeout_seconds: int, workers: int
) -> list[list[official.OfficialResult]]:
    """official.official_results over jobs that are made one at a time, a batch to a call.

    The evaluator's test processes are copies of the process that holds the batch's tests, so
    a batch stays far under the address-space limit.
    """
    results, batch, held = [], [], 0
    for candidates, tests in jobs:
        size = sum(len(test.input) + len(test.expected) for test in tests)
        if batch and held + size > batch_bytes:
            results += official.official_results(batch, timeout_seconds, workers)
            batch, held = [], 0
        batch.append((candidates, tests))
        held += size
    if batch:
        results += official.official_results(batch, timeout_seconds, workers)
    return results


def regrade_cell(source: pathlib.Path, problems: dict, plan: dict, rehearsal: bool) -> list[dict]:
    """The rows of the cell's samples.csv with the three graded columns made anew."""
    replies = ssd_eval.read_jsonl(source / "responses.jsonl")
    if rehearsal:
        replies = replies[:REHEARSAL_PROBLEMS]
    blocks = {
        reply["problem_id"]: [
            ssd_eval.CODE_BLOCK.findall(one_sample["response_text"])
            for one_sample in reply["samples"]
        ]
        for reply in replies
    }

    def jobs():
        for reply in replies:
            problem = problems[reply["problem_id"]]
            found = blocks[reply["problem_id"]]
            # As score_cell: the last blocks of all samples, then the first blocks.
            candidates = [one[-1] if one else "" for one in found]
            candidates += [one[0] if one else "" for one in found]
            yield candidates, [*problem.public_tests, *problem.private_tests()]

    execution = plan["execution"]
    graded = official_in_batches(
        jobs(), execution["batch_bytes"], execution["timeout_seconds"], execution["workers"]
    )
    of_problem = {reply["problem_id"]: results for reply, results in zip(replies, graded)}
    with open(source / "samples.csv", newline="") as handle:
        old_rows = [row for row in csv.DictReader(handle) if row["problem_id"] in of_problem]
    rows = []
    for old in old_rows:
        found = blocks[old["problem_id"]]
        index = int(old["sample_index"])
        results = of_problem[old["problem_id"]]
        result, first_result = results[index], results[len(found) + index]
        holds_code = bool(found[index])
        if holds_code != (old["has_code"] == "1"):
            raise SystemExit(f"{source} {old['problem_id']}: the saved reply is not the graded one")
        rows.append(
            {
                **old,
                "passed": int(holds_code and result.passed),
                "passed_first_block": int(holds_code and first_result.passed),
                "failure": "no_code" if not holds_code else (result.failure or ""),
                "old_passed": old["passed"],
                "old_passed_first_block": old["passed_first_block"],
                "old_failure": old["failure"],
            }
        )
    return rows


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def change_row(source_name: str, cell: str, rows: list[dict]) -> dict:
    gained = [row for row in rows if row["old_passed"] == "0" and row["passed"] == 1]
    lost = [row for row in rows if row["old_passed"] == "1" and row["passed"] == 0]
    said = collections.Counter(row["old_failure"] for row in gained)
    says = collections.Counter(row["failure"] for row in lost)
    return {
        "session": source_name,
        "cell": cell,
        "replies": len(rows),
        "passed_one_job": sum(row["old_passed"] == "1" for row in rows),
        "passed_in_batches": sum(row["passed"] for row in rows),
        "fail_to_pass": len(gained),
        **{f"fail_to_pass_{kind}": said.get(kind, 0) for kind in FAILURE_NAMES},
        "pass_to_fail": len(lost),
        **{f"pass_to_fail_{kind}": says.get(kind, 0) for kind in FAILURE_NAMES},
        "first_block_passed_one_job": sum(row["old_passed_first_block"] == "1" for row in rows),
        "first_block_passed_in_batches": sum(row["passed_first_block"] for row in rows),
    }


def changes_summary(changes: list[dict]) -> str:
    def percent(count: int, total: int) -> str:
        return f"{100 * count / total:.1f}%"

    def kinds(row: dict, prefix: str) -> str:
        parts = [
            f"{name} {row[f'{prefix}_{kind}']}"
            for kind, name in FAILURE_NAMES.items()
            if row[f"{prefix}_{kind}"]
        ]
        return ", ".join(parts)

    lines = [
        "# Official grading in batches: what changed",
        "",
        "Built by `scripts/ssd_official_regrade.py` from `changes.csv`. Do not edit.",
        "",
        "| Session | Cell | Replies | Pass, one job | Pass, in batches | Fail to pass "
        "| What the one job said of those | Pass to fail | What the batches say of those |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in changes:
        lines.append(
            f"| {row['session']} | {row['cell']} | {row['replies']} "
            f"| {percent(row['passed_one_job'], row['replies'])} "
            f"| {percent(row['passed_in_batches'], row['replies'])} "
            f"| {row['fail_to_pass']} | {kinds(row, 'fail_to_pass')} "
            f"| {row['pass_to_fail']} | {kinds(row, 'pass_to_fail')} |"
        )
    lines += [
        "",
        "The same replies and the same last closed block, graded by the official evaluator "
        "twice: once with all problems of a session in one job, as the sessions ran, and once "
        "a few problems to a job. Each session's own tables, built again from the new "
        "grading, are in its directory here.",
        "",
    ]
    return "\n".join(lines)


def run(plan: dict, session: pathlib.Path, rehearsal: bool) -> None:
    session.mkdir(parents=True, exist_ok=True)
    (session / "env.txt").write_text(pilot.environment({}))
    (session / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    changes = []
    if (session / "changes.csv").exists():
        with open(session / "changes.csv", newline="") as handle:
            changes = [
                {key: int(value) if value.isdigit() else value for key, value in row.items()}
                for row in csv.DictReader(handle)
            ]
    done = {(row["session"], row["cell"]) for row in changes}
    for entry in plan["sessions"]:
        source_session = REPO_ROOT / entry["source"]
        source_plan = yaml.safe_load((source_session / "plan.yaml").read_text())
        problems = {
            problem.problem_id: problem for problem in ssd_eval.read_problems(source_plan, False)
        }
        target = session / source_session.name
        target.mkdir(exist_ok=True)
        shutil.copy(source_session / "plan.yaml", target / "plan.yaml")
        shutil.copy(source_session / "env.txt", target / "env.txt")
        with open(source_session / "cells.csv", newline="") as handle:
            cell_records = list(csv.DictReader(handle))
        for record in cell_records:
            cell = record["cell"]
            if (source_session.name, cell) in done:
                continue
            rows = regrade_cell(source_session / cell, problems, plan, rehearsal)
            (target / cell).mkdir(exist_ok=True)
            # The summary reads the columns of the session's own files; the old ones stay beside.
            write_csv(target / cell / "samples.csv", rows)
            shutil.copy(source_session / cell / "cell.json", target / cell / "cell.json")
            changes.append(change_row(source_session.name, cell, rows))
            write_csv(session / "changes.csv", changes)
            print(json.dumps(changes[-1]), flush=True)
        write_csv(target / "cells.csv", cell_records)
    (session / "summary.md").write_text(changes_summary(changes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="the YAML file with the source sessions")
    parser.add_argument("--session", required=True, help="directory the results go to")
    parser.add_argument(
        "--rehearsal", action="store_true", help="a few problems of every cell; code check only"
    )
    arguments = parser.parse_args()
    with open(arguments.plan) as handle:
        plan = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session).resolve()
    if not arguments.rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    run(plan, session, arguments.rehearsal)


if __name__ == "__main__":
    main()
