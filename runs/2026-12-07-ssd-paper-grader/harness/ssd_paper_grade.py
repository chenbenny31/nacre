"""Grade the saved replies of finished cells again with the grader of the paper's released code
(apple/ml-ssd, evaluation/), run in our sandbox. Each cell of the plan becomes a cell of a new
session in the form scripts/ssd_summary.py reads, and graders.csv sets the official evaluator's
result beside it. A study outside the registered plan.

    .venv/bin/python scripts/ssd_paper_grade.py --plan configs/ssd_paper_grade.yaml \
        --session runs/<date>-<what>
"""

import argparse
import csv
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402

from nacre import execute, pilot  # noqa: E402

WORKER = pathlib.Path(__file__).with_name("ssd_paper_grade_worker.py")
PAPER_GRADER_FILES = ("evaluation/benchmark.py", "evaluation/livecodebench_utils.py")
REHEARSAL_PROBLEMS = 12


def paper_code(plan: dict) -> pathlib.Path:
    """The checkout of the paper's code, at the commit the plan names."""
    directory = REPO_ROOT / plan["paper_code"]["directory"]
    found = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if found != plan["paper_code"]["commit"]:
        raise SystemExit(f"{directory} is at {found or 'no commit'}, not at the plan's commit")
    return directory


def environment(plan: dict, directory: pathlib.Path) -> str:
    lines = [f"paper_code: {plan['paper_code']['repository']} {plan['paper_code']['commit']}"]
    lines += [
        f"sha256 {name}: {hashlib.sha256((directory / name).read_bytes()).hexdigest()}"
        for name in PAPER_GRADER_FILES
    ]
    return pilot.environment({}) + "\n".join(lines) + "\n"


def row_places(source: dict, wanted: set[str]) -> dict[str, list]:
    """Where each wanted problem's row lies in the benchmark files: path, offset and length."""
    places = {}
    for file_name in source["files"]:
        path = REPO_ROOT / "data" / "raw" / "lcb" / file_name
        offset = 0
        with open(path, "rb") as handle:
            for line in handle:
                problem_id = json.loads(line)["question_id"]
                if problem_id in wanted:
                    places[problem_id] = [str(path), offset, len(line)]
                offset += len(line)
    missing = wanted - set(places)
    if missing:
        raise SystemExit(f"problems not in the benchmark files: {sorted(missing)[:5]}")
    return places


def grade(job: dict, work: pathlib.Path, directory: pathlib.Path, log: pathlib.Path) -> dict:
    """Run the workers in the sandbox; the graded problems by their id."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "job.json").write_text(json.dumps(job))

    def graded_so_far() -> dict:
        return {
            row["problem_id"]: row
            for path in sorted(work.glob("graded-*.jsonl"))
            for row in ssd_eval.read_jsonl(path)
        }

    # A worker grades a problem when it is the first to make the problem's file here.
    claims = work / "claims"
    shutil.rmtree(claims, ignore_errors=True)
    claims.mkdir()
    for problem_id in graded_so_far():
        (claims / problem_id).touch()
    with open(log, "ab") as log_file:
        running = [
            subprocess.Popen(
                execute.sandbox_command(
                    work,
                    [
                        str(WORKER), str(work / "job.json"), str(work / f"graded-{index}.jsonl"),
                        str(directory),
                    ],  # fmt: skip
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=log_file,
            )
            for index in range(job["workers"])
        ]
        codes = [process.wait() for process in running]
    if any(codes):
        raise SystemExit(f"the paper's grader failed with codes {codes}; see {log}")
    (work / "job.json").unlink()
    shutil.rmtree(claims)
    return graded_so_far()


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def run(plan: dict, session: pathlib.Path, rehearsal: bool) -> None:
    directory = paper_code(plan)
    session.mkdir(parents=True, exist_ok=True)
    (session / "env.txt").write_text(environment(plan, directory))
    (session / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))

    sources, replies = {}, {}
    for cell in plan["cells"]:
        source = REPO_ROOT / cell["source"]
        rows = ssd_eval.read_jsonl(source / "responses.jsonl")
        if rehearsal:
            rows = rows[:REHEARSAL_PROBLEMS]
        sources[cell["id"]] = source
        replies[cell["id"]] = {
            row["problem_id"]: [one_sample["response_text"] for one_sample in row["samples"]]
            for row in rows
        }
    wanted = {problem_id for of_cell in replies.values() for problem_id in of_cell}
    job = {
        "cells": replies,
        "rows": row_places(plan["problems"], wanted),
        "workers": plan["execution"]["workers"],
        "memory_bytes": execute.MEMORY_BYTES,
    }
    graded = grade(job, session / "work", directory, session / "grade.log")

    cell_records, grader_rows = [], []
    for cell in plan["cells"]:
        name, source = cell["id"], sources[cell["id"]]
        with open(source / "samples.csv", newline="") as handle:
            official_rows = [row for row in csv.DictReader(handle) if row["problem_id"] in wanted]
        sample_rows = []
        for official in official_rows:
            if official["problem_id"] not in replies[name]:
                continue
            of_sample = graded[official["problem_id"]]["cells"][name][int(official["sample_index"])]
            last, first, second = of_sample["last"], of_sample["first"], of_sample["second"]
            if (last["failure"] == "no_code") != (official["has_code"] == "0"):
                raise SystemExit(f"the graders differ on whether {name} {official} holds code")
            sample_rows.append(
                {
                    **official,
                    "cell": name,
                    "passed": int(last["passed"]),
                    "passed_first_block": int(first["passed"]),
                    "failure": last["failure"],
                }
            )
            grader_rows.append(
                {
                    "cell": name,
                    "problem_id": official["problem_id"],
                    "sample_index": official["sample_index"],
                    "difficulty": official["difficulty"],
                    "style": official["style"],
                    "in_v5": official["in_v5"],
                    "in_v6": official["in_v6"],
                    "official_passed": official["passed"],
                    "official_failure": official["failure"],
                    "paper_passed": int(last["passed"]),
                    "paper_failure": last["failure"],
                    "code_blocks": official["code_blocks"],
                    "paper_passed_second_block": int(second["passed"]),
                    "paper_tests": last["tests"],
                    "paper_tests_passed": last["tests_passed"],
                    "paper_seconds": last["seconds"],
                    "hidden_tests": graded[official["problem_id"]]["hidden_tests"],
                }
            )
        (session / name).mkdir(exist_ok=True)
        write_csv(session / name / "samples.csv", sample_rows)
        record = json.loads((source / "cell.json").read_text())
        record.update(cell=name, problems=len(replies[name]), source=cell["source"])
        (session / name / "cell.json").write_text(json.dumps(record, indent=1) + "\n")
        cell_records.append(record)
    write_csv(session / "cells.csv", cell_records)
    write_csv(session / "graders.csv", grader_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="the YAML file with the cells to grade")
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument(
        "--rehearsal", action="store_true", help="a few problems of each cell; code check only"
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
