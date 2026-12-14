"""Evaluate models of the 3B supervision study on its problem sets, one server per plan.

Sets: `lcb`, the main study's 226 test problems, graded by the official evaluator as in stages 5
to 7; `lcb_early`, the 777 LiveCodeBench problems dated before 2024-11-07, graded the same way
(added for the revised gate B); `lcb8`, best of n on the 226 test problems at the plan's
`set_settings` for it, chosen by the public tests with scripts/ssd_best_of.py; `held_out`, the
120 APPS problems reserved in gate A; `train`, the APPS problems a model was trained on (the
lists named by the cell's `own`). APPS sets are graded on all tests in the main study's sandbox.
Sampling and LiveCodeBench grading are scripts/ssd_eval.py's.

    .venv/bin/python scripts/ssd_supervision_eval.py --plan <plan.yaml> --session <directory>
"""

import argparse
import concurrent.futures
import csv
import datetime
import json
import pathlib
import sys
import time

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_best_of  # noqa: E402
import ssd_eval  # noqa: E402
from nacre import pilot  # noqa: E402
from nacre.distill import filter as distill_filter  # noqa: E402
from nacre.distill import sample  # noqa: E402

REHEARSAL_APPS_PROBLEMS = 4
REHEARSAL_SAMPLES = 2


def apps_sets(plan: dict, rehearsal: bool) -> tuple[dict, dict, dict]:
    """APPS problems by id, the problem lists of gate A, and each problem's base-success group."""
    config = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())
    problems = {problem.problem_id: problem for problem in sample.eligible_problems(config)}
    lists = json.loads((REPO_ROOT / plan["audit"] / "problems.json").read_text())
    groups = {
        problem_id: group
        for group, members in lists["held_out_by_group"].items()
        for problem_id in members
    }
    if rehearsal:
        lists = {
            name: members[:REHEARSAL_APPS_PROBLEMS]
            for name, members in lists.items()
            if isinstance(members, list)
        }
    return problems, lists, groups


def problems_of(cell: dict, set_name: str, apps: dict, lists: dict) -> list:
    if set_name == "held_out":
        return [apps[problem_id] for problem_id in lists["held_out"]]
    owned = cell["own"] if isinstance(cell["own"], list) else [cell["own"]]
    wanted = sorted({problem_id for name in owned for problem_id in lists[name]})
    return [apps[problem_id] for problem_id in wanted]


def score_apps(cell_id: str, set_name: str, problems: list, directory, execution, groups) -> None:
    """Grade the last closed block of every sample on all of its problem's tests."""
    by_id = {problem.problem_id: problem for problem in problems}
    replies = ssd_eval.read_jsonl(directory / "responses.jsonl")
    jobs = []
    for reply in replies:
        problem = by_id[reply["problem_id"]]
        for sample_index, one_sample in enumerate(reply["samples"]):
            found = ssd_eval.CODE_BLOCK.findall(one_sample["response_text"])
            jobs.append((problem, sample_index, one_sample, found[-1] if found else None))

    def passed(job) -> bool:
        problem, _, _, code = job
        if code is None:
            return False
        return distill_filter.passes(code, list(problem.tests), execution["timeout_seconds"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=execution["workers"]) as pool:
        outcomes = list(pool.map(passed, jobs))
    rows = [
        {
            "cell": cell_id,
            "set": set_name,
            "problem_id": problem.problem_id,
            "group": groups.get(problem.problem_id, ""),
            "sample_index": sample_index,
            "finish_reason": one_sample["finish_reason"],
            "completion_tokens": one_sample["completion_tokens"],
            "has_code": int(code is not None),
            "passed": int(outcome),
        }
        for (problem, sample_index, one_sample, code), outcome in zip(jobs, outcomes)
    ]
    partial = directory / "samples.csv.partial"
    with open(partial, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(directory / "samples.csv")


def score_best_of(cell_id: str, problems: list, directory: pathlib.Path, execution: dict) -> None:
    """Grade every sample, then choose one a problem by the public tests."""
    ssd_eval.score_cell(cell_id, problems, directory, execution)
    ssd_best_of.select_cell(directory.parent, cell_id)


DONE_FILE = {"lcb8": "selections.csv"}


def timed(function, record: pathlib.Path, label: str, *arguments) -> None:
    """Run a grading job and append its wall-clock seconds, for the budget projection."""
    started = time.perf_counter()
    function(*arguments)
    with open(record, "a") as handle:
        handle.write(f"{label},{time.perf_counter() - started:.1f}\n")


def write_cells(session: pathlib.Path) -> None:
    records = [
        {"set": path.parent.parent.name, **json.loads(path.read_text())}
        for path in sorted(session.glob("*/*/cell.json"))
    ]
    with open(session / "cells.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(plan: dict, session: pathlib.Path, rehearsal: bool) -> None:
    lcb_sets = {
        set_name: ssd_eval.read_problems({"problems": plan[f"{set_name}_problems"]}, rehearsal)
        for set_name in ("lcb", "lcb_early")
        if f"{set_name}_problems" in plan
    }
    apps, lists, groups = apps_sets(plan, rehearsal)
    settings = plan.get("set_settings", {})
    if any("lcb8" in cell["sets"] for cell in plan["cells"]):
        # scripts/ssd_best_of.py reads the problems and the sandbox from the set's plan.yaml.
        (session / "lcb8").mkdir(parents=True, exist_ok=True)
        best_of_plan = {"problems": plan["lcb_problems"], "execution": plan["execution"]}
        (session / "lcb8" / "plan.yaml").write_text(yaml.safe_dump(best_of_plan, sort_keys=False))
    servers = list(dict.fromkeys(cell["server"] for cell in plan["cells"]))
    # Grading is CPU work, so one part is graded while the next is being sampled.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as grader:
        grading = []

        def grade(cell: dict, set_name: str, problems: list, directory: pathlib.Path) -> None:
            if (directory / DONE_FILE.get(set_name, "samples.csv")).exists():
                return
            execution = plan["execution"]
            record, label = session / "grading.csv", f"{set_name}/{cell['id']}"
            if set_name == "lcb8":
                arguments = (score_best_of, cell["id"], problems, directory, execution)
            elif set_name in lcb_sets:
                arguments = (ssd_eval.score_cell, cell["id"], problems, directory, execution)
            else:
                arguments = (
                    score_apps, cell["id"], set_name, problems, directory, execution, groups
                )
            grading.append(grader.submit(timed, arguments[0], record, label, *arguments[1:]))

        for name in servers:
            parts = []
            for cell in (cell for cell in plan["cells"] if cell["server"] == name):
                for set_name in cell["sets"]:
                    if set_name == "lcb8":
                        problems = lcb_sets["lcb"]
                    elif set_name in lcb_sets:
                        problems = lcb_sets[set_name]
                    else:
                        problems = problems_of(cell, set_name, apps, lists)
                    # A set may sample at its own setting, as best of n does.
                    of_set = {**cell, **settings.get(set_name, {})}
                    parts.append((of_set, set_name, problems, session / set_name / cell["id"]))
            waiting = [part for part in parts if not (part[3] / "responses.jsonl").exists()]
            for part in parts:
                if part not in waiting:
                    grade(*part)
            if not waiting:
                continue
            with ssd_eval.server_for(name, plan, session) as server:
                for cell, set_name, problems, directory in waiting:
                    ssd_eval.sample_cell(server.base_url, cell, plan, problems, directory)
                    write_cells(session)
                    grade(cell, set_name, problems, directory)
        for future in grading:
            future.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="the YAML file with servers and cells")
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument("--rehearsal", action="store_true", help="a few problems; code check")
    parser.add_argument("--resume", action="store_true", help="go on after a stop")
    arguments = parser.parse_args()
    with open(arguments.plan) as handle:
        plan = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session).resolve()
    has_run = (session / "env.txt").exists()
    if has_run and not arguments.resume:
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    if not arguments.rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    if arguments.rehearsal:
        plan["samples"] = REHEARSAL_SAMPLES
        for cell in plan["cells"]:
            if "samples" in cell:
                cell["samples"] = REHEARSAL_SAMPLES
    session.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    if has_run:
        with open(session / "env.txt", "a") as handle:
            handle.write(f"resumed_utc: {now}\n")
    else:
        (session / "env.txt").write_text(pilot.environment({}))
        (session / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    run(plan, session, arguments.rehearsal)


if __name__ == "__main__":
    main()
