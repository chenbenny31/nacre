"""Best of n for a graded cell of scripts/ssd_eval.py, as the main study chooses: each sample's
last closed block runs the problem's public tests, nacre.select picks one, and the hidden result
of that one is read from the cell's samples.csv. Writes selections.csv in the cell.

    .venv/bin/python scripts/ssd_best_of.py --session runs/<date>-<what> --cell <id>
"""

import argparse
import csv
import dataclasses
import pathlib
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402

from nacre import select  # noqa: E402


@dataclasses.dataclass(frozen=True)
class PublicResult:
    passed: bool


def select_cell(session: pathlib.Path, cell: str) -> list[dict]:
    plan = yaml.safe_load((session / "plan.yaml").read_text())
    problems = {problem.problem_id: problem for problem in ssd_eval.read_problems(plan, False)}
    replies = ssd_eval.read_jsonl(session / cell / "responses.jsonl")
    with open(session / cell / "samples.csv", newline="") as handle:
        hidden = {
            (row["problem_id"], int(row["sample_index"])): row for row in csv.DictReader(handle)
        }
    # One job per public test, so a candidate's passes can be counted as nacre.select wants.
    jobs, owners = [], []
    for reply in replies:
        problem = problems[reply["problem_id"]]
        found = [
            ssd_eval.CODE_BLOCK.findall(sample["response_text"]) for sample in reply["samples"]
        ]
        candidates = [blocks[-1] if blocks else "" for blocks in found]
        for test_index, test in enumerate(problem.public_tests):
            jobs.append((candidates, [test]))
            owners.append((reply["problem_id"], test_index))
    execution = plan["execution"]
    results = ssd_eval.official_in_batches(
        jobs, ssd_eval.OFFICIAL_BATCH_BYTES, execution["timeout_seconds"], execution["workers"]
    )
    by_problem = {}
    for (problem_id, _), outcome in zip(owners, results):
        by_problem.setdefault(problem_id, []).append([result.passed for result in outcome])
    rows = []
    for reply in replies:
        problem_id = reply["problem_id"]
        samples = len(reply["samples"])
        per_test = by_problem.get(problem_id, [])
        public_results = []
        for index in range(samples):
            if hidden[(problem_id, index)]["has_code"] != "1":
                public_results.append(None)
            else:
                public_results.append([PublicResult(passed[index]) for passed in per_test])
        choice = select.select(public_results)
        chosen = hidden[(problem_id, choice.selected_index)]
        rows.append(
            {
                "cell": cell,
                "problem_id": problem_id,
                "difficulty": chosen["difficulty"],
                "samples": samples,
                "public_tests": len(per_test),
                "selected_index": choice.selected_index,
                "branch": choice.branch,
                "selected_passed": chosen["passed"],
                "any_passed": int(
                    any(hidden[(problem_id, index)]["passed"] == "1" for index in range(samples))
                ),
            }
        )
    with open(session / cell / "selections.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of an ssd_eval session")
    parser.add_argument("--cell", action="append", required=True, help="a cell id; may repeat")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session).resolve()
    for cell in arguments.cell:
        rows = select_cell(session, cell)
        chosen = sum(row["selected_passed"] == "1" for row in rows)
        print(f"{cell}: chosen answer passes on {chosen} of {len(rows)} problems", flush=True)


if __name__ == "__main__":
    main()
