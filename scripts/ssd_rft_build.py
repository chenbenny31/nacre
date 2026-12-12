"""Build the training set of one round of test-filtered self-distillation: the replies of earlier
sampling cells (scripts/ssd_eval.py) that pass all tests of their problem, without duplicates
and at most a few to a problem, as chat messages that scripts/ssd_distill.py trains on.

    .venv/bin/python scripts/ssd_rft_build.py --source runs/<study>/round1-sample/base \
        --output runs/<study>/round1-train/coder-3b
"""

import argparse
import collections
import csv
import hashlib
import json
import pathlib
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402

from nacre.data import lcb  # noqa: E402
from nacre.distill import filter as main_filter  # noqa: E402

# The main study kept 2 replies a problem; this study keeps more of the problems the model
# solves only sometimes, where a pass is rare and so worth more.
MAX_PER_PROBLEM = 4
EVALUATION_LISTS = ("data/splits/lcb_dev.json", "data/splits/lcb_test.json")


def evaluation_statements(files: list[str]) -> dict[str, str]:
    listed = set()
    for path in EVALUATION_LISTS:
        listing = json.loads((REPO_ROOT / path).read_text())
        listed |= {entry["problem_id"] for entry in listing["problems"]}
    return {
        problem.problem_id: problem.content
        for problem in lcb.read_problems(REPO_ROOT / "data" / "raw" / "lcb", files)
        if problem.problem_id in listed
    }


def code_hash(text: str) -> str:
    blocks = ssd_eval.CODE_BLOCK.findall(text)
    return hashlib.sha256((blocks[-1] if blocks else text).strip().encode()).hexdigest()


def build(sources: list[pathlib.Path], output: pathlib.Path) -> dict:
    if (output / "train.jsonl").exists():
        raise SystemExit(f"{output} holds a training set already")
    output.mkdir(parents=True, exist_ok=True)
    plan = yaml.safe_load((sources[0].parent / "plan.yaml").read_text())
    problems = {problem.problem_id: problem for problem in ssd_eval.read_problems(plan, False)}
    overlaps = main_filter.statement_overlaps(
        {problem_id: problem.content for problem_id, problem in problems.items()},
        evaluation_statements(plan["problems"]["files"]),
    )
    excluded = {overlap["training"] for overlap in overlaps}

    candidates, per_source = [], []
    for source in sources:
        replies = {
            reply["problem_id"]: reply for reply in ssd_eval.read_jsonl(source / "responses.jsonl")
        }
        with open(source / "samples.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        passing = [row for row in rows if row["passed"] == "1"]
        of_problem = collections.defaultdict(list)
        for row in rows:
            of_problem[row["problem_id"]].append(int(row["passed"]))
        per_source.append(
            {
                "source": str(source.relative_to(REPO_ROOT)),
                "problems": len(of_problem),
                "samples": len(rows),
                "samples_passing": len(passing),
                "problems_with_a_pass": sum(any(values) for values in of_problem.values()),
                "by_difficulty": {
                    difficulty: {
                        "problems": sum(
                            problems[problem_id].difficulty == difficulty
                            for problem_id in of_problem
                        ),
                        "with_a_pass": sum(
                            problems[problem_id].difficulty == difficulty and any(values)
                            for problem_id, values in of_problem.items()
                        ),
                        "samples_passing": sum(
                            problems[row["problem_id"]].difficulty == difficulty
                            for row in passing
                        ),
                    }
                    for difficulty in ("easy", "medium", "hard")
                },
            }
        )
        for row in passing:
            text = replies[row["problem_id"]]["samples"][int(row["sample_index"])]["response_text"]
            candidates.append((source, row, text))

    # The sources in the order given, then sample order: the newest model's replies go first.
    seen, taken, kept = collections.defaultdict(set), collections.Counter(), []
    outcomes = collections.Counter()
    for source, row, text in candidates:
        problem_id = row["problem_id"]
        digest = code_hash(text)
        if problem_id in excluded:
            outcomes["overlaps_evaluation"] += 1
        elif digest in seen[problem_id]:
            outcomes["duplicate"] += 1
        elif taken[problem_id] >= MAX_PER_PROBLEM:
            outcomes["over_cap"] += 1
        else:
            taken[problem_id] += 1
            outcomes["kept"] += 1
            problem = problems[problem_id]
            kept.append(
                {
                    "problem_id": problem_id,
                    "source": str(source.relative_to(REPO_ROOT)),
                    "sample_index": int(row["sample_index"]),
                    "difficulty": problem.difficulty,
                    "messages": [
                        *ssd_eval.messages(problem, "main"),
                        {"role": "assistant", "content": text},
                    ],
                }
            )
        seen[problem_id].add(digest)
    ssd_eval.write_jsonl(output / "train.jsonl", kept)
    record = {
        "sources": per_source,
        "max_per_problem": MAX_PER_PROBLEM,
        "outcomes_of_passing_samples": dict(outcomes),
        "training_samples": len(kept),
        "training_problems": len(taken),
        "training_by_difficulty": dict(collections.Counter(row["difficulty"] for row in kept)),
        "statement_overlaps": overlaps,
    }
    (output / "build.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", action="append", required=True, help="a graded cell directory; may repeat"
    )
    parser.add_argument("--output", required=True, help="directory that train.jsonl goes to")
    arguments = parser.parse_args()
    record = build(
        [pathlib.Path(source).resolve() for source in arguments.source],
        pathlib.Path(arguments.output).resolve(),
    )
    print(json.dumps({key: value for key, value in record.items() if key != "sources"}))


if __name__ == "__main__":
    main()
