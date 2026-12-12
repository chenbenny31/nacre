"""Pass rates of graded cells of scripts/ssd_eval.py at smaller token limits, from their saved
replies: each reply is cut to its first L tokens and the last closed block inside the cut is
graded by the official evaluator. A reply that ends before L keeps its graded result. Writes
curve.csv in the session.

    .venv/bin/python scripts/ssd_budget_curve.py --session runs/<date>-<what> --cell <id> \
        --limit 512 --limit 1024
"""

import argparse
import csv
import pathlib
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402


def curve(session: pathlib.Path, cells: list[str], limits: list[int]) -> list[dict]:
    from transformers import AutoTokenizer

    plan = yaml.safe_load((session / "plan.yaml").read_text())
    problems = {problem.problem_id: problem for problem in ssd_eval.read_problems(plan, False)}
    [server] = plan["servers"].values()
    tokenizer = AutoTokenizer.from_pretrained(server["repo"], revision=server["revision"])
    rows = []
    for cell in cells:
        replies = ssd_eval.read_jsonl(session / cell / "responses.jsonl")
        with open(session / cell / "samples.csv", newline="") as handle:
            graded = {
                (row["problem_id"], int(row["sample_index"])): row
                for row in csv.DictReader(handle)
            }
        for limit in limits:
            jobs, owners, results = [], [], {}
            for reply in replies:
                for index, sample in enumerate(reply["samples"]):
                    key = (reply["problem_id"], index)
                    token_ids = tokenizer(sample["response_text"], add_special_tokens=False)[
                        "input_ids"
                    ]
                    if len(token_ids) <= limit:
                        results[key] = graded[key]["passed"] == "1"
                        continue
                    cut = tokenizer.decode(token_ids[:limit])
                    blocks = ssd_eval.CODE_BLOCK.findall(cut)
                    if not blocks:
                        results[key] = False
                        continue
                    problem = problems[reply["problem_id"]]
                    jobs.append(([blocks[-1]], [*problem.public_tests, *problem.private_tests()]))
                    owners.append(key)
            execution = plan["execution"]
            outcome = ssd_eval.official_in_batches(
                jobs,
                ssd_eval.OFFICIAL_BATCH_BYTES,
                execution["timeout_seconds"],
                execution["workers"],
            )
            for key, [result] in zip(owners, outcome):
                results[key] = result.passed
            for (problem_id, index), passed in sorted(results.items()):
                rows.append(
                    {
                        "cell": cell,
                        "limit": limit,
                        "problem_id": problem_id,
                        "difficulty": graded[(problem_id, index)]["difficulty"],
                        "sample_index": index,
                        "passed": int(passed),
                    }
                )
            print(f"{cell} at {limit} tokens: {len(jobs)} cut replies graded", flush=True)
    with open(session / "curve.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of an ssd_eval session")
    parser.add_argument("--cell", action="append", required=True, help="a cell id; may repeat")
    parser.add_argument("--limit", action="append", type=int, required=True, help="tokens")
    arguments = parser.parse_args()
    curve(pathlib.Path(arguments.session).resolve(), arguments.cell, arguments.limit)


if __name__ == "__main__":
    main()
