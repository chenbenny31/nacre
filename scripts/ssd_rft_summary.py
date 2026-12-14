"""Build summary.md for stage 4 of the self-distillation study (test-filtered self-distillation
on LiveCodeBench problems dated before the test split, two rounds): what each round harvested,
what training did, and the pass rates and paired differences on the main study's test split.

    .venv/bin/python scripts/ssd_rft_summary.py --study runs/<date>-<what>
"""

import argparse
import json
import pathlib
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_summary  # noqa: E402

from nacre.data.splits import table  # noqa: E402

ROUNDS = ("round1", "round2")
DIFFICULTIES = ("easy", "medium", "hard")


def harvest_parts(study: pathlib.Path) -> list[str]:
    rows, kept_rows = [], []
    for round_name in ROUNDS:
        path = study / f"{round_name}-train" / "coder-3b" / "build.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        for source in record["sources"]:
            by_difficulty = source["by_difficulty"]
            rows.append(
                [
                    round_name,
                    source["source"].split("/", 2)[-1],
                    source["problems"],
                    source["samples"],
                    ssd_summary.percent(source["samples_passing"], source["samples"]),
                    ssd_summary.percent(source["problems_with_a_pass"], source["problems"]),
                    *[
                        f"{counts['with_a_pass']} of {counts['problems']}"
                        for counts in (by_difficulty[level] for level in DIFFICULTIES)
                    ],
                ]
            )
        outcomes = record["outcomes_of_passing_samples"]
        kept_rows.append(
            [
                round_name,
                record["training_samples"],
                record["training_problems"],
                *[record["training_by_difficulty"].get(level, 0) for level in DIFFICULTIES],
                outcomes.get("duplicate", 0),
                outcomes.get("over_cap", 0),
                outcomes.get("overlaps_evaluation", 0),
            ]
        )
    if not rows:
        return []
    return [
        "## What the sampling harvested",
        "",
        table(
            [
                "Round", "Cell", "Problems", "Samples", "Samples that pass",
                "Problems with a pass", "Easy with a pass", "Medium with a pass",
                "Hard with a pass",
            ],
            rows,
        ),
        "A sample passes when the last closed code block of its reply passes every public and "
        "hidden test in the official evaluator.",
        "",
        table(
            [
                "Round", "Training samples", "Problems", "Easy", "Medium", "Hard",
                "Dropped as duplicates", "Dropped over the cap", "Dropped as like a test problem",
            ],
            kept_rows,
        ),
    ]


def training_parts(study: pathlib.Path) -> list[str]:
    rows = []
    for round_name in ROUNDS:
        path = study / f"{round_name}-train" / "train-coder-3b" / "train.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        rows.append(
            [
                round_name,
                record["examples"],
                record["examples_over_max_length"],
                record["optimizer_steps"],
                f"{record['loss_first_tenth']:.3f}",
                f"{record['loss_last_tenth']:.3f}",
                f"{record['train_seconds']:.0f}",
                record["peak_memory_mebibytes"],
                ", ".join(checkpoint["adapter"] for checkpoint in record["checkpoints"]),
            ]
        )
    if not rows:
        return []
    return [
        "## Training",
        "",
        table(
            [
                "Round", "Sequences", "Over the length limit", "Optimizer steps",
                "Loss, first tenth", "Loss, last tenth", "Seconds", "Peak memory, MiB",
                "Adapters",
            ],
            rows,
        ),
    ]


def evaluation_parts(study: pathlib.Path) -> list[str]:
    session = study / "eval-test"
    if not (session / "plan.yaml").exists():
        return []
    plan = yaml.safe_load((session / "plan.yaml").read_text())
    samples = {
        cell["id"]: ssd_summary.read_csv(session / cell["id"] / "samples.csv")
        for cell in plan["cells"]
        if (session / cell["id"] / "samples.csv").exists()
    }
    problems = {cell: ssd_summary.by_problem(rows) for cell, rows in samples.items()}
    rate_rows = []
    for cell, rows in samples.items():
        rate_rows.append(
            [
                cell,
                len(problems[cell]),
                len(rows) // len(problems[cell]),
                ssd_summary.shown(ssd_summary.rate(list(problems[cell].values()), 1)),
                *[
                    ssd_summary.shown(
                        ssd_summary.rate(
                            ssd_summary.chosen_problems(problems[cell], "all", level), 1
                        )
                    )
                    for level in DIFFICULTIES
                ],
                ssd_summary.percent(sum(row["has_code"] == "0" for row in rows), len(rows)),
                f"{sum(int(row['completion_tokens']) for row in rows) / len(rows):.0f}",
            ]
        )
    difference_rows, looked_at = [], 0
    for comparison in plan.get("comparisons", []):
        first, second = comparison["first"], comparison["second"]
        if first not in problems or second not in problems:
            continue
        found = ssd_summary.difference(problems[first], problems[second], "all")
        looked_at += 1
        difference_rows.append(
            [
                comparison["name"],
                f"{first} minus {second}",
                found["problems"],
                f"{found['estimate']:+.1f}",
                f"{found['low']:+.1f} to {found['high']:+.1f}",
                found["reading"],
            ]
        )
    return [
        "## Pass rates on the test split, %",
        "",
        table(
            [
                "Cell", "Problems", "Samples per problem", "pass@1", "Easy", "Medium", "Hard",
                "Replies without code", "Completion tokens, mean",
            ],
            rate_rows,
        ),
        "pass@1 is the mean over problems of the share of a problem's samples that pass every "
        "public and hidden test in the official evaluator, grading the last closed block.",
        "",
        "## Differences, pass@1 points",
        "",
        table(
            ["Comparison", "Cells", "Problems", "Estimate", "95% interval", "Reading"],
            difference_rows,
        ),
        f"Problems are resampled {ssd_summary.RESAMPLES:,} times, paired across the two cells. "
        f"\"No difference\" needs the whole interval inside "
        f"±{ssd_summary.NO_DIFFERENCE_POINTS:.0f} points. {looked_at} intervals are looked at.",
    ]


def summary(study: pathlib.Path) -> str:
    parts = [
        "# Test-filtered self-distillation on earlier LiveCodeBench problems: summary",
        "",
        "Built by `scripts/ssd_rft_summary.py` from the files of this study. Do not edit.",
        "",
        *harvest_parts(study),
        "",
        *training_parts(study),
        "",
        *evaluation_parts(study),
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, help="directory of the study")
    arguments = parser.parse_args()
    study = pathlib.Path(arguments.study).resolve()
    (study / "summary.md").write_text(summary(study))


if __name__ == "__main__":
    main()
