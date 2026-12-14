"""Build summary.md for stage 5 of the self-distillation study: the 3B model sampled with a
request to reason first, adapters trained on those replies at several reply lengths and doses,
and their pass rates on the main study's test split, alone, as best of 8, and at smaller limits.

    .venv/bin/python scripts/ssd_reason_summary.py --study runs/<date>-<what>
"""

import argparse
import collections
import csv
import json
import pathlib
import sys

import numpy
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_summary  # noqa: E402

from nacre.data.splits import table  # noqa: E402

DIFFICULTIES = ("easy", "medium", "hard")
# A reply "reasons first" when this much text comes before its first code fence.
REASONING_CHARACTERS = 300


def sampling_parts(study: pathlib.Path) -> list[str]:
    path = study / "sample" / "coder-3b" / "sample.json"
    if not path.exists():
        return []
    record = json.loads(path.read_text())
    return [
        "## Sampling",
        "",
        table(
            [
                "Prompts", "Refused", "Cut off at max_tokens", "Without a code fence",
                "Kept", "Completion tokens, mean", "Seconds",
            ],
            [
                [
                    record["prompts"],
                    record["refused"],
                    record["cut_off_at_max_tokens"],
                    record["without_code_fence"],
                    record["kept"],
                    f"{record['completion_tokens'] / max(1, record['prompts']):.0f}",
                    f"{record['sample_seconds']:.0f}",
                ]
            ],
        ),
    ]


def training_parts(study: pathlib.Path) -> list[str]:
    rows = []
    for path in sorted(study.glob("train-*/train-*/train.json")):
        record = json.loads(path.read_text())
        rows.append(
            [
                path.parts[-3],
                record["training"].get("reply_max_tokens") or "whole reply",
                record["examples"],
                record["epochs"],
                record["reply_tokens"],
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
                "Run", "Reply tokens kept", "Sequences", "Epochs", "Reply tokens trained",
                "Loss, first tenth", "Loss, last tenth", "Seconds", "Peak memory, MiB",
                "Adapters",
            ],
            rows,
        ),
    ]


def reasons_first(text: str) -> bool:
    fence = text.find("```")
    return (len(text) if fence < 0 else fence) >= REASONING_CHARACTERS


def paired(first: dict[str, float], second: dict[str, float]) -> dict:
    """First minus second, mean over problems in points, paired bootstrap 95% interval."""
    identifiers = sorted(set(first) & set(second))
    gaps = numpy.array([100 * (first[key] - second[key]) for key in identifiers])
    generator = numpy.random.default_rng(0)
    drawn = generator.integers(0, len(gaps), size=(ssd_summary.RESAMPLES, len(gaps)))
    low, high = numpy.percentile(gaps[drawn].mean(axis=1), [2.5, 97.5])
    if low > 0:
        reading = "the first is higher"
    elif high < 0:
        reading = "the first is lower"
    elif -ssd_summary.NO_DIFFERENCE_POINTS <= low and high <= ssd_summary.NO_DIFFERENCE_POINTS:
        reading = "no difference"
    else:
        reading = "cannot tell"
    return {"problems": len(gaps), "estimate": gaps.mean(), "low": low, "high": high,
            "reading": reading}


def evaluation_parts(study: pathlib.Path, session_name: str = "eval") -> list[str]:
    session = study / session_name
    if not (session / "plan.yaml").exists():
        return []
    plan = yaml.safe_load((session / "plan.yaml").read_text())
    samples, replies = {}, {}
    for cell in plan["cells"]:
        directory = session / cell["id"]
        if (directory / "samples.csv").exists():
            samples[cell["id"]] = ssd_summary.read_csv(directory / "samples.csv")
            replies[cell["id"]] = [
                sample["response_text"]
                for reply in ssd_summary_replies(directory)
                for sample in reply["samples"]
            ]
    single = {
        cell: {
            problem_id: entry["passed"] / entry["samples"]
            for problem_id, entry in ssd_summary.by_problem(rows).items()
        }
        for cell, rows in samples.items()
    }
    rate_rows = []
    for cell, rows in samples.items():
        problems = ssd_summary.by_problem(rows)
        rate_rows.append(
            [
                cell,
                len(rows) // len(problems),
                ssd_summary.shown(ssd_summary.rate(list(problems.values()), 1)),
                *[
                    ssd_summary.shown(
                        ssd_summary.rate(ssd_summary.chosen_problems(problems, "all", level), 1)
                    )
                    for level in DIFFICULTIES
                ],
                f"{sum(int(row['completion_tokens']) for row in rows) / len(rows):.0f}",
                ssd_summary.percent(
                    sum(row["finish_reason"] == "length" for row in rows), len(rows)
                ),
                ssd_summary.percent(sum(row["has_code"] == "0" for row in rows), len(rows)),
                ssd_summary.percent(sum(map(reasons_first, replies[cell])), len(replies[cell])),
            ]
        )
    parts = [
        "## Pass rates on the test split, one sample, %",
        "",
        table(
            [
                "Cell", "Samples per problem", "pass@1", "Easy", "Medium", "Hard",
                "Completion tokens, mean", "Cut off", "Without code",
                f"Reasons first ({REASONING_CHARACTERS}+ characters before the code)",
            ],
            rate_rows,
        ),
        "pass@1 is the mean over problems of the share of a problem's samples whose last closed "
        "block passes every public and hidden test in the official evaluator.",
        "",
    ]

    chosen = {}
    for cell in samples:
        path = session / cell / "selections.csv"
        if path.exists():
            chosen[cell] = {
                row["problem_id"]: (int(row["selected_passed"]), int(row["any_passed"]))
                for row in ssd_summary.read_csv(path)
            }
    if chosen:
        parts += [
            "## Best of 8, chosen by the public tests, %",
            "",
            table(
                ["Cell", "Problems", "Chosen answer passes", "One of the 8 passes"],
                [
                    [
                        cell,
                        len(found),
                        f"{100 * sum(value[0] for value in found.values()) / len(found):.1f}",
                        f"{100 * sum(value[1] for value in found.values()) / len(found):.1f}",
                    ]
                    for cell, found in chosen.items()
                ],
            ),
            "",
        ]

    difference_rows, looked_at = [], 0
    for comparison in plan.get("comparisons", []):
        first, second = comparison["first"], comparison["second"]
        if comparison.get("measure") == "best of 8":
            if first not in chosen or second not in chosen:
                continue
            found = paired(
                {key: value[0] for key, value in chosen[first].items()},
                {key: value[0] for key, value in chosen[second].items()},
            )
        else:
            if first not in single or second not in single:
                continue
            found = paired(single[first], single[second])
        looked_at += 1
        difference_rows.append(
            [
                comparison["name"],
                comparison.get("measure", "pass@1"),
                f"{first} minus {second}",
                found["problems"],
                f"{found['estimate']:+.1f}",
                f"{found['low']:+.1f} to {found['high']:+.1f}",
                found["reading"],
            ]
        )
    parts += [
        "## Differences, points",
        "",
        table(
            ["Comparison", "Measure", "Cells", "Problems", "Estimate", "95% interval", "Reading"],
            difference_rows,
        ),
        f"Problems are resampled {ssd_summary.RESAMPLES:,} times, paired across the two cells. "
        f"\"No difference\" needs the whole interval inside "
        f"±{ssd_summary.NO_DIFFERENCE_POINTS:.0f} points. {looked_at} intervals are looked at.",
        "",
    ]

    if (session / "curve.csv").exists():
        by_cell = collections.defaultdict(lambda: collections.defaultdict(list))
        for row in ssd_summary.read_csv(session / "curve.csv"):
            by_cell[row["cell"]][int(row["limit"])].append(row)
        limits = sorted({limit for cell in by_cell.values() for limit in cell})
        curve_rows = []
        for cell, at_limit in by_cell.items():
            values = []
            for limit in limits:
                problems = collections.defaultdict(list)
                for row in at_limit.get(limit, []):
                    problems[row["problem_id"]].append(int(row["passed"]))
                values.append(
                    f"{100 * numpy.mean([numpy.mean(found) for found in problems.values()]):.1f}"
                    if problems
                    else ""
                )
            curve_rows.append([cell, *values])
        parts += [
            "## pass@1 at smaller token limits, %",
            "",
            table(["Cell", *[f"{limit:,} tokens" for limit in limits]], curve_rows),
            "Each saved reply is cut to its first tokens and the last closed block inside the cut "
            "is graded; a reply that ends before the limit keeps its result. Not regenerated.",
            "",
        ]
    return parts


def ssd_summary_replies(directory: pathlib.Path) -> list[dict]:
    with open(directory / "responses.jsonl") as handle:
        return [json.loads(line) for line in handle]


def summary(study: pathlib.Path) -> str:
    parts = [
        "# The 3B model, reasoning first, self-distilled: summary",
        "",
        "Built by `scripts/ssd_reason_summary.py` from the files of this study. Do not edit.",
        "",
        *sampling_parts(study),
        "",
        *training_parts(study),
        "",
        *evaluation_parts(study),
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
