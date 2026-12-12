"""Build summary.md for a session of scripts/ssd_eval.py: pass rates of each cell on the paper's
two LiveCodeBench splits and the paired differences the plan names, beside the paper's values.

    .venv/bin/python scripts/ssd_summary.py --session runs/<date>-<what>
"""

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre.data.splits import table  # noqa: E402

SPLITS = {"v6": "in_v6", "v5": "in_v5"}
DIFFICULTIES = ("easy", "medium", "hard")
RESAMPLES = 10_000
# The `failure` column of samples.csv: empty for a pass, else the first failing test's kind.
OUTCOMES = ("", "no_code", "wrong_answer", "runtime", "timeout", "runner_error")
FAILURE_NAMES = {
    "": "passed",
    "no_code": "no code",
    "wrong_answer": "wrong answer",
    "runtime": "runtime error",
    "timeout": "time limit",
    "runner_error": "runner error",
}
# The main study's rule: "no difference" needs the whole interval inside this many points.
NO_DIFFERENCE_POINTS = 3.0


def read_csv(path: pathlib.Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def pass_at(passed: int, samples: int, chosen: int) -> float:
    """Chance that at least one of `chosen` samples drawn without replacement passes."""
    if samples - passed < chosen:
        return 1.0
    return 1.0 - math.comb(samples - passed, chosen) / math.comb(samples, chosen)


def by_problem(rows: list[dict], column: str = "passed") -> dict[str, dict]:
    """Per problem: its split flags, its difficulty and how many of its samples passed."""
    problems = {}
    for row in rows:
        entry = problems.setdefault(
            row["problem_id"],
            {
                "in_v5": row["in_v5"] == "1",
                "in_v6": row["in_v6"] == "1",
                "difficulty": row["difficulty"],
                "samples": 0,
                "passed": 0,
            },
        )
        entry["samples"] += 1
        entry["passed"] += int(row[column])
    return problems


def chosen_problems(problems: dict[str, dict], split: str, difficulty: str | None) -> list[dict]:
    return [
        entry
        for entry in problems.values()
        if (split == "all" or entry[SPLITS[split]])
        and (difficulty is None or entry["difficulty"] == difficulty)
    ]


def rate(problems: list[dict], chosen: int) -> float | None:
    values = [
        pass_at(entry["passed"], entry["samples"], chosen)
        for entry in problems
        if entry["samples"] >= chosen
    ]
    return 100 * sum(values) / len(values) if values else None


def shown(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}"


def difference(first: dict[str, dict], second: dict[str, dict], split: str) -> dict | None:
    """First minus second in pass@1 points over the split's problems, with a paired interval."""
    identifiers = sorted(
        problem_id
        for problem_id, entry in first.items()
        if problem_id in second and (split == "all" or entry[SPLITS[split]])
    )
    gaps = numpy.array(
        [
            100 * first[problem_id]["passed"] / first[problem_id]["samples"]
            - 100 * second[problem_id]["passed"] / second[problem_id]["samples"]
            for problem_id in identifiers
        ]
    )
    if len(gaps) == 0:
        return None
    generator = numpy.random.default_rng(0)
    drawn = generator.integers(0, len(gaps), size=(RESAMPLES, len(gaps)))
    low, high = numpy.percentile(gaps[drawn].mean(axis=1), [2.5, 97.5])
    if low > 0:
        reading = "the first is higher"
    elif high < 0:
        reading = "the first is lower"
    elif -NO_DIFFERENCE_POINTS <= low and high <= NO_DIFFERENCE_POINTS:
        reading = "no difference"
    else:
        reading = "cannot tell"
    return {
        "problems": len(gaps),
        "estimate": gaps.mean(),
        "low": low,
        "high": high,
        "reading": reading,
    }


def percent(count: int, total: int) -> str:
    return f"{100 * count / total:.1f}%" if total else ""


def code_rows(samples: dict[str, list[dict]]) -> list[list]:
    """Per cell: how many replies hold a closed block, by difficulty, and how those fare."""
    rows = []
    for cell, records in samples.items():
        with_code = [record for record in records if record["has_code"] == "1"]
        row = [cell, len(records), percent(len(with_code), len(records))]
        for level in DIFFICULTIES:
            of_level = [record for record in records if record["difficulty"] == level]
            with_code_here = sum(record["has_code"] == "1" for record in of_level)
            row.append(percent(with_code_here, len(of_level)))
        row.append(percent(sum(record["passed"] == "1" for record in with_code), len(with_code)))
        rows.append(row)
    return rows


def failure_rows(samples: dict[str, list[dict]]) -> list[list]:
    """Per cell, the share of replies with each outcome the official evaluator names."""
    return [
        [cell, len(rows)]
        + [percent(sum(row["failure"] == kind for row in rows), len(rows)) for kind in OUTCOMES]
        for cell, rows in samples.items()
    ]


def paired_code_rows(plan: dict, samples: dict[str, list[dict]]) -> list[list]:
    """Per comparison: the same sample of the same problem in both cells, by which holds code."""
    rows = []
    for comparison in plan.get("comparisons", []):
        first, second = comparison["first"], comparison["second"]
        if first not in samples or second not in samples:
            continue
        of_second = {
            (record["problem_id"], record["sample_index"]): record for record in samples[second]
        }
        pairs = [
            (record, of_second[(record["problem_id"], record["sample_index"])])
            for record in samples[first]
            if (record["problem_id"], record["sample_index"]) in of_second
        ]
        both = [pair for pair in pairs if pair[0]["has_code"] == pair[1]["has_code"] == "1"]
        only_second = [
            pair for pair in pairs if pair[0]["has_code"] == "0" and pair[1]["has_code"] == "1"
        ]
        only_first = [
            pair for pair in pairs if pair[0]["has_code"] == "1" and pair[1]["has_code"] == "0"
        ]
        rows.append(
            [
                comparison["name"],
                f"{first}, {second}",
                len(pairs),
                len(both),
                percent(sum(pair[0]["passed"] == "1" for pair in both), len(both)),
                percent(sum(pair[1]["passed"] == "1" for pair in both), len(both)),
                len(only_second),
                percent(sum(pair[1]["passed"] == "1" for pair in only_second), len(only_second)),
                len(only_first),
                percent(sum(pair[0]["passed"] == "1" for pair in only_first), len(only_first)),
            ]
        )
    return rows


def recipe_parts(session: pathlib.Path) -> list[str]:
    """The sampling and training of scripts/ssd_distill.py, when the session holds them."""
    sampled = [json.loads(path.read_text()) for path in sorted(session.glob("*/sample.json"))]
    trained = [json.loads(path.read_text()) for path in sorted(session.glob("*/train.json"))]
    if not sampled:
        return []
    sample_rows = [
        [
            record["model"],
            record["generation"]["temperature"],
            record["generation"]["top_k"],
            record["generation"]["top_p"],
            record["generation"]["max_tokens"],
            record["prompts"],
            record["refused"] + record["empty"],
            f"{record['cut_off_at_max_tokens']} ({percent_of(record, 'cut_off_at_max_tokens')})",
            f"{record['without_code_fence']} ({percent_of(record, 'without_code_fence')})",
            record.get("dropped_as_cut_off", 0),
            record["dropped_as_shortest"],
            record["kept"],
            round(record["kept_completion_tokens"] / record["kept"]),
            record["sample_seconds"],
        ]
        for record in sampled
    ]
    train_rows = [
        [
            record["model"],
            record["examples"],
            record["examples_over_max_length"],
            record["training"]["max_length"],
            record["epochs"],
            record["optimizer_steps"],
            f"{record['loss_first_tenth']:.3f}",
            f"{record['loss_last_tenth']:.3f}",
            record["peak_memory_mebibytes"],
            record["train_seconds"],
            ", ".join(
                f"{checkpoint['adapter']} ({checkpoint['sequences']:,})"
                for checkpoint in record["checkpoints"]
            ),
        ]
        for record in trained
    ]
    return [
        "## Sampling and training\n\n"
        + table(
            [
                "Model", "Temperature", "top-k", "top-p", "max_tokens", "Prompts",
                "Refused or empty", "Cut off at max_tokens", "Without a code fence",
                "Dropped as cut off", "Dropped as shortest", "Kept",
                "Completion tokens of a kept reply, mean",
                "Sampling, s",
            ],  # fmt: skip
            sample_rows,
        )
        + "\n"
        + table(
            [
                "Model", "Training examples", "Left out, over max_length", "max_length", "Epochs",
                "Optimizer steps", "Loss, first tenth", "Loss, last tenth", "Peak memory, MiB",
                "Training, s", "Adapters saved (sequences seen)",
            ],  # fmt: skip
            train_rows,
        )
        + "\nBuilt from the `sample.json` and `train.json` that `scripts/ssd_distill.py` wrote. "
        "One reply per prompt, none checked; the shares are of all prompts. Examples over "
        "max_length are counted among the kept replies and left out of training.\n"
    ]


def percent_of(record: dict, key: str) -> str:
    return f"{100 * record[key] / record['prompts']:.2f}%"


def kinds(records: list[dict], column: str) -> str:
    """The failure kinds of `records` in one cell of a table, most frequent first."""
    counts = {}
    for record in records:
        counts[record[column]] = counts.get(record[column], 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{FAILURE_NAMES[kind]} {count}" for kind, count in ordered)


def grader_parts(session: pathlib.Path) -> list[str]:
    """The same replies in the official evaluator and in the paper's grader, when both ran."""
    if not (session / "graders.csv").exists():
        return []
    by_cell = {}
    for record in read_csv(session / "graders.csv"):
        by_cell.setdefault(record["cell"], []).append(record)
    rows, style_rows = [], []
    for cell, records in by_cell.items():
        official = {index for index, row in enumerate(records) if row["official_passed"] == "1"}
        paper = {index for index, row in enumerate(records) if row["paper_passed"] == "1"}
        only_paper = [records[index] for index in sorted(paper - official)]
        only_official = [records[index] for index in sorted(official - paper)]
        rows.append(
            [
                cell,
                len(records),
                percent(len(official), len(records)),
                percent(len(paper), len(records)),
                len(official & paper),
                len(only_paper),
                kinds(only_paper, "official_failure"),
                len(only_official),
                kinds(only_official, "paper_failure"),
            ]
        )
        for style in ("stdin", "functional"):
            of_style = [row for row in records if row["style"] == style]
            style_rows.append(
                [
                    cell,
                    style,
                    len(of_style),
                    percent(sum(row["official_passed"] == "1" for row in of_style), len(of_style)),
                    percent(sum(row["paper_passed"] == "1" for row in of_style), len(of_style)),
                ]
            )
    block_rows = [
        [
            cell,
            len(records),
            sum(int(record["code_blocks"]) > 2 for record in records),
            percent(sum(record["paper_passed"] == "1" for record in records), len(records)),
            percent(
                sum(record["paper_passed_second_block"] == "1" for record in records),
                len(records),
            ),
        ]
        for cell, records in by_cell.items()
    ]
    plain = {
        record["problem_id"]
        for records in by_cell.values()
        for record in records
        if record["hidden_tests"] == "plain"
    }
    return [
        "## The two graders on the same replies\n\n"
        + table(
            [
                "Cell", "Replies", "Pass, official evaluator", "Pass, paper's grader",
                "Pass in both", "Pass only in the paper's grader",
                "What the official evaluator said of those", "Pass only in the official evaluator",
                "What the paper's grader said of those",
            ],  # fmt: skip
            rows,
        )
        + "\n"
        + table(
            [
                "Cell", "Problem style", "Replies", "Pass, official evaluator",
                "Pass, paper's grader",
            ],  # fmt: skip
            style_rows,
        )
        + "\nThe official evaluator runs the public and the hidden tests with a time limit for "
        "each test. The paper's grader (apple/ml-ssd, `evaluation/livecodebench_utils.py`) runs "
        "the hidden tests only, with one time limit for all of them together, its own list of "
        "imports and its own reading of a function problem's inputs. Both grade the last closed "
        f"block of the same reply. {len(plain)} problems hold their hidden tests as plain JSON, "
        "which the paper's decoder does not read; they are read as JSON here.\n\n"
        + table(
            [
                "Cell", "Replies", "Replies with more than two blocks", "Pass, last block",
                "Pass, second block",
            ],  # fmt: skip
            block_rows,
        )
        + "\nBoth columns are the paper's grader. The second block, or the only one, is what a "
        "reply closed at two blocks would have had graded, as in the earlier sessions; the "
        "paper's code grades the last block of the whole reply.\n"
    ]


def summary(session: pathlib.Path) -> str:
    plan = yaml.safe_load((session / "plan.yaml").read_text())
    cells = {row["cell"]: row for row in read_csv(session / "cells.csv")}
    samples = {
        cell: read_csv(session / cell / "samples.csv")
        for cell in cells
        if (session / cell / "samples.csv").exists()
    }
    problems = {cell: by_problem(rows) for cell, rows in samples.items()}
    by_first_block = {
        cell: by_problem(rows, "passed_first_block") for cell, rows in samples.items()
    }
    paper = plan.get("paper_values", {})
    if plan.get("grader") == "paper":
        pass_rule = (
            "that pass every hidden test in the grader of the paper's code (apple/ml-ssd, "
            "`evaluation/`), which has one time limit for all tests of a reply together"
        )
        outcome_note = (
            "The paper's grader stops at the first failing test. For a function problem it does "
            "not tell a raised error from a wrong value, so both are wrong answers here"
        )
    else:
        pass_rule = "that pass every test, public and hidden, in the official evaluator"
        outcome_note = "The official evaluator stops at the first failing test and names its kind"

    cell_rows = []
    for cell, rows in samples.items():
        record = cells[cell]
        cut_off = sum(row["finish_reason"] == "length" for row in rows)
        closed = sum(row["finish_reason"] == "code_blocks" for row in rows)
        no_code = sum(row["has_code"] == "0" for row in rows)
        tokens = sum(int(row["completion_tokens"]) for row in rows)
        cell_rows.append(
            [
                cell,
                record["server"],
                record["model"],
                record["prompt"],
                record["temperature"],
                record["top_k"] or "none",
                record["top_p"] or "none",
                len(problems[cell]),
                record["samples_per_problem"],
                f"{100 * cut_off / len(rows):.1f}%",
                f"{100 * closed / len(rows):.1f}%",
                f"{100 * no_code / len(rows):.1f}%",
                f"{sum(int(row['code_blocks']) for row in rows) / len(rows):.1f}",
                round(tokens / len(rows)),
                record["generation_seconds"],
            ]
        )

    rate_rows = []
    for cell in samples:
        row = [cell]
        for split in SPLITS:
            chosen = chosen_problems(problems[cell], split, None)
            for count in (1, 5):
                row += [
                    shown(rate(chosen, count)),
                    shown(paper.get(cell, {}).get(f"{split}_pass{count}")),
                ]
        row.append(shown(rate(chosen_problems(problems[cell], "all", None), 1)))
        for split in (*SPLITS, "all"):
            row.append(shown(rate(chosen_problems(by_first_block[cell], split, None), 1)))
        rate_rows.append(row)

    difficulty_rows = [
        [cell, split]
        + [shown(rate(chosen_problems(problems[cell], split, level), 1)) for level in DIFFICULTIES]
        + [len(chosen_problems(problems[cell], split, level)) for level in DIFFICULTIES]
        for cell in samples
        for split in SPLITS
    ]

    difference_rows = []
    for comparison in plan.get("comparisons", []):
        first, second = comparison["first"], comparison["second"]
        if first not in problems or second not in problems:
            continue
        for split in (*SPLITS, "all"):
            result = difference(problems[first], problems[second], split)
            if result is None:
                continue
            of_first = difference(by_first_block[first], by_first_block[second], split)
            difference_rows.append(
                [
                    comparison["name"],
                    f"{first} minus {second}",
                    split,
                    result["problems"],
                    f"{result['estimate']:+.1f}",
                    f"{result['low']:+.1f} to {result['high']:+.1f}",
                    result["reading"],
                    shown(comparison.get("paper", {}).get(split)),
                    f"{of_first['estimate']:+.1f}",
                    f"{of_first['low']:+.1f} to {of_first['high']:+.1f}",
                    of_first["reading"],
                ]
            )

    missing = [cell["id"] for cell in plan["cells"] if cell["id"] not in samples]
    parts = [
        "# Self-distillation check summary\n\n"
        "Built by `scripts/ssd_summary.py` from the CSV files of this session. Do not edit.\n",
        "## Conditions\n\n```text\n" + (session / "env.txt").read_text() + "```\n",
        *recipe_parts(session),
        "## Cells\n\n"
        + table(
            [
                "Cell", "Server", "Model", "Prompt", "Temperature", "top-k", "top-p", "Problems",
                "Samples per problem", "Cut off at max_tokens", "Closed at the block limit",
                "Replies without code",
                "Code blocks per reply", "Completion tokens, mean", "Generation, s",
            ],  # fmt: skip
            cell_rows,
        )
        + (f"\nCells of the plan without results: {', '.join(missing)}.\n" if missing else ""),
        "## Pass rates, %\n\n"
        + table(
            [
                "Cell", "v6 pass@1", "paper", "v6 pass@5", "paper", "v5 pass@1", "paper",
                "v5 pass@5", "paper", "All problems pass@1", "First block: v6 pass@1",
                "First block: v5 pass@1", "First block: all pass@1",
            ],  # fmt: skip
            rate_rows,
        )
        + "\nv6 is the 131 problems of February to May 2025 and v5 the 374 of August 2024 to "
        "February 2025, as in the paper; the two share February 2025. pass@1 is the mean over "
        f"problems of the share of a problem's samples {pass_rule}. pass@5 is the chance that "
        "one of 5 of a problem's samples passes. "
        "The paper columns are its Table 2, where a cell stands for one of its rows. "
        "The code graded is the last closed fenced block of a reply, the paper's rule; the "
        '"first block" columns grade the first one instead, which differs when a reply repeats '
        "itself.\n",
        "## Pass@1 by difficulty, %\n\n"
        + table(
            ["Cell", "Split", "Easy", "Medium", "Hard", "Easy, n", "Medium, n", "Hard, n"],
            difficulty_rows,
        ),
        "## Differences, pass@1 points\n\n"
        + table(
            [
                "Comparison", "Cells", "Split", "Problems", "Estimate", "95% interval", "Reading",
                "Paper", "First block: estimate", "First block: 95% interval",
                "First block: reading",
            ],  # fmt: skip
            difference_rows,
        )
        + f"\nProblems are resampled {RESAMPLES:,} times, paired across the two cells. "
        f'"No difference" needs the whole interval inside ±{NO_DIFFERENCE_POINTS:g} points. '
        f"The paper gives no intervals. {2 * len(difference_rows)} intervals are looked at: "
        f"{len(difference_rows)} rows under each of the two grading rules.\n",
        "## Replies with and without code\n\n"
        + table(
            [
                "Cell", "Replies", "With code", "Easy, with code", "Medium, with code",
                "Hard, with code", "Pass rate of replies with code",
            ],  # fmt: skip
            code_rows(samples),
        )
        + "\n"
        + table(
            [
                "Comparison", "First, second", "Pairs", "Both hold code", "First passes",
                "Second passes", "Only the second holds code", "Second passes there",
                "Only the first holds code", "First passes there",
            ],  # fmt: skip
            paired_code_rows(plan, samples),
        )
        + "\nA reply holds code when it has a closed fenced block inside the token limit. A pair "
        "is the same sample of the same problem in the two cells. These rows are not comparisons "
        "of the plan: the replies that reach their code are mostly the easier problems, so the "
        "rates show what the token limit cost a cell, not which model is better.\n",
        "## Outcomes of the replies\n\n"
        + table(
            [
                "Cell", "Replies", "Passed", "No code", "Wrong answer", "Runtime error",
                "Time limit", "Runner error",
            ],  # fmt: skip
            failure_rows(samples),
        )
        + f"\n{outcome_note}; these are shares of all replies of a cell. Not a comparison of "
        "the plan.\n",
        *grader_parts(session),
    ]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the session")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session).resolve()
    text = summary(session)
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
