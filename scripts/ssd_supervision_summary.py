"""Summary of the 3B supervision study's main run: the 18 registered intervals and the counts.

Reads main/eval/group-*/<set>/<cell>/ (samples.csv, and selections.csv for best of 8), the
training records in main/data/ and the runner's times.csv. Pass@1 of a model on a problem is the
share of its 3 samples that pass; a condition's estimate is the mean over its seeds. Intervals
resample the problems, paired across conditions, and inside each condition its seeds; base is
one model and is not resampled. Writes main/summary.md and main/intervals.csv.

    .venv/bin/python scripts/ssd_supervision_summary.py --main runs/<date>-ssd-supervision-3b/main
"""

import argparse
import collections
import csv
import json
import pathlib
import statistics
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import ssd_eval  # noqa: E402
import ssd_supervision_pilot_summary as pilot_summary  # noqa: E402

table = pilot_summary.table
CONDITIONS = ("A", "B", "C", "D", "E")
TESTED_SETS = ("lcb_early", "lcb", "held_out")
SET_NAMES = {
    "lcb_early": "777 earlier LiveCodeBench problems",
    "lcb": "226 LiveCodeBench test problems",
    "held_out": "120 held-out APPS problems",
}
COMPARISONS = (
    ("C", "base"), ("A", "base"), ("C", "A"), ("C", "B"), ("D", "C"), ("E", "D"),
)
LEVELS = {
    "lcb_early": (0.95, 0.99, 0.99, 0.99, 0.99, 0.99),
    "lcb": (1 - 0.05 / 6,) * 6,
    "held_out": (1 - 0.05 / 6,) * 6,
}
NO_DIFFERENCE_POINTS = 3.0
RESAMPLES = 10_000
REHEARSAL_RESAMPLES = 1_000
SEED = 6


def reading(low: float, high: float) -> str:
    """The handout's readings, in points."""
    if low > 0:
        return "higher"
    if high < 0:
        return "lower"
    if low >= -NO_DIFFERENCE_POINTS and high <= NO_DIFFERENCE_POINTS:
        return "no difference"
    return "cannot tell"


def condition_of(cell: str) -> str:
    return "base" if cell == "base" else cell.split("-")[0]


def cell_directories(evaluation: pathlib.Path, set_name: str) -> dict[str, pathlib.Path]:
    # Only groups that finished and passed the runner's check: a group cut off by the budget
    # would leave the conditions with unequal seeds.
    return {
        path.name: path
        for path in sorted(evaluation.glob(f"group-*/{set_name}/*"))
        if path.is_dir()
        and (path / "samples.csv").exists()
        and (path.parent.parent / "done").exists()
    }


def matrices(shares: dict[str, dict[str, float]]) -> tuple[list[str], dict]:
    """Problem ids and, by condition, a seeds-by-problems array of pass shares."""
    ids = sorted(shares["base"])
    by_condition = collections.defaultdict(list)
    for cell in sorted(shares):
        by_condition[condition_of(cell)].append([shares[cell][problem_id] for problem_id in ids])
    return ids, {condition: numpy.array(rows) for condition, rows in by_condition.items()}


def bootstrap(arrays: dict, resamples: int, generator) -> dict[str, numpy.ndarray]:
    """For every condition, resampled per-problem means with one shared draw of problems."""
    problems = arrays["base"].shape[1]
    picks = generator.integers(0, problems, (resamples, problems))
    resampled = {}
    for condition, values in arrays.items():
        seeds = values.shape[0]
        if condition == "base":
            means = numpy.broadcast_to(values[0], (resamples, problems))
        else:
            weights = generator.multinomial(seeds, [1 / seeds] * seeds, size=resamples) / seeds
            means = weights @ values
        resampled[condition] = numpy.take_along_axis(means, picks, axis=1)
    return resampled


def mean_text(values) -> str:
    return f"{100 * statistics.mean(values):.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, help="the main run's directory")
    parser.add_argument("--rehearsal", action="store_true", help="fewer resamples; code check")
    arguments = parser.parse_args()
    main_directory = pathlib.Path(arguments.main)
    evaluation = main_directory / "eval"
    resamples = REHEARSAL_RESAMPLES if arguments.rehearsal else RESAMPLES
    generator = numpy.random.default_rng(SEED)

    shares = {
        set_name: {
            cell: pilot_summary.per_problem(directory / "samples.csv")
            for cell, directory in cell_directories(evaluation, set_name).items()
        }
        for set_name in ("lcb_early", "lcb", "held_out", "train")
    }
    cells = sorted(shares["lcb"])
    seeds_of = collections.Counter(condition_of(cell) for cell in cells if cell != "base")

    # The 18 registered intervals.
    interval_rows, csv_rows, readings = [], [], {}
    for set_name in TESTED_SETS:
        ids, arrays = matrices(shares[set_name])
        resampled = bootstrap(arrays, resamples, generator)
        for (first, second), level in zip(COMPARISONS, LEVELS[set_name]):
            estimate = arrays[first].mean() - arrays[second].mean()
            differences = (resampled[first] - resampled[second]).mean(axis=1)
            tail = (1 - level) / 2
            low, high = 100 * numpy.quantile(differences, [tail, 1 - tail])
            verdict = reading(low, high)
            readings[(set_name, first, second)] = verdict
            role = "primary" if (set_name, first, second) == ("lcb_early", "C", "base") else ""
            interval_rows.append(
                [set_name, f"{first} minus {second}", role, f"{100 * level:.1f}%",
                 f"{100 * estimate:+.1f}", f"{low:+.1f} to {high:+.1f}", verdict]
            )
            csv_rows.append(
                {"set": set_name, "first": first, "second": second, "level": level,
                 "problems": len(ids), "estimate_points": round(100 * estimate, 2),
                 "low_points": round(low, 2), "high_points": round(high, 2), "reading": verdict}
            )
    with open(main_directory / "intervals.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Pass@1 by set: the mean over seeds, and the lowest and highest seed.
    pass_rows = []
    for condition in ("base", *CONDITIONS):
        row = [condition, seeds_of.get(condition, 1)]
        for set_name in ("lcb_early", "lcb", "held_out"):
            means = [
                statistics.mean(values.values())
                for cell, values in shares[set_name].items()
                if condition_of(cell) == condition
            ]
            text = mean_text(means)
            if len(means) > 1:
                text += f" ({100 * min(means):.1f} to {100 * max(means):.1f})"
            row.append(text)
        pass_rows.append(row)

    # Best of 8 on the test problems: the chosen answer and whether any of 8 passes.
    best_rows = []
    distinct = collections.defaultdict(list)
    for cell, directory in cell_directories(evaluation, "lcb8").items():
        for reply in ssd_eval.read_jsonl(directory / "responses.jsonl"):
            programs = set()
            for one_sample in reply["samples"]:
                found = ssd_eval.CODE_BLOCK.findall(one_sample["response_text"])
                if found:
                    programs.add(found[-1].strip())
            distinct[condition_of(cell)].append(len(programs))
    selections = collections.defaultdict(lambda: ([], []))
    for cell, directory in cell_directories(evaluation, "lcb8").items():
        rows = list(csv.DictReader(open(directory / "selections.csv")))
        chosen, anything = selections[condition_of(cell)]
        chosen.append(statistics.mean(int(row["selected_passed"]) for row in rows))
        anything.append(statistics.mean(int(row["any_passed"]) for row in rows))
    for condition in ("base", *CONDITIONS):
        if condition not in selections:
            continue
        chosen, anything = selections[condition]
        best_rows.append(
            [condition, mean_text(chosen), mean_text(anything),
             f"{statistics.mean(distinct[condition]):.2f}"]
        )

    # Own training problems against base on the same problems.
    own_rows = []
    for condition in CONDITIONS:
        adapter_means, base_means = [], []
        for cell, values in shares["train"].items():
            if condition_of(cell) != condition:
                continue
            adapter_means.append(statistics.mean(values.values()))
            base_means.append(statistics.mean(shares["train"]["base"][key] for key in values))
        if adapter_means:
            own_rows.append(
                [condition, mean_text(base_means), mean_text(adapter_means),
                 f"{100 * (statistics.mean(adapter_means) - statistics.mean(base_means)):+.1f}"]
            )

    # Problems solved (at least half the samples pass) by base and not by the condition's mean,
    # and the reverse; counted, not tested.
    change_rows = []
    for set_name in ("lcb_early", "lcb"):
        ids, arrays = matrices(shares[set_name])
        base_solved = arrays["base"][0] >= 0.5
        for condition in CONDITIONS:
            if condition not in arrays:
                continue
            solved = arrays[condition].mean(axis=0) >= 0.5
            change_rows.append(
                [set_name, condition, int((solved & ~base_solved).sum()),
                 int((base_solved & ~solved).sum())]
            )

    # Differences from base by how often base solved the problem; counted, not tested.
    bucket_rows = []
    for set_name in ("lcb_early", "lcb"):
        ids, arrays = matrices(shares[set_name])
        base_counts = numpy.rint(arrays["base"][0] * pilot_summary.SAMPLES_PER_PROBLEM)
        for bucket, chosen in (
            ("base 0 of 3", base_counts == 0),
            ("base 1 or 2 of 3", (base_counts > 0) & (base_counts < 3)),
            ("base 3 of 3", base_counts == 3),
        ):
            row = [set_name, bucket, int(chosen.sum())]
            for condition in CONDITIONS:
                if condition in arrays and chosen.any():
                    difference = arrays[condition].mean(axis=0) - arrays["base"][0]
                    row.append(f"{100 * difference[chosen].mean():+.1f}")
                else:
                    row.append("")
            bucket_rows.append(row)

    # Held-out APPS by the base model's success on the saved replies (gate A's groups).
    group_rows = []
    groups_of = {}
    for cell, directory in cell_directories(evaluation, "held_out").items():
        for row in csv.DictReader(open(directory / "samples.csv")):
            groups_of[row["problem_id"]] = row["group"]
    for group in ("frequent", "rare", "unsolved"):
        if group not in groups_of.values():
            continue
        row = [group]
        for condition in ("base", *CONDITIONS):
            means = [
                statistics.mean(
                    share for problem_id, share in values.items() if groups_of[problem_id] == group
                )
                for cell, values in shares["held_out"].items()
                if condition_of(cell) == condition
            ]
            row.append(mean_text(means) if means else "")
        group_rows.append(row)

    # Replies on the test problems: length and replies without code (a stop condition).
    reply_rows = []
    by_condition = collections.defaultdict(lambda: ([], []))
    for cell, directory in cell_directories(evaluation, "lcb").items():
        lengths, without_code = by_condition[condition_of(cell)]
        for row in csv.DictReader(open(directory / "samples.csv")):
            lengths.append(int(row["completion_tokens"]))
            without_code.append(int(row["has_code"] == "0"))
    for condition in ("base", *CONDITIONS):
        if condition in by_condition:
            lengths, without_code = by_condition[condition]
            reply_rows.append(
                [condition, f"{statistics.mean(lengths):.0f}", mean_text(without_code)]
            )

    # Training records.
    training = collections.defaultdict(list)
    for path in sorted((main_directory / "data").glob("train-*/train.json")):
        record = json.loads(path.read_text())
        condition = record["data"].removeprefix("train_").removesuffix(".jsonl")
        training[condition].append(record)
    training_rows = []
    for condition, records in sorted(training.items()):
        per_example = [record["reply_tokens"] / record["examples"] for record in records]
        training_rows.append(
            [condition, len(records), records[0]["examples"],
             f"{statistics.mean(per_example):.0f}",
             f"{statistics.mean(record['loss_first_tenth'] for record in records):.3f}",
             f"{statistics.mean(record['loss_last_tenth'] for record in records):.3f}",
             f"{statistics.mean(record['train_seconds'] for record in records):.0f}"]
        )

    # Time: GPU steps from the runner, CPU grading from each evaluation group.
    gpu_seconds = collections.Counter()
    for line in open(main_directory / "times.csv"):
        step, started, ended = line.strip().split(",")
        gpu_seconds["training" if step.startswith("train-") else "evaluation"] += (
            int(ended) - int(started)
        )
    grading_seconds = sum(
        float(line.strip().split(",")[1])
        for path in evaluation.glob("group-*/grading.csv")
        for line in open(path)
    )

    primary = next(row for row in csv_rows if row["set"] == "lcb_early" and row["first"] == "C"
                   and row["second"] == "base")
    text = (
        "# 3B supervision study: main run\n\n"
        "Built by `scripts/ssd_supervision_summary.py` from the run's files. Do not edit. "
        "Predictions: `predictions.md`.\n\n"
        f"**Primary, C minus base on the {SET_NAMES['lcb_early']}:** "
        f"{primary['estimate_points']:+.1f} points, 95% interval {primary['low_points']:+.1f} "
        f"to {primary['high_points']:+.1f}: {primary['reading']}.\n\n"
        "## The 18 registered intervals\n\n"
        f"Points of pass@1. {resamples:,} resamples: problems paired across conditions, seeds "
        "inside each condition; base not resampled. \"Higher\" or \"lower\" needs the interval "
        f"clear of zero, \"no difference\" needs it inside ±{NO_DIFFERENCE_POINTS:.0f} points, "
        "anything else is \"cannot tell\". 18 intervals were looked at; every other number "
        "below is counted, not tested.\n\n"
        + table(["Set", "Comparison", "Role", "Interval", "Estimate", "Interval, points",
                 "Reading"], interval_rows)
        + "\n## Pass@1, %\n\n"
        "0.2 / top-p 0.95, 3 samples a problem, seed 6. Mean over seeds, lowest and highest "
        "seed in brackets.\n\n"
        + table(["Condition", "Seeds", *(SET_NAMES[name] for name in
                                         ("lcb_early", "lcb", "held_out"))], pass_rows)
        + "\n## Best of 8 on the test problems, %\n\n"
        "0.6 / top-p 0.95, 8 samples, one chosen by the public tests (`nacre.select`).\n\n"
        + table(["Condition", "Chosen answer passes", "Any of 8 passes",
                 "Distinct programs among 8"], best_rows)
        + "\n## Own training problems, pass@1 %\n\n"
        + table(["Condition", "Base on them", "Adapters", "Difference, points"], own_rows)
        + "\n## Problems gained and lost against base\n\n"
        "Solved: at least half of the samples pass (base: 2 of 3; a condition: its mean over "
        "seeds).\n\n"
        + table(["Set", "Condition", "Solved, base not", "Base solved, condition not"],
                change_rows)
        + "\n## Difference from base by base's success on the problem, points\n\n"
        + table(["Set", "Base solved", "Problems", *CONDITIONS], bucket_rows)
        + "\n## Held-out APPS by gate A's groups, pass@1 %\n\n"
        + table(["Group", "base", *CONDITIONS], group_rows)
        + "\n## Replies on the test problems\n\n"
        + table(["Condition", "Reply tokens, mean", "Samples without code, %"], reply_rows)
        + "\n## Training\n\n"
        + table(["Condition", "Adapters", "Examples", "Reply tokens an example",
                 "Loss, first tenth", "Loss, last tenth", "Seconds"], training_rows)
        + "\n## Time\n\n"
        + table(
            ["Part", "Hours"],
            [["GPU, training", f"{gpu_seconds['training'] / 3600:.1f}"],
             ["GPU, evaluation steps (wall-clock, grading tail included)",
              f"{gpu_seconds['evaluation'] / 3600:.1f}"],
             ["GPU, total", f"{sum(gpu_seconds.values()) / 3600:.1f}"],
             ["CPU grading, mostly beside the GPU", f"{grading_seconds / 3600:.1f}"]],
        )
    )
    (main_directory / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
