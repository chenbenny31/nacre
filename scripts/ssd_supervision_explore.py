"""Exploratory analyses of the 3B supervision study's main run, outside its 18 intervals.

Usage: ssd_supervision_explore.py --study runs/2026-12-12-ssd-supervision-3b
Writes <study>/exploratory/summary.md and the CSV files the report's figures read. Nothing here
was registered before the run; the three intervals are labelled exploratory.
"""

import argparse
import csv
import json
import pathlib
import statistics
import sys

import numpy

SCRIPTS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import ssd_supervision_pilot_summary as pilot_summary  # noqa: E402
import ssd_supervision_summary as registered  # noqa: E402

REPO_ROOT = SCRIPTS.parent
# Base samples drawn before the main run and independent of it: 4 at 0.8 on the 777 earlier
# problems, and 3 seeds of 8 at 0.6 on the 226 test problems.
HARVEST = REPO_ROOT / "runs" / "2026-12-10-ssd-verified-3b" / "harvest" / "plain" / "samples.csv"
MAIN_TEST = REPO_ROOT / "runs" / "2026-12-04-eval-test"
MAIN_TEST_CELLS = ("base-multi-s1", "base-multi-s2", "base-multi-s3")
SETS = ("lcb_early", "lcb")
SET_TITLES = {"lcb_early": "777 earlier problems", "lcb": "226 test problems"}
CONDITIONS = ("base", *registered.CONDITIONS)
GROUPS = ("never", "sometimes", "mostly")
GROUP_TITLES = {
    "never": "base never passed",
    "sometimes": "base passed at most half",
    "mostly": "base passed more than half",
}
OUTCOMES = ("passed", "wrong_answer", "runtime", "timeout", "no_code")
LENGTH_EDGES = (0, 64, 128, 256, 512, 1024, 2048, 4096, 4097)
RESAMPLES = 10_000
SEED = 6


def read_rows(path: pathlib.Path) -> list[dict]:
    with open(path) as handle:
        return list(csv.DictReader(handle))


def outcome_of(row: dict) -> str:
    return "passed" if row["passed"] == "1" else row["failure"]


def independent_base(set_name: str) -> dict[str, float]:
    """Pass share of each problem in base samples that the main run did not draw."""
    if set_name == "lcb_early":
        return pilot_summary.per_problem(HARVEST)
    outcomes: dict[str, list[int]] = {}
    for cell in MAIN_TEST_CELLS:
        with open(MAIN_TEST / cell / "samples.jsonl") as handle:
            for line in handle:
                record = json.loads(line)
                outcomes.setdefault(record["problem_id"], []).append(int(record["official_pass"]))
    return {problem_id: statistics.mean(passed) for problem_id, passed in outcomes.items()}


def group_of(share: float) -> str:
    if share == 0:
        return "never"
    return "sometimes" if share <= 0.5 else "mostly"


def points(value: float) -> str:
    return f"{100 * value:.1f}"


def signed(value: float) -> str:
    return f"{100 * value:+.1f}"


def interval_row(name: str, differences: numpy.ndarray, estimate: float) -> list[str]:
    low, high = numpy.quantile(differences, [0.025, 0.975])
    return [name, signed(estimate), f"{signed(low)} to {signed(high)}", registered.reading(
        100 * low, 100 * high)]


def write_csv(path: pathlib.Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, help="the study's directory")
    arguments = parser.parse_args()
    study = pathlib.Path(arguments.study)
    evaluation = study / "main" / "eval"
    output = study / "exploratory"
    output.mkdir(exist_ok=True)
    generator = numpy.random.default_rng(SEED)

    rows_of = {
        set_name: {
            cell: read_rows(directory / "samples.csv")
            for cell, directory in registered.cell_directories(evaluation, set_name).items()
        }
        for set_name in SETS
    }
    arrays, ids_of, problem_facts = {}, {}, {}
    for set_name in SETS:
        shares = {
            cell: pilot_summary.per_problem(directory / "samples.csv")
            for cell, directory in registered.cell_directories(evaluation, set_name).items()
        }
        ids_of[set_name], arrays[set_name] = registered.matrices(shares)
        problem_facts[set_name] = {
            row["problem_id"]: (row["difficulty"], row["style"])
            for row in rows_of[set_name]["base"]
        }

    # Problems grouped by base samples drawn apart from the main run, so the grouping does not
    # share noise with the main run's base cell (no regression to the mean).
    group_rows, group_csv = [], []
    for set_name in SETS:
        prior = independent_base(set_name)
        ids = ids_of[set_name]
        missing = [problem_id for problem_id in ids if problem_id not in prior]
        if missing:
            raise SystemExit(f"{set_name}: {len(missing)} problems without independent samples")
        labels = numpy.array([group_of(prior[problem_id]) for problem_id in ids])
        for group in GROUPS:
            chosen = labels == group
            means = {
                condition: arrays[set_name][condition][:, chosen].mean()
                for condition in CONDITIONS
            }
            prior_mean = statistics.mean(
                prior[problem_id] for problem_id, label in zip(ids, labels) if label == group
            )
            group_rows.append(
                [SET_TITLES[set_name], GROUP_TITLES[group], int(chosen.sum()), points(prior_mean),
                 *(points(means[condition]) for condition in CONDITIONS),
                 signed(means["C"] - means["base"])]
            )
            group_csv.append(
                [set_name, group, int(chosen.sum()),
                 *(f"{100 * (means[condition] - means['base']):.3f}" for condition in CONDITIONS)]
            )

    # By difficulty and by problem style.
    facet_rows, facet_csv = [], []
    for set_name in SETS:
        ids = ids_of[set_name]
        for position, facet in ((0, "difficulty"), (1, "style")):
            values = numpy.array(
                [problem_facts[set_name][problem_id][position] for problem_id in ids]
            )
            for value in sorted(set(values), key=["easy", "medium", "hard", "functional",
                                                   "stdin"].index):
                chosen = values == value
                means = {
                    condition: arrays[set_name][condition][:, chosen].mean()
                    for condition in CONDITIONS
                }
                facet_rows.append(
                    [SET_TITLES[set_name], value, int(chosen.sum()),
                     *(points(means[condition]) for condition in CONDITIONS),
                     signed(means["C"] - means["base"])]
                )
                facet_csv.append(
                    [set_name, facet, value, int(chosen.sum()),
                     *(f"{100 * (means[condition] - means['base']):.3f}"
                       for condition in CONDITIONS)]
                )

    # Three exploratory intervals. Seeds are drawn once per resample and used on both sets, as
    # the same adapters answered both; problems are drawn apart, as the sets share none.
    seeds = arrays["lcb_early"]["C"].shape[0]
    weights = generator.multinomial(seeds, [1 / seeds] * seeds, size=RESAMPLES) / seeds
    pilot_base = pilot_summary.per_problem(
        study / "pilot-early" / "eval" / "lcb_early" / "base" / "samples.csv"
    )
    pilot_base_array = numpy.array([pilot_base[problem_id] for problem_id in ids_of["lcb_early"]])
    resampled = {}
    for set_name in SETS:
        problems = len(ids_of[set_name])
        picks = generator.integers(0, problems, (RESAMPLES, problems))
        condition_means = numpy.take_along_axis(weights @ arrays[set_name]["C"], picks, axis=1)
        resampled[set_name] = condition_means.mean(axis=1) - arrays[set_name]["base"][0][
            picks].mean(axis=1)
        if set_name == "lcb_early":
            resampled["pilot"] = condition_means.mean(axis=1) - pilot_base_array[picks].mean(
                axis=1)
    estimate = {
        set_name: arrays[set_name]["C"].mean() - arrays[set_name]["base"].mean()
        for set_name in SETS
    }
    estimate["pilot"] = arrays["lcb_early"]["C"].mean() - pilot_base_array.mean()
    interval_rows = [
        interval_row("C minus base, earlier problems (the registered primary, again)",
                     resampled["lcb_early"], estimate["lcb_early"]),
        interval_row("C minus the revised gate B's base run, earlier problems",
                     resampled["pilot"], estimate["pilot"]),
        interval_row("C minus base on the earlier problems, minus the same on the test problems",
                     resampled["lcb_early"] - resampled["lcb"],
                     estimate["lcb_early"] - estimate["lcb"]),
    ]

    # Reply lengths and outcomes on the earlier problems, all samples of every seed.
    length_rows, length_csv, outcome_rows = [], [], []
    for set_name in SETS:
        for condition in CONDITIONS:
            samples = [
                row for cell, rows in rows_of[set_name].items()
                if registered.condition_of(cell) == condition for row in rows
            ]
            tokens = [int(row["completion_tokens"]) for row in samples]
            finished = [int(row["completion_tokens"]) for row in samples
                        if row["finish_reason"] == "stop"]
            cut_off = sum(row["finish_reason"] == "length" for row in samples) / len(samples)
            length_rows.append(
                [SET_TITLES[set_name], condition, len(samples), f"{statistics.median(tokens):.0f}",
                 f"{statistics.mean(tokens):.0f}", f"{statistics.mean(finished):.0f}",
                 f"{100 * cut_off:.1f}"]
            )
            if set_name == "lcb_early":
                counts = numpy.histogram(tokens, bins=LENGTH_EDGES)[0]
                for low, high, count in zip(LENGTH_EDGES, LENGTH_EDGES[1:], counts):
                    length_csv.append([condition, low, high, f"{100 * count / len(tokens):.3f}"])
                outcome_rows.append(
                    [condition, len(samples),
                     *(f"{100 * share:.1f}" for share in (
                         sum(outcome_of(row) == outcome for row in samples) / len(samples)
                         for outcome in OUTCOMES))]
                )

    # Where D and E fail on problems that C solves: wrong programs or missing ones?
    ids = ids_of["lcb_early"]
    c_solves = {
        problem_id for problem_id, share in zip(ids, arrays["lcb_early"]["C"].mean(axis=0))
        if share >= 0.5
    }
    solved_rows = []
    for condition in ("base", "D", "E"):
        failures = [
            outcome_of(row) for cell, rows in rows_of["lcb_early"].items()
            if registered.condition_of(cell) == condition
            for row in rows if row["problem_id"] in c_solves and row["passed"] != "1"
        ]
        solved_rows.append(
            [condition, len(failures),
             *(f"{100 * failures.count(outcome) / len(failures):.1f}" for outcome in OUTCOMES[1:])]
        )

    write_csv(output / "groups.csv", ["set", "group", "problems", *CONDITIONS], group_csv)
    write_csv(output / "facets.csv", ["set", "facet", "value", "problems", *CONDITIONS], facet_csv)
    write_csv(output / "lengths.csv", ["condition", "low", "high", "percent"], length_csv)
    write_csv(output / "intervals.csv", ["comparison", "estimate", "interval", "reading"],
              interval_rows)

    seeds_text = f"{seeds} seeds"
    text = "\n\n".join([
        "# 3B supervision study: exploratory analyses",
        "Built by `scripts/ssd_supervision_explore.py` from the main run's sample files and two "
        "earlier sets of base samples. Do not edit. None of this was registered before the run; "
        "the registered results are in `../main/summary.md`. Pass@1 in %, differences in points; "
        f"conditions are the mean over their {seeds_text}.",
        "## Problems grouped by independent base samples",
        "The main run's table by base success groups problems on the base cell it then compares "
        "against, so it carries regression to the mean. Here the groups come from base samples "
        "drawn before the main run: 4 at 0.8 on the 777 earlier problems "
        "(`runs/2026-12-10-ssd-verified-3b/harvest/plain`) and 3 seeds of 8 at 0.6 on the 226 "
        "test problems (`runs/2026-12-04-eval-test`, base best of 8).",
        pilot_summary.table(
            ["Set", "Group", "Problems", "Earlier base pass share", *CONDITIONS, "C minus base"],
            group_rows,
        ),
        "## By difficulty and problem style",
        pilot_summary.table(["Set", "Problems of", "Problems", *CONDITIONS, "C minus base"],
                            facet_rows),
        "## Three exploratory intervals, 95%",
        f"{RESAMPLES:,} resamples. Seeds are drawn once per resample and used on both sets; "
        "problems are drawn apart. The second row swaps in the base run of the revised gate B "
        "(`../pilot-early/`), same seed and settings.",
        pilot_summary.table(["Comparison", "Estimate", "95% interval", "Reading"], interval_rows),
        "## Reply lengths",
        "Completion tokens of every sample. Finished means the reply stopped before 4,096 tokens.",
        pilot_summary.table(
            ["Set", "Condition", "Samples", "Median", "Mean", "Mean, finished", "Cut off, %"],
            length_rows,
        ),
        "## Outcomes on the earlier problems, % of samples",
        pilot_summary.table(["Condition", "Samples", *OUTCOMES], outcome_rows),
        "## How D and E fail on the problems C solves",
        f"The {len(c_solves)} earlier problems where C passes at least half of its samples, mean "
        "over seeds; the failed samples of each condition on them, by first failure, %.",
        pilot_summary.table(["Condition", "Failed samples", *OUTCOMES[1:]], solved_rows),
    ]) + "\n"
    (output / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
