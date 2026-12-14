"""Gate B summary of the 3B supervision study: the smallest difference the main run can detect.

Reads the pilot (A's replies, three adapters of A, base, on LiveCodeBench, held-out APPS and A's
training problems), estimates the variance parts the planned analysis meets, simulates that
analysis on data built from them, and projects the main run's GPU time. Writes pilot/summary.md.
"""

import argparse
import csv
import datetime
import json
import math
import pathlib
import re
import statistics
import sys

import numpy

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre.data.splits import table  # noqa: E402

SETS = ("lcb", "held_out", "train")
MAIN_SEEDS = 10
MAIN_ADAPTERS = 50
ADAPTERS_PER_SERVER = 10
POWER = 0.8
MARGIN_POINTS = 3.0
BUDGET_HOURS = 24.0
SIMULATED_EXPERIMENTS = 300
SIMULATED_RESAMPLES = 1000
SAMPLES_PER_PROBLEM = 3
# Problems base is evaluated on in the main run's training set: A, C and D share 220, B and E
# have 220 each.
BASE_TRAINING_PROBLEMS = 660
# The saved pair of 3B adapters trained on APPS: the main study's S2 and its swapped control.
SAVED_PAIR = (REPO_ROOT / "runs" / "2026-12-04-eval-test", "distilled", "ctrl-swapped")
STAGE_7_CELLS = REPO_ROOT / "runs" / "2026-12-10-ssd-verified-3b" / "eval" / "cells.csv"
LOG_TIME = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d)")


def per_problem(path: pathlib.Path) -> dict[str, float]:
    """Share of a problem's samples that pass, by problem id."""
    outcomes: dict[str, list[int]] = {}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            outcomes.setdefault(row["problem_id"], []).append(int(row["passed"]))
    return {problem_id: statistics.mean(passed) for problem_id, passed in outcomes.items()}


def saved_pair() -> tuple[numpy.ndarray, numpy.ndarray]:
    directory, first, second = SAVED_PAIR

    def shares(model: str) -> dict[str, float]:
        passed: dict[str, list[int]] = {}
        for seed in (1, 2, 3):
            for line in open(directory / f"{model}-single-s{seed}" / "samples.jsonl"):
                row = json.loads(line)
                passed.setdefault(row["problem_id"], []).append(int(row["official_pass"]))
        return {problem_id: statistics.mean(values) for problem_id, values in passed.items()}

    first_shares, second_shares = shares(first), shares(second)
    ids = sorted(first_shares)
    return (
        numpy.array([first_shares[problem_id] for problem_id in ids]),
        numpy.array([second_shares[problem_id] for problem_id in ids]),
    )


def sampling_variance(shares: numpy.ndarray) -> float:
    """Mean unbiased variance of a problem's pass share from SAMPLES_PER_PROBLEM samples."""
    return float(numpy.mean(shares * (1 - shares) / (SAMPLES_PER_PROBLEM - 1)))


def interaction_variance(first: numpy.ndarray, second: numpy.ndarray, noise: float) -> float:
    """Spread of the true per-problem difference between two models, sampling noise taken out."""
    return max(float(numpy.var(first - second, ddof=1)) - noise, 0.0)


def simulate_power(
    difference: float, parts: dict, against_base: bool, level: float, generator
) -> float:
    """Share of simulated main runs whose interval for the comparison lies above zero."""
    problems, seeds = parts["problems"], MAIN_SEEDS
    shift_variance = max(parts["seed_mean_variance"] - parts["within_variance"] / problems, 0.0)
    lower_tail = (1 - level) / 2
    detected = 0
    for _ in range(SIMULATED_EXPERIMENTS):
        if against_base:
            first_effect = generator.normal(0, math.sqrt(parts["interaction"]), problems)
            second_effect = numpy.zeros(problems)
        else:
            half = math.sqrt(parts["interaction"] / 2)
            first_effect = generator.normal(0, half, problems)
            second_effect = generator.normal(0, half, problems)
        first = (
            difference
            + first_effect
            + generator.normal(0, math.sqrt(shift_variance), (seeds, 1))
            + generator.normal(0, math.sqrt(parts["within_variance"]), (seeds, problems))
        )
        if against_base:
            second = second_effect + generator.normal(
                0, math.sqrt(parts["base_variance"]), (1, problems)
            )
        else:
            second = (
                second_effect
                + generator.normal(0, math.sqrt(shift_variance), (seeds, 1))
                + generator.normal(0, math.sqrt(parts["within_variance"]), (seeds, problems))
            )
        estimates = resampled(first, second, generator)
        if numpy.quantile(estimates, lower_tail) > 0:
            detected += 1
    return detected / SIMULATED_EXPERIMENTS


def resampled(first: numpy.ndarray, second: numpy.ndarray, generator) -> numpy.ndarray:
    """The planned bootstrap: problems resampled paired, seeds resampled inside each model."""
    problems = first.shape[1]

    def seed_means(values: numpy.ndarray) -> numpy.ndarray:
        count = values.shape[0]
        picks = generator.integers(0, count, (SIMULATED_RESAMPLES, count))
        weights = numpy.stack([numpy.bincount(row, minlength=count) for row in picks]) / count
        return weights @ values

    differences = seed_means(first) - seed_means(second)
    picks = generator.integers(0, problems, (SIMULATED_RESAMPLES, problems))
    return numpy.take_along_axis(differences, picks, axis=1).mean(axis=1)


def detectable(parts: dict, against_base: bool, level: float, seed: int) -> float:
    """Smallest difference, in points, found with POWER on a grid around the normal estimate."""
    problems, seeds = parts["problems"], MAIN_SEEDS
    interaction, within = parts["interaction"], parts["within_variance"]
    if against_base:
        per_problem_part = interaction + within / seeds + parts["base_variance"]
        spread = per_problem_part / problems + parts["seed_mean_variance"] / seeds
    else:
        per_problem_part = interaction + 2 * within / seeds
        spread = per_problem_part / problems + 2 * parts["seed_mean_variance"] / seeds
    normal = statistics.NormalDist()
    guess = (normal.inv_cdf(1 - (1 - level) / 2) + normal.inv_cdf(POWER)) * math.sqrt(spread)
    generator = numpy.random.default_rng(seed)
    for factor in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0):
        if simulate_power(guess * factor, parts, against_base, level, generator) >= POWER:
            return 100 * guess * factor
    return float("inf")


def log_seconds(path: pathlib.Path) -> float | None:
    """Seconds from the server's first log line to its last timestamp before it was ready."""
    if not path.exists():
        return None
    stamps, ready = [], False
    for line in open(path, errors="replace"):
        if "Application startup complete" in line:
            ready = True
            break
        found = LOG_TIME.search(line)
        if found:
            stamps.append(datetime.datetime.strptime(found.group(1), "%m-%d %H:%M:%S"))
    if not ready or len(stamps) < 2:
        return None
    return (stamps[-1] - stamps[0]).total_seconds()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, help="the pilot directory")
    parser.add_argument("--prefix", required=True, help="adapter name prefix of the pilot")
    arguments = parser.parse_args()
    pilot = pathlib.Path(arguments.pilot)
    evaluation = pilot / "eval"
    cells = sorted(path.name for path in (evaluation / "lcb").iterdir() if path.is_dir())
    adapters = [cell for cell in cells if cell != "base"]
    shares = {
        set_name: {
            cell: per_problem(evaluation / set_name / cell / "samples.csv") for cell in cells
        }
        for set_name in SETS
    }

    pass_rows = [
        [
            cell,
            *(f"{100 * statistics.mean(shares[set_name][cell].values()):.1f}" for set_name in SETS),
        ]
        for cell in cells
    ]
    seed_rows, parts_by_set = [], {}
    pair_first, pair_second = saved_pair()
    pair_interaction = interaction_variance(
        pair_first,
        pair_second,
        sampling_variance(pair_first) + sampling_variance(pair_second),
    )
    for set_name in SETS:
        ids = sorted(shares[set_name]["base"])
        base = numpy.array([shares[set_name]["base"][problem_id] for problem_id in ids])
        seeded = numpy.array(
            [[shares[set_name][cell][problem_id] for problem_id in ids] for cell in adapters]
        )
        means = seeded.mean(axis=1)
        seed_mean_variance = float(numpy.var(means, ddof=1))
        within_variance = float(numpy.mean(numpy.var(seeded, axis=0, ddof=1)))
        base_variance = sampling_variance(base)
        pilot_interaction = interaction_variance(
            seeded.mean(axis=0), base, within_variance / len(adapters) + base_variance
        )
        interaction = pilot_interaction
        if set_name == "lcb":
            interaction = max(pilot_interaction, pair_interaction)
        # Three seeds leave two degrees of freedom: the upper end of an 80% interval of the spread.
        upper_factor = 2 / (-2 * math.log(0.9))
        parts_by_set[set_name] = {
            "problems": len(ids),
            "seed_mean_variance": seed_mean_variance,
            "seed_mean_variance_upper": seed_mean_variance * upper_factor,
            "within_variance": within_variance,
            "base_variance": base_variance,
            "interaction": interaction,
            "pilot_interaction": pilot_interaction,
        }
        seed_rows.append(
            [
                set_name,
                len(ids),
                ", ".join(f"{100 * mean:.1f}" for mean in means),
                f"{100 * math.sqrt(seed_mean_variance):.2f}",
                f"{100 * math.sqrt(seed_mean_variance * upper_factor):.2f}",
                f"{100 * math.sqrt(within_variance):.1f}",
                f"{100 * math.sqrt(pilot_interaction):.1f}",
            ]
        )

    comparisons = [
        ("primary: C minus base", "lcb", True, 0.95),
        ("secondary: adapter minus adapter", "lcb", False, 0.99),
        ("secondary: C minus base", "held_out", True, 1 - 0.05 / 6),
        ("secondary: adapter minus adapter", "held_out", False, 1 - 0.05 / 6),
    ]
    detect_rows, primary_upper = [], None
    for index, (name, set_name, against_base, level) in enumerate(comparisons):
        parts = parts_by_set[set_name]
        at_estimate = detectable(parts, against_base, level, seed=index)
        upper = {**parts, "seed_mean_variance": parts["seed_mean_variance_upper"]}
        at_upper = detectable(upper, against_base, level, seed=100 + index)
        if index == 0:
            primary_upper = at_upper
        detect_rows.append(
            [name, set_name, f"{100 * level:.1f}%", f"{at_estimate:.1f}", f"{at_upper:.1f}"]
        )

    # Budget: wall-clock of the pilot's steps and the server's generation seconds.
    steps = {}
    for line in open(pilot / "times.csv"):
        step, started, ended = line.strip().split(",")
        steps[step] = int(ended) - int(started)
    train_seconds = statistics.mean(
        seconds for step, seconds in steps.items() if step.startswith("train-")
    )
    generation = {}
    with open(evaluation / "cells.csv") as handle:
        for row in csv.DictReader(handle):
            generation[(row["set"], row["cell"])] = float(row["generation_seconds"])
    grading = {}
    for line in open(evaluation / "grading.csv"):
        label, seconds = line.strip().split(",")
        grading[label] = float(seconds)
    with open(STAGE_7_CELLS) as handle:
        stage_7 = {row["cell"]: float(row["generation_seconds"]) for row in csv.DictReader(handle)}
    best_of_ratio = stage_7["base-8"] / stage_7["base"]
    startup = log_seconds(evaluation / "serve-coder-3b.log") or 0.0

    def mean_generation(set_name: str) -> float:
        return statistics.mean(generation[(set_name, cell)] for cell in adapters)

    per_adapter = (
        train_seconds
        + mean_generation("lcb") * (1 + best_of_ratio)
        + mean_generation("held_out")
        + mean_generation("train")
    )
    base_seconds = (
        generation[("lcb", "base")] * (1 + best_of_ratio)
        + generation[("held_out", "base")]
        + generation[("train", "base")] * BASE_TRAINING_PROBLEMS / parts_by_set["train"]["problems"]
    )
    restarts = math.ceil(MAIN_ADAPTERS / ADAPTERS_PER_SERVER)
    gpu_hours = (MAIN_ADAPTERS * per_adapter + base_seconds + restarts * startup) / 3600
    grading_per_adapter = statistics.mean(
        grading[f"lcb/{cell}"] * (1 + best_of_ratio * 8 / 3)
        + grading[f"held_out/{cell}"]
        + grading[f"train/{cell}"]
        for cell in adapters
    )
    cpu_hours = MAIN_ADAPTERS * grading_per_adapter / 3600
    budget_rows = [
        ["Training an adapter, wall-clock with loading", f"{train_seconds:.0f} s"],
        ["LiveCodeBench pass@1, generation, an adapter", f"{mean_generation('lcb'):.0f} s"],
        ["Best of 8 against pass@1, generation (stage 7)", f"{best_of_ratio:.2f}x"],
        ["Held-out APPS, generation, an adapter", f"{mean_generation('held_out'):.0f} s"],
        ["Own training problems, generation, an adapter", f"{mean_generation('train'):.0f} s"],
        ["Server start", f"{startup:.0f} s, {restarts} starts"],
        ["Main run, GPU", f"{gpu_hours:.1f} h"],
        ["Main run, grading on the CPU, mostly beside the GPU", f"{cpu_hours:.1f} h"],
    ]

    a_record = json.loads((pilot / "sample-a" / "a.json").read_text())
    train_records = [
        json.loads(path.read_text())
        for path in sorted((pilot / "sample-a").glob(f"train-{arguments.prefix}-A-s*/train.json"))
    ]
    go = primary_upper <= MARGIN_POINTS and gpu_hours <= BUDGET_HOURS
    verdict = (
        "**Go**: the primary comparison detects "
        f"{primary_upper:.1f} points at the upper seed spread, and the main run projects to "
        f"{gpu_hours:.1f} GPU-hours."
        if go
        else "**Stop**: the primary comparison needs "
        f"{primary_upper:.1f} points at the upper seed spread (limit {MARGIN_POINTS:.0f}), or the "
        f"main run projects to {gpu_hours:.1f} GPU-hours (limit {BUDGET_HOURS:.0f})."
    )
    text = (
        "# 3B supervision study, gate B: pilot and sensitivity\n\n"
        "Built by `scripts/ssd_supervision_pilot_summary.py` from the pilot's files. Do not edit. "
        "The pilot's adapters size the main run; they are not part of its result.\n\n"
        f"{verdict}\n\n"
        "## A's training replies\n\n"
        + table(
            ["Problems", "With code", "Passing", "Cut off", "Over length", "Training rows",
             "Reply tokens, total", "Reply tokens, mean"],
            [[a_record["problems"], a_record["with_code"], a_record["passing"],
              a_record["cut_off"], a_record["over_length"], a_record["training_rows"],
              a_record["reply_tokens_total"], a_record["reply_tokens_mean"]]],
        )
        + "\n## Training\n\n"
        + table(
            ["Adapter", "Examples", "Optimizer steps", "Loss, first tenth", "Loss, last tenth",
             "Seconds"],
            [[record["name"], record["examples"], record["optimizer_steps"],
              f"{record['loss_first_tenth']:.3f}", f"{record['loss_last_tenth']:.3f}",
              f"{record['train_seconds']:.0f}"] for record in train_records],
        )
        + "\n## Pass@1, %\n\n"
        "0.2 / top-p 0.95, 3 samples a problem, seed 6. `train` is A's own training problems.\n\n"
        + table(["Cell", *SETS], pass_rows)
        + "\n## Spread\n\n"
        + table(
            ["Set", "Problems", "Seed means, %", "Spread of a seed's mean, points",
             "Upper end, 80% interval", "Spread of a problem across seeds, points",
             "Per-problem spread of A minus base, noise removed, points"],
            seed_rows,
        )
        + f"\nThe saved pair of APPS-trained adapters (S2 and the swapped control, "
        f"`runs/2026-12-04-eval-test`) gives a per-problem spread of "
        f"{100 * math.sqrt(pair_interaction):.1f} points on LiveCodeBench, noise removed; the "
        "simulation uses the larger of that and the pilot's.\n\n"
        "## Smallest detectable difference, points\n\n"
        f"Simulated main runs: {MAIN_SEEDS} seeds a condition, the planned bootstrap (problems "
        f"paired, seeds inside each model) with {SIMULATED_RESAMPLES:,} resamples, "
        f"{SIMULATED_EXPERIMENTS} runs a point; the smallest difference found with "
        f"{POWER:.0%} power on a grid around the normal estimate.\n\n"
        + table(
            ["Comparison", "Set", "Interval", "At the seed spread measured",
             "At its upper end"],
            detect_rows,
        )
        + "\n## Budget of the main run\n\n"
        f"{MAIN_ADAPTERS} adapters, each trained, evaluated on LiveCodeBench pass@1 and best of 8, "
        "held-out APPS and its training problems; base on all; one server for every "
        f"{ADAPTERS_PER_SERVER} adapters. Pilot steps: "
        + ", ".join(f"{step} {seconds} s" for step, seconds in steps.items())
        + ".\n\n"
        + table(["Part", "Value"], budget_rows)
    )
    (pilot / "summary.md").write_text(text)
    (pilot / "sensitivity.json").write_text(json.dumps(parts_by_set, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
