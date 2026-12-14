"""Revised gate B summary of the 3B supervision study: sensitivity with the 777 earlier problems.

Reads the first gate B (pilot/: base and three adapters of A on the 226 test problems, held-out
APPS and A's training problems) and the revised pilot (the same models on the 777 LiveCodeBench
problems dated before 2024-11-07), simulates the planned analysis as the first summary did, with
a finer grid, and projects the main run with the new set. Writes pilot-early/summary.md.
"""

import argparse
import csv
import json
import math
import pathlib
import statistics
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import ssd_supervision_pilot_summary as first  # noqa: E402

table = first.table
SETS = ("lcb_early", "lcb", "held_out", "train")
GRID_STEP_POINTS = 0.1
REHEARSAL_EXPERIMENTS = 20
REHEARSAL_RESAMPLES = 200


def parts_of(base: numpy.ndarray, seeded: numpy.ndarray, floor_interaction: float) -> dict:
    """Variance parts of one set, as the first summary estimates them."""
    seed_mean_variance = float(numpy.var(seeded.mean(axis=1), ddof=1))
    within_variance = float(numpy.mean(numpy.var(seeded, axis=0, ddof=1)))
    base_variance = first.sampling_variance(base)
    pilot_interaction = first.interaction_variance(
        seeded.mean(axis=0), base, within_variance / seeded.shape[0] + base_variance
    )
    # Three seeds leave two degrees of freedom: the upper end of an 80% interval of the spread.
    upper_factor = 2 / (-2 * math.log(0.9))
    return {
        "problems": base.size,
        "seed_mean_variance": seed_mean_variance,
        "seed_mean_variance_upper": seed_mean_variance * upper_factor,
        "within_variance": within_variance,
        "base_variance": base_variance,
        "interaction": max(pilot_interaction, floor_interaction),
        "pilot_interaction": pilot_interaction,
    }


def detectable_fine(parts: dict, against_base: bool, level: float, seed: int) -> float:
    """Smallest difference, in points, with POWER, stepping up from 0.7 of the normal estimate."""
    seeds = first.MAIN_SEEDS
    if against_base:
        per_problem_part = parts["interaction"] + parts["within_variance"] / seeds
        per_problem_part += parts["base_variance"]
        spread = per_problem_part / parts["problems"] + parts["seed_mean_variance"] / seeds
    else:
        per_problem_part = parts["interaction"] + 2 * parts["within_variance"] / seeds
        spread = per_problem_part / parts["problems"] + 2 * parts["seed_mean_variance"] / seeds
    normal = statistics.NormalDist()
    guess = (normal.inv_cdf(1 - (1 - level) / 2) + normal.inv_cdf(first.POWER)) * math.sqrt(spread)
    generator = numpy.random.default_rng(seed)
    points = max(GRID_STEP_POINTS, round(70 * guess, 1))
    while points <= 200 * guess:
        if first.simulate_power(points / 100, parts, against_base, level, generator) >= first.POWER:
            return points
        points = round(points + GRID_STEP_POINTS, 1)
    return float("inf")


def styles_of(path: pathlib.Path) -> dict[str, str]:
    with open(path) as handle:
        return {row["problem_id"]: row["style"] for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, help="the first gate B's directory")
    parser.add_argument("--revised", required=True, help="this revised pilot's directory")
    parser.add_argument("--rehearsal", action="store_true", help="few simulated runs; code check")
    arguments = parser.parse_args()
    pilot, revised = pathlib.Path(arguments.pilot), pathlib.Path(arguments.revised)
    if arguments.rehearsal:
        first.SIMULATED_EXPERIMENTS = REHEARSAL_EXPERIMENTS
        first.SIMULATED_RESAMPLES = REHEARSAL_RESAMPLES
    directory_of = {
        "lcb_early": revised / "eval",
        "lcb": pilot / "eval",
        "held_out": pilot / "eval",
        "train": pilot / "eval",
    }
    early = revised / "eval" / "lcb_early"
    cells = sorted(path.name for path in early.iterdir() if path.is_dir())
    adapters = [cell for cell in cells if cell != "base"]
    shares = {
        set_name: {
            cell: first.per_problem(directory_of[set_name] / set_name / cell / "samples.csv")
            for cell in cells
        }
        for set_name in SETS
    }
    pair_first, pair_second = first.saved_pair()
    pair_interaction = first.interaction_variance(
        pair_first,
        pair_second,
        first.sampling_variance(pair_first) + first.sampling_variance(pair_second),
    )

    parts_by_set, spread_rows = {}, []
    for set_name in SETS:
        ids = sorted(shares[set_name]["base"])
        base = numpy.array([shares[set_name]["base"][problem_id] for problem_id in ids])
        seeded = numpy.array(
            [[shares[set_name][cell][problem_id] for problem_id in ids] for cell in adapters]
        )
        # The saved pair was evaluated on the 226 test problems only.
        parts = parts_of(base, seeded, pair_interaction if set_name == "lcb" else 0.0)
        parts_by_set[set_name] = parts
        spread_rows.append(
            [
                set_name,
                parts["problems"],
                ", ".join(f"{100 * mean:.1f}" for mean in seeded.mean(axis=1)),
                f"{100 * math.sqrt(parts['seed_mean_variance']):.2f}",
                f"{100 * math.sqrt(parts['seed_mean_variance_upper']):.2f}",
                f"{100 * math.sqrt(parts['within_variance']):.1f}",
                f"{100 * math.sqrt(parts['pilot_interaction']):.1f}",
            ]
        )

    pass_rows = [
        [
            cell,
            *(f"{100 * statistics.mean(shares[set_name][cell].values()):.1f}" for set_name in SETS),
        ]
        for cell in cells
    ]
    styles = styles_of(revised / "eval" / "lcb_early" / "base" / "samples.csv")
    style_names = sorted(set(styles.values()))
    style_rows = []
    for cell in cells:
        row = [cell]
        for style in style_names:
            values = [
                share for problem_id, share in shares["lcb_early"][cell].items()
                if styles[problem_id] == style
            ]
            row.append(f"{100 * statistics.mean(values):.1f}")
        style_rows.append(row)
    style_counts = [
        f"{style} {sum(1 for value in styles.values() if value == style)}" for style in style_names
    ]

    comparisons = [
        ("primary: C minus base", "lcb_early", True, 0.95),
        ("secondary: adapter minus adapter", "lcb_early", False, 0.99),
        ("secondary: C minus base", "lcb", True, 1 - 0.05 / 6),
        ("secondary: adapter minus adapter", "lcb", False, 1 - 0.05 / 6),
        ("secondary: C minus base", "held_out", True, 1 - 0.05 / 6),
        ("secondary: adapter minus adapter", "held_out", False, 1 - 0.05 / 6),
    ]
    detect_rows, primary_upper = [], None
    for index, (name, set_name, against_base, level) in enumerate(comparisons):
        parts = parts_by_set[set_name]
        at_estimate = detectable_fine(parts, against_base, level, seed=index)
        upper = {**parts, "seed_mean_variance": parts["seed_mean_variance_upper"]}
        at_upper = detectable_fine(upper, against_base, level, seed=100 + index)
        if index == 0:
            primary_upper = at_upper
        detect_rows.append(
            [name, set_name, f"{100 * level:.1f}%", f"{at_estimate:.1f}", f"{at_upper:.1f}"]
        )
    # The first summary's coarse grid on the same parts, to show what the finer grid changes.
    primary_upper_parts = {
        **parts_by_set["lcb_early"],
        "seed_mean_variance": parts_by_set["lcb_early"]["seed_mean_variance_upper"],
    }
    coarse_upper = first.detectable(primary_upper_parts, True, 0.95, seed=200)

    # Budget: the first pilot's training and generation, this pilot's generation and grading.
    def seconds_by_label(path: pathlib.Path) -> dict[str, float]:
        found = {}
        for line in open(path):
            label, seconds = line.strip().split(",")
            found[label] = float(seconds)
        return found

    def steps_of(path: pathlib.Path) -> dict[str, int]:
        found = {}
        for line in open(path):
            step, started, ended = line.strip().split(",")
            found[step] = int(ended) - int(started)
        return found

    pilot_steps, revised_steps = steps_of(pilot / "times.csv"), steps_of(revised / "times.csv")
    train_seconds = statistics.mean(
        seconds for step, seconds in pilot_steps.items() if step.startswith("train-")
    )
    generation = {}
    for directory in (pilot / "eval", revised / "eval"):
        with open(directory / "cells.csv") as handle:
            for row in csv.DictReader(handle):
                generation[(row["set"], row["cell"])] = float(row["generation_seconds"])
    grading = seconds_by_label(pilot / "eval" / "grading.csv")
    grading |= seconds_by_label(revised / "eval" / "grading.csv")
    with open(first.STAGE_7_CELLS) as handle:
        stage_7 = {row["cell"]: float(row["generation_seconds"]) for row in csv.DictReader(handle)}
    best_of_ratio = stage_7["base-8"] / stage_7["base"]
    startup = first.log_seconds(pilot / "eval" / "serve-coder-3b.log") or 0.0

    def mean_generation(set_name: str) -> float:
        return statistics.mean(generation[(set_name, cell)] for cell in adapters)

    per_adapter = (
        train_seconds
        + mean_generation("lcb") * (1 + best_of_ratio)
        + mean_generation("lcb_early")
        + mean_generation("held_out")
        + mean_generation("train")
    )
    training_share = first.BASE_TRAINING_PROBLEMS / parts_by_set["train"]["problems"]
    base_seconds = (
        generation[("lcb", "base")] * (1 + best_of_ratio)
        + generation[("lcb_early", "base")]
        + generation[("held_out", "base")]
        + generation[("train", "base")] * training_share
    )
    restarts = math.ceil(first.MAIN_ADAPTERS / first.ADAPTERS_PER_SERVER)
    gpu_hours = (first.MAIN_ADAPTERS * per_adapter + base_seconds + restarts * startup) / 3600
    grading_per_adapter = statistics.mean(
        grading[f"lcb/{cell}"] * (1 + best_of_ratio * 8 / 3)
        + grading[f"lcb_early/{cell}"]
        + grading[f"held_out/{cell}"]
        + grading[f"train/{cell}"]
        for cell in adapters
    )
    cpu_hours = first.MAIN_ADAPTERS * grading_per_adapter / 3600
    revised_grading = sum(grading[f"lcb_early/{cell}"] for cell in cells)
    budget_rows = [
        ["This pilot, wall-clock of the evaluation step", f"{revised_steps['eval']} s"],
        ["This pilot, grading on the CPU, 4 cells", f"{revised_grading:.0f} s"],
        ["Earlier problems pass@1, generation, an adapter",
         f"{mean_generation('lcb_early'):.0f} s"],
        ["Earlier problems pass@1, grading, an adapter",
         f"{statistics.mean(grading[f'lcb_early/{cell}'] for cell in adapters):.0f} s"],
        ["Training an adapter, wall-clock with loading (first pilot)", f"{train_seconds:.0f} s"],
        ["Test problems pass@1, generation, an adapter", f"{mean_generation('lcb'):.0f} s"],
        ["Best of 8 against pass@1, generation (stage 7)", f"{best_of_ratio:.2f}x"],
        ["Held-out APPS, generation, an adapter", f"{mean_generation('held_out'):.0f} s"],
        ["Own training problems, generation, an adapter", f"{mean_generation('train'):.0f} s"],
        ["Server start", f"{startup:.0f} s, {restarts} starts"],
        ["Main run, GPU", f"{gpu_hours:.1f} h"],
        ["Main run, grading on the CPU, mostly beside the GPU", f"{cpu_hours:.1f} h"],
    ]

    go = primary_upper <= first.MARGIN_POINTS and gpu_hours <= first.BUDGET_HOURS
    verdict = (
        "**Go**: the primary comparison detects "
        f"{primary_upper:.1f} points at the upper seed spread, and the main run projects to "
        f"{gpu_hours:.1f} GPU-hours."
        if go
        else "**Stop**: the primary comparison needs "
        f"{primary_upper:.1f} points at the upper seed spread (limit "
        f"{first.MARGIN_POINTS:.0f}), or the main run projects to {gpu_hours:.1f} GPU-hours "
        f"(limit {first.BUDGET_HOURS:.0f})."
    )
    text = (
        "# 3B supervision study, revised gate B: the 777 earlier problems\n\n"
        "Built by `scripts/ssd_supervision_pilot_early_summary.py` from the first gate B's files "
        "(`pilot/`) and this pilot's. Do not edit. The pilot's adapters size the main run; they "
        "are not part of its result. The first gate B and its summary stand as they were.\n\n"
        f"{verdict}\n\n"
        "## Pass@1, %\n\n"
        "0.2 / top-p 0.95, 3 samples a problem, seed 6. `lcb_early` is the 777 problems dated "
        "before 2024-11-07, `lcb` the 226 test problems, `train` A's own training problems.\n\n"
        + table(["Cell", *SETS], pass_rows)
        + "\nThe earlier problems by the form of the program asked for ("
        + ", ".join(style_counts)
        + " problems); every training example is a function problem.\n\n"
        + table(["Cell", *style_names], style_rows)
        + "\n## Spread\n\n"
        + table(
            ["Set", "Problems", "Seed means, %", "Spread of a seed's mean, points",
             "Upper end, 80% interval", "Spread of a problem across seeds, points",
             "Per-problem spread of A minus base, noise removed, points"],
            spread_rows,
        )
        + f"\nFor `lcb` the simulation uses the larger of the pilot's per-problem spread and the "
        f"saved pair's ({100 * math.sqrt(pair_interaction):.1f} points), as the first summary "
        "did.\n\n"
        "## Smallest detectable difference, points\n\n"
        f"Simulated main runs: {first.MAIN_SEEDS} seeds a condition, the planned bootstrap "
        f"(problems paired, seeds inside each model) with {first.SIMULATED_RESAMPLES:,} "
        f"resamples, {first.SIMULATED_EXPERIMENTS} runs a point; the smallest difference with "
        f"{first.POWER:.0%} power, in steps of {GRID_STEP_POINTS} points from 0.7 of the normal "
        "estimate. 18 intervals are registered: six comparisons on each of `lcb_early`, `lcb` "
        "and `held_out`; the table shows the two kinds on each set.\n\n"
        + table(
            ["Comparison", "Set", "Interval", "At the seed spread measured", "At its upper end"],
            detect_rows,
        )
        + f"\nThe first summary's coarse grid gives {coarse_upper:.1f} points for the primary "
        "comparison at the upper end.\n\n"
        "## Budget of the main run\n\n"
        f"{first.MAIN_ADAPTERS} adapters, each trained, evaluated on the test problems at pass@1 "
        "and best of 8, the earlier problems at pass@1, held-out APPS and its training problems; "
        f"base on all; one server for every {first.ADAPTERS_PER_SERVER} adapters.\n\n"
        + table(["Part", "Value"], budget_rows)
    )
    (revised / "summary.md").write_text(text)
    (revised / "sensitivity.json").write_text(json.dumps(parts_by_set, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
