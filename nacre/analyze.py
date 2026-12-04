"""Build summary.md for the test session: pass rates, the three registered tests, break-even
(design §1, §9, §10)."""

import argparse
import collections
import dataclasses
import itertools
import math
import pathlib

import numpy
import yaml

from nacre import align, freeze, pilot_summary, select
from nacre.data.splits import table
from nacre.eval_dev import DISTILLED
from nacre.execute import TestResult
from nacre.pilot_summary import DIFFICULTIES, read_jsonl
from nacre.serve import BASE_MODEL_NAME

# Design §9.4: problems are resampled, paired across strategies, this many times.
RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
# Design §9.4: two strategies count as equal only if the whole interval is inside this.
EQUIVALENCE_MARGIN = 0.03
# Design §10.4: break-even points are also given in days at these rates.
QUERIES_PER_DAY = (20, 100, 500)
GROUPS = ("single", "multi")
# The registered tests of design §1 name the four strategies of the plan.
PLAN = {
    "S0": (BASE_MODEL_NAME, "single"),
    "S1": (BASE_MODEL_NAME, "multi"),
    "S2": (DISTILLED, "single"),
    "S3": (DISTILLED, "multi"),
}
# Design §8.3: the parts of the one-time cost that are GPU time.
GPU_PARTS = ("sample_seconds", "train_seconds", "dev_seconds", "retry_seconds")
# The line the prompt leaves for the solution; a reply of only this line echoes the prompt.
PLACEHOLDER = "# YOUR CODE HERE"
FAILURE_KINDS = ("pass", "wrong_answer", "runtime", "timeout", "syntax", "no_code")


@dataclasses.dataclass(frozen=True)
class Cell:
    """One model with one way of sampling, over every seed."""

    # One list per seed, each in the order of the problem list.
    selections: list[list[dict]]
    # samples[seed position][problem position] holds that problem's candidates in index order.
    samples: list[list[list[dict]]]
    costs: list[dict]

    def every_sample(self) -> list[dict]:
        return [
            sample for problems in self.samples for candidates in problems for sample in candidates
        ]

    def delivered(self) -> list[dict]:
        """The delivered candidate of every problem and seed."""
        return [
            candidates[selection["selected_index"]]
            for selections, problems in zip(self.selections, self.samples)
            for selection, candidates in zip(selections, problems)
        ]

    def per_problem(self, field: str, expected=True) -> numpy.ndarray:
        """Design §9.1: a problem's value is its mean over the seeds."""
        by_seed = [
            [selection[field] == expected for selection in selections]
            for selections in self.selections
        ]
        return numpy.array(by_seed, dtype=float).mean(axis=0)


def read_cells(session: pathlib.Path, frozen: dict) -> dict[tuple[str, str], Cell]:
    cells = {}
    for model in frozen["test"]["models"]:
        for group in GROUPS:
            selections, samples, costs = [], [], []
            for seed in frozen["sampling"]["seeds"]:
                directory = session / f"{model}-{group}-s{seed}"
                selections.append(read_jsonl(directory / "selections.jsonl"))
                by_problem = collections.defaultdict(list)
                for sample in read_jsonl(directory / "samples.jsonl"):
                    by_problem[sample["problem_id"]].append(sample)
                samples.append(
                    [
                        sorted(
                            by_problem[selection["problem_id"]],
                            key=lambda sample: sample["sample_index"],
                        )
                        for selection in selections[-1]
                    ]
                )
                costs.append(read_jsonl(directory / "costs.jsonl")[0])
            cells[model, group] = Cell(selections, samples, costs)
    return cells


def names(frozen: dict) -> dict[str, tuple[str, str]]:
    """Every strategy of the session under the name the tables use."""
    named = dict(PLAN)
    for model in frozen["test"]["models"]:
        if (model, "single") not in PLAN.values():
            named[f"{model}, 1 sample"] = (model, "single")
            named[f"{model}, 8 samples"] = (model, "multi")
    return named


class Bootstrap:
    """The same resampled problems for every quantity read on one set of problems."""

    def __init__(self, rows: numpy.ndarray):
        generator = numpy.random.default_rng(BOOTSTRAP_SEED)
        self.rows = rows
        self.draws = rows[generator.integers(0, len(rows), size=(RESAMPLES, len(rows)))]

    def read(self, values: dict[str, numpy.ndarray], formula) -> tuple[float, numpy.ndarray]:
        """The formula on the problems' means, and on the means of every resample."""
        # A resample in which a strategy solves nothing gives an infinite cost per solved.
        with numpy.errstate(divide="ignore", invalid="ignore"):
            point = formula({name: series[self.rows].mean() for name, series in values.items()})
            resampled = formula(
                {name: series[self.draws].mean(axis=1) for name, series in values.items()}
            )
        return float(point), numpy.asarray(resampled, dtype=float)


def interval(resampled: numpy.ndarray) -> tuple[float, float]:
    """The 2.5% and 97.5% percentiles of the resampled values."""
    if numpy.isfinite(resampled).all():
        low, high = numpy.percentile(resampled, [2.5, 97.5])
        return float(low), float(high)
    # Infinite values cannot be interpolated between, so each bound is a resampled value.
    # A resample with no value at all counts against both readings.
    undefined = numpy.isnan(resampled)
    lowest_first = numpy.sort(numpy.where(undefined, -numpy.inf, resampled))
    highest_last = numpy.sort(numpy.where(undefined, numpy.inf, resampled))
    last = len(resampled) - 1
    low = lowest_first[math.floor(0.025 * last)]
    high = highest_last[math.ceil(0.975 * last)]
    return float(low), float(high)


def verdict(low: float, high: float, supported_above_zero: bool) -> str:
    """Design §1: an interval that spans zero is read in neither direction."""
    if low > 0:
        return "supported" if supported_above_zero else "refuted"
    if high < 0:
        return "refuted" if supported_above_zero else "supported"
    return "cannot tell"


def equivalence(low: float, high: float) -> str:
    """Design §9.4, for a difference "first minus second"."""
    if low > 0:
        return "the first is higher"
    if high < 0:
        return "the first is lower"
    if -EQUIVALENCE_MARGIN <= low and high <= EQUIVALENCE_MARGIN:
        return "no difference"
    return "cannot tell"


def break_even(one_time: float, trained_rate, trained_cost: float, other_rate, other_cost: float):
    """Design §10.1: N* = C / (a(t) c(u) / a(u) - c(t)); infinite when that is not positive."""
    trained_rate = numpy.asarray(trained_rate, dtype=float)
    other_rate = numpy.asarray(other_rate, dtype=float)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        denominator = trained_rate * other_cost / other_rate - trained_cost
        return numpy.where(denominator > 0, one_time / denominator, numpy.inf)


def best_of(candidates: list[dict], public_results: list[list[str] | None], size: int) -> float:
    """Design §9.3: the pass rate of the selection rule over every subset of that size."""
    as_results = [
        None if results is None else [TestResult(result == "pass", None) for result in results]
        for results in public_results
    ]
    passed = []
    for subset in itertools.combinations(range(len(candidates)), size):
        chosen = select.select([as_results[index] for index in subset]).selected_index
        passed.append(candidates[subset[chosen]]["official_pass"])
    return sum(passed) / len(passed)


def best_of_curve(cell: Cell) -> dict[int, numpy.ndarray]:
    """Per problem, the best-of-n pass rate for every n up to the number of candidates."""
    curve = {}
    for size in range(1, len(cell.samples[0][0]) + 1):
        by_seed = [
            [
                best_of(candidates, selection["public_results"], size)
                for selection, candidates in zip(selections, problems)
            ]
            for selections, problems in zip(cell.selections, cell.samples)
        ]
        curve[size] = numpy.array(by_seed).mean(axis=0)
    return curve


def distinct(cell: Cell, field: str) -> numpy.ndarray:
    """Per problem, how many different values the candidates that hold code have."""
    by_seed = [
        [
            len({sample[field] for sample in candidates if sample["code"] is not None})
            for candidates in problems
        ]
        for problems in cell.samples
    ]
    return numpy.array(by_seed, dtype=float).mean(axis=0)


def query_costs(session: pathlib.Path, frozen: dict, cells: dict) -> dict[tuple[str, str], list]:
    """GPU-seconds per query of each strategy, one value per seed (design §8.2)."""
    costs = {}
    for (model, group), cell in cells.items():
        rows = cell.costs
        if group == "single" and frozen["test"]["single_cost"] == "timing":
            rows = [
                read_jsonl(session / f"{model}-cost-s{seed}" / "costs.jsonl")[0]
                for seed in frozen["sampling"]["seeds"]
            ]
        costs[model, group] = [pilot_summary.seconds_per_request(row) for row in rows]
    return costs


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def points(value: float) -> str:
    return f"{100 * value:+.1f}"


def whole(value: float) -> str:
    return "none" if numpy.isinf(value) else f"{value:,.0f}"


def pass_section(named: dict, cells: dict, difficulty: numpy.ndarray) -> str:
    rows = []
    for name, key in named.items():
        cell = cells[key]
        passed = cell.per_problem("selected_pass")
        by_seed = [
            sum(selection["selected_pass"] for selection in selections) / len(selections)
            for selections in cell.selections
        ]
        delivered = cell.delivered()
        rows.append(
            [
                name,
                percent(passed.mean()),
                *(
                    percent(passed[difficulty == level].mean())
                    if (difficulty == level).any()
                    else ""
                    for level in DIFFICULTIES
                ),
                f"{percent(min(by_seed))} to {percent(max(by_seed))}",
                percent(sum(sample["private_pass"] for sample in delivered) / len(delivered)),
            ]
        )
    counts = ", ".join(f"{(difficulty == level).sum()} {level}" for level in DIFFICULTIES)
    headers = ["Strategy", "a(S)", *DIFFICULTIES, "Lowest to highest seed", "Hidden tests pass"]
    return (
        table(headers, rows)
        + f"\n{len(difficulty)} problems: {counts}. a(S) is the share of problems whose delivered "
        "solution passes every test by the official evaluator; a problem's value is its mean "
        "over the seeds. The last column is our runner's verdict on the hidden tests alone.\n"
    )


def registered_section(rates: dict, costs: dict, difficulty: numpy.ndarray) -> str:
    everything = Bootstrap(numpy.arange(len(difficulty)))
    easier = Bootstrap(numpy.flatnonzero(difficulty != "hard"))

    def seconds(value: float) -> str:
        return f"{value:+.3f}"

    tests = [
        (
            "Premise of H1: a(S1) - a(S0), easy and medium",
            easier,
            lambda rate: rate["S1"] - rate["S0"],
            True,
            points,
        ),
        (
            "H1: (a(S2) - a(S0)) - (a(S1) - a(S0)) / 2, easy and medium",
            easier,
            lambda rate: (rate["S2"] - rate["S0"]) - (rate["S1"] - rate["S0"]) / 2,
            True,
            points,
        ),
        (
            "H2: c(S1) / a(S1) - c(S2) / a(S2), GPU-seconds per solved problem",
            everything,
            lambda rate: costs["S1"] / rate["S1"] - costs["S2"] / rate["S2"],
            True,
            seconds,
        ),
        (
            "H3: (a(S3) - a(S2)) - (a(S1) - a(S0))",
            everything,
            lambda rate: (rate["S3"] - rate["S2"]) - (rate["S1"] - rate["S0"]),
            False,
            points,
        ),
    ]
    rows, without_value = [], 0
    for name, bootstrap, formula, supported_above_zero, shown in tests:
        point, resampled = bootstrap.read(rates, formula)
        low, high = interval(resampled)
        reading = verdict(low, high, supported_above_zero)
        rows.append([name, shown(point), f"{shown(low)} to {shown(high)}", reading])
        without_value += int((~numpy.isfinite(resampled)).sum())
    if rows[0][-1] == "supported":
        rows[0][-1] = "holds"
    else:
        rows[0][-1] = "does not hold: H1 cannot be tested"
        rows[1][-1] = "not tested: the premise does not hold"
    text = (
        table(["Quantity", "Estimate", "95% interval", "Reading"], rows)
        + f"\nPass rates are in points. Problems are resampled {RESAMPLES:,} times, paired across "
        "strategies; a cost is one number per strategy and stays fixed. These are the only "
        "registered tests, and they are not corrected for being three.\n"
    )
    if without_value:
        text += (
            f"\nIn {without_value:,} resamples S1 or S2 solves nothing, so the cost of a solved "
            "problem is infinite. Where both solve nothing the difference has no value and "
            "counts at both ends of the interval.\n"
        )
    return text


def cost_section(named: dict, cells: dict, per_seed: dict, frozen: dict) -> str:
    rows = []
    for name, key in named.items():
        cell, seconds = cells[key], per_seed[key]
        tokens = sum(cost["completion_tokens"] for cost in cell.costs)
        queries = sum(cost["problems"] for cost in cell.costs)
        public = [cost["public_test_seconds"] for cost in cell.costs]
        rows.append(
            [
                name,
                *(f"{value:.3f}" for value in seconds),
                f"{numpy.mean(seconds):.3f}",
                f"{tokens / queries:.0f}",
                "" if None in public else f"{sum(public) / queries:.3f}",
                f"{sum(cost['preemptions'] or 0 for cost in cell.costs):.0f}",
            ]
        )
    seeds = [f"Seed {seed}" for seed in frozen["sampling"]["seeds"]]
    if frozen["test"]["single_cost"] == "timing":
        source = (
            f"timing-only jobs that send the problems {frozen['test']['cost_passes']} times, "
            "because a job of test size does not keep the GPU full"
        )
    else:
        source = "the scored jobs themselves"
    headers = [
        "Strategy", *seeds, "c(S), mean", "Completion tokens per query",
        "Public tests, s per query", "Preemptions in the scored jobs",
    ]  # fmt: skip
    return (
        table(headers, rows)
        + f"\nc(S) is GPU-seconds of generation per query. For one sample it comes from {source}; "
        "for 8 samples from the scored jobs. Running the public tests is CPU time, not in c(S).\n"
    )


def break_even_section(rates: dict, costs: dict, frozen: dict) -> str:
    one_time = frozen["one_time_cost"]
    gpu_seconds = sum(one_time[part] for part in GPU_PARTS)
    bootstrap = Bootstrap(numpy.arange(len(rates["S0"])))
    rows = []
    for trained, other in (("S2", "S1"), ("S2", "S0"), ("S3", "S1")):

        def formula(rate, trained=trained, other=other):
            return break_even(
                gpu_seconds, rate[trained], costs[trained], rate[other], costs[other]
            )

        point, resampled = bootstrap.read(rates, formula)
        finite = resampled[numpy.isfinite(resampled)]
        low, high = interval(finite) if len(finite) else (numpy.inf, numpy.inf)
        days = " / ".join(
            "none" if numpy.isinf(point) else f"{point / rate:,.0f}" for rate in QUERIES_PER_DAY
        )
        rows.append(
            [
                f"{trained} against {other}",
                f"{costs[trained] / rates[trained].mean():.2f}",
                f"{costs[other] / rates[other].mean():.2f}",
                whole(point),
                f"{whole(low)} to {whole(high)}" if len(finite) else "",
                percent(1 - len(finite) / len(resampled)),
                days,
            ]
        )
    per_day = " / ".join(str(rate) for rate in QUERIES_PER_DAY)
    headers = [
        "Pair", "GPU-s per solved, first", "GPU-s per solved, second", "N* queries",
        "95% interval where finite", "Resamples with no finite N*",
        f"Days at {per_day} queries a day",
    ]  # fmt: skip
    return (
        f"One-time cost C in GPU-seconds: {one_time['sample_seconds']:.0f} sampling + "
        f"{one_time['train_seconds']:.0f} training + {one_time['dev_seconds']:.0f} dev check + "
        f"{one_time['retry_seconds']:.0f} retraining = **{gpu_seconds:.0f}**. Filtering took "
        f"{one_time['filter_seconds']:.0f} s of CPU wall time; it enters only the wait-time view."
        "\n\n"
        + table(headers, rows)
        + "\nThe three pairs are read together (design §10.1): a finite N* against S1 means "
        "little if S0 is as cheap per solved problem as S2.\n"
    )


def equal_accuracy(base: dict[int, float], target: float, costs: dict, gpu_seconds: float) -> str:
    """Design §10.2: how many samples of the base model match a(S2), and what that costs."""
    sizes = sorted(base)
    fewest, most = sizes[0], sizes[-1]

    def base_cost(size: int) -> float:
        share = (size - fewest) / (most - fewest)
        return costs["S0"] + share * (costs["S1"] - costs["S0"])

    reaching = [size for size in sizes if base[size] >= target]
    if not reaching:
        bound = gpu_seconds / (base_cost(most) - costs["S2"])
        return (
            f"The base model does not reach a(S2) = {percent(target)} with {most} samples: "
            f"n_eq > {most}. With n = {most} the break-even is at most {bound:,.0f} queries."
        )
    if reaching[0] == fewest:
        return (
            f"One sample of the base model at this temperature reaches a(S2) = {percent(target)}: "
            "distillation brought no gain that sampling could be traded for."
        )
    saved = base_cost(reaching[0]) - costs["S2"]
    queries = "no number of" if saved <= 0 else f"{gpu_seconds / saved:,.0f}"
    return (
        f"The base model needs n_eq = {reaching[0]} samples to reach a(S2) = {percent(target)}. "
        f"That costs {base_cost(reaching[0]):.3f} GPU-seconds per query by linear interpolation "
        f"between c(S0) and c(S1); against c(S2) = {costs['S2']:.3f} the break-even is at "
        f"{queries} queries."
    )


def curve_section(curves: dict, target: float, costs: dict, frozen: dict) -> str:
    sizes = sorted(curves[BASE_MODEL_NAME])
    rows = [
        [model, *(percent(curve[size].mean()) for size in sizes)]
        for model, curve in curves.items()
    ]
    base = {size: curves[BASE_MODEL_NAME][size].mean() for size in sizes}
    gpu_seconds = sum(frozen["one_time_cost"][part] for part in GPU_PARTS)
    return (
        table(["Model", *(f"n = {size}" for size in sizes)], rows)
        + "\nEvery subset of n of the 8 candidates, one chosen by the rule, at temperature "
        f"{frozen['sampling']['multi']['temperature']}. "
        + equal_accuracy(base, target, costs, gpu_seconds)
        + "\n"
    )


def selection_section(cells: dict, frozen: dict) -> str:
    rows = []
    for model in frozen["test"]["models"]:
        cell = cells[model, "multi"]
        delivered = cell.per_problem("selected_pass").mean()
        oracle = cell.per_problem("oracle_pass").mean()
        passing_public = [sample for sample in cell.every_sample() if sample["public_pass_all"]]
        overfit = sum(not sample["private_pass"] for sample in passing_public)
        rows.append(
            [
                model,
                percent(delivered),
                percent(oracle),
                points(oracle - delivered),
                f"{delivered / oracle:.2f}" if oracle else "",
                f"{overfit} of {len(passing_public)}",
                percent(1 - cell.per_problem("branch", "all_pass").mean()),
            ]
        )
    headers = [
        "Model, 8 samples", "Delivered passes", "Any candidate passes", "Selection loss, points",
        "Selection efficiency", "Candidates passing all public tests but not the hidden ones",
        "Problems where no candidate passes all public tests",
    ]  # fmt: skip
    return table(headers, rows)


def diversity_section(cells: dict, curves: dict, frozen: dict) -> str:
    measures = {}
    for model in frozen["test"]["models"]:
        cell, curve = cells[model, "multi"], curves[model]
        measures[model] = {
            "Distinct programs of 8": distinct(cell, "code_hash"),
            "Distinct test outcomes of 8": distinct(cell, "test_vector"),
            "Best of 8 minus best of 1, points": 100 * (curve[max(curve)] - curve[min(curve)]),
        }
    bootstrap = Bootstrap(numpy.arange(len(curves[BASE_MODEL_NAME][1])))
    rows = []
    for measure in measures[BASE_MODEL_NAME]:
        values = {model: measures[model][measure] for model in measures}
        point, resampled = bootstrap.read(
            values, lambda mean: mean[DISTILLED] - mean[BASE_MODEL_NAME]
        )
        low, high = interval(resampled)
        rows.append(
            [
                measure,
                *(f"{series.mean():.2f}" for series in values.values()),
                f"{point:+.2f}",
                f"{low:+.2f} to {high:+.2f}",
            ]
        )
    headers = ["Mean per problem", *measures, "distilled minus base", "95% interval"]
    return (
        table(headers, rows)
        + "\nDescriptive: the registered test of H3 is in the table of registered tests. "
        "All models are sampled at the same temperature here.\n"
    )


def control_section(rates: dict, frozen: dict) -> str:
    bootstrap = Bootstrap(numpy.arange(len(rates["S0"])))
    rows = []
    for model, record in frozen["adapters"].items():
        if model == DISTILLED:
            continue
        for plan_name, label in (("S2", "1 sample"), ("S3", "8 samples")):
            control = f"{model}, {label}"

            def difference(rate, plan_name=plan_name, control=control):
                return rate[plan_name] - rate[control]

            point, resampled = bootstrap.read(rates, difference)
            low, high = interval(resampled)
            rows.append(
                [
                    f"{plan_name} minus {control}",
                    record["role"],
                    points(point),
                    f"{points(low)} to {points(high)}",
                    equivalence(low, high),
                ]
            )
    return (
        table(["Difference, points", "The control is", "Estimate", "95% interval", "Reading"], rows)
        + f'\n"No difference" needs the whole interval inside ±{100 * EQUIVALENCE_MARGIN:.0f} '
        "points (design §9.4).\n"
    )


def decomposition_section(cells: dict, costs: dict) -> str:
    rows = []
    for name in ("S1", "S3"):
        cell = cells[PLAN[name]]
        delivered = cell.per_problem("selected_pass").mean()
        oracle = cell.per_problem("oracle_pass").mean()
        rows.append(
            [
                name,
                percent(oracle),
                f"{delivered / oracle:.2f}" if oracle else "",
                f"{costs[name]:.3f}",
                f"{costs[name] / delivered:.2f}" if delivered else "",
            ]
        )
    headers = [
        "Strategy", "A candidate passes", "Share of those delivered", "c(S)", "GPU-s per solved"
    ]
    return table(headers, rows)


def failure_section(named: dict, cells: dict) -> str:
    rows = []
    for name, key in named.items():
        found = collections.Counter(
            "pass" if sample["official_pass"] else (sample["failure_type"] or "other")
            for sample in cells[key].delivered()
        )
        listed = [found[kind] for kind in FAILURE_KINDS]
        rows.append([name, *listed, sum(found.values()) - sum(listed)])
    return table(["Delivered solutions", *FAILURE_KINDS, "other"], rows)


def reply_section(named: dict, cells: dict) -> str:
    rows = []
    for name, key in named.items():
        samples = cells[key].every_sample()
        tokens = [sample["completion_tokens"] for sample in samples]
        rows.append(
            [
                name,
                len(samples),
                sum(sample["code"] is None for sample in samples),
                sum(sample["finish_reason"] == "length" for sample in samples),
                sum((sample["code"] or "").strip() == PLACEHOLDER for sample in samples),
                f"{numpy.mean(tokens):.0f} / {numpy.median(tokens):.0f} / {max(tokens)}",
            ]
        )
    headers = [
        "Strategy", "Samples", "Without code", "Cut off at max_tokens",
        "Only the prompt's placeholder line", "Completion tokens: mean / median / max",
    ]  # fmt: skip
    return table(headers, rows)


def flag_section(session: pathlib.Path) -> str:
    _, costs = pilot_summary.read_costs(session)
    missed = [run_id for run_id, cost in costs.items() if cost["missed_samples"]]
    preempted = [
        f"{run_id} ({cost['preemptions']:.0f})"
        for run_id, cost in costs.items()
        if cost["preemptions"]
    ]
    return (
        "Jobs that missed GPU or server readings: " + (", ".join(missed) or "none") + ".\n"
        "Jobs with preemptions: " + (", ".join(preempted) or "none") + ".\n"
    )


def summary(session: pathlib.Path, frozen: dict) -> str:
    cells = read_cells(session, frozen)
    named = names(frozen)
    first_seed = cells[PLAN["S0"]].samples[0]
    difficulty = numpy.array([candidates[0]["difficulty"] for candidates in first_seed])
    rates = {name: cells[key].per_problem("selected_pass") for name, key in named.items()}
    per_seed = query_costs(session, frozen, cells)
    costs = {name: float(numpy.mean(per_seed[key])) for name, key in named.items()}
    curves = {model: best_of_curve(cells[model, "multi"]) for model in frozen["test"]["models"]}
    decided = frozen["decided_from"]
    sections = [
        "# Test summary\n\n"
        "Built by `python -m nacre.analyze` from the files of this session and "
        "`configs/frozen.yaml`. Do not edit.\n",
        "## Conditions\n\n```text\n"
        + (session / "env.txt").read_text()
        + f"frozen from: {decided['pilot']}, {decided['eval_dev']}, {decided['timing']}, "
        f"{decided['distill']}\n```\n",
        "## Pass rates\n\n" + pass_section(named, cells, difficulty),
        "## Registered tests\n\n" + registered_section(rates, costs, difficulty),
        "## Cost per query\n\n" + cost_section(named, cells, per_seed, frozen),
        "## Break-even in GPU-seconds\n\n" + break_even_section(rates, costs, frozen),
        "## Best of n, and how many samples match the distilled model\n\n"
        + curve_section(curves, rates["S2"].mean(), costs, frozen),
        "## Selection by the public tests\n\n" + selection_section(cells, frozen),
        "## Diversity of the 8 candidates\n\n" + diversity_section(cells, curves, frozen),
        "## Controls\n\n" + control_section(rates, frozen),
        "## Where the cost of a solved problem comes from\n\n"
        + decomposition_section(cells, costs),
        "## Failure types of the delivered solutions\n\n" + failure_section(named, cells),
        "## Replies\n\n" + reply_section(named, cells),
        "## Agreement of the two evaluators\n\n"
        + align.summary(read_jsonl(session / "comparisons.jsonl"), unexplained="unexplained"),
        "## Flags\n\n" + flag_section(session),
    ]
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the test session")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session)
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    text = summary(session, frozen)
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
