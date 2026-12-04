"""Summarize a latency session and give the break-even in waiting time (design §8.2, §10.1)."""

import argparse
import collections
import dataclasses
import math
import pathlib

import numpy
import yaml

from nacre import analyze, freeze
from nacre.analyze import PLAN
from nacre.data.splits import table
from nacre.pilot_summary import read_jsonl

PAIRS = (("S2", "S1"), ("S2", "S0"), ("S3", "S1"))
RATIOS = (("S1", "S0"), ("S3", "S2"), ("S2", "S0"), ("S3", "S1"))
# Where a query stood among the four that answered its problem.
FIRST, AFTER_OTHER, AFTER_SAME = "first", "after the other model", "after the same model"


def read_rows(session: pathlib.Path) -> dict[str, list[dict]]:
    """The queries of each strategy in the order of the problems."""
    by_strategy = collections.defaultdict(list)
    for row in read_jsonl(session / "latency.jsonl"):
        by_strategy[row["strategy"]].append(row)
    problems = [row["problem_id"] for row in by_strategy["S0"]]
    for strategy in PLAN:
        if [row["problem_id"] for row in by_strategy[strategy]] != problems:
            raise SystemExit(f"{strategy} did not answer the problems S0 answered")
    return dict(by_strategy)


def standing(row: dict) -> str:
    if row["position"] == 0:
        return FIRST
    return AFTER_SAME if row["prompt_seen"] else AFTER_OTHER


@dataclasses.dataclass(frozen=True)
class Histogram:
    """One of the server's histograms, added up over some queries."""

    buckets: dict[str, float]
    total: float
    count: float

    def mean(self, scale: float = 1.0) -> str:
        return f"{scale * self.total / self.count:.1f}" if self.count else ""

    def bucket(self, fraction: float, scale: float = 1.0) -> str:
        """The bounds of the bucket that holds this quantile; the server keeps no finer value."""
        bounds = sorted((float(bound), count) for bound, count in self.buckets.items())
        if not bounds or bounds[-1][1] <= 0:
            return ""
        lower = 0.0
        for upper, count in bounds:
            if count >= fraction * bounds[-1][1]:
                break
            lower = upper
        if math.isinf(upper):
            return f"over {scale * lower:g}"
        return f"{scale * lower:g} to {scale * upper:g}"


def histogram(rows: list[dict], field: str) -> Histogram:
    buckets, total, count = collections.Counter(), 0.0, 0.0
    for row in rows:
        part = row["histograms"].get(field)
        if part is not None:
            buckets.update(part["buckets"])
            total += part["sum"]
            count += part["count"]
    return Histogram(dict(buckets), total, count)


def wait_section(by_strategy: dict[str, list[dict]]) -> str:
    rows = []
    for strategy in PLAN:
        queries = by_strategy[strategy]
        waits = numpy.array([row["wait_seconds"] for row in queries])
        median, high = numpy.percentile(waits, [50, 95])
        tested = [row["public_test_seconds"] for row in queries]
        rows.append(
            [
                strategy,
                len(queries),
                f"{waits.mean():.2f}",
                f"{median:.2f}",
                f"{high:.2f}",
                f"{waits.max():.2f}",
                f"{numpy.mean([row['generation_seconds'] for row in queries]):.2f}",
                "" if None in tested else f"{numpy.mean(tested):.2f}",
                f"{numpy.mean([row['completion_tokens'] for row in queries]):.0f}",
                f"{numpy.mean([row['longest_completion_tokens'] for row in queries]):.0f}",
                sum(row["cut_off"] for row in queries),
            ]
        )
    headers = [
        "Strategy", "Queries", "Wait, mean s", "p50", "p95", "Longest", "Generation, mean s",
        "Public tests, mean s", "Completion tokens per query", "Longest reply, mean tokens",
        "Replies cut off at max_tokens",
    ]  # fmt: skip
    return (
        table(headers, rows)
        + "\nA wait runs from the request to the delivered solution. With 8 samples it holds "
        "the public tests of the candidates and the choice; a single sample is delivered as "
        "it is. One query is in flight at a time.\n"
    )


def ratio_section(by_strategy: dict[str, list[dict]], costs: dict[str, float]) -> str:
    waits = {
        strategy: numpy.array([row["wait_seconds"] for row in by_strategy[strategy]])
        for strategy in PLAN
    }
    bootstrap = analyze.Bootstrap(numpy.arange(len(waits["S0"])))
    rows = []
    for above, below in RATIOS:
        point, resampled = bootstrap.read(
            waits, lambda mean, above=above, below=below: mean[above] / mean[below]
        )
        low, high = analyze.interval(resampled)
        rows.append(
            [
                f"{above} / {below}",
                f"{point:.2f}",
                f"{low:.2f} to {high:.2f}",
                f"{costs[above] / costs[below]:.2f}",
            ]
        )
    headers = ["Ratio", "Mean wait", "95% interval", "GPU-seconds per query, test session"]
    return (
        table(headers, rows)
        + f"\nThe interval resamples the problems of this session {analyze.RESAMPLES:,} times, "
        "paired across strategies. The last column is c(S) of the test session, where the GPU "
        "is kept full.\n"
    )


def server_section(by_strategy: dict[str, list[dict]]) -> str:
    rows = []
    for strategy in PLAN:
        queries = by_strategy[strategy]
        first = histogram(queries, "time_to_first_token")
        between = histogram(queries, "inter_token_latency")
        rows.append(
            [
                strategy,
                f"{first.count:.0f}",
                first.mean(1000),
                first.bucket(0.95, 1000),
                between.mean(1000),
                between.bucket(0.50, 1000),
                between.bucket(0.95, 1000),
            ]
        )
    headers = [
        "Strategy", "First tokens counted", "Time to first token, mean ms", "p95 lies in, ms",
        "Between tokens, mean ms", "p50 lies in, ms", "p95 lies in, ms",
    ]  # fmt: skip
    return (
        table(headers, rows)
        + "\nFrom the server's histograms, read before and after each query. A mean is the "
        "histogram's sum over its count. A percentile is given as the bucket it lies in: the "
        "server keeps nothing finer. The 8 samples of a query are counted one by one.\n"
    )


def order_section(by_strategy: dict[str, list[dict]]) -> str:
    rows = []
    for strategy in PLAN:
        for kind in (FIRST, AFTER_OTHER, AFTER_SAME):
            queries = [row for row in by_strategy[strategy] if standing(row) == kind]
            if not queries:
                continue
            counted = [row for row in queries if row["prefix_cache_queries"]]
            asked = sum(row["prefix_cache_queries"] for row in counted)
            hits = sum(row["prefix_cache_hits"] for row in counted)
            first = histogram(queries, "time_to_first_token")
            rows.append(
                [
                    strategy,
                    kind,
                    len(queries),
                    analyze.percent(hits / asked) if asked else "",
                    first.mean(1000),
                    f"{numpy.mean([row['generation_seconds'] for row in queries]):.2f}",
                ]
            )
    headers = [
        "Strategy", "The query came", "Queries", "Prompt tokens found in the prefix cache",
        "Time to first token, mean ms", "Generation, mean s",
    ]  # fmt: skip
    return (
        table(headers, rows)
        + "\nThe four strategies answer a problem one after another, so a later one may find "
        "the prompt in the server's cache, which a user's new question would not. Each "
        "strategy is first on a quarter of the problems and follows its own model on half. "
        "The groups hold different problems, so their generation times differ for that "
        "reason too.\n"
    )


def break_even_section(
    by_strategy: dict[str, list[dict]], rates: dict, costs: dict[str, float], frozen: dict
) -> str:
    one_time = frozen["one_time_cost"]
    gpu_seconds = sum(one_time[part] for part in analyze.GPU_PARTS)
    wall_seconds = gpu_seconds + one_time["filter_seconds"]
    waits = {
        strategy: float(numpy.mean([row["wait_seconds"] for row in by_strategy[strategy]]))
        for strategy in PLAN
    }
    bootstrap = analyze.Bootstrap(numpy.arange(len(rates["S0"])))
    rows = []
    for trained, other in PAIRS:

        def waiting(rate, trained=trained, other=other):
            return analyze.break_even(
                wall_seconds, rate[trained], waits[trained], rate[other], waits[other]
            )

        def generating(rate, trained=trained, other=other):
            return analyze.break_even(
                gpu_seconds, rate[trained], costs[trained], rate[other], costs[other]
            )

        point, resampled = bootstrap.read(rates, waiting)
        gpu_point, _ = bootstrap.read(rates, generating)
        finite = resampled[numpy.isfinite(resampled)]
        low, high = analyze.interval(finite) if len(finite) else (numpy.inf, numpy.inf)
        days = " / ".join(
            "none" if numpy.isinf(point) else f"{point / rate:,.0f}"
            for rate in analyze.QUERIES_PER_DAY
        )
        rows.append(
            [
                f"{trained} against {other}",
                f"{waits[trained] / rates[trained].mean():.1f}",
                f"{waits[other] / rates[other].mean():.1f}",
                analyze.whole(point),
                f"{analyze.whole(low)} to {analyze.whole(high)}" if len(finite) else "",
                analyze.percent(1 - len(finite) / len(resampled)),
                days,
                analyze.whole(gpu_point),
            ]
        )
    per_day = " / ".join(str(rate) for rate in analyze.QUERIES_PER_DAY)
    headers = [
        "Pair", "Wait per solved problem, first, s", "second, s", "N* queries",
        "95% interval where finite", "Resamples with no finite N*",
        f"Days at {per_day} queries a day", "N* in GPU-seconds, test session",
    ]  # fmt: skip
    return (
        f"One-time wait: {gpu_seconds:.0f} GPU-seconds + {one_time['filter_seconds']:.0f} s of "
        f"filtering = **{wall_seconds:.0f}** s. This is the wait of someone who prepares the "
        "model. Someone who is given the adapter has nothing to pay back: for them only the "
        "waits per solved problem compare.\n\n"
        + table(headers, rows)
        + f"\nPass rates are those of the test session, all {len(rates['S0'])} problems and "
        f"every seed; waits are the means of this session's {len(by_strategy['S0'])} problems "
        "and stay fixed when problems are resampled.\n"
    )


def flag_section(session: pathlib.Path, by_strategy: dict[str, list[dict]]) -> str:
    [record] = read_jsonl(session / "costs.jsonl")
    queries = [row for rows in by_strategy.values() for row in rows]
    unread = sum(row["preemptions"] is None for row in queries)
    preempted = sum(row["preemptions"] or 0 for row in queries)
    return (
        f"Queries whose server counters could not be read: {unread}.\n"
        f"Preemptions: {preempted:.0f}.\n"
        f"GPU readings missed in the session: {record['missed_samples']}.\n"
        f"The session took {record['session_seconds'] / 60:.0f} minutes; GPU utilization "
        f"averaged {record['gpu_utilization_mean_percent']:.0f}%.\n"
    )


def summary(session: pathlib.Path, test_session: pathlib.Path, frozen: dict) -> str:
    by_strategy = read_rows(session)
    cells = analyze.read_cells(test_session, frozen)
    rates = {name: cells[key].per_problem("selected_pass") for name, key in PLAN.items()}
    per_seed = analyze.query_costs(test_session, frozen, cells)
    costs = {name: float(numpy.mean(per_seed[key])) for name, key in PLAN.items()}
    sections = [
        "# Latency summary\n\n"
        "Built by `python -m nacre.latency_summary` from the files of this session, of "
        f"`{test_session.name}` and `configs/frozen.yaml`. Do not edit.\n",
        "## Conditions\n\n```text\n" + (session / "env.txt").read_text() + "```\n",
        "## Wait per query\n\n" + wait_section(by_strategy),
        "## Eight samples against one\n\n" + ratio_section(by_strategy, costs),
        "## The server's view\n\n" + server_section(by_strategy),
        "## Does the order of the strategies matter?\n\n" + order_section(by_strategy),
        "## Break-even in waiting time\n\n"
        + break_even_section(by_strategy, rates, costs, frozen),
        "## Flags\n\n" + flag_section(session, by_strategy),
    ]
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the latency session")
    parser.add_argument("--test-session", required=True, help="directory of the test session")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session)
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    text = summary(session, pathlib.Path(arguments.test_session), frozen)
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
