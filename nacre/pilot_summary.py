"""Build summary.md for a pilot session from the files in its directory (design §12)."""

import argparse
import collections
import json
import pathlib
import statistics

from nacre import align, extract
from nacre.data.splits import table

# Design §12: outside this range the main experiment could hardly tell the strategies apart.
READABLE_PASS_RATE = (0.10, 0.80)
# Per-request cost of a short and a long single-sample job may differ by this much.
FILL_TOLERANCE = 0.10
# A higher concurrency this close to the best throughput is taken instead of the best.
TIE_TOLERANCE = 0.03
OFFICIAL_STOP = "###"
# A job's time up to this share of its tokens is shown beside its whole time.
BUSY_SHARE = 0.95
DIFFICULTIES = ("easy", "medium", "hard")


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def tokens_per_second(cost: dict) -> float:
    return cost["completion_tokens"] / cost["generation_seconds"]


def seconds_per_request(cost: dict) -> float:
    return cost["generation_seconds"] / cost["problems"]


def official_stop_changes_code(response_text: str) -> bool:
    """Whether cutting the reply at lcb_runner's stop sequence would change the extracted code."""
    cut = response_text.split(OFFICIAL_STOP, 1)[0]
    return extract.extract_code(cut) != extract.extract_code(response_text)


def choose_concurrency(rounds_by_concurrency: dict[int, list[dict]]) -> int | None:
    """The largest concurrency without preemption whose median throughput is at the top.

    None when every concurrency had a preemption in some round.
    """
    medians = {
        sequences: statistics.median(tokens_per_second(cost) for cost in costs)
        for sequences, costs in rounds_by_concurrency.items()
        if all(cost["preemptions"] == 0 for cost in costs)
    }
    if not medians:
        return None
    best = max(medians.values())
    return max(
        sequences for sequences, median in medians.items() if median >= (1 - TIE_TOLERANCE) * best
    )


def fill_ratio(once: list[dict], many: list[dict]) -> float:
    """Median seconds per request of the one-pass job over that of the many-pass job."""
    return statistics.median(map(seconds_per_request, once)) / statistics.median(
        map(seconds_per_request, many)
    )


def fill_differs(ratio: float) -> bool:
    return ratio > 1 + FILL_TOLERANCE or ratio < 1 / (1 + FILL_TOLERANCE)


def pass_rows(session: pathlib.Path, run_ids: list[str]) -> list[list]:
    rows = []
    for run_id in run_ids:
        selections = read_jsonl(session / run_id / "selections.jsonl")
        samples = read_jsonl(session / run_id / "samples.jsonl")
        difficulty = {sample["problem_id"]: sample["difficulty"] for sample in samples}
        passed = collections.Counter(
            difficulty[selection["problem_id"]]
            for selection in selections
            if selection["selected_pass"]
        )
        total = collections.Counter(difficulty[selection["problem_id"]] for selection in selections)
        branches = collections.Counter(selection["branch"] for selection in selections)
        delivered = sum(selection["selected_pass"] for selection in selections)
        rows.append(
            [
                run_id,
                len(selections),
                f"{delivered} ({delivered / len(selections):.1%})",
                sum(selection["oracle_pass"] for selection in selections),
                *(f"{passed[level]} of {total[level]}" for level in DIFFICULTIES),
                f"{sum(sample['official_pass'] for sample in samples)} of {len(samples)}",
                f"{branches['all_pass']} / {branches['most_pass']} / {branches['none']}",
            ]
        )
    return rows


def reply_rows(session: pathlib.Path, run_ids: list[str]) -> list[list]:
    rows = []
    for run_id in run_ids:
        samples = read_jsonl(session / run_id / "samples.jsonl")
        texts = [sample["response_text"] for sample in samples]
        tokens = [sample["completion_tokens"] for sample in samples]
        rows.append(
            [
                run_id,
                len(samples),
                sum(sample["code"] is None for sample in samples),
                sum(sample["finish_reason"] == "length" for sample in samples),
                sum(sum(extract.FENCE in line for line in text.split("\n")) != 2 for text in texts),
                sum(OFFICIAL_STOP in text for text in texts),
                sum(official_stop_changes_code(text) for text in texts),
                f"{statistics.mean(tokens):.0f} / {statistics.median(tokens):.0f} / {max(tokens)}",
            ]
        )
    return rows


def seconds_to_share_of_tokens(series: list[dict], share: float) -> float | None:
    """When the given share of a job's tokens had been generated, from its per-second rows.

    The rest of the job's time is its tail: a few long replies with the GPU nearly idle.
    """
    totals = [
        (row["seconds"], row["server_generation_tokens"])
        for row in series
        if row.get("server_generation_tokens") is not None
    ]
    if len(totals) < 2 or totals[-1][1] <= totals[0][1]:
        return None
    wanted = totals[0][1] + share * (totals[-1][1] - totals[0][1])
    return next(seconds for seconds, total in totals if total >= wanted)


def shown(value: float | None, pattern: str) -> str:
    """A reading that was missed leaves its cell empty."""
    return "" if value is None else format(value, pattern)


def timing_row(run_id: str, passes: int, cost: dict, series: list[dict]) -> list:
    hit_share = None
    if cost["prefix_cache_hits"] is not None and cost["prefix_cache_queries"]:
        hit_share = cost["prefix_cache_hits"] / cost["prefix_cache_queries"]
    return [
        run_id,
        f"{cost['problems']} x {cost['samples_per_problem']}",
        passes,
        cost["concurrent_sequences"],
        f"{cost['generation_seconds']:.1f}",
        shown(seconds_to_share_of_tokens(series, BUSY_SHARE), ".0f"),
        f"{seconds_per_request(cost):.3f}",
        cost["completion_tokens"],
        f"{tokens_per_second(cost):.0f}",
        shown(cost["kv_cache_usage_peak"], ".2f"),
        shown(cost["preemptions"], ".0f"),
        shown(cost["requests_running_mean"], ".0f"),
        shown(cost["requests_waiting_mean"], ".0f"),
        shown(hit_share, ".0%"),
        shown(cost["gpu_utilization_mean_percent"], ".0f"),
        shown(cost["energy_watt_hours"], ".2f"),
        shown(cost["public_test_seconds"], ".0f"),
        cost["missed_samples"],
    ]


def timing_groups(jobs: list[dict], costs: dict[str, dict]) -> dict[str, dict[str, list[dict]]]:
    """Cost rows of the timing jobs as groups[group][shape], one row per round.

    A timing job is named r<round>-<group>-c<concurrency>; the group is once, single or multi.
    Sessions up to 2026-12-04 have one one-pass job instead, r<round>-single-once.
    """
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for entry in jobs:
        if not entry["scored"] and entry["run_id"] in costs:
            _, group, shape = entry["run_id"].split("-")
            groups[group][shape].append(costs[entry["run_id"]])
    return groups


def by_concurrency(shapes: dict[str, list[dict]]) -> dict[int, list[dict]]:
    return {int(shape[1:]): rows for shape, rows in shapes.items() if shape != "once"}


def concurrency_section(group: str, rounds_by_concurrency: dict[int, list[dict]]) -> str:
    rounds = max(len(costs) for costs in rounds_by_concurrency.values())
    rows = []
    for sequences, costs in sorted(rounds_by_concurrency.items()):
        rates = [tokens_per_second(cost) for cost in costs]
        rows.append(
            [
                sequences,
                *(f"{rate:.0f}" for rate in rates),
                f"{statistics.median(rates):.0f}",
                f"{sum(cost['preemptions'] or 0 for cost in costs):.0f}",
                shown(max((cost["kv_cache_usage_peak"] or 0 for cost in costs)), ".2f"),
            ]
        )
    headers = ["Concurrent sequences", *(f"Round {index + 1}" for index in range(rounds))]
    headers += ["Median tokens/s", "Preemptions, all rounds", "KV cache peak"]
    return table(headers, rows) + "\n" + concurrency_outcome(group, rounds_by_concurrency) + "\n"


def concurrency_outcome(group: str, rounds_by_concurrency: dict[int, list[dict]]) -> str:
    chosen = choose_concurrency(rounds_by_concurrency)
    if chosen is None:
        return f"Every concurrency tried for {group} jobs had a preemption; none is chosen."
    return f"By the rule, {group} jobs run with **{chosen}** concurrent sequences."


def fill_outcome(groups: dict[str, dict[str, list[dict]]]) -> str:
    chosen = choose_concurrency(by_concurrency(groups["single"]))
    if chosen is None:
        return "No concurrency is chosen for single-sample jobs, so the comparison is not made."
    once, many = groups["once"].get(f"c{chosen}"), groups["single"][f"c{chosen}"]
    if once is None:
        # At another concurrency the ratio would mix job length with concurrency.
        return (
            f"This session has no one-pass job at {chosen} concurrent sequences, the "
            "concurrency chosen for single-sample jobs, so the comparison is not made."
        )
    ratio = fill_ratio(once, many)
    if fill_differs(ratio):
        reading = (
            "more than the tolerance, so single-sample cost on the test split comes from "
            "timing-only jobs with as many sequences as an 8-sample job"
        )
    else:
        reading = "within the tolerance, so single-sample cost comes from the scored jobs"

    def values(costs: list[dict]) -> str:
        return ", ".join(f"{seconds_per_request(cost):.3f}" for cost in costs)

    return (
        f"Seconds per request with one pass over the problems: {values(once)}. "
        f"With several passes at {chosen} concurrent sequences: {values(many)}. "
        f"Ratio of the medians: **{ratio:.2f}**, {reading} (tolerance {FILL_TOLERANCE:.0%})."
    )


def read_costs(session: pathlib.Path) -> tuple[list[dict], dict[str, dict]]:
    """A session's job list and the cost row of each job."""
    jobs = json.loads((session / "jobs.json").read_text())
    costs = {
        entry["run_id"]: read_jsonl(session / entry["run_id"] / "costs.jsonl")[0] for entry in jobs
    }
    return jobs, costs


def timing_choices(session: pathlib.Path) -> dict:
    """What a timing session decides: each kind's concurrency, and the short-to-long ratio."""
    jobs, costs = read_costs(session)
    groups = timing_groups(jobs, costs)
    single = choose_concurrency(by_concurrency(groups["single"]))
    once = groups["once"].get(f"c{single}")
    return {
        "single": single,
        "multi": choose_concurrency(by_concurrency(groups["multi"])),
        "fill_ratio": None if once is None else fill_ratio(once, groups["single"][f"c{single}"]),
        "missed_readings": sum(cost["missed_samples"] for cost in costs.values()),
    }


def flag_section(jobs: list[dict], costs: dict[str, dict]) -> str:
    flagged = [run_id for run_id, cost in costs.items() if cost["missed_samples"]]
    if not flagged:
        return "No job missed a GPU or server reading.\n"
    kept = {run_id: cost for run_id, cost in costs.items() if run_id not in flagged}
    groups = timing_groups(jobs, kept)
    return (
        "Jobs that missed GPU or server readings; they stay in the tables above: "
        + ", ".join(flagged)
        + ".\n\nWithout them: "
        + concurrency_outcome("single-sample", by_concurrency(groups["single"]))
        + " "
        + concurrency_outcome("8-sample", by_concurrency(groups["multi"]))
        + " "
        + fill_outcome(groups)
        + "\n"
    )


def summary(session: pathlib.Path) -> str:
    jobs, costs = read_costs(session)
    passes = {entry["run_id"]: entry["passes"] for entry in jobs}
    scored = [entry["run_id"] for entry in jobs if entry["scored"]]
    first_config = json.loads((session / jobs[0]["run_id"] / "config.json").read_text())
    groups = timing_groups(jobs, costs)

    sections = [
        "# Pilot summary\n\n"
        "Built by `python -m nacre.pilot_summary` from the files of this session. Do not edit.\n",
        "## Conditions\n\n```text\n"
        + (session / "env.txt").read_text()
        + f"server: {' '.join(first_config['server_command'])}\n"
        + f"cache: {first_config['cache_config']}\n```\n",
    ]
    if scored:
        sections += scored_sections(session, scored, costs)
    else:
        sections.append("This session has timing jobs only; nothing was scored.\n")
    sections += [
        "## Every job, in the order it ran\n\n"
        + table(
            [
                "Job", "Requests x samples", "Passes", "Concurrent sequences", "Generation s",
                f"s to {BUSY_SHARE:.0%} of tokens", "s per request", "Completion tokens",
                "Tokens/s", "KV cache peak", "Preemptions",
                "Sequences running, mean", "Sequences waiting, mean", "Prefix cache hits",
                "GPU utilization %", "Wh", "Public tests s", "Missed readings",
            ],  # fmt: skip
            [
                timing_row(
                    run_id, passes[run_id], cost, read_jsonl(session / run_id / "metrics_ts.jsonl")
                )
                for run_id, cost in costs.items()
            ],
        ),
        "## Concurrency of single-sample jobs\n\n"
        + concurrency_section("single-sample", by_concurrency(groups["single"])),
        "## Concurrency of 8-sample jobs\n\n"
        + concurrency_section("8-sample", by_concurrency(groups["multi"])),
        "## Does a short single-sample job cost the same per request as a long one?\n\n"
        + fill_outcome(groups)
        + "\n",
        "## Flags\n\n" + flag_section(jobs, costs),
    ]
    return "\n".join(sections)


def scored_sections(session: pathlib.Path, scored: list[str], costs: dict[str, dict]) -> list[str]:
    [single_scored] = [run_id for run_id in scored if costs[run_id]["group"] == "single"]
    selections = read_jsonl(session / single_scored / "selections.jsonl")
    single_rate = sum(selection["selected_pass"] for selection in selections) / len(selections)
    low, high = READABLE_PASS_RATE
    position = "inside" if low <= single_rate <= high else "OUTSIDE"
    return [
        "## Pass rates of the scored jobs\n\n"
        + table(
            [
                "Job", "Problems", "Delivered solution passes", "Any candidate passes",
                *DIFFICULTIES, "Samples that pass", "all_pass / most_pass / none",
            ],  # fmt: skip
            pass_rows(session, scored),
        )
        + f"\nThe single-sample pass rate, {single_rate:.1%}, is {position} the readable range "
        f"of {low:.0%} to {high:.0%}.\n",
        "## Replies of the scored jobs\n\n"
        + table(
            [
                "Job", "Samples", "Without code", "Cut off at max_tokens", "Fence lines not two",
                f"Contain {OFFICIAL_STOP}", f"Code changes if cut at {OFFICIAL_STOP}",
                "Completion tokens: mean / median / max",
            ],  # fmt: skip
            reply_rows(session, scored),
        ),
        "## Agreement of the two evaluators on the scored samples\n\n"
        + align.summary(read_jsonl(session / "comparisons.jsonl")),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the pilot session")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session)
    text = summary(session)
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
