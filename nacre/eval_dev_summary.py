"""Build summary.md for a dev-evaluation session: keep or retrain, and T8 (design §7.4, §5.2)."""

import argparse
import collections
import dataclasses
import json
import pathlib

from nacre import align, pilot_summary
from nacre.data.splits import table
from nacre.eval_dev import CONTROL, DISTILLED
from nacre.pilot_summary import read_jsonl

# Design §7.4: the distilled model may be this far below the base model on dev and still stay.
KEEP_MARGIN = 0.03


def pass_rate(selection_files: list[pathlib.Path]) -> float:
    """a(S): per problem the mean over seeds of "the delivered solution passes", then the mean."""
    by_problem = collections.defaultdict(list)
    for path in selection_files:
        for selection in read_jsonl(path):
            by_problem[selection["problem_id"]].append(selection["selected_pass"])
    return sum(sum(passed) / len(passed) for passed in by_problem.values()) / len(by_problem)


def keeps(distilled_rate: float, base_rate: float) -> bool:
    return distilled_rate >= base_rate - KEEP_MARGIN


def choose_temperature(base: dict[float, float], distilled: dict[float, float]) -> float:
    """The temperature with the highest mean of the two models' rates; a tie goes to the lower."""
    means = {temperature: (base[temperature] + distilled[temperature]) / 2 for temperature in base}
    best = max(means.values())
    return min(temperature for temperature, mean in means.items() if mean == best)


def best_temperature(rates: dict[float, float]) -> float:
    return min(temperature for temperature, rate in rates.items() if rate == max(rates.values()))


@dataclasses.dataclass(frozen=True)
class Decisions:
    """The dev pass rates the two rules read; the summary prints them and the freeze uses them."""

    base_rate: float
    distilled_rate: float
    control_rate: float
    base_by_temperature: dict[float, float]
    distilled_by_temperature: dict[float, float]
    # T_dev: the GPU-seconds of the distilled model's single-sample jobs.
    dev_seconds: float

    @property
    def kept(self) -> bool:
        return keeps(self.distilled_rate, self.base_rate)

    @property
    def temperature(self) -> float:
        return choose_temperature(self.base_by_temperature, self.distilled_by_temperature)


def decisions(session: pathlib.Path, pilot_session: pathlib.Path) -> Decisions:
    jobs = [entry["run_id"] for entry in json.loads((session / "jobs.json").read_text())]
    costs = {run_id: read_jsonl(session / run_id / "costs.jsonl")[0] for run_id in jobs}

    def selections(run_ids: list[str], directory: pathlib.Path = session) -> list[pathlib.Path]:
        return [directory / run_id / "selections.jsonl" for run_id in run_ids]

    def single(model: str) -> list[str]:
        return [run_id for run_id in jobs if run_id.startswith(f"{model}-single-")]

    multi = [run_id for run_id in jobs if run_id.startswith(f"{DISTILLED}-multi-")]
    distilled_by_temperature = {
        costs[run_id]["temperature"]: pass_rate(selections([run_id])) for run_id in multi
    }
    return Decisions(
        base_rate=pass_rate(selections(["s0"], pilot_session) + selections(single("base"))),
        distilled_rate=pass_rate(selections(single(DISTILLED))),
        control_rate=pass_rate(selections(single(CONTROL))),
        base_by_temperature={
            temperature: pass_rate(selections([f"s1-t{temperature}"], pilot_session))
            for temperature in distilled_by_temperature
        },
        distilled_by_temperature=distilled_by_temperature,
        dev_seconds=sum(costs[run_id]["generation_seconds"] for run_id in single(DISTILLED)),
    )


def summary(session: pathlib.Path, pilot_session: pathlib.Path) -> str:
    jobs = [entry["run_id"] for entry in json.loads((session / "jobs.json").read_text())]
    found = decisions(session, pilot_session)
    base_rate, distilled_rate = found.base_rate, found.distilled_rate
    control_rate, dev_seconds = found.control_rate, found.dev_seconds
    base_by_temperature = found.base_by_temperature
    distilled_by_temperature = found.distilled_by_temperature
    temperatures = list(distilled_by_temperature)
    chosen = found.temperature
    verdict = (
        "the distilled model is kept"
        if found.kept
        else "design §7.4 allows one retraining with half the learning rate"
    )
    temperature_rows = [
        [
            temperature,
            f"{base_by_temperature[temperature]:.1%}",
            f"{distilled_by_temperature[temperature]:.1%}",
            f"{(base_by_temperature[temperature] + distilled_by_temperature[temperature]) / 2:.1%}",
        ]
        for temperature in temperatures
    ]
    pass_headers = [
        "Job", "Problems", "Delivered solution passes", "Any candidate passes",
        *pilot_summary.DIFFICULTIES, "Samples that pass", "all_pass / most_pass / none",
    ]  # fmt: skip
    reply_headers = [
        "Job", "Samples", "Without code", "Cut off at max_tokens", "Fence lines not two",
        f"Contain {pilot_summary.OFFICIAL_STOP}",
        f"Code changes if cut at {pilot_summary.OFFICIAL_STOP}",
        "Completion tokens: mean / median / max",
    ]  # fmt: skip
    return "\n".join(
        [
            "# Dev evaluation summary\n\n"
            "Built by `python -m nacre.eval_dev_summary` from this session and the pilot "
            f"session `{pilot_session.name}`. Do not edit.\n",
            "## Conditions\n\n```text\n" + (session / "env.txt").read_text() + "```\n",
            "## Keep or retrain\n\n"
            + table(
                ["Model, one sample, 3 seeds", "Pass rate on dev"],
                [
                    ["base (S0)", f"{base_rate:.1%}"],
                    ["distilled (S2)", f"{distilled_rate:.1%}"],
                    ["control (A1)", f"{control_rate:.1%}"],
                ],
            )
            + f"\nS2 minus S0 is {100 * (distilled_rate - base_rate):+.1f} points; the margin "
            f"is -{100 * KEEP_MARGIN:.0f} points, so {verdict}. "
            f"The three S2 jobs took {dev_seconds:.0f} GPU-seconds (T_dev).\n",
            "## T8\n\n"
            + table(["Temperature", "Base (S1)", "Distilled (S3)", "Mean"], temperature_rows)
            + f"\nBy the rule T8 is **{chosen}**. On its own the base model is best at "
            f"{best_temperature(base_by_temperature)} and the distilled model at "
            f"{best_temperature(distilled_by_temperature)}.\n",
            "## Pass rates of this session's jobs\n\n"
            + table(pass_headers, pilot_summary.pass_rows(session, jobs)),
            "## Replies\n\n" + table(reply_headers, pilot_summary.reply_rows(session, jobs)),
            "## Agreement of the two evaluators\n\n"
            + align.summary(read_jsonl(session / "comparisons.jsonl")),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the dev session")
    parser.add_argument("--pilot-session", required=True, help="the pilot it builds on")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session)
    text = summary(session, pathlib.Path(arguments.pilot_session))
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
