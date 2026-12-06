"""Build summary.md for a weights-check session: the adapter on 4-bit against bf16 base weights
(design §7.5)."""

import argparse
import collections
import dataclasses
import pathlib

import numpy
import yaml

from nacre import align, analyze, freeze, weights_check
from nacre.analyze import percent, points
from nacre.data.splits import table
from nacre.eval_dev import DISTILLED
from nacre.pilot_summary import DIFFICULTIES, read_jsonl

TRAINED, LOADED, SERVED = "4-bit, transformers", "bf16, transformers", "bf16, vLLM"
# First minus second, and what the pair differs in.
PAIRS = (
    (TRAINED, SERVED, "design §7.5: as trained against as served"),
    (TRAINED, LOADED, "the base weights alone"),
    (LOADED, SERVED, "the engine alone"),
)


@dataclasses.dataclass(frozen=True)
class Arm:
    """One way of running the adapter, over every seed, on the problems of the session."""

    # One list per seed, each in the order of the session's problems.
    selections: list[list[dict]]
    samples: list[list[dict]]

    def per_problem(self) -> numpy.ndarray:
        """Design §9.1: a problem's value is its mean over the seeds."""
        by_seed = [
            [selection["selected_pass"] for selection in selections]
            for selections in self.selections
        ]
        return numpy.array(by_seed, dtype=float).mean(axis=0)

    def passing_seeds(self) -> numpy.ndarray:
        return numpy.rint(self.per_problem() * len(self.selections)).astype(int)


def _samples(directory: pathlib.Path, problem_ids: list[str]) -> list[dict]:
    by_id = {sample["problem_id"]: sample for sample in read_jsonl(directory / "samples.jsonl")}
    return [by_id[problem_id] for problem_id in problem_ids]


def read_arms(session: pathlib.Path, reference: pathlib.Path, seeds: list[int]) -> dict[str, Arm]:
    first_job = session / weights_check.run_id(weights_check.ARMS[0], seeds[0])
    problem_ids = [
        selection["problem_id"] for selection in read_jsonl(first_job / "selections.jsonl")
    ]
    arms = {}
    for name, arm in zip((TRAINED, LOADED), weights_check.ARMS):
        directories = [session / weights_check.run_id(arm, seed) for seed in seeds]
        arms[name] = Arm(
            [read_jsonl(directory / "selections.jsonl") for directory in directories],
            [_samples(directory, problem_ids) for directory in directories],
        )
    arms[SERVED] = Arm(
        [weights_check.served_selections(reference, seed, problem_ids) for seed in seeds],
        [_samples(reference / f"{DISTILLED}-single-s{seed}", problem_ids) for seed in seeds],
    )
    return arms


def pass_section(arms: dict[str, Arm], reference: pathlib.Path) -> str:
    rows = []
    for name, arm in arms.items():
        weights, engine = name.split(", ")
        by_seed = [
            numpy.mean([selection["selected_pass"] for selection in selections])
            for selections in arm.selections
        ]
        samples = [sample for one_seed in arm.samples for sample in one_seed]
        tokens = [sample["completion_tokens"] for sample in samples]
        rows.append(
            [
                weights,
                engine,
                percent(arm.per_problem().mean()),
                f"{percent(min(by_seed))} to {percent(max(by_seed))}",
                sum(sample["code"] is None for sample in samples),
                sum(sample["finish_reason"] == "length" for sample in samples),
                f"{numpy.mean(tokens):.0f}",
            ]
        )
    headers = [
        "Base weights", "Engine", "Pass rate", "Lowest to highest seed", "Replies without code",
        "Cut off at max_tokens", "Completion tokens, mean",
    ]  # fmt: skip
    first_seed = arms[TRAINED].samples[0]
    counts = collections.Counter(sample["difficulty"] for sample in first_seed)
    mix = ", ".join(f"{counts[difficulty]} {difficulty}" for difficulty in DIFFICULTIES)
    return (
        table(headers, rows)
        + f"\n{len(first_seed)} problems: {mix}. Every row is the distilled adapter with one "
        f"sample per problem and seed, {len(arms[TRAINED].selections)} seeds; a problem's value "
        "is its mean over the seeds. The vLLM row is read from the served jobs of "
        f"`{reference.name}`; nothing was sampled again for it.\n"
    )


def difference_section(arms: dict[str, Arm]) -> str:
    rates = {name: arm.per_problem() for name, arm in arms.items()}
    bootstrap = analyze.Bootstrap(numpy.arange(len(rates[TRAINED])))
    rows = []
    for first, second, isolates in PAIRS:

        def difference(rate, first=first, second=second):
            return rate[first] - rate[second]

        point, resampled = bootstrap.read(rates, difference)
        low, high = analyze.interval(resampled)
        seeds_first, seeds_second = arms[first].passing_seeds(), arms[second].passing_seeds()
        rows.append(
            [
                f"{first} minus {second}",
                isolates,
                points(point),
                f"{points(low)} to {points(high)}",
                analyze.equivalence(low, high),
                f"{(seeds_first > seeds_second).sum()} / {(seeds_first == seeds_second).sum()} / "
                f"{(seeds_first < seeds_second).sum()}",
            ]
        )
    headers = [
        "Difference, points", "What differs", "Estimate", "95% interval", "Reading",
        "Problems where the first passes in more / as many / fewer seeds",
    ]  # fmt: skip
    return (
        table(headers, rows)
        + f"\nProblems are resampled {analyze.RESAMPLES:,} times, paired across the rows. "
        f'"No difference" needs the whole interval inside ±{100 * analyze.EQUIVALENCE_MARGIN:.0f} '
        "points (design §9.4). The first row is the sum of the other two. The samples of the two "
        "engines are drawn independently, so a problem can differ between rows by chance.\n"
    )


def prompt_section(arms: dict[str, Arm]) -> str:
    ours = [sample["prompt_tokens"] for sample in arms[TRAINED].samples[0]]
    theirs = [sample["prompt_tokens"] for sample in arms[SERVED].samples[0]]
    same = sum(one == other for one, other in zip(ours, theirs))
    return (
        f"Prompts with the same number of tokens in transformers and in vLLM: {same} of "
        f"{len(ours)}.\n"
    )


def summary(session: pathlib.Path, reference: pathlib.Path, frozen: dict) -> str:
    arms = read_arms(session, reference, frozen["sampling"]["seeds"])
    sections = [
        "# Weights check summary\n\n"
        "Built by `python -m nacre.weights_check_summary` from the files of this session and of "
        f"`{reference.name}`. Do not edit.\n",
        "## Conditions\n\n```text\n" + (session / "env.txt").read_text() + "```\n",
        "## Pass rates\n\n" + pass_section(arms, reference),
        "## Differences\n\n" + difference_section(arms),
        "## Prompts\n\n" + prompt_section(arms),
        "## Agreement of the two evaluators\n\n"
        + align.summary(read_jsonl(session / "comparisons.jsonl"), unexplained="unexplained"),
    ]
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the weights-check session")
    parser.add_argument(
        "--reference-session",
        required=True,
        help="the session whose served single-sample jobs of the adapter are compared",
    )
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session)
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    text = summary(session, pathlib.Path(arguments.reference_session), frozen)
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
