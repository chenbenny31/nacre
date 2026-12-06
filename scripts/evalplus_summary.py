"""Build summary.md for an EvalPlus session: greedy pass@1 of the base and the distilled model
on HumanEval+ and MBPP+ (design §4.3)."""

import argparse
import json
import pathlib
import sys

import numpy

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre import analyze  # noqa: E402
from nacre.analyze import percent, points  # noqa: E402
from nacre.data.splits import table  # noqa: E402
from nacre.eval_dev import DISTILLED  # noqa: E402
from nacre.serve import BASE_MODEL_NAME  # noqa: E402
from scripts.evalplus_check import DATASETS, samples_path  # noqa: E402

PASS = "pass"
# Design §4.3: a drop of more than this is named in the report.
NAMED_DROP = 0.02
NAMES = {"humaneval": "HumanEval", "mbpp": "MBPP"}


def passes(session: pathlib.Path, dataset: str, model: str) -> dict[str, tuple[bool, bool]]:
    """Per task: passes the original tests, and passes the original and the extra tests."""
    path = samples_path(session, dataset, model)
    results = json.loads(path.with_name(path.stem + "_eval_results.json").read_text())["eval"]
    verdicts = {}
    for task, replies in results.items():
        [reply] = replies
        original = reply["base_status"] == PASS
        verdicts[task] = (original, original and reply["plus_status"] == PASS)
    return verdicts


def rows(session: pathlib.Path) -> list[list]:
    lines = []
    for dataset in DATASETS:
        base = passes(session, dataset, BASE_MODEL_NAME)
        distilled = passes(session, dataset, DISTILLED)
        if base.keys() != distilled.keys():
            raise SystemExit(f"{dataset}: the two models did not answer the same tasks")
        tasks = sorted(base)
        bootstrap = analyze.Bootstrap(numpy.arange(len(tasks)))
        for position, label in enumerate((NAMES[dataset], NAMES[dataset] + "+")):
            rates = {
                "base": numpy.array([base[task][position] for task in tasks], dtype=float),
                "distilled": numpy.array(
                    [distilled[task][position] for task in tasks], dtype=float
                ),
            }
            point, resampled = bootstrap.read(rates, lambda rate: rate["distilled"] - rate["base"])
            low, high = analyze.interval(resampled)
            changed = int((rates["base"] != rates["distilled"]).sum())
            lines.append(
                [
                    label,
                    len(tasks),
                    percent(rates["base"].mean()),
                    percent(rates["distilled"].mean()),
                    points(point),
                    f"{points(low)} to {points(high)}",
                    changed,
                    "named in the report" if point < -NAMED_DROP else "no",
                ]
            )
    return lines


def summary(session: pathlib.Path) -> str:
    headers = [
        "Benchmark", "Tasks", "Base model", "Distilled model", "Distilled minus base, points",
        "95% interval", "Tasks where the two differ", "Drop of more than 2 points",
    ]  # fmt: skip
    return "\n".join(
        [
            "# EvalPlus summary\n\n"
            "Built by `python scripts/evalplus_summary.py` from EvalPlus's result files in this "
            "session. Do not edit.\n",
            "## Conditions\n\n```text\n" + (session / "env.txt").read_text() + "```\n",
            "## Pass@1, greedy\n\n"
            + table(headers, rows(session))
            + "\nOne greedy reply per task through EvalPlus's own pipeline: its prompt, its "
            "limit on new tokens, its sanitizer and its evaluator. A row without + counts the "
            "benchmark's original tests; a row with + also needs EvalPlus's extra tests. Tasks "
            f"are resampled {analyze.RESAMPLES:,} times, paired across the two models. Design "
            "§4.3 names a drop of more than 2 points; the interval is beside it.\n",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the EvalPlus session")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session).resolve()
    text = summary(session)
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
