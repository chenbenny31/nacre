"""Rehearse the agreement check on APPS reference solutions, some with a failure put in."""

import argparse
import dataclasses
import json
import pathlib
import sys
import time

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre import align  # noqa: E402
from nacre.data import apps  # noqa: E402

MAX_TESTS = 50
# What a broken candidate does on its k-th test: a wrong answer, an error, or a hang.
CALL_FAULTS = {
    "wrong": "return None",
    "error": "raise RuntimeError('injected')",
    "hang": "while True: pass",
}
STDIN_FAULTS = {**CALL_FAULTS, "wrong": "print('injected')"}


def with_call_fault(code: str, function_name: str, fault: str, at_call: int) -> str:
    return (
        f"{code}\n\n"
        f"nacre_original = {function_name}\n"
        "nacre_calls = [0]\n"
        f"def {function_name}(*arguments):\n"
        "    nacre_calls[0] += 1\n"
        f"    if nacre_calls[0] == {at_call}:\n"
        f"        {CALL_FAULTS[fault]}\n"
        "    return nacre_original(*arguments)\n"
    )


def with_stdin_fault(code: str, fault: str, at_run: int) -> str:
    # The official wrapper turns the script into a function, so the count lives in builtins.
    return (
        "import builtins\n"
        "builtins.nacre_runs = getattr(builtins, 'nacre_runs', 0) + 1\n"
        f"if builtins.nacre_runs == {at_run}:\n"
        f"    {STDIN_FAULTS[fault]}\n"
        f"{code}\n"
    )


def strict(test):
    # The official evaluator knows one expected value, so both sides get the unwrapped one.
    return dataclasses.replace(
        test, expected=test.alternative_expected or test.expected, alternative_expected=None
    )


def build_items(problems: list[apps.AppsProblem], hang_every: int) -> list[align.Item]:
    items = []
    for position, problem in enumerate(problems):
        tests = tuple(strict(test) for test in problem.tests)
        solution = problem.solutions[0]
        name = f"apps-{problem.problem_id}"
        items.append(align.Item(f"{name} reference", solution, tests))
        faults = ["wrong", "error"] + (["hang"] if position % hang_every == 0 else [])
        for at, fault in enumerate(faults, start=2):
            if problem.function_name:
                broken = with_call_fault(solution, problem.function_name, fault, at)
            else:
                broken = with_stdin_fault(solution, fault, at)
            items.append(align.Item(f"{name} {fault} at test {at}", broken, tests))
        if not problem.function_name:
            other = problems[(position + 1) % len(problems)]
            if not other.function_name:
                crossed = f"{name} with the solution of {other.problem_id}"
                items.append(align.Item(crossed, other.solutions[0], tests))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--problems-per-style", type=int, default=100)
    parser.add_argument("--output", default=str(REPO_ROOT / "runs" / "align-rehearsal"))
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    execution = config["execution"]

    eligible = json.loads((REPO_ROOT / "data" / "splits" / "apps_eligible.json").read_text())
    eligible_ids = {entry["problem_id"] for entry in eligible["problems"]}
    source = config["data"]["apps"]
    chosen = {"functional": [], "stdin": []}
    for problem in apps.read_problems(REPO_ROOT / "data" / "raw" / "apps" / source["files"][0]):
        fits = problem.problem_id in eligible_ids and len(problem.tests) <= MAX_TESTS
        if fits and len(chosen[problem.style]) < arguments.problems_per_style:
            chosen[problem.style].append(problem)
    items = build_items(chosen["functional"], hang_every=5)
    items += build_items(chosen["stdin"], hang_every=5)

    started = time.perf_counter()
    rows = align.check(items, execution["timeout_seconds"], execution["workers"])
    elapsed = time.perf_counter() - started
    output = pathlib.Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparisons.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    text = (
        "# Agreement rehearsal\n\n"
        "Built by `make rehearse-align`. It checks the two evaluators; it is not a result.\n\n"
        f"APPS reference solutions of {len(chosen['functional'])} functional and "
        f"{len(chosen['stdin'])} stdin problems with at most {MAX_TESTS} tests, plus copies with "
        "a wrong answer, an error or a hang put in at a known test, and stdin solutions run on "
        f"another problem's tests. Timeout {execution['timeout_seconds']} s, "
        f"{execution['workers']} workers, {elapsed:.0f} s in all.\n\n" + align.summary(rows)
    )
    (output / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
