"""Read APPS training problems and keep those with enough tests (design §4.1)."""

import dataclasses
import json
import pathlib
import sys
from collections.abc import Iterator

from nacre.execute import Test

# One training problem holds a 56,130-digit integer, past any limit worth choosing.
sys.set_int_max_str_digits(0)

PREFERRED_MIN_TESTS = 5
FALLBACK_MIN_TESTS = 3
MIN_ELIGIBLE_PROBLEMS = 1500


@dataclasses.dataclass(frozen=True)
class AppsProblem:
    problem_id: int
    content: str
    difficulty: str
    starter_code: str
    function_name: str | None
    tests: tuple[Test, ...]
    # Reference solutions; nothing is trained on them, they only rehearse the test runner.
    solutions: tuple[str, ...]

    @property
    def style(self) -> str:
        return "functional" if self.function_name else "stdin"


def _as_text(value) -> str:
    # APPS stores stdin text either whole or as a list of lines.
    if isinstance(value, list):
        return "\n".join(str(line) for line in value)
    return str(value)


def convert_tests(input_output: dict) -> tuple[Test, ...]:
    """APPS tests in lcb_runner's encoding, so one runner serves both datasets."""
    function_name = input_output.get("fn_name")
    pairs = zip(input_output.get("inputs") or [], input_output.get("outputs") or [])
    tests = []
    for given, expected in pairs:
        if function_name:
            wrapped = isinstance(expected, list) and len(expected) == 1
            tests.append(
                Test(
                    kind="functional",
                    input="\n".join(json.dumps(argument) for argument in given),
                    expected=json.dumps(expected),
                    function_name=function_name,
                    alternative_expected=json.dumps(expected[0]) if wrapped else None,
                )
            )
        else:
            tests.append(Test(kind="stdin", input=_as_text(given), expected=_as_text(expected)))
    return tuple(tests)


def read_problems(path: pathlib.Path) -> Iterator[AppsProblem]:
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            raw_tests = (row.get("input_output") or "").strip()
            input_output = json.loads(raw_tests) if raw_tests else {}
            yield AppsProblem(
                problem_id=row["id"],
                content=row["question"],
                difficulty=row["difficulty"],
                starter_code=row["starter_code"],
                function_name=input_output.get("fn_name"),
                tests=convert_tests(input_output),
                solutions=tuple(json.loads(row.get("solutions") or "[]")),
            )


def choose_min_tests(test_counts: list[int]) -> int:
    """Design §4.1: 5 tests, or 3 when 5 leaves fewer than 1,500 problems."""
    for min_tests in (PREFERRED_MIN_TESTS, FALLBACK_MIN_TESTS):
        if sum(count >= min_tests for count in test_counts) >= MIN_ELIGIBLE_PROBLEMS:
            return min_tests
    raise ValueError(
        f"fewer than {MIN_ELIGIBLE_PROBLEMS} problems have {FALLBACK_MIN_TESTS} tests; "
        "design §4.1 falls back to the APPS test split here, which is not implemented"
    )
