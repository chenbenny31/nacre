"""Read LiveCodeBench problems and cut them into dev and test (design §4.2)."""

import base64
import collections
import dataclasses
import datetime
import io
import json
import pathlib
import pickle
import random
import re
import zlib
from collections.abc import Iterable, Iterator

from nacre.execute import Test


@dataclasses.dataclass(frozen=True)
class LcbProblem:
    problem_id: str
    title: str
    content: str
    platform: str
    contest_id: str
    contest_date: datetime.datetime
    difficulty: str
    starter_code: str
    function_name: str | None
    public_tests: tuple[Test, ...]
    encoded_private_tests: str = dataclasses.field(repr=False)

    @property
    def style(self) -> str:
        return "functional" if self.function_name else "stdin"

    @property
    def contest(self) -> tuple[str, str]:
        return (self.platform, self.contest_id)

    def private_tests(self) -> tuple[Test, ...]:
        cases = decode_private_tests(self.encoded_private_tests)
        return _as_tests(cases, self.function_name)


class _DataOnlyUnpickler(pickle.Unpickler):
    # The official decoder calls pickle.loads. The payload is one str, so nothing needs loading.
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"hidden tests refer to {module}.{name}")


def decode_private_tests(encoded: str) -> list[dict]:
    """Same steps as lcb_runner's CodeGenerationProblem, without running code from the file."""
    try:
        return json.loads(encoded)
    except json.JSONDecodeError:
        pickled = zlib.decompress(base64.b64decode(encoded.encode("utf-8")))
        return json.loads(_DataOnlyUnpickler(io.BytesIO(pickled)).load())


def _as_tests(cases: list[dict], function_name: str | None) -> tuple[Test, ...]:
    return tuple(
        Test(
            kind=case["testtype"],
            input=case["input"],
            expected=case["output"],
            function_name=function_name,
        )
        for case in cases
    )


def read_problems(directory: pathlib.Path, file_names: list[str]) -> Iterator[LcbProblem]:
    for file_name in file_names:
        with open(directory / file_name) as handle:
            for line in handle:
                row = json.loads(line)
                function_name = json.loads(row["metadata"]).get("func_name")
                yield LcbProblem(
                    problem_id=row["question_id"],
                    title=row["question_title"],
                    content=row["question_content"],
                    platform=row["platform"],
                    contest_id=row["contest_id"],
                    contest_date=datetime.datetime.fromisoformat(row["contest_date"]),
                    difficulty=row["difficulty"],
                    starter_code=row["starter_code"],
                    function_name=function_name,
                    public_tests=_as_tests(json.loads(row["public_test_cases"]), function_name),
                    encoded_private_tests=row["private_test_cases"],
                )


def split_dev_test(
    problems: Iterable[LcbProblem], min_contest_date: datetime.datetime, dev_size: int
) -> tuple[list[LcbProblem], list[LcbProblem]]:
    """Dev is the earliest dev_size problems on or after the date, extended to a contest's end."""
    eligible = sorted(
        (problem for problem in problems if problem.contest_date >= min_contest_date),
        key=lambda problem: (problem.contest_date, problem.contest, problem.problem_id),
    )
    boundary = min(dev_size, len(eligible))
    while 0 < boundary < len(eligible):
        if eligible[boundary].contest != eligible[boundary - 1].contest:
            break
        boundary += 1
    dev, test = eligible[:boundary], eligible[boundary:]
    # Holds as long as a contest's problems share one date; the check catches data where they don't.
    split_contests = {problem.contest for problem in dev} & {problem.contest for problem in test}
    if split_contests:
        raise ValueError(f"contests on both sides of the split: {sorted(split_contests)}")
    return dev, test


def latency_subset(problems: list[LcbProblem], size: int, seed: int) -> list[LcbProblem]:
    """A fixed sample in the given order, with each difficulty's share kept (largest remainder)."""
    if len(problems) <= size:
        return list(problems)
    by_difficulty = collections.defaultdict(list)
    for problem in problems:
        by_difficulty[problem.difficulty].append(problem)
    exact_share = {
        difficulty: size * len(group) / len(problems) for difficulty, group in by_difficulty.items()
    }
    quota = {difficulty: int(share) for difficulty, share in exact_share.items()}
    by_remainder = sorted(
        exact_share,
        key=lambda difficulty: (quota[difficulty] - exact_share[difficulty], difficulty),
    )
    for difficulty in by_remainder[: size - sum(quota.values())]:
        quota[difficulty] += 1
    generator = random.Random(seed)
    chosen = set()
    for difficulty in sorted(by_difficulty):
        picked = generator.sample(by_difficulty[difficulty], quota[difficulty])
        chosen.update(problem.problem_id for problem in picked)
    return [problem for problem in problems if problem.problem_id in chosen]


def errata_names(errata_text: str) -> set[str]:
    """The problem names listed in lcb_runner's ERRATA.md."""
    return set(re.findall(r"^\d+\. (\S+) - ", errata_text, flags=re.MULTILINE))


def in_errata(problem: LcbProblem, names: set[str]) -> bool:
    # AtCoder entries are problem ids; LeetCode entries are the title as a slug.
    return problem.problem_id in names or problem.title.lower().replace(" ", "-") in names


def read_split(
    splits_directory: pathlib.Path, raw_directory: pathlib.Path, file_names: list[str], name: str
) -> list[LcbProblem]:
    """The problems of data/splits/lcb_<name>.json, in the order of that list."""
    listing = json.loads((splits_directory / f"lcb_{name}.json").read_text())
    wanted = [entry["problem_id"] for entry in listing["problems"]]
    wanted_ids = set(wanted)
    found = {
        problem.problem_id: problem
        for problem in read_problems(raw_directory, file_names)
        if problem.problem_id in wanted_ids
    }
    return [found[problem_id] for problem_id in wanted]


def latest_before(
    problems: Iterable[LcbProblem], cutoff: datetime.datetime, per_style: int
) -> list[LcbProblem]:
    """The latest problems of each style dated before the cut-off; none is in dev or test."""
    earlier = sorted(
        (problem for problem in problems if problem.contest_date < cutoff),
        key=lambda problem: (problem.contest_date, problem.problem_id),
    )
    chosen = []
    for style in ("functional", "stdin"):
        chosen += [problem for problem in earlier if problem.style == style][-per_style:]
    return chosen
