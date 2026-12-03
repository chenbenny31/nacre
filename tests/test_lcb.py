import base64
import collections
import dataclasses
import datetime
import json
import pickle
import zlib

import pytest

from nacre.data import lcb
from nacre.execute import Test

CUTOFF = datetime.datetime(2024, 11, 7)
ERRATA = """## Multiple Solutions Accepted
1. abc311_c - Multiple solutions accepted
7. find-the-peaks - Multiple solutions accepted

## Erroneous Test Cases
4. arc189_a - Single erroneous test case with incorrect output
"""


def problem(problem_id, contest_id, date, difficulty="easy", platform="atcoder"):
    return lcb.LcbProblem(
        problem_id=problem_id,
        title=problem_id,
        content="",
        platform=platform,
        contest_id=contest_id,
        contest_date=datetime.datetime.fromisoformat(date),
        difficulty=difficulty,
        starter_code="",
        function_name=None,
        public_tests=(),
        encoded_private_tests="[]",
    )


def ids(problems):
    return [item.problem_id for item in problems]


def encode(cases):
    """Hidden tests as the dataset stores them."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(cases)))).decode()


def three_contests():
    return (
        [problem(f"a{index}", "first", "2024-11-09T00:00:00") for index in range(3)]
        + [problem(f"b{index}", "second", "2024-11-16T00:00:00") for index in range(3)]
        + [problem("c0", "third", "2024-11-23T00:00:00")]
    )


def test_private_tests_decode_from_both_storage_forms():
    cases = [{"input": "1", "output": "2", "testtype": "stdin"}]
    assert lcb.decode_private_tests(json.dumps(cases)) == cases
    assert lcb.decode_private_tests(encode(cases)) == cases


def test_private_tests_decoder_loads_no_code():
    refers_to_a_function = base64.b64encode(zlib.compress(pickle.dumps(print))).decode()
    with pytest.raises(pickle.UnpicklingError):
        lcb.decode_private_tests(refers_to_a_function)


def test_read_problems_maps_the_dataset_fields(tmp_path):
    row = {
        "question_title": "Two Sum",
        "question_content": "statement",
        "platform": "leetcode",
        "question_id": "3000",
        "contest_id": "weekly-contest-1",
        "contest_date": "2024-11-09T18:30:00",
        "starter_code": "class Solution:\n    def twoSum(self, numbers, target):\n        ",
        "difficulty": "easy",
        "public_test_cases": json.dumps(
            [{"input": "[1, 2]\n3", "output": "[0, 1]", "testtype": "functional"}]
        ),
        "private_test_cases": encode(
            [{"input": "[5]\n5", "output": "[0]", "testtype": "functional"}]
        ),
        "metadata": json.dumps({"func_name": "twoSum"}),
    }
    (tmp_path / "part.jsonl").write_text(json.dumps(row) + "\n")
    [loaded] = lcb.read_problems(tmp_path, ["part.jsonl"])
    assert loaded.style == "functional"
    assert loaded.contest == ("leetcode", "weekly-contest-1")
    assert loaded.contest_date == datetime.datetime(2024, 11, 9, 18, 30)
    assert loaded.public_tests == (Test("functional", "[1, 2]\n3", "[0, 1]", "twoSum"),)
    assert loaded.private_tests() == (Test("functional", "[5]\n5", "[0]", "twoSum"),)


def test_split_keeps_only_problems_on_or_after_the_date():
    problems = [
        problem("before", "c0", "2024-11-06T23:59:59"),
        problem("on", "c1", "2024-11-07T00:00:00"),
        problem("after", "c2", "2024-11-08T00:00:00"),
    ]
    dev, test = lcb.split_dev_test(problems, CUTOFF, dev_size=1)
    assert ids(dev) == ["on"]
    assert ids(test) == ["after"]


def test_split_extends_dev_to_the_end_of_a_contest():
    dev, test = lcb.split_dev_test(three_contests(), CUTOFF, dev_size=4)
    assert ids(dev) == ["a0", "a1", "a2", "b0", "b1", "b2"]
    assert ids(test) == ["c0"]


def test_split_cuts_between_contests_without_extending():
    dev, test = lcb.split_dev_test(three_contests(), CUTOFF, dev_size=3)
    assert ids(dev) == ["a0", "a1", "a2"]
    assert ids(test) == ["b0", "b1", "b2", "c0"]


def test_split_does_not_depend_on_input_order():
    forward = lcb.split_dev_test(three_contests(), CUTOFF, dev_size=4)
    backward = lcb.split_dev_test(reversed(three_contests()), CUTOFF, dev_size=4)
    assert forward == backward


def test_split_treats_same_time_contests_on_two_platforms_as_two_contests():
    problems = [
        problem("y0", "round-1", "2024-11-09T00:00:00", platform="leetcode"),
        problem("x0", "round-1", "2024-11-09T00:00:00", platform="atcoder"),
        problem("x1", "round-1", "2024-11-09T00:00:00", platform="atcoder"),
    ]
    dev, test = lcb.split_dev_test(problems, CUTOFF, dev_size=1)
    assert ids(dev) == ["x0", "x1"]
    assert ids(test) == ["y0"]


def test_split_takes_everything_into_dev_when_there_are_too_few_problems():
    dev, test = lcb.split_dev_test(three_contests(), CUTOFF, dev_size=50)
    assert len(dev) == 7
    assert test == []


def test_split_rejects_a_contest_whose_problems_carry_two_dates():
    problems = [
        problem("a0", "first", "2024-11-09T00:00:00"),
        problem("b0", "second", "2024-11-10T00:00:00"),
        problem("a1", "first", "2024-11-11T00:00:00"),
    ]
    with pytest.raises(ValueError):
        lcb.split_dev_test(problems, CUTOFF, dev_size=2)


def with_difficulties(easy, medium, hard):
    counts = {"easy": easy, "medium": medium, "hard": hard}
    return [
        problem(f"{difficulty}{index}", f"{difficulty}{index}", "2024-12-01T00:00:00", difficulty)
        for difficulty, count in counts.items()
        for index in range(count)
    ]


def test_latency_subset_keeps_each_difficulty_share_and_the_order():
    problems = with_difficulties(easy=30, medium=50, hard=120)
    subset = lcb.latency_subset(problems, size=100, seed=0)
    counts = collections.Counter(item.difficulty for item in subset)
    assert counts == {"easy": 15, "medium": 25, "hard": 60}
    assert subset == [item for item in problems if item in subset]
    assert subset == lcb.latency_subset(problems, size=100, seed=0)
    assert subset != lcb.latency_subset(problems, size=100, seed=1)


def test_latency_subset_gives_the_spare_place_to_the_largest_remainder():
    problems = with_difficulties(easy=7, medium=7, hard=6)
    subset = lcb.latency_subset(problems, size=10, seed=0)
    counts = collections.Counter(item.difficulty for item in subset)
    assert counts == {"easy": 4, "medium": 3, "hard": 3}


def test_latency_subset_is_everything_when_the_split_is_small():
    problems = with_difficulties(easy=2, medium=2, hard=2)
    assert lcb.latency_subset(problems, size=100, seed=0) == problems


def test_errata_names_match_atcoder_ids_and_leetcode_title_slugs():
    names = lcb.errata_names(ERRATA)
    assert names == {"abc311_c", "find-the-peaks", "arc189_a"}
    leetcode = dataclasses.replace(
        problem("3001", "weekly-contest-2", "2024-12-01T00:00:00", platform="leetcode"),
        title="Find the Peaks",
    )
    assert lcb.in_errata(problem("arc189_a", "arc189", "2024-12-08T00:00:00"), names)
    assert lcb.in_errata(leetcode, names)
    assert not lcb.in_errata(problem("abc400_a", "abc400", "2025-04-05T00:00:00"), names)


def test_read_split_returns_the_listed_problems_in_the_listed_order(tmp_path):
    rows = [
        {
            "question_title": name,
            "question_content": "statement",
            "platform": "atcoder",
            "question_id": name,
            "contest_id": "abc000",
            "contest_date": "2024-11-09T00:00:00",
            "starter_code": "",
            "difficulty": "easy",
            "public_test_cases": "[]",
            "private_test_cases": "[]",
            "metadata": "{}",
        }
        for name in ("one", "two", "three")
    ]
    (tmp_path / "part.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    listing = {"problems": [{"problem_id": "three"}, {"problem_id": "one"}]}
    (tmp_path / "lcb_dev.json").write_text(json.dumps(listing))
    assert ids(lcb.read_split(tmp_path, tmp_path, ["part.jsonl"], "dev")) == ["three", "one"]
