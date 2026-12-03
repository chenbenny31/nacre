import json

import pytest

from nacre.data import apps
from nacre.execute import Test


def test_call_tests_put_one_json_value_per_line_and_keep_both_expected_forms():
    tests = apps.convert_tests(
        {"fn_name": "join", "inputs": [[1, "a\nb"], [[1, 2]]], "outputs": [[3], [[1, 2]]]}
    )
    assert tests == (
        Test("functional", '1\n"a\\nb"', "[3]", "join", "3"),
        Test("functional", "[1, 2]", "[[1, 2]]", "join", "[1, 2]"),
    )


def test_call_tests_have_no_alternative_unless_wrapped_in_a_one_element_list():
    tests = apps.convert_tests(
        {"fn_name": "solve", "inputs": [[1], [2], [3]], "outputs": [7, [1, 2], []]}
    )
    assert [test.expected for test in tests] == ["7", "[1, 2]", "[]"]
    assert [test.alternative_expected for test in tests] == [None, None, None]


def test_stdin_tests_join_lists_of_lines():
    tests = apps.convert_tests({"inputs": ["1 2\n", ["3", "4"]], "outputs": ["3\n", ["7"]]})
    assert tests == (Test("stdin", "1 2\n", "3\n"), Test("stdin", "3\n4", "7"))


def test_tests_pair_up_to_the_shorter_list():
    tests = apps.convert_tests({"inputs": ["1", "2", "3"], "outputs": ["1", "2"]})
    assert len(tests) == 2


def test_read_problems_handles_missing_tests_and_very_long_integers(tmp_path):
    long_integer = int("9" * 60000)
    rows = [
        {
            "id": 7,
            "question": "add two numbers",
            "difficulty": "introductory",
            "starter_code": "def add(left, right):\n",
            "solutions": json.dumps(["def add(left, right):\n    return left + right\n"]),
            "input_output": json.dumps(
                {"fn_name": "add", "inputs": [[long_integer, 1]], "outputs": [[long_integer + 1]]}
            ),
        },
        {
            "id": 8,
            "question": "no tests here",
            "difficulty": "interview",
            "starter_code": "",
            "input_output": "",
        },
    ]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with_tests, without_tests = apps.read_problems(path)
    assert (with_tests.problem_id, with_tests.style) == (7, "functional")
    assert with_tests.function_name == "add"
    assert with_tests.tests[0].alternative_expected == str(long_integer + 1)
    assert with_tests.solutions == ("def add(left, right):\n    return left + right\n",)
    assert (without_tests.style, without_tests.tests, without_tests.solutions) == ("stdin", (), ())


def test_min_tests_is_five_then_three_then_an_error():
    assert apps.choose_min_tests([5] * 1500) == 5
    assert apps.choose_min_tests([5] * 1499 + [3]) == 3
    with pytest.raises(ValueError):
        apps.choose_min_tests([3] * 1499)
