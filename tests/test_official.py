import pytest

from nacre.execute import Test
from nacre.official import OfficialResult, official_results

RUN = (
    "import os\n"
    "def run(mode):\n"
    "    if mode == 'raise':\n"
    "        raise ValueError(mode)\n"
    "    if mode == 'die':\n"
    "        os._exit(3)\n"
    "    while mode == 'loop':\n"
    "        pass\n"
    "    return 'other' if mode == 'wrong' else mode\n"
)


def cases_for(*modes):
    return [Test("functional", f'"{mode}"', f'"{mode}"', "run") for mode in modes]


def test_official_results_report_the_first_failure_of_each_candidate():
    problems = [
        ([RUN], cases_for("fine", "fine")),
        ([RUN], cases_for("fine", "wrong", "fine")),
        ([RUN], cases_for("fine", "fine", "raise")),
        ([RUN], cases_for("loop", "fine")),
        ([RUN], cases_for("fine", "die")),
        (["def run(mode:\n"], cases_for("fine")),
    ]
    graded = [result for [result] in official_results(problems, timeout_seconds=1, workers=2)]
    assert graded == [
        OfficialResult(True, None, None),
        OfficialResult(False, "wrong_answer", 1),
        OfficialResult(False, "runtime", 2),
        OfficialResult(False, "timeout", 0),
        OfficialResult(False, "runner_error", None),
        OfficialResult(False, "runtime", 0),
    ]


def test_official_results_grade_stdin_candidates_and_several_per_problem():
    script = "print(sum(int(word) for word in input().split()))\n"
    tests = [Test("stdin", "1 2", "3"), Test("stdin", "2 2", "4")]
    [graded] = official_results([([script, "print(3)\n"], tests)], timeout_seconds=6, workers=2)
    assert graded == [OfficialResult(True, None, None), OfficialResult(False, "wrong_answer", 1)]


def test_official_results_need_the_same_number_of_candidates_everywhere():
    with pytest.raises(ValueError):
        official_results([([RUN], cases_for("fine")), ([RUN, RUN], cases_for("fine"))], 6, 2)
