from nacre.execute import TestResult
from nacre.select import Selection, select


def results(*passed):
    return [TestResult(one, None if one else "wrong_answer") for one in passed]


def test_the_lowest_candidate_that_passes_every_public_test_is_chosen():
    candidates = [results(True, False), results(True, True), results(True, True)]
    assert select(candidates) == Selection(selected_index=1, branch="all_pass")


def test_without_a_full_pass_the_most_passed_wins_and_ties_go_to_the_lowest():
    candidates = [
        results(False, False, False),
        results(True, False, True),
        results(True, True, False),
    ]
    assert select(candidates) == Selection(selected_index=1, branch="most_pass")


def test_a_candidate_without_code_loses_to_one_with_code_that_passes_nothing():
    candidates = [None, results(False, False), results(False, False)]
    assert select(candidates) == Selection(selected_index=1, branch="most_pass")


def test_a_candidate_without_code_is_skipped_for_a_full_pass():
    assert select([None, results(True)]) == Selection(selected_index=1, branch="all_pass")


def test_no_code_anywhere_delivers_candidate_zero():
    assert select([None] * 8) == Selection(selected_index=0, branch="none")


def test_a_problem_without_public_tests_takes_the_first_candidate_with_code():
    assert select([None, results(), results()]) == Selection(selected_index=1, branch="all_pass")
