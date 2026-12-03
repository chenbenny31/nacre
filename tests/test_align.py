from nacre import align
from nacre.execute import Test, TestResult
from nacre.official import OfficialResult


def results(*failures):
    return [TestResult(failure is None, failure) for failure in failures]


def official(failure=None, index=None):
    return OfficialResult(passed=failure is None, failure=failure, first_failure_index=index)


def test_agreement_needs_the_same_first_failing_test_and_class():
    assert align.compare(results(None, None), official()) == "agree"
    assert align.compare(results(None, "wrong_answer", None), official("wrong_answer", 1)) == "agree"
    assert align.compare(results(None, "wrong_answer"), official("wrong_answer", 0)) == "mismatch"
    assert align.compare(results(None, "wrong_answer"), official("runtime", 1)) == "mismatch"
    assert align.compare(results(None, None), official("wrong_answer", 1)) == "mismatch"
    assert align.compare(results("runtime"), official()) == "mismatch"


def test_syntax_counts_as_the_official_runtime_class():
    assert align.compare(results("syntax", "syntax"), official("runtime", 0)) == "agree"


def test_a_runner_error_agrees_with_any_failure_of_ours():
    assert align.compare(results(None, "runtime", None), official("runner_error")) == "agree"
    assert align.compare(results(None, None), official("runner_error")) == "mismatch"


def test_a_timeout_on_either_side_makes_a_difference_timing():
    assert align.compare(results("timeout"), official()) == "timing"
    assert align.compare(results(None, None), official("timeout", 1)) == "timing"
    assert align.compare(results(None, "timeout"), official("wrong_answer", 1)) == "timing"
    assert align.compare(results(None, "timeout"), official("timeout", 1)) == "agree"


def test_check_runs_both_evaluators_and_the_summary_counts_them():
    add = "def combine(left, right):\n    return left + right\n"
    tests = (Test("functional", "1\n2", "3", "combine"), Test("functional", "1\n2", "4", "combine"))
    items = [
        align.Item("passes", add, tests[:1]),
        align.Item("wrong at the second test", add, tests),
        align.Item("does not parse", "def combine(left, right:\n", tests),
    ]
    rows = align.check(items, timeout_seconds=6, workers=2)
    assert [row["verdict"] for row in rows] == ["agree", "agree", "agree"]
    assert [row["ours"] for row in rows] == [None, [1, "wrong_answer"], [0, "syntax"]]
    assert [row["official"] for row in rows] == [None, [1, "wrong_answer"], [0, "runtime"]]
    text = align.summary(rows)
    assert "| Compared | 3 |" in text
    assert "| Differ otherwise (these block the freeze) | 0 |" in text


def test_a_difference_that_changes_between_two_runs_is_unstable(monkeypatch):
    item = align.Item("random", "", ())
    runs = iter(
        [
            {"identifier": "random", "verdict": "mismatch", "ours": [0, "wrong_answer"], "official": None},
            {"identifier": "random", "verdict": "mismatch", "ours": None, "official": [2, "wrong_answer"]},
        ]
    )
    monkeypatch.setattr(align, "_evaluate", lambda items, timeout_seconds, workers: [next(runs)])
    [row] = align.check([item], timeout_seconds=6, workers=2)
    assert (row["first_verdict"], row["verdict"]) == ("mismatch", "unstable")


def test_a_difference_that_repeats_exactly_stays_a_mismatch(monkeypatch):
    item = align.Item("steady", "", ())
    same = {"identifier": "steady", "verdict": "mismatch", "ours": [0, "wrong_answer"], "official": None}
    monkeypatch.setattr(align, "_evaluate", lambda items, timeout_seconds, workers: [dict(same)])
    [row] = align.check([item], timeout_seconds=6, workers=2)
    assert row["verdict"] == "mismatch"
