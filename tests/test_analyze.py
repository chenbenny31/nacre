import datetime
import json

import numpy
import pytest

from nacre import analyze, eval_test, serve
from nacre.data import lcb
from nacre.execute import Test

SUM = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"
WRONG = "print(0)\n"


def test_an_interval_that_spans_zero_is_read_in_neither_direction():
    assert analyze.verdict(0.01, 0.05, supported_above_zero=True) == "supported"
    assert analyze.verdict(-0.05, -0.01, supported_above_zero=True) == "refuted"
    assert analyze.verdict(-0.05, -0.01, supported_above_zero=False) == "supported"
    assert analyze.verdict(-0.01, 0.05, supported_above_zero=True) == "cannot tell"


def test_no_difference_needs_the_whole_interval_inside_the_margin():
    assert analyze.equivalence(-0.02, 0.025) == "no difference"
    assert analyze.equivalence(-0.02, 0.04) == "cannot tell"
    assert analyze.equivalence(0.01, 0.08) == "the first is higher"
    assert analyze.equivalence(-0.08, -0.01) == "the first is lower"


def test_the_break_even_point_is_infinite_when_the_trained_model_never_gets_cheaper():
    # Design §10.1's example: both single-sample strategies solve 20%, best-of-8 solves 30%.
    against_sampling = analyze.break_even(1000.0, 0.2, 1.0, 0.3, 6.0)
    assert against_sampling == pytest.approx(1000.0 / (0.2 * 6.0 / 0.3 - 1.0))
    assert numpy.isinf(analyze.break_even(1000.0, 0.2, 1.0, 0.2, 1.0))
    trained, other = numpy.array([0.2, 0.1]), numpy.array([0.3, 0.3])
    resampled = analyze.break_even(1000.0, trained, 1.0, other, 2.0)
    assert numpy.isfinite(resampled[0]) and numpy.isinf(resampled[1])


def test_best_of_n_applies_the_selection_rule_to_every_subset():
    candidates = [{"official_pass": passed} for passed in (False, True, False)]
    # Candidate 0 passes no public test, 1 passes it, 2 holds no code.
    public_results = [["wrong_answer"], ["pass"], None]
    assert analyze.best_of(candidates, public_results, 1) == pytest.approx(1 / 3)
    assert analyze.best_of(candidates, public_results, 2) == pytest.approx(2 / 3)
    assert analyze.best_of(candidates, public_results, 3) == 1.0


def test_every_quantity_on_a_set_of_problems_sees_the_same_resamples():
    values = {
        "first": numpy.array([1.0, 0.0, 1.0, 0.0]),
        "second": numpy.array([1.0, 0.0, 0.0, 0.0]),
    }

    def difference(rate):
        return rate["first"] - rate["second"]

    point, resampled = analyze.Bootstrap(numpy.arange(4)).read(values, difference)
    assert point == 0.25 and len(resampled) == analyze.RESAMPLES
    # Paired: the first is never below the second in any resample.
    assert resampled.min() >= 0
    again = analyze.Bootstrap(numpy.arange(4)).read(values, difference)[1]
    assert (resampled == again).all()
    low, high = analyze.interval(resampled)
    assert low <= point <= high


def test_a_resample_without_a_value_counts_against_both_readings():
    finite = numpy.linspace(1.0, 2.0, 1000)
    assert analyze.interval(finite) == tuple(numpy.percentile(finite, [2.5, 97.5]))
    # 5% of the resamples are infinite: the upper bound is, the lower one is a value.
    one_sided = numpy.concatenate([finite[:950], numpy.full(50, numpy.inf)])
    low, high = analyze.interval(one_sided)
    assert low > 1.0 and high == numpy.inf
    assert analyze.verdict(low, high, supported_above_zero=True) == "supported"
    undefined = numpy.concatenate([finite[:950], numpy.full(50, numpy.nan)])
    low, high = analyze.interval(undefined)
    assert low == -numpy.inf and high == numpy.inf
    assert analyze.verdict(low, high, supported_above_zero=True) == "cannot tell"


def test_h1_is_not_tested_when_sampling_eight_gains_nothing():
    difficulty = numpy.array(["easy"] * 40)
    solved = numpy.array([1.0] * 10 + [0.0] * 30)
    rates = {"S0": solved, "S1": solved, "S2": numpy.roll(solved, 5), "S3": solved}
    costs = {"S0": 0.1, "S1": 0.4, "S2": 0.1, "S3": 0.4}
    text = analyze.registered_section(rates, costs, difficulty)
    [premise] = [line for line in text.splitlines() if line.startswith("| Premise of H1")]
    [first] = [line for line in text.splitlines() if line.startswith("| H1")]
    assert premise.endswith("| does not hold: H1 cannot be tested |")
    assert first.endswith("| not tested: the premise does not hold |")


def test_a_whole_test_session_is_summarized(fake_vllm, quiet_gpu, tmp_path, monkeypatch):
    class FakeServer:
        def __init__(self, config, adapters, log_path):
            self.base_url = fake_vllm.base_url

        def recorded_command(self):
            return ["fake", "server"]

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            pass

    monkeypatch.setattr(serve, "Server", FakeServer)
    fake_vllm.default_text = f"```python\n{SUM}```\n"
    problems = [
        lcb.LcbProblem(
            problem_id=name,
            title=name,
            content="Sum the numbers.",
            platform="atcoder",
            contest_id="abc000",
            contest_date=datetime.datetime(2024, 1, 1),
            difficulty=difficulty,
            starter_code="",
            function_name=None,
            public_tests=(Test("stdin", "1 2", expected, None),),
            encoded_private_tests=json.dumps(
                [{"input": "2 2", "output": "4", "testtype": "stdin"}]
            ),
        )
        # The second problem's public test expects a wrong sum, so nothing passes it.
        for name, difficulty, expected in (("first", "easy", "3"), ("second", "hard", "4"))
    ]
    shape = {"top_p": 0.95, "max_tokens": 2000}
    frozen = {
        "sampling": {
            "single": {"n": 1, "temperature": 0.2, **shape},
            "multi": {"n": 8, "temperature": 0.6, **shape},
            "seeds": [1, 2],
        },
        "serving": {"concurrent_sequences": {"single": 4, "multi": 8}},
        "execution": {"timeout_seconds": 6, "workers": 4},
        "test": {
            "models": ["base", "distilled", "ctrl"],
            "single_cost": "timing",
            "cost_passes": 2,
        },
        "adapters": {"distilled": {"role": "S2 and S3"}, "ctrl": {"role": "A1"}},
        "one_time_cost": {
            "sample_seconds": 500.0,
            "filter_seconds": 400.0,
            "train_seconds": 700.0,
            "dev_seconds": 20.0,
            "retry_seconds": 0.0,
        },
        "decided_from": {"pilot": "p", "eval_dev": "e", "timing": "t", "distill": "d"},
    }
    session = tmp_path / "session"
    session.mkdir()
    eval_test.run(frozen, session, problems, {}, "rehearsal", tmp_path / "registry.json")
    text = analyze.summary(session, frozen)
    assert "| S0 | 50.0% | 100.0% |  | 0.0% |" in text
    assert "2 problems: 1 easy, 0 medium, 1 hard." in text
    assert "H3: (a(S3) - a(S2)) - (a(S1) - a(S0)) | +0.0 | +0.0 to +0.0 | cannot tell |" in text
    assert "= **1220**" in text
    assert "S2 minus ctrl, 1 sample | A1 | +0.0 | +0.0 to +0.0 | no difference |" in text
    assert "| Compared | 108 |" in text
    assert "Jobs with preemptions: none." in text
