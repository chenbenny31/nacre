import datetime
import itertools
import json

import pytest

from nacre import eval_test, latency, latency_summary, serve
from nacre.analyze import PLAN
from nacre.data import lcb
from nacre.execute import Test

SUM = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"


def test_each_strategy_holds_each_position_once_and_precedes_each_other_twice():
    for strategy in PLAN:
        assert sorted(order.index(strategy) for order in latency.ORDERS) == [0, 1, 2, 3]
    for first, second in itertools.permutations(PLAN, 2):
        ahead = sum(order.index(first) < order.index(second) for order in latency.ORDERS)
        assert ahead == 2


def test_a_failed_reading_of_the_server_leaves_the_counters_empty():
    counters, buckets = latency.growth(None, {})
    assert counters == dict.fromkeys(latency.SERVER_COUNTERS)
    assert buckets == {}
    name = "vllm:time_to_first_token_seconds"
    before = {
        ("vllm:prefix_cache_queries_total", None): 10.0,
        (f"{name}_bucket", "0.1"): 1.0,
        (f"{name}_sum", None): 0.05,
        (f"{name}_count", None): 1.0,
    }
    after = {
        ("vllm:prefix_cache_queries_total", None): 25.0,
        (f"{name}_bucket", "0.1"): 3.0,
        (f"{name}_sum", None): 0.25,
        (f"{name}_count", None): 3.0,
    }
    counters, histograms = latency.growth(before, after)
    assert counters["prefix_cache_queries"] == 15.0 and counters["preemptions"] == 0.0
    first = histograms["time_to_first_token"]
    assert first["buckets"] == {"0.1": 2.0} and first["count"] == 2.0
    assert first["sum"] == pytest.approx(0.2)


def test_a_percentile_of_the_servers_histogram_is_given_as_its_bucket():
    def query(buckets: dict, total: float) -> dict:
        return {"histograms": {"x": {"buckets": buckets, "sum": total, "count": 4.0}}}

    rows = [
        query({"0.01": 1.0, "0.025": 4.0, "+Inf": 4.0}, 0.06),
        query({"0.01": 3.0, "0.025": 3.0, "+Inf": 4.0}, 0.14),
        {"histograms": {}},
    ]
    total = latency_summary.histogram(rows, "x")
    assert (total.count, total.mean(1000)) == (8.0, "25.0")
    assert total.bucket(0.50, 1000) == "0 to 10"
    assert total.bucket(0.80, 1000) == "10 to 25"
    assert total.bucket(0.95, 1000) == "over 25"
    assert latency_summary.histogram([], "x").mean() == ""


def test_no_latency_run_while_the_test_split_is_being_scored(tmp_path):
    registry_path = tmp_path / "registry.json"
    assert not latency.scoring_in_progress(registry_path)
    registry_path.write_text(json.dumps({"base-single-s1": {"state": "done"}}))
    assert not latency.scoring_in_progress(registry_path)
    registry_path.write_text(json.dumps({"base-single-s1": {"state": "in_progress"}}))
    assert latency.scoring_in_progress(registry_path)


@pytest.fixture
def sessions(fake_vllm, quiet_gpu, tmp_path, monkeypatch):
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
            difficulty="easy",
            starter_code="",
            function_name=None,
            public_tests=(Test("stdin", "1 2", expected, None),),
            encoded_private_tests=json.dumps(
                [{"input": "2 2", "output": "4", "testtype": "stdin"}]
            ),
        )
        # The public test of the last two expects a wrong sum, so nothing passes it.
        for name, expected in (("one", "3"), ("two", "3"), ("three", "4"), ("four", "4"))
    ]
    shape = {"top_p": 0.95, "max_tokens": 2000}
    frozen = {
        "sampling": {
            "single": {"n": 1, "temperature": 0.2, **shape},
            "multi": {"n": 8, "temperature": 0.6, **shape},
            "seeds": [1],
        },
        "serving": {"concurrent_sequences": {"single": 4, "multi": 8}},
        "execution": {"timeout_seconds": 6, "workers": 4},
        "test": {
            "models": ["base", "distilled"],
            "single_cost": "scored",
            "cost_passes": 2,
            "latency_seed": 1,
        },
        "adapters": {"distilled": {"role": "S2 and S3"}},
        "one_time_cost": {
            "sample_seconds": 500.0,
            "filter_seconds": 400.0,
            "train_seconds": 700.0,
            "dev_seconds": 20.0,
            "retry_seconds": 0.0,
        },
    }
    return frozen, problems, tmp_path


def test_every_strategy_answers_every_problem_one_query_at_a_time(sessions, fake_vllm):
    frozen, problems, tmp_path = sessions
    session = tmp_path / "latency"
    latency.run(frozen, session, problems, {}, "rehearsal")
    rows = [json.loads(line) for line in (session / "latency.jsonl").read_text().splitlines()]
    assert len(rows) == 4 * 4 and fake_vllm.most_in_flight == 1
    # Both models answer once before anything is timed.
    warm_up = serve.WARM_UP_MESSAGES[0]["content"]
    assert [body["model"] for body in fake_vllm.bodies[:2]] == ["base", "distilled"]
    assert sum(body["messages"][-1]["content"] == warm_up for body in fake_vllm.bodies) == 2
    assert [row["strategy"] for row in rows[4:8]] == ["S3", "S2", "S1", "S0"]
    assert [row["prompt_seen"] for row in rows[4:8]] == [False, True, False, True]
    for row in rows:
        if row["group"] == "single":
            assert row["public_test_seconds"] is None and row["selected_index"] is None
            assert row["wait_seconds"] == row["generation_seconds"]
        else:
            assert row["wait_seconds"] > row["generation_seconds"]
            passes = row["problem_id"] in ("one", "two")
            assert row["branch"] == ("all_pass" if passes else "most_pass")
        assert row["request_seed"] == 1_000_000 + row["problem_index"]
        assert row["prefix_cache_queries"] == 10.0
    replies = (session / "responses.jsonl").read_text().splitlines()
    assert len(replies) == 16 and len(json.loads(replies[1])["samples"]) == 8
    [record] = [json.loads(line) for line in (session / "costs.jsonl").read_text().splitlines()]
    assert (record["mode"], record["problems"]) == ("latency", 4)


def test_a_latency_session_is_summarized_with_the_test_sessions_pass_rates(sessions):
    frozen, problems, tmp_path = sessions
    test_session = tmp_path / "test"
    test_session.mkdir()
    eval_test.run(frozen, test_session, problems, {}, "rehearsal", tmp_path / "registry.json")
    session = tmp_path / "latency"
    latency.run(frozen, session, problems, {}, "rehearsal")
    text = latency_summary.summary(session, test_session, frozen)
    assert "| S0 | 4 |" in text and "| S3 | 4 |" in text
    assert "| S1 / S0 |" in text
    assert "| S0 | first | 1 |" in text and "| S0 | after the same model | 2 |" in text
    # 500 + 700 + 20 GPU-seconds, and 400 s of filtering.
    assert "= **1620** s" in text
    # Every strategy solves the same half of the problems, so the adapter is never paid back.
    assert "| S2 against S0 |" in text and "| none |" in text
    assert "Queries whose server counters could not be read: 0." in text


def test_a_strategy_that_missed_a_problem_is_not_summarized(sessions):
    frozen, problems, tmp_path = sessions
    session = tmp_path / "latency"
    latency.run(frozen, session, problems, {}, "rehearsal")
    lines = (session / "latency.jsonl").read_text().splitlines()
    (session / "latency.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SystemExit, match="did not answer"):
        latency_summary.read_rows(session)
