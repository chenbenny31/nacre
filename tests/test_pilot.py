import datetime
import json

import yaml

from nacre import pilot, pilot_summary, serve
from nacre.data import lcb
from nacre.execute import REPO_ROOT, Test

SUM = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"


def config() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())


def cost(tokens_per_second: float, preemptions: int = 0, seconds: float = 10.0) -> dict:
    return {
        "completion_tokens": tokens_per_second * seconds,
        "generation_seconds": seconds,
        "problems": 100,
        "preemptions": preemptions,
    }


def test_the_plan_scores_four_jobs_first_and_reverses_the_timing_order_every_round():
    planned = pilot.plan(config(), "dev")
    scored = [item.spec.run_id for item in planned if item.scored]
    assert scored == ["s0", "s1-t0.2", "s1-t0.6", "s1-t1.0"]
    assert [item.scored for item in planned[:4]] == [True] * 4
    rounds = [
        [item.spec.run_id.split("-", 1)[1] for item in planned if item.spec.run_id.startswith(name)]
        for name in ("r1-", "r2-", "r3-")
    ]
    assert rounds[0][0] == "once-c48" and rounds[0][-1] == "multi-c256"
    assert rounds[1] == rounds[0][::-1]
    assert rounds[2] == rounds[0]


def test_the_jobs_of_a_round_send_the_same_requests_and_never_a_scored_one():
    planned = pilot.plan(config(), "dev")
    seeds = {item.spec.run_id: item.spec.seed for item in planned}
    assert {seeds[name] for name in seeds if name.startswith("r2-")} == {102}
    assert seeds["s0"] == seeds["s1-t0.6"] == 1
    passes = {item.spec.run_id: item.passes for item in planned}
    assert (passes["r1-once-c64"], passes["r1-single-c64"], passes["r1-multi-c256"]) == (1, 8, 1)
    splits = {item.spec.run_id: item.spec.split for item in planned}
    assert (splits["s0"], splits["s1-t1.0"], splits["r1-once-c64"]) == ("dev", "dev", "timing")
    # The short job runs wherever the long one does, so the two differ in length only.
    sequences = {item.spec.run_id: item.spec.concurrent_sequences for item in planned}
    assert sequences["r1-once-c48"] == sequences["r1-single-c48"] == 48


def test_a_timing_only_plan_leaves_out_the_scored_jobs_and_nothing_else():
    full = pilot.plan(config(), "dev")
    timing = pilot.plan(config(), "dev", timing_only=True)
    assert not any(item.scored for item in timing)
    assert timing == [item for item in full if not item.scored]


def test_the_highest_throughput_without_preemption_is_chosen():
    rounds = {16: [cost(900), cost(1000), cost(1100)], 32: [cost(1900), cost(2000), cost(2100)]}
    assert pilot_summary.choose_concurrency(rounds) == 32
    slower_above = {**rounds, 64: [cost(1500)] * 3}
    assert pilot_summary.choose_concurrency(slower_above) == 32


def test_a_higher_concurrency_within_the_tie_tolerance_is_taken_instead():
    rounds = {32: [cost(2000)] * 3, 64: [cost(1950)] * 3, 128: [cost(1900)] * 3}
    assert pilot_summary.choose_concurrency(rounds) == 64


def test_a_concurrency_with_a_preemption_in_any_round_is_not_chosen():
    rounds = {64: [cost(2000)] * 3, 128: [cost(3000), cost(3000, preemptions=1), cost(3000)]}
    assert pilot_summary.choose_concurrency(rounds) == 64
    assert pilot_summary.choose_concurrency({128: [cost(3000, preemptions=2)]}) is None


def test_the_fill_ratio_compares_median_seconds_per_request():
    once = [cost(1, seconds=30), cost(1, seconds=20), cost(1, seconds=25)]
    many = [cost(1, seconds=10)] * 3
    assert pilot_summary.fill_ratio(once, many) == 2.5
    assert pilot_summary.fill_differs(2.5) and pilot_summary.fill_differs(0.8)
    assert not pilot_summary.fill_differs(1.09) and not pilot_summary.fill_differs(0.95)


def test_short_and_long_jobs_are_compared_only_at_the_chosen_concurrency():
    long_jobs = {"c48": [cost(2000, seconds=10)] * 3, "c64": [cost(2100, seconds=10)] * 3}
    short_jobs = {"c48": [cost(1, seconds=99)] * 3, "c64": [cost(1, seconds=12)] * 3}
    compared = pilot_summary.fill_outcome({"once": short_jobs, "single": long_jobs})
    assert "at 64 concurrent sequences" in compared and "**1.20**, more than" in compared
    # A session from before the short job ran at every point: its ratio would mix two things.
    earlier = {"once": {}, "single": {**long_jobs, "once": short_jobs["c64"]}}
    assert "no one-pass job at 64" in pilot_summary.fill_outcome(earlier)
    assert "Ratio" not in pilot_summary.fill_outcome(earlier)


def test_the_time_to_a_share_of_the_tokens_leaves_out_the_tail():
    series = [
        {"seconds": 0.0, "server_generation_tokens": 1000.0},
        {"seconds": 1.0, "server_generation_tokens": 1500.0},
        {"seconds": 2.0, "server_generation_tokens": 1960.0},
        {"seconds": 3.0, "server_generation_tokens": 1980.0},
        {"seconds": 9.0, "server_generation_tokens": 2000.0},
    ]
    assert pilot_summary.seconds_to_share_of_tokens(series, 0.95) == 2.0
    assert pilot_summary.seconds_to_share_of_tokens(series, 1.0) == 9.0
    assert pilot_summary.seconds_to_share_of_tokens(series[:1], 0.95) is None
    assert pilot_summary.seconds_to_share_of_tokens([{"seconds": 0.0}], 0.95) is None


def test_the_official_stop_sequence_matters_only_when_it_cuts_the_code():
    after = "```python\nvalue = 1\n```\n### Explanation\nIt sets a value."
    inside = "```python\n### helper\nvalue = 1\n```"
    before = "### Solution\n```python\nvalue = 1\n```"
    assert not pilot_summary.official_stop_changes_code(after)
    assert pilot_summary.official_stop_changes_code(inside)
    assert pilot_summary.official_stop_changes_code(before)
    assert not pilot_summary.official_stop_changes_code("no code and no marker")


def test_a_whole_pilot_session_runs_and_is_summarized(fake_vllm, quiet_gpu, tmp_path, monkeypatch):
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
            encoded_private_tests=json.dumps([{"input": "2 2", "output": "4", "testtype": "stdin"}]),
        )
        # The second problem's public test expects a wrong sum, so nothing passes it.
        for name, difficulty, expected in (("first", "easy", "3"), ("second", "hard", "4"))
    ]
    small = config()
    small["pilot"].update(timing_rounds=2, single_passes=2, single_concurrency=[8])
    small["serving"].update(concurrent_sequences=8, concurrency_sweep=[8, 16])
    small["execution"]["workers"] = 4
    session = tmp_path / "session"
    session.mkdir()
    pilot.run(small, session, problems, problems[:1], "rehearsal")

    assert not (session / "r1-once-c8" / "samples.jsonl").exists()
    assert (session / "r1-once-c8" / "responses.jsonl").exists()
    # Timing jobs sample their own problem list: here one problem, twice in a two-pass job.
    timed = (session / "r1-single-c8" / "responses.jsonl").read_text().splitlines()
    assert [json.loads(line)["problem_id"] for line in timed] == ["first", "first"]
    assert len((session / "comparisons.jsonl").read_text().splitlines()) == 2 * (1 + 3 * 8)
    text = pilot_summary.summary(session)
    assert "| s0 | 2 | 1 (50.0%) | 1 | 1 of 1 | 0 of 0 | 0 of 1 | 1 of 2 | 0 / 0 / 0 |" in text
    assert "| s1-t0.6 | 2 | 1 (50.0%) | 1 | 1 of 1 | 0 of 0 | 0 of 1 | 8 of 16 | 1 / 1 / 0 |" in text
    assert "The single-sample pass rate, 50.0%, is inside the readable range" in text
    assert "| Compared | 50 |" in text and "(these block the freeze) | 0 |" in text
    assert "By the rule, single-sample jobs run with **8** concurrent sequences." in text
    assert "By the rule, 8-sample jobs run with **" in text
    assert "Ratio of the medians: **" in text
    assert "No job missed a GPU or server reading." in text
    assert "tracked_files_changed" in text and "server: fake server" in text

    timing_session = tmp_path / "timing"
    timing_session.mkdir()
    pilot.run(small, timing_session, problems, problems[:1], "rehearsal", timing_only=True)
    assert not (timing_session / "s0").exists()
    assert not (timing_session / "comparisons.jsonl").exists()
    timing_text = pilot_summary.summary(timing_session)
    assert "This session has timing jobs only; nothing was scored." in timing_text
    assert "## Pass rates" not in timing_text
    assert "By the rule, single-sample jobs run with **8** concurrent sequences." in timing_text
