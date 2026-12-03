import json

import yaml

from nacre.distill import filter as distill_filter
from nacre.distill import sample
from nacre.execute import REPO_ROOT, Test

SUM = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"
# Right whenever the two numbers are equal: passes "1 1" and "2 2", fails "1 2".
DOUBLE = "import sys\nprint(2 * int(sys.stdin.read().split()[0]))\n"


def stdin_tests(*pairs) -> list[Test]:
    return [Test("stdin", f"{left} {right}", str(left + right)) for left, right in pairs]


def row(problem_id, sample_index, reply_hash, passed=True, has_code=True, tokens=100):
    return {
        "problem_id": problem_id,
        "sample_index": sample_index,
        "difficulty": "introductory",
        "tests": 12,
        "prompt_tokens": 500,
        "completion_tokens": tokens,
        "finish_reason": "stop",
        "has_code": has_code,
        "reply_hash": reply_hash,
        "passed": passed,
        "passed_first_half": passed,
        "passed_second_half": passed,
    }


def test_a_problem_with_few_tests_is_judged_on_all_of_them_at_once():
    tests = stdin_tests((1, 1), (1, 2), (2, 2))
    assert distill_filter.judge(SUM, tests, 6) == (True, None)
    assert distill_filter.judge(DOUBLE, tests, 6) == (False, None)


def test_a_problem_with_many_tests_is_judged_half_by_half():
    # Even-numbered tests have equal numbers, so DOUBLE passes that half and fails the other.
    pairs = [(index, index if index % 2 == 0 else index + 1) for index in range(10)]
    tests = stdin_tests(*pairs)
    assert distill_filter.judge(SUM, tests, 6) == (True, True)
    assert distill_filter.judge(DOUBLE, tests, 6) == (True, False)
    assert distill_filter.judge("print(0)\n", tests[1:] + tests[:1], 6) == (False, None)


def test_training_marks_follow_the_order_deduplicate_cap_length():
    rows = [
        row(1, 0, "a", has_code=False, passed=False),
        row(1, 1, "b", passed=False),
        row(1, 2, "c"),
        row(1, 3, "c"),
        row(1, 4, "d", tokens=2000),
        row(1, 5, "e"),
        row(2, 0, "c"),
    ]
    distill_filter.mark_training(rows, max_per_problem=2, max_tokens=2048)
    assert [one["outcome"] for one in rows] == [
        "no_code", "failed", "kept", "duplicate", "too_long", "over_cap", "kept",
    ]  # fmt: skip


def test_the_control_draws_as_many_replies_as_were_kept_without_looking_at_the_tests():
    rows = [row(1, index, f"h{index}", passed=index in (2, 5)) for index in range(8)]
    rows += [row(2, index, "same", passed=False) for index in range(8)]
    rows += [
        row(3, index, f"k{index}", tokens=100 if index else 3000) for index in range(8)
    ]
    distill_filter.mark_training(rows, max_per_problem=2, max_tokens=2048)
    distill_filter.mark_control(rows, seed=0, max_tokens=2048)
    by_problem = {name: [one for one in rows if one["problem_id"] == name] for name in (1, 2, 3)}
    assert sum(one["control"] for one in by_problem[1]) == 2
    assert sum(one["control"] for one in by_problem[2]) == 0
    # Problem 3's over-long first reply took one of the two places, so one reply was kept;
    # the control draws one as well, and never the over-long one.
    assert [one["outcome"] for one in by_problem[3][:3]] == ["too_long", "kept", "over_cap"]
    assert sum(one["control"] for one in by_problem[3]) == 1
    assert not by_problem[3][0]["control"]
    first_draw = [one["control"] for one in rows]
    distill_filter.mark_control(rows, seed=0, max_tokens=2048)
    assert [one["control"] for one in rows] == first_draw
    distill_filter.mark_control(rows, seed=1, max_tokens=2048)
    assert sum(one["control"] for one in rows) == sum(first_draw)


def test_statement_overlaps_find_exact_and_near_copies_only():
    statement = "Given an array of integers find the two numbers that add up to the target value."
    evaluation = {"lcb-1": statement, "lcb-2": "Count the islands in a grid of ones and zeros."}
    training = {
        "apps-1": statement.upper(),
        "apps-2": statement + " Return their indices.",
        "apps-3": "Print the largest prime factor of the number given on the first line of input.",
    }
    found = {one["training"]: one for one in distill_filter.statement_overlaps(training, evaluation)}
    assert set(found) == {"apps-1", "apps-2"}
    assert found["apps-1"]["exact"] and not found["apps-2"]["exact"]
    assert found["apps-2"]["evaluation"] == "lcb-1"


def test_the_trial_subset_is_fixed_by_its_seed_and_keeps_the_list_order():
    problems = list(range(50))
    chosen = sample.trial_problems(problems, 10, seed=0)
    assert len(chosen) == 10 and chosen == sorted(chosen)
    assert sample.trial_problems(problems, 10, seed=0) == chosen
    assert sample.trial_problems(problems, 10, seed=1) != chosen


def test_judged_replies_become_a_training_set_and_a_summary():
    class Problem:
        problem_id, difficulty, style = 7, "introductory", "stdin"
        tests = tuple(stdin_tests(*[(index, index) for index in range(6)]))

    fenced = "```python\n{}```\n".format
    texts = (fenced(SUM), "no code", fenced("print(0)\n"), fenced(SUM), fenced(DOUBLE))
    replies = [
        {
            "problem_id": 7,
            "prompt_tokens": 300,
            "samples": [
                {"response_text": text, "completion_tokens": 50, "finish_reason": "stop"}
                for text in texts
            ],
        }
    ]
    rows, seconds = distill_filter.judge_replies(replies, {7: Problem}, 6, workers=4)
    distill_filter.mark_training(rows, max_per_problem=2, max_tokens=2048)
    distill_filter.mark_control(rows, seed=0, max_tokens=2048)
    assert [one["outcome"] for one in rows] == ["kept", "no_code", "failed", "duplicate", "kept"]
    assert seconds > 0
    stats = distill_filter.statistics_of(rows)
    assert (stats["training_samples"], stats["control_samples"]) == (2, 2)
    assert stats["problems_with_two_kept"] == 1 and stats["audit_problems"] == 0
    config = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())
    stats.update(sample_seconds=12.0, filter_seconds=3.0, workers=4, statement_overlaps=[])
    text = distill_filter.summary(stats, config)
    assert "| kept | 2 (40.0%) |" in text
    assert "FEWER THAN the 1000" in text
    assert json.dumps(stats)
