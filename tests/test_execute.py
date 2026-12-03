from nacre import execute
from nacre.execute import Test, first_failure, run_tests

ADD = "class Solution:\n    def add(self, left, right):\n        return left + right\n"
SUM_SCRIPT = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"


def call(arguments: str, expected: str, name: str = "add", alternative: str | None = None) -> Test:
    return Test("functional", arguments, expected, name, alternative)


def failures(code: str, tests: list[Test], timeout_seconds: int = 6) -> list[str | None]:
    return [result.failure for result in run_tests(code, tests, timeout_seconds)]


def test_every_call_test_runs_after_a_failure():
    tests = [call("1\n2", "3"), call("1\n2", "4"), call("[1]\n[2]", "[1, 2]")]
    results = run_tests(ADD, tests, 6)
    assert [result.passed for result in results] == [True, False, True]
    assert first_failure(results) == (1, "wrong_answer")
    assert first_failure(results[:1]) is None


def test_a_plain_function_and_a_returned_tuple_are_accepted():
    code = "def pair(left, right):\n    return (left, right)\n"
    assert failures(code, [call("1\n2", "[1, 2]", "pair")]) == [None]


def test_call_errors_are_told_apart():
    code = (
        "def run(mode):\n"
        "    if mode == 'raise':\n"
        "        raise ValueError(mode)\n"
        "    while mode == 'loop':\n"
        "        pass\n"
        "    return mode\n"
    )
    tests = [call(f'"{mode}"', f'"{mode}"', "run") for mode in ("raise", "loop", "fine")]
    assert failures(code, tests, timeout_seconds=1) == ["runtime", "timeout", None]


def test_a_syntax_error_fails_every_test_as_syntax():
    tests = [call("1\n2", "3"), call("1\n2", "3")]
    assert failures("def add(left, right:\n", tests) == ["syntax", "syntax"]


def test_other_load_failures_fail_every_test_as_runtime():
    tests = [call("1\n2", "3", "combine"), call("1\n2", "3", "combine")]
    other_name = "def other(left, right):\n    return left + right\n"
    assert failures(other_name, tests) == ["runtime", "runtime"]
    assert failures("raise ValueError('at import')\n", tests) == ["runtime", "runtime"]
    assert failures("import sys\nsys.exit(0)\n", tests) == ["runtime", "runtime"]


def test_state_carries_from_one_test_to_the_next_as_in_the_official_evaluator():
    code = "calls = []\ndef count():\n    calls.append(1)\n    return len(calls)\n"
    assert failures(code, [call("", "1", "count"), call("", "2", "count")]) == ["runtime", "runtime"]
    code = "calls = []\ndef count(step):\n    calls.append(step)\n    return len(calls)\n"
    assert failures(code, [call("1", "1", "count"), call("1", "2", "count")]) == [None, None]


def test_a_dead_interpreter_fails_one_test_and_the_rest_still_run():
    code = "import os\ndef run(mode):\n    if mode == 'die':\n        os._exit(3)\n    return mode\n"
    tests = [call('"ok"', '"ok"', "run"), call('"die"', '"die"', "run"), call('"ok"', '"ok"', "run")]
    assert failures(code, tests) == [None, "runtime", None]


def test_a_hang_that_swallows_the_alarm_is_killed_as_a_timeout(monkeypatch):
    monkeypatch.setattr(execute, "WATCHDOG_GRACE_SECONDS", 1)
    code = (
        "def run(mode):\n"
        "    while mode == 'hang':\n"
        "        try:\n"
        "            while True:\n"
        "                pass\n"
        "        except BaseException:\n"
        "            pass\n"
        "    return mode\n"
    )
    tests = [call('"hang"', '"hang"', "run"), call('"ok"', '"ok"', "run")]
    assert failures(code, tests, timeout_seconds=1) == ["timeout", None]


def test_stdin_output_is_compared_by_stripped_lines_and_then_as_numbers():
    tests = [
        Test("stdin", "1 2\n", "3\n"),
        Test("stdin", "1 2", "  3  "),
        Test("stdin", "1 2", "3.0"),
        Test("stdin", "1 2", "4"),
        Test("stdin", "1 2", "3\n3"),
        Test("stdin", "x", "0"),
    ]
    assert failures(SUM_SCRIPT, tests) == [None, None, None, "wrong_answer", "wrong_answer", "runtime"]


def test_stdin_script_under_a_main_guard_reads_input_and_may_exit():
    code = (
        "import sys\n"
        "def main():\n"
        "    first = input()\n"
        "    rest = sys.stdin.readline()\n"
        "    print(int(first) + int(rest))\n"
        "    sys.exit(0)\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    assert failures(code, [Test("stdin", "2\n3\n", "5")]) == [None]


def test_stdin_timeout_and_what_follows():
    code = "word = input()\nwhile word == 'loop':\n    pass\nprint(word)\n"
    tests = [Test("stdin", "loop", "loop"), Test("stdin", "fine", "fine")]
    assert failures(code, tests, timeout_seconds=1) == ["timeout", None]


def test_prints_in_a_call_solution_do_not_disturb_the_results():
    code = (
        "import sys\n"
        "def add(left, right):\n"
        "    print('noise')\n"
        "    print('noise', file=sys.stderr)\n"
        "    return left + right\n"
    )
    assert failures(code, [call("1\n2", "3"), call("2\n2", "4")]) == [None, None]


def test_the_alternative_expected_value_is_accepted_as_well():
    code = "def one(value):\n    return value\n"
    tests = [
        call("5", "[5]", "one", alternative="5"),
        call("[5]", "[5]", "one", alternative="5"),
        call("6", "[5]", "one", alternative="5"),
        call("5", "[5]", "one"),
    ]
    assert failures(code, tests) == [None, None, "wrong_answer", "wrong_answer"]


def test_the_sandbox_has_no_network_a_memory_limit_and_no_job_file():
    code = (
        "import os, socket\n"
        "def probe(what):\n"
        "    if what == 'network':\n"
        "        try:\n"
        "            socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "            return 'reachable'\n"
        "        except OSError:\n"
        "            return 'blocked'\n"
        "    if what == 'memory':\n"
        "        return len(bytearray(5 * 2**30))\n"
        "    return sorted(os.listdir('.'))\n"
    )
    tests = [
        call('"network"', '"blocked"', "probe"),
        call('"memory"', "0", "probe"),
        call('"files"', "[]", "probe"),
    ]
    assert failures(code, tests) == [None, "runtime", None]


def test_no_tests_means_no_results():
    assert run_tests(ADD, [], 6) == []


def test_stopping_at_the_first_failure_ends_the_list_there():
    tests = [call("1\n2", "3"), call("1\n2", "4"), call("1\n2", "3")]
    results = run_tests(ADD, tests, 6, stop_at_first_failure=True)
    assert [result.failure for result in results] == [None, "wrong_answer"]
    assert len(run_tests(ADD, [tests[0], tests[2]], 6, stop_at_first_failure=True)) == 2


def test_stopping_at_the_first_failure_gives_one_result_for_code_that_does_not_load():
    tests = [call("1\n2", "3"), call("1\n2", "3")]
    results = run_tests("def add(left, right:\n", tests, 6, stop_at_first_failure=True)
    assert [result.failure for result in results] == ["syntax"]
