"""Runs one candidate against its tests inside the sandbox, one result line per test.

Compiling, calling and comparing are lcb_runner's functions; only the loops are ours.
"""

import json
import os
import resource
import signal
import sys


def emit(results_file, message: dict) -> None:
    results_file.write(json.dumps(message) + "\n")
    results_file.flush()


def failure_of(error: Exception) -> str:
    # lcb_runner tells a timeout from other errors by this same text match.
    return "timeout" if "timeoutexception" in repr(error).lower() else "runtime"


def stdin_outputs_match(testing_util, prediction: str, expected: str) -> bool:
    """The comparison inside lcb_runner's grade_stdio: stripped lines, then numbers as Decimal."""
    predicted_lines = testing_util.get_stripped_lines(prediction)
    expected_lines = testing_util.get_stripped_lines(expected)
    if len(predicted_lines) != len(expected_lines):
        return False
    for predicted_line, expected_line in zip(predicted_lines, expected_lines):
        if predicted_line == expected_line:
            continue
        converted, predicted_numbers = testing_util.convert_line_to_decimals(predicted_line)
        if not converted:
            return False
        converted, expected_numbers = testing_util.convert_line_to_decimals(expected_line)
        if not converted:
            return False
        if predicted_numbers != expected_numbers:
            return False
    return True


def prepare(testing_util, job: dict):
    """Compile the candidate and parse call arguments, as the official grade functions do first."""
    timeout_seconds = job["timeout_seconds"]
    if job["function_name"] is None:
        wrapped = testing_util.make_function(testing_util.clean_if_name(job["code"]))
        compiled = testing_util.compile_code(wrapped, timeout_seconds)
        method = testing_util.get_function(compiled, "wrapped_function")
        calls = None
    else:
        prefixed = testing_util.import_string + "\n\n" + job["code"]
        compiled = testing_util.compile_code(prefixed, timeout_seconds)
        method = testing_util.get_function(compiled, job["function_name"])
        calls = []
        for test in job["tests"]:
            arguments = [json.loads(line) for line in test["input"].split("\n")]
            accepted = [json.loads(test["expected"])]
            if test["alternative_expected"] is not None:
                accepted.append(json.loads(test["alternative_expected"]))
            calls.append((arguments, accepted))
    if method is None:
        raise LookupError("the candidate does not define the function under test")
    return method, calls


def run_call(method, arguments: list, accepted: list, timeout_seconds: int):
    signal.alarm(timeout_seconds)
    try:
        prediction = method(*arguments)
        signal.alarm(0)
        if isinstance(prediction, tuple):
            prediction = list(prediction)
        # The official check is `prediction == expected`; APPS tests carry a second accepted value.
        matched = prediction == accepted[0]
        if not matched and len(accepted) > 1:
            matched = prediction == accepted[1]
        return None if matched else "wrong_answer"
    except Exception as error:
        signal.alarm(0)
        return failure_of(error)
    finally:
        signal.alarm(0)


def run_stdin(testing_util, method, test: dict, timeout_seconds: int):
    failure = None
    signal.alarm(timeout_seconds)
    with testing_util.Capturing() as captured:
        try:
            testing_util.call_method(method, test["input"])
            signal.alarm(0)
        except Exception as error:
            signal.alarm(0)
            failure = failure_of(error)
        finally:
            signal.alarm(0)
    if failure is None and not stdin_outputs_match(testing_util, captured[0], test["expected"]):
        failure = "wrong_answer"
    return failure


def main() -> None:
    job_path, lcb_runner_root = sys.argv[1], sys.argv[2]
    with open(job_path) as handle:
        job = json.load(handle)
    # The candidate must not find the expected outputs on disk.
    os.unlink(job_path)
    # Results leave on the original stdout; whatever the candidate prints there goes nowhere.
    results_file = os.fdopen(os.dup(1), "w")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)

    sys.path.insert(0, lcb_runner_root)
    from lcb_runner.evaluation import testing_util

    resource.setrlimit(resource.RLIMIT_AS, (job["memory_bytes"], job["memory_bytes"]))
    signal.signal(signal.SIGALRM, testing_util.timeout_handler)
    testing_util.reliability_guard()
    emit(results_file, {"event": "loaded"})
    # From here on stderr belongs to the candidate; a startup error has already been reported.
    os.dup2(1, 2)

    try:
        method, calls = prepare(testing_util, job)
        compile_failure = None
    except SyntaxError:
        compile_failure = "syntax"
    except Exception:
        # The official evaluator reports every other load failure, a timeout included, as runtime.
        compile_failure = "runtime"
    emit(results_file, {"event": "compiled", "failure": compile_failure})
    if compile_failure is not None:
        return

    timeout_seconds = job["timeout_seconds"]
    for index, test in enumerate(job["tests"]):
        if calls is None:
            failure = run_stdin(testing_util, method, test, timeout_seconds)
        else:
            failure = run_call(method, *calls[index], timeout_seconds)
        emit(results_file, {"failure": failure})


if __name__ == "__main__":
    main()
