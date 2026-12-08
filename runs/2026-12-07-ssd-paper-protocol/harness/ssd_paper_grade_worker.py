"""Runs the grader of the paper's released code (apple/ml-ssd, evaluation/) inside the sandbox.

One line of JSON per problem goes to the output as it is graded, so a stopped run goes on.
"""

import gc
import json
import os
import pathlib
import resource
import sys
import time
import types

# What the paper's grader puts in a failed test's output when the code raised or never ran.
RAISED = ("Runtime error:", "Error:", "Compilation failed", "Could not find wrapped_function")


def failure_kind(entry: dict) -> str:
    """The kind of the first failing test, as far as the paper's grader tells kinds apart."""
    if entry["correctness"]:
        return ""
    if entry["reason"] == "Does not contain code component.":
        return "no_code"
    if entry["reason"] != "Code is incorrect.":
        return "runner_error"
    output = entry["test_output"] or ""
    if output == "Error: Time out!":
        return "timeout"
    # For a function problem the grader gives the bare message of an error, like a wrong value.
    return "runtime" if output.startswith(RAISED) else "wrong_answer"


def main() -> None:
    job_path, output_path, paper_code_root = sys.argv[1:4]
    with open(job_path) as handle:
        job = json.load(handle)
    # benchmark.py imports these two to generate and to load problems; grading uses neither.
    sys.modules["vllm"] = types.SimpleNamespace(SamplingParams=None)
    sys.modules["datasets"] = types.SimpleNamespace(
        Dataset=None, concatenate_datasets=None, load_dataset=None
    )
    sys.path.insert(0, paper_code_root)
    from evaluation import benchmark, livecodebench_utils

    paper_guard = livecodebench_utils.reliability_guard

    def guard_with_memory_limit():
        # The one change to the paper's grader: the address-space limit our own runner sets.
        resource.setrlimit(resource.RLIMIT_AS, (job["memory_bytes"], job["memory_bytes"]))
        paper_guard()

    livecodebench_utils.reliability_guard = guard_with_memory_limit
    grader = benchmark.LiveCodeBenchV6(llm=None, tokenizer=None)

    def example_of(problem_id: str) -> tuple[dict, str]:
        path, offset, length = job["rows"][problem_id]
        with open(path, "rb") as handle:
            handle.seek(offset)
            row = json.loads(handle.read(length))
        try:
            tests = livecodebench_utils.translate_private_test_cases(row["private_test_cases"])
            decoded_as = "packed"
        except Exception:
            # Older problems hold their hidden tests as plain JSON, which that function rejects.
            tests, decoded_as = json.loads(row["private_test_cases"]), "plain"
        return livecodebench_utils.map_to_example({**row, "private_test_cases": tests}), decoded_as

    def grade_problem(problem_id: str) -> dict:
        example, decoded_as = example_of(problem_id)
        graded_by_code = {}

        def grade(blocks: list[str]) -> dict:
            # The paper's code grades the last of the blocks it is given.
            code = blocks[-1] if blocks else None
            if code not in graded_by_code:
                started = time.monotonic()
                entry = grader.evaluate_single_example({**example, "model_answer": blocks})
                graded_by_code[code] = {
                    "passed": bool(entry["correctness"]),
                    "failure": failure_kind(entry),
                    "tests": len(example["test"]),
                    "tests_passed": entry["num_tests_passed"],
                    "seconds": round(time.monotonic() - started, 1),
                }
                # Each grading starts a manager process, which ends when its objects are freed.
                gc.collect()
            return graded_by_code[code]

        cells = {}
        for cell, replies in job["cells"].items():
            if problem_id in replies:
                found = [benchmark.has_code(text) for text in replies[problem_id]]
                cells[cell] = [
                    {
                        "last": grade(blocks),
                        "first": grade(blocks[:1]),
                        # What a reply closed at its second block would have had graded.
                        "second": grade(blocks[:2]),
                    }
                    for blocks in found
                ]
        return {"problem_id": problem_id, "hidden_tests": decoded_as, "cells": cells}

    # The paper's code grades from a pool of threads, and a test process started beside other
    # threads can hang. Here every process grades one reply at a time and takes the next
    # problem that no other process has claimed.
    claims = pathlib.Path(output_path).parent / "claims"
    with open(output_path, "a") as output:
        for problem_id in sorted(job["rows"]):
            try:
                os.close(os.open(claims / problem_id, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            output.write(json.dumps(grade_problem(problem_id)) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
