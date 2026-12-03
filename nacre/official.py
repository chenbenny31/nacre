"""The official LiveCodeBench evaluator, run in the same sandbox as our own runner (design §6)."""

import dataclasses
import json
import pathlib
import subprocess
import tempfile

from nacre import execute
from nacre.execute import Test

WORKER = pathlib.Path(__file__).with_name("official_worker.py")
FAILURE_OF_ERROR_CODE = {-2: "wrong_answer", -3: "timeout", -4: "runtime", -5: "runner_error"}


@dataclasses.dataclass(frozen=True)
class OfficialResult:
    passed: bool
    # The official evaluator stops at the first failing test, so this is all it tells about one.
    failure: str | None
    first_failure_index: int | None


def as_sample(tests: list[Test]) -> dict:
    """Tests in the form CodeGenerationProblem.get_evaluation_sample gives the evaluator."""
    return {
        "input_output": json.dumps(
            {
                "inputs": [test.input for test in tests],
                "outputs": [test.expected for test in tests],
                "fn_name": tests[0].function_name,
            }
        )
    }


def official_results(
    problems: list[tuple[list[str], list[Test]]], timeout_seconds: int, workers: int
) -> list[list[OfficialResult]]:
    """Grade each problem's candidates with codegen_metrics; one list of results per problem."""
    candidate_counts = {len(candidates) for candidates, _ in problems}
    if len(candidate_counts) > 1:
        # codegen_metrics asserts that every problem has as many candidates as the first.
        raise ValueError(f"problems differ in number of candidates: {sorted(candidate_counts)}")
    job = {
        "samples": [as_sample(tests) for _, tests in problems],
        "generations": [candidates for candidates, _ in problems],
        "timeout_seconds": timeout_seconds,
        "workers": workers,
        "memory_bytes": execute.MEMORY_BYTES,
    }
    with tempfile.TemporaryDirectory(prefix="nacre-official-") as work_directory:
        job_path = pathlib.Path(work_directory) / "job.json"
        output_path = pathlib.Path(work_directory) / "graded.json"
        job_path.write_text(json.dumps(job))
        arguments = [str(WORKER), str(job_path), str(output_path), str(execute.LCB_RUNNER_ROOT)]
        completed = subprocess.run(
            execute.sandbox_command(work_directory, arguments),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if completed.returncode != 0 or not output_path.exists():
            evaluator_error = completed.stderr.decode()[-2000:]
            raise RuntimeError(f"the official evaluator failed: {evaluator_error}")
        graded = json.loads(output_path.read_text())
    return [[_as_result(sample) for sample in problem] for problem in graded]


def _as_result(graded: dict) -> OfficialResult:
    if graded["passed"]:
        return OfficialResult(passed=True, failure=None, first_failure_index=None)
    failure = FAILURE_OF_ERROR_CODE[graded["error_code"]]
    # After a runner error the result list no longer says which test was running.
    index = None if failure == "runner_error" else graded["results_length"] - 1
    return OfficialResult(passed=False, failure=failure, first_failure_index=index)
