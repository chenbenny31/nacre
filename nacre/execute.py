"""Run a candidate against tests in a sandbox, every test to the end (design §6)."""

import concurrent.futures
import dataclasses
import json
import os
import pathlib
import select
import subprocess
import sys
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
LCB_RUNNER_ROOT = REPO_ROOT / "third_party" / "LiveCodeBench"
WORKER = pathlib.Path(__file__).with_name("execute_worker.py")
# The official evaluator's comments name 4 GB; it sets no limit itself.
MEMORY_BYTES = 4 * 2**30
# A test may take its timeout; past this margin the interpreter is hung and gets killed.
WATCHDOG_GRACE_SECONDS = 5
# Reading the job is untimed in the official evaluator; hidden tests reach tens of megabytes.
LOAD_SECONDS = 120


@dataclasses.dataclass(frozen=True)
class Test:
    """One test in lcb_runner's encoding: a JSON value per line for a call, raw text for stdin."""

    # Keeps pytest from collecting this class because of its name.
    __test__ = False

    kind: str
    input: str
    expected: str
    function_name: str | None = None
    # APPS wraps a call's expected value in a one-element list; this is the value inside.
    alternative_expected: str | None = None


@dataclasses.dataclass(frozen=True)
class TestResult:
    """failure is None, "syntax", "runtime", "timeout" or "wrong_answer"."""

    __test__ = False

    passed: bool
    failure: str | None


def failed(failure: str) -> TestResult:
    return TestResult(passed=False, failure=failure)


def sandbox_command(work_directory: pathlib.Path, arguments: list[str]) -> list[str]:
    return [*sandbox_prefix(work_directory), sys.executable, "-I", *arguments]


def sandbox_prefix(work_directory: pathlib.Path, environment: dict | None = None) -> list[str]:
    """No network, a read-only filesystem, a private /tmp and one writable directory."""
    settings = [part for name, value in (environment or {}).items()
                for part in ("--setenv", name, str(value))]
    return [
        "bwrap",
        "--unshare-net",
        # With its own process namespace, killing the sandbox kills whatever the candidate started.
        "--unshare-pid",
        "--die-with-parent",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        # A checkout that lives under /tmp would otherwise vanish behind the private /tmp.
        "--ro-bind", str(REPO_ROOT), str(REPO_ROOT),
        "--bind", str(work_directory), str(work_directory),
        "--chdir", str(work_directory),
        *settings,
        "--",
    ]


class _Messages:
    """JSON lines from the worker, each awaited for a limited time."""

    def __init__(self, stream):
        self.descriptor = stream.fileno()
        self.pending = b""
        self.timed_out = False

    def next(self, seconds: float) -> dict | None:
        """The next message, or None when the worker ended or stayed silent too long."""
        deadline = time.monotonic() + seconds
        while b"\n" not in self.pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.descriptor], [], [], remaining)[0]:
                self.timed_out = True
                return None
            chunk = os.read(self.descriptor, 65536)
            if not chunk:
                return None
            self.pending += chunk
        line, _, self.pending = self.pending.partition(b"\n")
        return json.loads(line)


def _run_worker(
    code: str, tests: list[Test], timeout_seconds: int, stop_at_first_failure: bool
) -> tuple[list[TestResult], tuple[str, str] | None]:
    """Results for a prefix of the tests, and why the worker stopped early if it did.

    The reason is ("compile", failure), ("died", failure) or, when asked to stop at the
    first failing test, ("stopped", failure); None means every test ran.
    """
    job = {
        "code": code,
        "function_name": tests[0].function_name,
        "timeout_seconds": timeout_seconds,
        "memory_bytes": MEMORY_BYTES,
        "tests": [
            {
                "input": test.input,
                "expected": test.expected,
                "alternative_expected": test.alternative_expected,
            }
            for test in tests
        ],
    }
    patience = timeout_seconds + WATCHDOG_GRACE_SECONDS
    results = []
    with tempfile.TemporaryDirectory(prefix="nacre-") as work_directory:
        job_path = pathlib.Path(work_directory) / "job.json"
        job_path.write_text(json.dumps(job))
        worker = subprocess.Popen(
            sandbox_command(work_directory, [str(WORKER), str(job_path), str(LCB_RUNNER_ROOT)]),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            messages = _Messages(worker.stdout)
            if messages.next(LOAD_SECONDS) is None:
                worker.kill()
                # Nothing of the candidate has run yet, so this is our fault, not a test result.
                startup_error = worker.stderr.read().decode()[-2000:]
                raise RuntimeError(f"the test worker did not start: {startup_error}")
            compiled = messages.next(patience)
            if compiled is None:
                return results, ("compile", "timeout" if messages.timed_out else "runtime")
            if compiled["failure"] is not None:
                return results, ("compile", compiled["failure"])
            for _ in tests:
                message = messages.next(patience)
                if message is None:
                    return results, ("died", "timeout" if messages.timed_out else "runtime")
                failure = message["failure"]
                results.append(TestResult(passed=failure is None, failure=failure))
                if stop_at_first_failure and failure is not None:
                    return results, ("stopped", failure)
            return results, None
        finally:
            worker.kill()
            worker.wait()
            worker.stdout.close()
            worker.stderr.close()


def run_tests(
    code: str, tests: list[Test], timeout_seconds: int, stop_at_first_failure: bool = False
) -> list[TestResult]:
    """One result per test. Tests share an interpreter, as officially, until it dies or hangs.

    With stop_at_first_failure the list ends at the first failing test; only the APPS filter,
    which needs no more than pass or fail, asks for that.
    """
    results = []
    while len(results) < len(tests):
        finished, stopped = _run_worker(
            code, tests[len(results) :], timeout_seconds, stop_at_first_failure
        )
        results.extend(finished)
        if stopped is None:
            break
        phase, failure = stopped
        if phase == "stopped":
            break
        if stop_at_first_failure:
            results.append(failed(failure))
            break
        if phase == "compile":
            results.extend(failed(failure) for _ in tests[len(results) :])
        else:
            # The interpreter died or hung in this test; a fresh one takes the tests after it.
            results.append(failed(failure))
    return results


def first_failure(results: list[TestResult]) -> tuple[int, str] | None:
    for index, result in enumerate(results):
        if not result.passed:
            return index, result.failure
    return None


def run_tests_many(
    jobs: list[tuple[str, list[Test]]], timeout_seconds: int, workers: int
) -> list[list[TestResult]]:
    """run_tests for many candidates at once; each thread only waits on its sandbox."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_tests, code, tests, timeout_seconds) for code, tests in jobs]
        return [future.result() for future in futures]
