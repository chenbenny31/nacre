"""Candidate tasks from a commit, and the sandbox runs that decide whether one is a task.

A candidate is a function the commit changed, graded by the tests the commit changed. It
becomes a task only if the commit's own code passes those tests twice, and a stubbed body and,
when the function existed before, its previous version each fail at least one of them.
"""

import dataclasses
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

from nacre.execute import sandbox_prefix
from nacre.repo_bench import history, source

# A test that cannot finish in this long counts as failed; a whole run gets the same per test.
SECONDS_PER_TEST = 60
SETUP_SECONDS = 60


@dataclasses.dataclass(frozen=True)
class Repo:
    name: str
    path: Path
    head: str
    # The source tree whose functions become tasks, such as "sympy".
    package: str
    # "pytest", or "django" for Django's own tests/runtests.py.
    runner: str
    release_day: str | None
    # Where a shallow clone starts, so fetched pull requests stop there too.
    since: str
    # The interpreter whose environment has the repo's test dependencies.
    python: str
    # A module the repo reads its version from, which a git archive lacks the metadata to build.
    version_module: str | None = None
    # The workbench uses its own interpreter and exposes only the runtime and a temporary tree.
    local_python: bool = False


@dataclasses.dataclass(frozen=True)
class Candidate:
    repo: str
    commit: str
    parent: str
    side: str
    path: str
    qualname: str
    new: bool
    tests: tuple[str, ...]


def is_test(path: str) -> bool:
    parts = path.split("/")
    return path.endswith(".py") and (
        parts[-1].startswith("test_") or parts[-1] in ("tests.py", "conftest.py")
        or "tests" in parts[:-1])


def test_id(repo: Repo, path: str, qualname: str) -> str | None:
    if repo.runner == "pytest":
        # pytest collects only Test classes, and one id it cannot find stops the whole run.
        if any(not name.startswith("Test") for name in qualname.split(".")[:-1]):
            return None
        return f"{path}::{qualname.replace('.', '::')}"
    if not path.startswith("tests/"):
        return None
    return path[len("tests/"):-len(".py")].replace("/", ".") + "." + qualname


def parsed(text: str | None) -> bool:
    try:
        source.functions(text or "")
        return True
    except SyntaxError:
        return False


def candidates(repo: Repo, commit: history.Commit, side: str) -> list[Candidate]:
    files = history.changed_files(repo.path, commit.parent, commit.sha)
    tests = []
    for path in filter(is_test, files):
        before = history.show(repo.path, commit.parent, path)
        after = history.show(repo.path, commit.sha, path)
        if not (parsed(before) and parsed(after)):
            continue
        for name in source.changed(before, after):
            if name.rsplit(".", 1)[-1].startswith("test") and (
                    identifier := test_id(repo, path, name)) is not None:
                tests.append(identifier)
    if not tests:
        return []
    found = []
    for path in files:
        if not path.endswith(".py") or not path.startswith(repo.package + "/") or is_test(path):
            continue
        before = history.show(repo.path, commit.parent, path)
        after = history.show(repo.path, commit.sha, path)
        if not (parsed(before) and parsed(after)):
            continue
        old = source.functions(before) if before is not None else {}
        for name in source.changed(before, after):
            function = source.functions(after)[name]
            # One-statement bodies leave nothing to write, and a body on the def line cannot
            # be stubbed apart from the signature.
            if function.statements < 2 or function.body_line == function.def_line:
                continue
            found.append(Candidate(repo.name, commit.sha, commit.parent, side, path, name,
                                   name not in old, tuple(tests)))
    return found


def materialize(repo: Repo, commit: str, tree: Path) -> None:
    tree.mkdir(parents=True)
    archive = subprocess.Popen(["git", "-C", str(repo.path), "archive", commit],
                               stdout=subprocess.PIPE)
    with tarfile.open(fileobj=archive.stdout, mode="r|") as stream:
        stream.extractall(tree, filter="data")
    if archive.wait() != 0:
        raise RuntimeError(f"git archive {commit} failed in {repo.path}")
    if repo.version_module:
        (tree / repo.version_module).write_text(
            f'__version__ = "0+nacre"\n__commit_id__ = "{commit}"\n')


def _local_sandbox(tree: Path) -> list[str]:
    """Give pytest the Python runtime, the checked-out snapshot and a private temp directory."""
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--tmpfs", "/tmp", "--dev", "/dev", "--proc", "/proc"]
    for directory in dict.fromkeys(("/usr", "/bin", "/lib", "/lib64", sys.base_prefix, sys.prefix)):
        if Path(directory).is_dir() and directory != "/":
            args.extend(("--ro-bind", directory, directory))
    # uv can link the venv through a minor-version alias outside the resolved base prefix.
    alias = Path(sys._base_executable).parent.parent
    if alias.is_symlink() and alias.resolve() == Path(sys.base_prefix):
        args.extend(("--symlink", sys.base_prefix, str(alias)))
    return [*args, "--bind", str(tree), str(tree), "--chdir", str(tree),
            "--setenv", "PATH", f"{sys.prefix}/bin:/usr/bin:/bin",
            "--setenv", "HOME", "/tmp", "--setenv", "PYTHONNOUSERSITE", "1",
            "--setenv", "PYTHONPATH", f"{tree}/src:{tree}",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--"]


def run_tests(repo: Repo, tree: Path, tests: list[str]) -> dict[str, str]:
    """passed, failed, skipped or missing for each test id."""
    environment = {"PYTHONPATH": tree, "PYTHONDONTWRITEBYTECODE": 1}
    report = tree / ".nacre-junit.xml"
    report.unlink(missing_ok=True)
    if repo.runner == "pytest":
        arguments = [repo.python, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                     "-o", "addopts=", f"--junitxml={report}", *tests]
    else:
        arguments = [repo.python, "tests/runtests.py", "--parallel=1", "--noinput", "-v", "2",
                     *tests]
    prefix = _local_sandbox(tree) if repo.local_python else sandbox_prefix(tree, environment)
    try:
        finished = subprocess.run([*prefix, *arguments], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True,
                                  timeout=SETUP_SECONDS + SECONDS_PER_TEST * len(tests))
    except subprocess.TimeoutExpired:
        return {test: "failed" for test in tests}
    if repo.runner == "pytest":
        if repo.local_python and not report.exists() and finished.returncode:
            detail = (finished.stderr or finished.stdout).strip()[-400:]
            raise RuntimeError(f"Sandboxed pytest could not start or write results. {detail}")
        return pytest_outcomes(report, tests)
    return django_outcomes(finished.stderr, tests)


def pytest_outcomes(report: Path, tests: list[str]) -> dict[str, str]:
    outcomes = {test: "missing" for test in tests}
    if not report.exists():
        return outcomes
    by_case = {}
    for case in ElementTree.parse(report).iter("testcase"):
        # Parametrized cases share one id; any failing parameter fails the test.
        name = case.get("name").split("[", 1)[0]
        outcome = ("failed" if case.find("failure") is not None or case.find("error") is not None
                   else "skipped" if case.find("skipped") is not None else "passed")
        key = (case.get("classname"), name)
        if by_case.get(key) != "failed":
            by_case[key] = outcome
    for test in tests:
        path, *names = test.split("::")
        module = path[:-len(".py")].replace("/", ".")
        key = (".".join([module, *names[:-1]]), names[-1])
        outcomes[test] = by_case.get(key, "missing")
    return outcomes


DJANGO_LINE = re.compile(r"^(\w+) \(([\w.]+)\)\s*(?:\n.*?)?\.\.\. (ok|FAIL|ERROR|skipped|expected"
                         r" failure|unexpected success)", re.MULTILINE)


def django_outcomes(output: str, tests: list[str]) -> dict[str, str]:
    outcomes = {test: "missing" for test in tests}
    for _, label, verdict in DJANGO_LINE.findall(output):
        if label in outcomes:
            outcomes[label] = ("passed" if verdict in ("ok", "expected failure")
                               else "skipped" if verdict == "skipped" else "failed")
    return outcomes


@dataclasses.dataclass(frozen=True)
class Check:
    candidate: Candidate
    # Tests that passed in both runs of the commit's own code; a task is graded on these.
    passing: tuple[str, ...]
    disagreeing: tuple[str, ...]
    stub_fails: bool
    # None for a function the commit added.
    previous_fails: bool | None
    # Why the candidate is not a task, or None when it is one.
    reason: str | None


def check_commit(repo: Repo, commit: str, found: list[Candidate], scratch: Path) -> list[Check]:
    tree = scratch / commit[:12]
    shutil.rmtree(tree, ignore_errors=True)
    materialize(repo, commit, tree)
    try:
        tests = sorted({test for candidate in found for test in candidate.tests})
        first, second = run_tests(repo, tree, tests), run_tests(repo, tree, tests)
        if all(outcome == "missing" for outcome in first.values()):
            return [Check(candidate, (), (), False, None, "the tests did not run")
                    for candidate in found]
        passing = tuple(test for test in tests if first[test] == second[test] == "passed")
        disagreeing = tuple(test for test in tests if first[test] != second[test])
        return [check_candidate(repo, tree, candidate, passing, disagreeing)
                for candidate in found]
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def check_candidate(repo: Repo, tree: Path, candidate: Candidate, passing: tuple,
                    disagreeing: tuple) -> Check:
    if not passing:
        return Check(candidate, passing, disagreeing, False, None,
                     "the commit's own code passes none of its changed tests twice")
    path = tree / candidate.path
    text = path.read_text()

    def fails_with(edited: str) -> bool:
        path.write_text(edited)
        try:
            outcomes = run_tests(repo, tree, list(passing))
        finally:
            path.write_text(text)
        return any(outcome != "passed" for outcome in outcomes.values())

    stub_fails = fails_with(source.stub(text, candidate.qualname))
    previous_fails = None
    if not candidate.new:
        before = history.show(repo.path, candidate.parent, candidate.path)
        previous_fails = fails_with(source.replace(
            text, candidate.qualname, source.definition(before, candidate.qualname)))
    reason = ("a stubbed body passes the tests" if not stub_fails
              else "the previous version passes the tests" if previous_fails is False else None)
    return Check(candidate, passing, disagreeing, stub_fails, previous_fails, reason)
