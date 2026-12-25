"""Benchmark a local Python checkout using its committed history and a loopback server."""

import csv
import dataclasses
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from nacre.backends import Workload, openai_compatible
from nacre.gen import Sampling
from nacre.repo_bench import check, history, prompt, report, retrieve, source

WINDOW = 10_000


@dataclasses.dataclass(frozen=True)
class Task:
    candidate: check.Candidate
    tests: tuple[str, ...]

    @property
    def key(self):
        c = self.candidate
        return f"{c.repo}:{c.commit[:12]}:{c.path}:{c.qualname}"


def repository(path: Path, package: str | None) -> check.Repo:
    path = path.resolve()
    if not path.is_dir() or not (path / ".git").exists():
        raise ValueError("--repo must point to the root of a local Git checkout")
    head = history.git(path, "rev-parse", "--verify", "HEAD", check=False).strip()
    if not head:
        raise ValueError("The repository has no commits")
    files = history.git(path, "ls-tree", "-r", "--name-only", head).splitlines()
    if package is None:
        packages = {str(Path(f).parent) for f in files if f.endswith("/__init__.py")
                    and not check.is_test(f) and (f.count("/") == 1 or
                                                  f.startswith("src/") and f.count("/") == 2)}
        named = {p for p in packages if Path(p).name == path.name.replace("-", "_")}
        choices = named or packages
        if len(choices) != 1:
            raise ValueError("Could not infer one Python package. Specify --package pkg or "
                             "--package src/pkg relative to the checkout.")
        package = choices.pop()
    package = str(Path(package))
    if (package in (".", "src") or Path(package).is_absolute() or ".." in Path(package).parts
            or not any(f.startswith(package + "/") and f.endswith(".py") for f in files)):
        raise ValueError(f"No committed Python package at {package!r}")
    return check.Repo(path.name, path, head, package, "pytest", None, "", sys.executable,
                      local_python=True)


def discover(repo: check.Repo, limit: int | None, scratch: Path) -> tuple[str, list[Task]]:
    """Use the newer half for tasks and the earlier snapshot for optional retrieval."""
    commits = history.first_parent(repo.path, repo.head)
    if len(commits) < 2:
        raise ValueError("Need at least two commits. Check for a shallow clone.")
    _, held = history.split(commits, None)
    held = held or [commits[-1]]
    snapshot = held[0].parent
    texts = retrieve.read_tree(repo.path, snapshot, repo.package)
    seen = set()
    for path, text in texts.items():
        if check.is_test(path):
            continue
        try:
            seen.update(f.normalized for f in source.functions(text).values())
        except SyntaxError:
            continue
    tasks = []
    for commit in reversed(held):
        candidates = []
        for candidate in check.candidates(repo, commit, "held-out"):
            text = history.show(repo.path, commit.sha, candidate.path)
            body = source.functions(text)[candidate.qualname].normalized
            if body not in seen:
                candidates.append(candidate)
                seen.add(body)
        if not candidates:
            continue
        for tested in check.check_commit(repo, commit.sha, candidates, scratch):
            if tested.reason is None and not tested.disagreeing:
                tasks.append(Task(tested.candidate, tested.passing))
                if len(tasks) == limit:
                    return snapshot, tasks
    return snapshot, tasks


def _messages(repo: check.Repo, task: Task, index: retrieve.Index | None) -> list[dict]:
    c = task.candidate
    text = history.show(repo.path, c.commit, c.path)
    window = prompt.window(text, c.qualname, WINDOW)
    chunks = []
    if index is not None:
        signature = source.definition(source.stub(text, c.qualname, prompt.REMOVED), c.qualname)
        chunks = index.search(c.qualname + "\n" + signature, WINDOW, {(c.path, c.qualname)})
    return prompt.messages(c.path, c.qualname, window, chunks)


def _grade(repo: check.Repo, task: Task, answer: str) -> tuple[bool, bool]:
    c = task.candidate
    written = prompt.definition(answer, c.qualname)
    if written is None:
        return False, False
    # Each answer gets a fresh snapshot, so one candidate cannot change another's tests.
    with tempfile.TemporaryDirectory(prefix="nacre-grade-") as scratch:
        tree = Path(scratch) / "tree"
        check.materialize(repo, c.commit, tree)
        path = tree / c.path
        path.write_text(source.replace(path.read_text(), c.qualname, written))
        outcomes = check.run_tests(repo, tree, list(task.tests))
    return True, bool(outcomes) and all(v == "passed" for v in outcomes.values())


def _prepare_output(output: Path, settings: dict) -> list[dict]:
    """Resume only an identical task set, model and workload."""
    manifest = output / "settings.json"
    path = output / "results.csv"
    if output.exists() and any(output.iterdir()):
        if not manifest.exists() or json.loads(manifest.read_text()) != settings:
            raise ValueError("Output contains a different run. Choose another --output directory.")
        if path.exists():
            return report.read_rows(path)
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(settings, indent=2) + "\n")
    with path.open("x", newline="") as file:
        csv.DictWriter(file, report.FIELDS).writeheader()
    return []


def run(args) -> dict:
    repo = repository(args.repo, args.package)
    if not shutil.which("bwrap"):
        raise RuntimeError("Install Bubblewrap (bwrap) to run repository tests on Linux.")
    print(f"Checking committed tests in {repo.name}/{repo.package} at {repo.head[:12]} …",
          file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="nacre-audit-") as scratch:
        snapshot, tasks = discover(repo, args.limit, Path(scratch))
    if not tasks:
        raise ValueError("No eligible tasks. Need commits changing both package functions and "
                         "pytest tests. Check the package, Git history and test dependencies.")
    if args.audit_only:
        return dict(repo=repo.name, package=repo.package, head=repo.head, snapshot=snapshot,
                    tasks=len(tasks), commits=len({t.candidate.commit for t in tasks}))
    arms = ["direct", "retrieval"] if args.compare_retrieval else ["direct"]
    workload = Workload(40960, 1, args.effort, Sampling(1, args.temperature, 0.95, args.max_tokens),
                        top_k=20)
    settings = dict(version=1, head=repo.head, package=repo.package, snapshot=snapshot,
                    tasks=[t.key for t in tasks], arms=arms, samples=args.samples,
                    model=args.model, port=args.port, workload=dataclasses.asdict(workload))
    rows = _prepare_output(args.output, settings) if args.output else []
    done = report.checked_keys(rows, settings, partial=True)
    index = None
    if args.compare_retrieval:
        texts = retrieve.read_tree(repo.path, snapshot, repo.package)
        index = retrieve.Index(retrieve.chunks(texts, check.is_test))
    total = len(tasks) * len(arms) * args.samples
    for sample in range(args.samples):
        for position, task in enumerate(tasks):
            for arm in arms:
                if (task.key, arm, sample) in done:
                    continue
                print(f"[{len(rows)+1}/{total}] {arm} {task.key}", file=sys.stderr)
                messages = _messages(repo, task, index if arm == "retrieval" else None)
                seed = sample * len(tasks) + position
                body = openai_compatible.request_body(args.model, messages, seed, workload)
                answer, timing = openai_compatible.local_completion(args.port, body)
                started = time.monotonic()
                has_code, passed = _grade(repo, task, answer)
                row = dict(task=task.key, repo=repo.name, commit=task.candidate.commit,
                           arm=arm, sample=sample, has_code=has_code, passed=passed,
                           grading_seconds=time.monotonic()-started, **timing)
                rows.append(row)
                if args.output:
                    with (args.output / "results.csv").open("a", newline="") as file:
                        csv.DictWriter(file, report.FIELDS).writerow(row)
    return report.summarize(rows, settings, args.dedicated_gpu)
