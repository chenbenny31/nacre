"""Phase 2 audit, CPU only: every candidate task in each repo's history, checked in the sandbox.

Splits each repo's first-parent history into development and held-out commits, drops held-out
candidates whose code predates the model's release or copies other code, then runs each
remaining commit's tests. Writes candidates.csv, tasks.jsonl, settings.json and summary.md.
"""

import argparse
import collections
import concurrent.futures
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

from nacre.engines import DATA
from nacre.repo_bench import check, history, source

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_repos(names: list[str]) -> list[check.Repo]:
    config = yaml.safe_load((REPO_ROOT / "configs/repos.yaml").read_text())
    repos = []
    for name in names:
        entry = config["repos"][name]
        here = entry.get("url") is None
        path = REPO_ROOT if here else DATA / "repos" / name
        repos.append(check.Repo(
            name, path, entry.get("head") or history.git(path, "rev-parse", "HEAD").strip(),
            entry["package"], entry["runner"], entry["release_day"], entry.get("since", ""),
            sys.executable if entry.get("python") == "this"
            else str(DATA / config["python_for_tests"]),
            entry.get("version_module")))
    return repos


def snapshot_bodies(repo: check.Repo, commit: str) -> dict[str, set[tuple[str, str]]]:
    """Every function body in the package at commit, to find held-out targets that copy one."""
    bodies = collections.defaultdict(set)
    for path in history.git(repo.path, "ls-tree", "-r", "--name-only", commit,
                            repo.package).splitlines():
        if not path.endswith(".py") or check.is_test(path):
            continue
        text = history.show(repo.path, commit, path)
        if check.parsed(text):
            for name, function in source.functions(text).items():
                bodies[function.normalized].add((path, name))
    return bodies


def body(repo: check.Repo, candidate: check.Candidate) -> str:
    text = history.show(repo.path, candidate.commit, candidate.path)
    return source.functions(text)[candidate.qualname].normalized


def leakage(repo: check.Repo, development: list, held_out: list, found: dict) -> tuple[dict, dict]:
    """Held-out task dates, and why a held-out candidate is excluded before any test runs."""
    dates, excluded = {}, {}
    snapshot = snapshot_bodies(repo, development[-1].sha)
    development_bodies = {body(repo, candidate) for commit in development
                          for candidate in found[commit.sha]}
    for commit in held_out:
        if not found[commit.sha]:
            continue
        dates[commit.sha] = history.earliest_author_date(repo.path, commit, repo.since)
        for candidate in found[commit.sha]:
            target = body(repo, candidate)
            key = (candidate.commit, candidate.qualname)
            if repo.release_day and dates[commit.sha][:10] <= repo.release_day:
                excluded[key] = "its code existed on or before the release day"
            elif snapshot.get(target, set()) - {(candidate.path, candidate.qualname)}:
                excluded[key] = "it copies a function in the development snapshot"
            elif target in development_bodies:
                excluded[key] = "it matches a development task"
    return dates, excluded


def audit(repo: check.Repo, session: Path, workers: int, limit: int | None) -> tuple[list, str]:
    development, held_out = history.split(history.first_parent(repo.path, repo.head),
                                          repo.release_day)
    if limit:
        development, held_out = development[-limit:], held_out[:limit]
    found = {commit.sha: check.candidates(repo, commit, side)
             for side, commits in (("development", development), ("held-out", held_out))
             for commit in commits}
    dates, excluded = leakage(repo, development, held_out, found)
    scratch = DATA / "scratch" / "repo-audit" / session.name / repo.name
    to_check = {sha: [candidate for candidate in candidates
                      if (candidate.commit, candidate.qualname) not in excluded]
                for sha, candidates in found.items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        checks = {sha: pool.submit(check.check_commit, repo, sha, candidates, scratch)
                  for sha, candidates in to_check.items() if candidates}
        checked = {(result.candidate.commit, result.candidate.qualname): result
                   for future in checks.values() for result in future.result()}
    rows = []
    for sha, candidates in found.items():
        for candidate in candidates:
            key = (sha, candidate.qualname)
            result = checked.get(key)
            rows.append({
                "repo": repo.name, "side": candidate.side, "commit": sha,
                "task_date": dates.get(sha, ""), "path": candidate.path,
                "qualname": candidate.qualname, "new": candidate.new,
                "tests": len(candidate.tests),
                "passing": len(result.passing) if result else "",
                "disagreeing": len(result.disagreeing) if result else "",
                "stub_fails": result.stub_fails if result else "",
                "previous_fails": "" if result is None or result.previous_fails is None
                else result.previous_fails,
                "reason": excluded.get(key) or (result.reason if result else None) or "",
                "passing_tests": list(result.passing) if result else []})
    return rows, development[-1].sha


def summarize(rows: list[dict], session: Path, repos: list[check.Repo]) -> None:
    lines = [f"# Repo task audit ({session.name})", "",
             "Built by scripts/repo_audit.py from candidates.csv. A task is a function a commit "
             "changed, graded by the tests that commit changed: the commit's own code passes "
             "them twice, and a stubbed body and the previous version each fail one.", "",
             "| Repo | Side | Commits with candidates | Candidates | Tasks | Commits with tasks |",
             "| --- | --- | --- | --- | --- | --- |"]
    for repo in repos:
        for side in ("development", "held-out"):
            group = [row for row in rows if row["repo"] == repo.name and row["side"] == side]
            tasks = [row for row in group if not row["reason"]]
            commits = len({row["commit"] for row in group})
            lines.append(f"| {repo.name} | {side} | {commits} | {len(group)} | {len(tasks)} "
                         f"| {len({row['commit'] for row in tasks})} |")
    lines += ["", "Why candidates are not tasks:", "",
              "| Repo | Side | Reason | Candidates |", "| --- | --- | --- | --- |"]
    reasons = collections.Counter((row["repo"], row["side"], row["reason"]) for row in rows
                                  if row["reason"])
    for (name, side, reason), count in sorted(reasons.items()):
        lines.append(f"| {name} | {side} | {reason} | {count} |")
    disagreeing = sum(int(row["disagreeing"] or 0) for row in rows)
    lines += ["", f"Tests whose two runs of the commit's own code disagreed: {disagreeing} "
              "(counted once per candidate that shares them)."]
    (session / "summary.md").write_text("\n".join(lines) + "\n")


def packages(python: str) -> dict[str, str]:
    listing = subprocess.run(
        [python, "-c", "import importlib.metadata as m\n"
         "for d in m.distributions(): print(d.metadata['Name'], d.version)"],
        capture_output=True, text=True, check=True).stdout
    return dict(sorted(line.split(" ", 1) for line in listing.splitlines()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--repos", nargs="+", default=["nacre", "sympy", "django"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="newest N development and oldest N held-out "
                        "commits per repo, for a rehearsal")
    arguments = parser.parse_args()
    session = arguments.session
    if not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    repos = load_repos(arguments.repos)
    rows, snapshots = [], {}
    for repo in repos:
        found, snapshots[repo.name] = audit(repo, session, arguments.workers, arguments.limit)
        rows += found
        print(repo.name, len(found), "candidates", flush=True)
    if not rows:
        raise SystemExit("no candidates in the commits read")
    with open(session / "candidates.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, [key for key in rows[0] if key != "passing_tests"])
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key != "passing_tests"}
                         for row in rows)
    with open(session / "tasks.jsonl", "w") as handle:
        for row in rows:
            if not row["reason"]:
                handle.write(json.dumps({
                    "repo": row["repo"], "side": row["side"], "commit": row["commit"],
                    "snapshot": snapshots[row["repo"]], "path": row["path"],
                    "qualname": row["qualname"], "new": row["new"],
                    "tests": row["passing_tests"]}) + "\n")
    (session / "settings.json").write_text(json.dumps(
        {"heads": {repo.name: repo.head for repo in repos}, "snapshots": snapshots,
         "limit": arguments.limit,
         "test_packages": {repo.name: packages(repo.python) for repo in repos}}, indent=1) + "\n")
    summarize(rows, session, repos)


if __name__ == "__main__":
    main()
