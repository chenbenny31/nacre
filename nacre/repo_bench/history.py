"""A repo's first-parent history, its split into development and held-out commits, and dates."""

import dataclasses
import datetime
import re
import subprocess
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class Commit:
    sha: str
    parent: str | None
    # ISO 8601 with the committer's own offset, as git prints %aI and %cI.
    author_date: str
    commit_date: str
    subject: str


def git(repo: Path, *arguments: str, check: bool = True) -> str:
    return subprocess.run(["git", "-C", str(repo), *arguments], capture_output=True, text=True,
                          check=check).stdout


def first_parent(repo: Path, head: str) -> list[Commit]:
    """Oldest first. A shallow clone's oldest commit has no parent and yields no task."""
    commits = []
    log_format = "--format=%H%x00%P%x00%aI%x00%cI%x00%s"
    for line in git(repo, "log", "--first-parent", "--reverse", log_format, head).splitlines():
        sha, parents, author, committed, subject = line.split("\0")
        commits.append(Commit(sha, parents.split()[0] if parents else None, author, committed,
                              subject))
    return commits


def changed_files(repo: Path, parent: str, commit: str) -> list[str]:
    """Paths added or modified; a rename counts as a deletion and an addition."""
    output = git(repo, "diff", "--no-renames", "--name-status", "--diff-filter=AM", parent, commit)
    return [line.split("\t", 1)[1] for line in output.splitlines()]


def show(repo: Path, commit: str, path: str) -> str | None:
    shown = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"],
                           capture_output=True, text=True)
    return shown.stdout if shown.returncode == 0 else None


def split(commits: list[Commit], release_day: str | None) -> tuple[list[Commit], list[Commit]]:
    """Development and held-out commits, in commit order and equal in number.

    Without a release day the history splits in half. With one, every commit that landed after
    that day is held out, and as many commits right before it are for development.
    """
    commits = [commit for commit in commits if commit.parent is not None]
    if release_day is None:
        half = len(commits) // 2
        # With an odd count the oldest commit is left out, so both sides stay equal.
        start = len(commits) - 2 * half
        return commits[start:start + half], commits[start + half:]
    later = [commit for commit in commits if commit.commit_date[:10] > release_day]
    if not later:
        return commits, []
    first_later = commits.index(later[0])
    earlier = commits[max(0, first_later - len(later)):first_later]
    return earlier, commits[first_later:]


PULL_REQUEST = re.compile(r"\(#(\d+)\)$")


def pull_request(subject: str) -> int | None:
    found = PULL_REQUEST.search(subject)
    return int(found.group(1)) if found else None


def earliest_author_date(repo: Path, commit: Commit, since: str) -> str:
    """When the code of this commit first existed, as far as the history shows.

    A merge brings its branch's commits; a squashed pull request is fetched from the remote
    with history back to since, so a branch that starts earlier shows a date before since.
    """
    if len(git(repo, "rev-list", "--parents", "-n1", commit.sha).split()) > 2:
        tip = f"{commit.sha}^2"
    elif (number := pull_request(commit.subject)) is not None:
        tip = f"refs/nacre/pull/{number}"
        reference = f"+refs/pull/{number}/head:{tip}"
        fetched = subprocess.run(["git", "-C", str(repo), "fetch", "--quiet",
                                  f"--shallow-since={since}", "origin", reference],
                                 capture_output=True, text=True)
        if fetched.returncode != 0:
            # git refuses a shallow-since fetch when the branch has no commit after since.
            git(repo, "fetch", "--quiet", "--depth=1", "origin", reference)
            head_date = git(repo, "log", "-1", "--format=%aI", tip).strip()
            if head_date[:10] >= since:
                raise RuntimeError(f"pull request {number} could not be fetched: "
                                   f"{fetched.stderr.strip()}")
            return min(commit.author_date, head_date, key=_utc)
    else:
        return commit.author_date
    dates = git(repo, "log", "--format=%aI", tip, "--not", commit.parent).split()
    return min([commit.author_date, *dates], key=_utc)


def _utc(date: str) -> str:
    return datetime.datetime.fromisoformat(date).astimezone(datetime.timezone.utc).isoformat()
