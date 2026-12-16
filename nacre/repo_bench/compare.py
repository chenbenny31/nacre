"""Paired comparison of two arms on repo tasks, with intervals that resample whole commits.

Tasks from one commit share code and tests, so they are not independent: the bootstrap draws
commits, not tasks, and draws them within each repo so the repo mix stays fixed.
"""

import collections
import random
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    tasks: int
    commits: int


def task_rates(rows: list[dict], arms: tuple[str, ...]) -> dict[str, dict]:
    """Share of samples passed per task and arm, with the task's repo and commit."""
    passed = collections.defaultdict(list)
    where = {}
    for row in rows:
        passed[row["task"], row["arm"]].append(bool(row["passed"]))
        where[row["task"]] = (row["repo"], row["commit"])
    rates = {}
    for task, (repo, commit) in where.items():
        rates[task] = {"repo": repo, "commit": commit,
                       **{arm: statistics.mean(passed[task, arm]) for arm in arms}}
    return rates


def bootstrap(values: list[tuple[str, str, float]], resamples: int = 10000,
              seed: int = 0) -> Interval:
    """Mean of (repo, commit, value) triples, with a 95% percentile interval over commits drawn
    with replacement within each repo."""
    clusters = collections.defaultdict(lambda: collections.defaultdict(list))
    for repo, commit, value in values:
        clusters[repo][commit].append(value)
    strata = [list(by_commit.values()) for by_commit in clusters.values()]
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        total, count = 0.0, 0
        for groups in strata:
            for group in rng.choices(groups, k=len(groups)):
                total += sum(group)
                count += len(group)
        means.append(total / count)
    means.sort()
    return Interval(statistics.mean(value for _, _, value in values),
                    means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1],
                    len(values), sum(len(groups) for groups in strata))
