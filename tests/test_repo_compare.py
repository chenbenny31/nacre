from nacre.repo_bench import compare


def test_task_rates_average_samples_per_task_and_arm():
    rows = [{"task": "t", "repo": "r", "commit": "c", "arm": arm, "passed": passed}
            for arm, passed in [("a", True), ("a", False), ("a", True), ("b", False)]]
    assert compare.task_rates(rows, ("a", "b")) == {
        "t": {"repo": "r", "commit": "c", "a": 2 / 3, "b": 0.0}}


def test_bootstrap_resamples_commits_so_one_big_commit_widens_the_interval():
    # Same task values, once spread over 20 commits and once with half of them in one commit.
    spread = [("r", f"c{n}", 1.0 if n % 2 else 0.0) for n in range(20)]
    lumped = [("r", "big" if n % 2 else f"c{n}", 1.0 if n % 2 else 0.0) for n in range(20)]
    spread_interval = compare.bootstrap(spread, 2000)
    lumped_interval = compare.bootstrap(lumped, 2000)
    assert spread_interval.estimate == lumped_interval.estimate == 0.5
    assert spread_interval.low < 0.5 < spread_interval.high
    assert (spread_interval.tasks, spread_interval.commits) == (20, 20)
    assert lumped_interval.commits == 11
    assert lumped_interval.high - lumped_interval.low > spread_interval.high - spread_interval.low


def test_bootstrap_keeps_each_repo_s_share_of_commits():
    # Repo "a" always scores 1 and repo "b" always 0, so a fixed mix gives a fixed mean.
    values = [("a", f"a{n}", 1.0) for n in range(3)] + [("b", f"b{n}", 0.0) for n in range(3)]
    interval = compare.bootstrap(values, 500)
    assert interval.low == interval.high == 0.5
