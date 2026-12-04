import datetime
import json
import subprocess

import pytest

from nacre import eval_test, serve
from nacre.data import lcb
from nacre.execute import Test

SUM = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"


def frozen(single_cost="timing", models=("base", "distilled", "ctrl")) -> dict:
    shape = {"top_p": 0.95, "max_tokens": 2000}
    return {
        "sampling": {
            "single": {"n": 1, "temperature": 0.2, **shape},
            "multi": {"n": 8, "temperature": 0.6, **shape},
            "seeds": [1, 2, 3],
        },
        "serving": {"concurrent_sequences": {"single": 64, "multi": 256}},
        "execution": {"timeout_seconds": 6, "workers": 4},
        "test": {"models": list(models), "single_cost": single_cost, "cost_passes": 8},
    }


def test_every_model_has_both_cells_for_every_seed_and_the_order_turns_round():
    planned = eval_test.plan(frozen(single_cost="scored"), "test")
    run_ids = [item.spec.run_id for item in planned]
    assert len(run_ids) == len(set(run_ids)) == 3 * 2 * 3
    assert run_ids[:6] == [
        "base-single-s1", "base-multi-s1", "distilled-single-s1",
        "distilled-multi-s1", "ctrl-single-s1", "ctrl-multi-s1",
    ]  # fmt: skip
    assert run_ids[6] == "ctrl-single-s2" and run_ids[12] == "base-single-s3"
    assert all(item.scored and item.passes == 1 for item in planned)
    by_id = {item.spec.run_id: item.spec for item in planned}
    single, multi = by_id["distilled-single-s2"], by_id["distilled-multi-s2"]
    assert (single.model, single.seed, single.split) == ("distilled", 2, "test")
    assert (single.sampling.samples, single.sampling.temperature) == (1, 0.2)
    assert (multi.sampling.samples, multi.sampling.temperature) == (8, 0.6)
    assert (single.concurrent_sequences, multi.concurrent_sequences) == (64, 256)


def test_a_cost_job_follows_each_models_cells_when_a_short_job_is_not_full():
    planned = eval_test.plan(frozen(single_cost="timing"), "test")
    assert [item.spec.run_id for item in planned[:3]] == [
        "base-single-s1", "base-multi-s1", "base-cost-s1",
    ]  # fmt: skip
    cost_job = planned[2]
    assert (cost_job.passes, cost_job.scored, cost_job.spec.split) == (8, False, "test-timing")
    assert (cost_job.spec.sampling.samples, cost_job.spec.concurrent_sequences) == (1, 64)
    # Its requests are not those of the scored job of the same seed.
    assert cost_job.spec.seed != planned[0].spec.seed
    assert sum(not item.scored for item in planned) == 9


def git(repository, *arguments):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
    )


def test_a_frozen_file_may_not_change_after_the_tag_but_new_files_may_come(tmp_path):
    git(tmp_path, "init", "--quiet")
    (tmp_path / "configs").mkdir()
    (tmp_path / "nacre").mkdir()
    (tmp_path / "configs" / "frozen.yaml").write_text("test: {}\n")
    (tmp_path / "nacre" / "job.py").write_text("value = 1\n")
    (tmp_path / "README.md").write_text("first\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "-m", "first")
    with pytest.raises(SystemExit, match="no commit tagged"):
        eval_test.changed_since_freeze(tmp_path)
    git(tmp_path, "tag", "frozen")
    assert eval_test.changed_since_freeze(tmp_path) == []

    (tmp_path / "nacre" / "analyze.py").write_text("value = 2\n")
    (tmp_path / "README.md").write_text("second\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "-m", "second")
    assert eval_test.changed_since_freeze(tmp_path) == []

    (tmp_path / "nacre" / "job.py").write_text("value = 3\n")
    assert eval_test.changed_since_freeze(tmp_path) == ["nacre/job.py"]
    (tmp_path / "configs" / "frozen.yaml").unlink()
    assert eval_test.changed_since_freeze(tmp_path) == ["configs/frozen.yaml", "nacre/job.py"]


@pytest.fixture
def small_session(fake_vllm, quiet_gpu, tmp_path, monkeypatch):
    class FakeServer:
        starts = 0

        def __init__(self, config, adapters, log_path):
            self.base_url = fake_vllm.base_url

        def recorded_command(self):
            return ["fake", "server"]

        def __enter__(self):
            FakeServer.starts += 1
            return self

        def __exit__(self, *exception):
            pass

    monkeypatch.setattr(serve, "Server", FakeServer)
    fake_vllm.default_text = f"```python\n{SUM}```\n"
    problems = [
        lcb.LcbProblem(
            problem_id=name,
            title=name,
            content="Sum the numbers.",
            platform="atcoder",
            contest_id="abc000",
            contest_date=datetime.datetime(2024, 1, 1),
            difficulty="easy",
            starter_code="",
            function_name=None,
            public_tests=(Test("stdin", "1 2", expected, None),),
            encoded_private_tests=json.dumps(
                [{"input": "2 2", "output": "4", "testtype": "stdin"}]
            ),
        )
        # The second problem's public test expects a wrong sum, so nothing passes it.
        for name, expected in (("first", "3"), ("second", "4"))
    ]
    values = frozen(models=("base", "ctrl"))
    values["sampling"]["seeds"] = [1]
    values["test"]["cost_passes"] = 2
    session = tmp_path / "session"
    session.mkdir()

    def run():
        eval_test.run(values, session, problems, {}, "rehearsal", tmp_path / "registry.json")

    return session, tmp_path / "registry.json", run, FakeServer


def test_a_session_runs_every_cell_once_and_refuses_a_second_run(small_session):
    session, registry_path, run, server = small_session
    run()
    registry = json.loads(registry_path.read_text())
    assert list(registry) == [
        "base-single-s1", "base-multi-s1", "base-cost-s1",
        "ctrl-single-s1", "ctrl-multi-s1", "ctrl-cost-s1",
    ]  # fmt: skip
    assert {entry["state"] for entry in registry.values()} == {"done"}
    assert registry["ctrl-multi-s1"]["run"] == "session/ctrl-multi-s1"
    assert all(entry["started"] <= entry["finished"] for entry in registry.values())
    selections = (session / "ctrl-multi-s1" / "selections.jsonl").read_text().splitlines()
    assert [json.loads(line)["selected_pass"] for line in selections] == [True, False]
    # A cost job sends the problems twice here and is never scored.
    timed = (session / "base-cost-s1" / "responses.jsonl").read_text().splitlines()
    assert len(timed) == 4 and not (session / "base-cost-s1" / "samples.jsonl").exists()
    assert len((session / "comparisons.jsonl").read_text().splitlines()) == 2 * 2 * (1 + 8)
    with pytest.raises(SystemExit, match="none is run again"):
        run()
    assert server.starts == 1


def test_an_interrupted_cell_goes_on_from_its_saved_replies(small_session, monkeypatch):
    session, registry_path, run, server = small_session
    scored = []

    def interrupted(run_directory, *arguments):
        scored.append(run_directory.name)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(eval_test.job, "evaluate", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run()
    registry = json.loads(registry_path.read_text())
    assert registry["base-single-s1"]["state"] == "in_progress"
    first_started = registry["base-single-s1"]["started"]
    replies = (session / "base-single-s1" / "responses.jsonl").read_text()

    run()
    registry = json.loads(registry_path.read_text())
    assert {entry["state"] for entry in registry.values()} == {"done"}
    assert registry["base-single-s1"]["started"] == first_started
    # Nothing was sampled a second time: the server did not start again.
    assert (session / "base-single-s1" / "responses.jsonl").read_text() == replies
    assert server.starts == 1
    assert (session / "env.txt").read_text().count("time_utc") == 2


def test_a_cell_started_in_one_session_is_not_run_in_another(small_session, tmp_path):
    session, registry_path, run, server = small_session
    registry_path.write_text(
        json.dumps(
            {
                "base-single-s1": {
                    "state": "in_progress",
                    "run": "earlier/base-single-s1",
                    "started": "2026-01-01T00:00:00+00:00",
                    "finished": None,
                }
            }
        )
    )
    with pytest.raises(SystemExit, match="a cell runs once"):
        run()
    assert server.starts == 0
