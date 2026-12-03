import dataclasses
import datetime
import json

import pytest

from nacre import gen, job
from nacre.data import lcb
from nacre.execute import Test

SUM = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"
# Right on the public test "1 2" and wrong on the hidden ones.
THREE = "print(3)\n"
WRONG = "print(0)\n"


def fenced(code: str) -> str:
    return f"Here is the program.\n```python\n{code}```\n"


def stdin_test(numbers: str) -> dict:
    total = sum(int(word) for word in numbers.split())
    return {"input": numbers, "output": str(total), "testtype": "stdin"}


def problem(problem_id: str, problem_class=lcb.LcbProblem) -> lcb.LcbProblem:
    return problem_class(
        problem_id=problem_id,
        title=problem_id,
        content=f"Sum the numbers ({problem_id}).",
        platform="atcoder",
        contest_id="abc000",
        contest_date=datetime.datetime(2024, 1, 1),
        difficulty="easy",
        starter_code="",
        function_name=None,
        public_tests=(Test("stdin", "1 2", "3", None),),
        encoded_private_tests=json.dumps([stdin_test("2 2"), stdin_test("5 6")]),
    )


def spec(group: str, samples: int) -> job.JobSpec:
    return job.JobSpec(
        run_id=f"rehearsal-{group}",
        split="rehearsal",
        model="base",
        group=group,
        seed=1,
        sampling=gen.Sampling(samples=samples, temperature=0.6, top_p=0.95, max_tokens=2000),
        concurrent_sequences=4,
    )


def read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_multi_job_saves_replies_chooses_by_public_tests_and_scores(
    fake_vllm, quiet_gpu, tmp_path
):
    problems = [problem("first"), problem("second"), problem("third")]
    fake_vllm.replies = {
        # The second candidate passes the public test but not the hidden ones; the third is right.
        1_000_000: [fenced(WRONG), fenced(THREE), fenced(SUM), "no code here"],
        # Nobody passes the public test.
        1_000_001: ["no code here", fenced(WRONG), fenced("print("), fenced(WRONG)],
        1_000_002: ["nothing"] * 4,
    }
    run_directory = tmp_path / "run"
    job.sample(fake_vllm.base_url, spec("multi", 4), problems, run_directory, {"note": "test"})

    replies = read(run_directory / "responses.jsonl")
    assert [reply["request_seed"] for reply in replies] == [1_000_000, 1_000_001, 1_000_002]
    assert replies[0]["prompt_text"].startswith("rendered \nYou will be given a question")
    assert [one["completion_tokens"] for one in replies[0]["samples"]] == [1, 2, 3, 4]
    [cost_row] = read(run_directory / "costs.jsonl")
    assert (cost_row["problems"], cost_row["completion_tokens"]) == (3, 30)
    assert cost_row["server_generation_tokens"] == 30
    assert cost_row["public_test_seconds"] is None
    saved_job = json.loads((run_directory / "config.json").read_text())["job"]
    assert saved_job["sampling"]["samples"] == 4
    with pytest.raises(FileExistsError):
        job.sample(fake_vllm.base_url, spec("multi", 4), problems, run_directory, {})

    job.evaluate(run_directory, problems, timeout_seconds=6, workers=4)
    selections = read(run_directory / "selections.jsonl")
    assert [(row["selected_index"], row["branch"]) for row in selections] == [
        (1, "all_pass"),
        (1, "most_pass"),
        (0, "none"),
    ]
    assert selections[0]["public_results"] == [["wrong_answer"], ["pass"], ["pass"], None]
    assert selections[1]["public_results"] == [None, ["wrong_answer"], ["syntax"], ["wrong_answer"]]
    # The chosen candidate fails the hidden tests although the third one would have passed.
    assert [(row["selected_pass"], row["oracle_pass"]) for row in selections] == [
        (False, True),
        (False, False),
        (False, False),
    ]
    samples = read(run_directory / "samples.jsonl")
    first = samples[:4]
    failure_types = [row["failure_type"] for row in first]
    assert failure_types == ["wrong_answer", "wrong_answer", None, "no_code"]
    assert [row["test_vector"] for row in first] == ["000", "100", "111", None]
    assert [row["official_pass"] for row in first] == [False, False, True, False]
    assert [row["official_first_failure"] for row in first[:2]] == [
        [0, "wrong_answer"],
        [1, "wrong_answer"],
    ]
    assert [row["private_pass"] for row in first] == [False, False, True, False]
    assert [row["public_pass_all"] for row in first] == [False, True, True, False]
    assert [row["selected"] for row in first] == [False, True, False, False]
    assert first[2]["code"] == SUM.rstrip("\n") and first[3]["code"] is None
    assert samples[6]["failure_type"] == "syntax"
    assert read(run_directory / "costs.jsonl")[0]["public_test_seconds"] > 0


def test_a_single_job_delivers_its_only_sample_without_running_public_tests(
    fake_vllm, quiet_gpu, tmp_path
):
    problems = [problem("first"), problem("second")]
    fake_vllm.replies = {1_000_000: [fenced(SUM)], 1_000_001: [fenced(THREE)]}
    run_directory = tmp_path / "run"
    job.sample(fake_vllm.base_url, spec("single", 1), problems, run_directory, {})
    job.evaluate(run_directory, problems, timeout_seconds=6, workers=4)
    selections = read(run_directory / "selections.jsonl")
    assert [(row["selected_index"], row["branch"]) for row in selections] == [(0, None), (0, None)]
    assert [row["selected_pass"] for row in selections] == [True, False]
    samples = read(run_directory / "samples.jsonl")
    assert [row["public_results"] for row in samples] == [None, None]
    assert [row["public_pass_all"] for row in samples] == [None, None]
    assert [row["official_pass"] for row in samples] == [True, False]
    assert read(run_directory / "costs.jsonl")[0]["public_test_seconds"] is None


def test_hidden_tests_are_not_decoded_before_the_choices_are_saved(fake_vllm, quiet_gpu, tmp_path):
    run_directory = tmp_path / "run"

    @dataclasses.dataclass(frozen=True)
    class Watched(lcb.LcbProblem):
        def private_tests(self):
            assert (run_directory / "selections.jsonl").exists()
            return super().private_tests()

    problems = [problem("first", Watched)]
    fake_vllm.replies = {1_000_000: [fenced(SUM), fenced(WRONG)]}
    job.sample(fake_vllm.base_url, spec("multi", 2), problems, run_directory, {})
    job.evaluate(run_directory, problems, timeout_seconds=6, workers=2)
    assert read(run_directory / "selections.jsonl")[0]["selected_pass"] is True


def test_a_saved_choice_is_kept_when_the_evaluation_runs_again(fake_vllm, quiet_gpu, tmp_path):
    problems = [problem("first")]
    fake_vllm.replies = {1_000_000: [fenced(SUM), fenced(SUM)]}
    run_directory = tmp_path / "run"
    job.sample(fake_vllm.base_url, spec("multi", 2), problems, run_directory, {})
    saved = {"problem_id": "first", "selected_index": 1, "branch": "all_pass"}
    saved["public_results"] = [["pass"], ["pass"]]
    (run_directory / "selections.jsonl").write_text(json.dumps(saved) + "\n")
    job.evaluate(run_directory, problems, timeout_seconds=6, workers=2)
    assert read(run_directory / "selections.jsonl")[0]["selected_index"] == 1
    assert [row["selected"] for row in read(run_directory / "samples.jsonl")] == [False, True]
