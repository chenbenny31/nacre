import datetime
import json

import pytest

from nacre import gen, job, weights_check, weights_check_summary
from nacre.data import lcb
from nacre.execute import Test

SUM = "import sys\nprint(sum(int(word) for word in sys.stdin.read().split()))\n"
PRODUCT = "import sys\nfirst, second = map(int, sys.stdin.read().split())\nprint(first * second)\n"
SEEDS = [1, 2]


def problem(name: str) -> lcb.LcbProblem:
    return lcb.LcbProblem(
        problem_id=name,
        title=name,
        content=f"Sum the numbers of {name}.",
        platform="atcoder",
        contest_id="abc000",
        contest_date=datetime.datetime(2024, 1, 1),
        difficulty="easy",
        starter_code="",
        function_name=None,
        public_tests=(Test("stdin", "1 2", "3", None),),
        encoded_private_tests=json.dumps([{"input": "2 2", "output": "4", "testtype": "stdin"}]),
    )


def test_the_subset_is_fixed_and_keeps_the_order_of_the_list():
    problems = [problem(f"p{number}") for number in range(10)]
    numbered = weights_check.subset(problems, 4, 0)
    assert numbered == weights_check.subset(problems, 4, 0)
    indexes = [index for index, _ in numbered]
    assert len(numbered) == 4 and indexes == sorted(indexes)
    assert all(problems[index] is one for index, one in numbered)
    assert numbered != weights_check.subset(problems, 4, 1)
    assert len(weights_check.subset(problems, 30, 0)) == 10


@pytest.fixture
def sessions(fake_vllm, quiet_gpu, tmp_path, monkeypatch):
    """A served reference session, and a weights-check session made without a model."""
    problems = [problem(name) for name in ("one", "two", "three", "four", "five")]
    config = {
        "model": {"repo": "none", "revision": "none"},
        "sampling": {
            "single": {"n": 1, "temperature": 0.2, "top_p": 0.95, "max_tokens": 2000},
            "seeds": SEEDS,
        },
        "execution": {"timeout_seconds": 6, "workers": 4},
    }
    fake_vllm.default_text = f"```python\n{SUM}```\n"
    reference = tmp_path / "reference"
    sampling = gen.Sampling(samples=1, temperature=0.2, top_p=0.95, max_tokens=2000)
    for seed in SEEDS:
        name = f"distilled-single-s{seed}"
        spec = job.JobSpec(name, "dev", "distilled", "single", seed, sampling, 4)
        job.sample(fake_vllm.base_url, spec, problems, reference / spec.run_id, {})
        job.evaluate(reference / spec.run_id, problems, 6, 4)

    def generate(model, tokenizer, messages, seed, sampling):
        # On 4-bit weights the stand-in multiplies in the problem named "two".
        wrong = model == "4bit" and "of two." in messages[-1]["content"]
        text = f"```python\n{PRODUCT if wrong else SUM}```\n"
        return gen.Reply("rendered", 7, 0.5, (gen.Sample(text, "stop", 20),))

    monkeypatch.setattr(weights_check, "load", lambda config, adapter, arm: arm)
    monkeypatch.setattr(weights_check, "generate", generate)
    monkeypatch.setattr(
        weights_check.AutoTokenizer, "from_pretrained", lambda *arguments, **options: None
    )
    session = tmp_path / "check"
    numbered = weights_check.subset(problems, 4, 0)
    weights_check.run(config, session, numbered, tmp_path / "adapter", "dev")
    return config, session, reference, numbered


def test_both_arms_leave_scored_jobs_for_every_seed(sessions):
    _, session, _, numbered = sessions
    for arm in weights_check.ARMS:
        for seed in SEEDS:
            directory = session / weights_check.run_id(arm, seed)
            samples = [
                json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()
            ]
            assert [sample["problem_id"] for sample in samples] == [
                one.problem_id for _, one in numbered
            ]
            replies = [
                json.loads(line)
                for line in (directory / "responses.jsonl").read_text().splitlines()
            ]
            assert [reply["request_seed"] for reply in replies] == [
                seed * 1_000_000 + index for index, _ in numbered
            ]
            for sample in samples:
                wrong = arm == "4bit" and sample["problem_id"] == "two"
                assert sample["official_pass"] is not wrong
                assert sample["model"] == "distilled" and sample["selected"]
    assert "peft: " in (session / "env.txt").read_text()
    assert (session / "comparisons.jsonl").exists()


def test_the_summary_sets_the_three_ways_of_running_the_adapter_side_by_side(sessions):
    config, session, reference, numbered = sessions
    text = weights_check_summary.summary(session, reference, config)
    solved = 100.0 if "two" not in [one.problem_id for _, one in numbered] else 75.0
    assert f"| 4-bit | transformers | {solved:.1f}% |" in text
    assert "| bf16 | transformers | 100.0% |" in text and "| bf16 | vLLM | 100.0% |" in text
    assert "| 4-bit, transformers minus bf16, vLLM | design §7.5" in text
    engine_row = "| bf16, transformers minus bf16, vLLM | the engine alone | +0.0 | +0.0 to +0.0 |"
    assert engine_row in text
    assert "| 0 / 4 / 0 |" in text
    assert "Prompts with the same number of tokens in transformers and in vLLM: 4 of 4." in text
    assert "`reference`" in text


def test_a_reference_without_the_problems_stops_the_session(sessions, tmp_path):
    _, _, reference, _ = sessions
    with pytest.raises(SystemExit, match="is missing"):
        weights_check.served_selections(tmp_path / "nowhere", 1, ["one"])
    with pytest.raises(SystemExit, match="does not hold 1 of the problems"):
        weights_check.served_selections(reference, 1, ["one", "six"])
