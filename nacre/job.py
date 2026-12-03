"""One job: sample every problem of a list, then choose and score (design §5, §6, §13)."""

import dataclasses
import json
import os
import pathlib
import time

from nacre import cost, execute, extract, gen, official, prompts, select
from nacre.data.lcb import LcbProblem


@dataclasses.dataclass(frozen=True)
class JobSpec:
    run_id: str
    split: str
    # "base", or the served name of an adapter.
    model: str
    # "single": the one sample is delivered. "multi": one is chosen by the public tests.
    group: str
    seed: int
    sampling: gen.Sampling
    concurrent_sequences: int
    mode: str = "throughput"


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    # Written beside the target and moved, so a crash never leaves half a file under its name.
    partial = path.with_name(path.name + ".partial")
    partial.write_text("".join(json.dumps(row) + "\n" for row in rows))
    os.replace(partial, path)


def sample(
    base_url: str, spec: JobSpec, problems: list, run_directory: pathlib.Path, settings: dict
) -> None:
    """The timed part: one request per problem. Writes responses.jsonl and costs.jsonl."""
    responses_path = run_directory / "responses.jsonl"
    if responses_path.exists():
        # The saved replies are the record; the same seed does not reproduce them.
        raise FileExistsError(f"{responses_path} exists; this run has already been sampled")
    run_directory.mkdir(parents=True, exist_ok=True)
    job_settings = {"job": dataclasses.asdict(spec), **settings}
    (run_directory / "config.json").write_text(json.dumps(job_settings, indent=1) + "\n")
    requests = [
        (
            prompts.messages(problem.content, problem.starter_code),
            gen.request_seed(spec.seed, index),
        )
        for index, problem in enumerate(problems)
    ]
    with cost.Meter(base_url, run_directory / "metrics_ts.jsonl") as meter:
        replies = gen.generate(
            base_url, spec.model, requests, spec.sampling, spec.concurrent_sequences
        )
    _write_jsonl(
        responses_path,
        [
            {
                "problem_id": problem.problem_id,
                "problem_index": index,
                "request_seed": seed,
                "request_seconds": round(reply.seconds, 3),
                "prompt_tokens": reply.prompt_tokens,
                "prompt_text": reply.prompt_text,
                "samples": [dataclasses.asdict(one_sample) for one_sample in reply.samples],
            }
            for index, (problem, (_, seed), reply) in enumerate(zip(problems, requests, replies))
        ],
    )
    cost_row = {
        "run_id": spec.run_id,
        "split": spec.split,
        "mode": spec.mode,
        "model": spec.model,
        "group": spec.group,
        "seed": spec.seed,
        "temperature": spec.sampling.temperature,
        "samples_per_problem": spec.sampling.samples,
        "problems": len(problems),
        "concurrent_sequences": spec.concurrent_sequences,
        "generation_seconds": round(meter.seconds, 3),
        # The public tests of a single-sample job are never run, so this stays empty for it.
        "public_test_seconds": None,
        "prompt_tokens": sum(reply.prompt_tokens for reply in replies),
        "completion_tokens": sum(
            one_sample.completion_tokens for reply in replies for one_sample in reply.samples
        ),
        **meter.record(),
    }
    _write_jsonl(run_directory / "costs.jsonl", [cost_row])


def evaluate(
    run_directory: pathlib.Path, problems: list[LcbProblem], timeout_seconds: int, workers: int
) -> None:
    """The untimed part: writes selections.jsonl first, then samples.jsonl with every score."""
    spec = json.loads((run_directory / "config.json").read_text())["job"]
    replies = _read_jsonl(run_directory / "responses.jsonl")
    by_id = {problem.problem_id: problem for problem in problems}
    ordered = [by_id[reply["problem_id"]] for reply in replies]
    codes = [
        [extract.extract_code(one_sample["response_text"]) for one_sample in reply["samples"]]
        for reply in replies
    ]
    selections = _choose(run_directory, spec, ordered, codes, timeout_seconds, workers)
    _score(run_directory, spec, ordered, replies, codes, selections, timeout_seconds, workers)


def _with_code(codes: list[list[str | None]]) -> list[tuple[int, int]]:
    """(problem index, sample index) of every candidate that holds code."""
    return [
        (problem_index, sample_index)
        for problem_index, problem_codes in enumerate(codes)
        for sample_index, code in enumerate(problem_codes)
        if code is not None
    ]


def _choose(
    run_directory: pathlib.Path,
    spec: dict,
    problems: list[LcbProblem],
    codes: list[list[str | None]],
    timeout_seconds: int,
    workers: int,
) -> list[dict]:
    selections_path = run_directory / "selections.jsonl"
    if selections_path.exists():
        # A choice that has been saved is not made a second time.
        return _read_jsonl(selections_path)
    if spec["group"] == "single":
        selections = [
            {
                "problem_id": problem.problem_id,
                "selected_index": 0,
                "branch": None,
                "public_results": None,
            }
            for problem in problems
        ]
    else:
        with_code = _with_code(codes)
        started = time.perf_counter()
        results = execute.run_tests_many(
            [
                (codes[problem_index][sample_index], list(problems[problem_index].public_tests))
                for problem_index, sample_index in with_code
            ],
            timeout_seconds,
            workers,
        )
        public_test_seconds = time.perf_counter() - started
        public_results = [[None] * len(problem_codes) for problem_codes in codes]
        for (problem_index, sample_index), candidate_results in zip(with_code, results):
            public_results[problem_index][sample_index] = candidate_results
        selections = []
        for problem, candidates in zip(problems, public_results):
            selection = select.select(candidates)
            selections.append(
                {
                    "problem_id": problem.problem_id,
                    "selected_index": selection.selected_index,
                    "branch": selection.branch,
                    # One list per candidate, "pass" or the failure per test; null without code.
                    "public_results": [
                        None
                        if candidate_results is None
                        else [result.failure or "pass" for result in candidate_results]
                        for candidate_results in candidates
                    ],
                }
            )
        [cost_row] = _read_jsonl(run_directory / "costs.jsonl")
        cost_row["public_test_seconds"] = round(public_test_seconds, 3)
        _write_jsonl(run_directory / "costs.jsonl", [cost_row])
    _write_jsonl(selections_path, selections)
    return selections


def _score(
    run_directory: pathlib.Path,
    spec: dict,
    problems: list[LcbProblem],
    replies: list[dict],
    codes: list[list[str | None]],
    selections: list[dict],
    timeout_seconds: int,
    workers: int,
) -> None:
    # The hidden tests are decoded here for the first time, after the choices are on disk.
    all_tests = [[*problem.public_tests, *problem.private_tests()] for problem in problems]
    # The official evaluator wants as many candidates for every problem; "" stands for no code.
    official_results = official.official_results(
        [
            ([code or "" for code in problem_codes], tests)
            for problem_codes, tests in zip(codes, all_tests)
        ],
        timeout_seconds,
        workers,
    )
    with_code = _with_code(codes)
    our_results = dict(
        zip(
            with_code,
            execute.run_tests_many(
                [
                    (codes[problem_index][sample_index], all_tests[problem_index])
                    for problem_index, sample_index in with_code
                ],
                timeout_seconds,
                workers,
            ),
        )
    )
    samples = []
    for problem_index, (problem, reply, selection) in enumerate(zip(problems, replies, selections)):
        for sample_index, one_sample in enumerate(reply["samples"]):
            samples.append(
                {
                    "run_id": spec["run_id"],
                    "split": spec["split"],
                    "problem_id": problem.problem_id,
                    "difficulty": problem.difficulty,
                    "platform": problem.platform,
                    "style": problem.style,
                    "model": spec["model"],
                    "group": spec["group"],
                    "seed": spec["seed"],
                    "sample_index": sample_index,
                    "temperature": spec["sampling"]["temperature"],
                    "prompt_tokens": reply["prompt_tokens"],
                    **one_sample,
                    "selected": sample_index == selection["selected_index"],
                    **_scores(
                        codes[problem_index][sample_index],
                        selection["public_results"] and selection["public_results"][sample_index],
                        selection["public_results"] is not None,
                        official_results[problem_index][sample_index],
                        our_results.get((problem_index, sample_index)),
                        len(problem.public_tests),
                    ),
                }
            )
    _write_jsonl(run_directory / "samples.jsonl", samples)

    for selection, problem_results in zip(selections, official_results):
        selection["selected_pass"] = problem_results[selection["selected_index"]].passed
        selection["oracle_pass"] = any(result.passed for result in problem_results)
    _write_jsonl(run_directory / "selections.jsonl", selections)


def _scores(
    code: str | None,
    public_results: list[str] | None,
    public_tests_were_run: bool,
    official_result: official.OfficialResult,
    results: list[execute.TestResult] | None,
    public_count: int,
) -> dict:
    """The fields of a samples.jsonl row that come from extraction and from running tests."""
    failure = execute.first_failure(results) if results is not None else None
    if code is None:
        failure_type = "no_code"
    else:
        failure_type = failure[1] if failure is not None else None
    public_pass_all = None
    if public_tests_were_run:
        public_pass_all = public_results is not None and all(
            result == "pass" for result in public_results
        )
    return {
        "code": code,
        "code_hash": extract.code_hash(code) if code is not None else None,
        "public_results": public_results,
        "public_pass_all": public_pass_all,
        "official_pass": official_result.passed,
        "official_first_failure": None
        if official_result.passed
        else [official_result.first_failure_index, official_result.failure],
        "private_pass": results is not None
        and all(result.passed for result in results[public_count:]),
        # One character per test, public tests first, in the official order.
        "test_vector": None
        if results is None
        else "".join("1" if result.passed else "0" for result in results),
        "failure_type": failure_type,
    }
