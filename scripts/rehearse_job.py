"""Rehearse single-sample and eight-sample jobs end to end on problems outside dev and test."""

import argparse
import datetime
import json
import pathlib
import shutil
import sys
import time

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre import align, cost, gen, job, prompts, serve  # noqa: E402
from nacre.data import lcb  # noqa: E402


def expected_prompt(problem: lcb.LcbProblem) -> str:
    """Our messages in Qwen's chat format; a unit test ties this text to lcb_runner's prompt."""
    system, user = prompts.messages(problem.content, problem.starter_code)
    return (
        f"<|im_start|>system\n{system['content']}<|im_end|>\n"
        f"<|im_start|>user\n{user['content']}<|im_end|>\n<|im_start|>assistant\n"
    )


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def job_row(run_directory: pathlib.Path, evaluation_seconds: float) -> list:
    [costs] = read_jsonl(run_directory / "costs.jsonl")
    samples = read_jsonl(run_directory / "samples.jsonl")
    selections = read_jsonl(run_directory / "selections.jsonl")
    return [
        costs["run_id"],
        costs["problems"],
        len(samples),
        sum(sample["code"] is None for sample in samples),
        sum(sample["finish_reason"] == "length" for sample in samples),
        sum(selection["selected_pass"] for selection in selections),
        sum(selection["oracle_pass"] for selection in selections),
        f"{costs['generation_seconds']:.1f}",
        costs["completion_tokens"],
        f"{costs['server_generation_tokens']:.0f}",
        f"{costs['completion_tokens'] / costs['generation_seconds']:.0f}",
        f"{costs['kv_cache_usage_peak']:.2f}",
        f"{costs['preemptions']:.0f}",
        f"{costs['requests_running_mean']:.1f}",
        f"{costs['prefix_cache_hits']:.0f} of {costs['prefix_cache_queries']:.0f}",
        f"{evaluation_seconds:.0f}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--output", default=str(REPO_ROOT / "runs" / "job-rehearsal"))
    parser.add_argument("--problems-per-style", type=int, default=6)
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    output = pathlib.Path(arguments.output)
    # A rehearsal may be repeated; its samples are not a record of anything.
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)

    source = config["data"]["lcb"]
    problems = lcb.latest_before(
        lcb.read_problems(REPO_ROOT / "data" / "raw" / "lcb", source["files"]),
        datetime.datetime.fromisoformat(source["min_contest_date"]),
        arguments.problems_per_style,
    )
    sampling = config["sampling"]
    single = gen.Sampling(
        samples=sampling["single"]["n"],
        temperature=sampling["single"]["temperature"],
        top_p=sampling["single"]["top_p"],
        max_tokens=sampling["single"]["max_tokens"],
    )
    multi = gen.Sampling(
        samples=sampling["multi"]["n"],
        temperature=sampling["multi"]["temperatures"][1],
        top_p=sampling["multi"]["top_p"],
        max_tokens=sampling["multi"]["max_tokens"],
    )
    smoke_adapter = REPO_ROOT / "adapters" / "smoke"
    adapters = {"smoke": smoke_adapter} if smoke_adapter.exists() else {}
    shapes = [("base", "single", single), ("base", "multi", multi)]
    shapes += [(name, "multi", multi) for name in adapters]
    specs = [
        job.JobSpec(
            run_id=f"{model}-{group}",
            split="rehearsal",
            model=model,
            group=group,
            seed=1,
            sampling=shape,
            concurrent_sequences=config["serving"]["concurrent_sequences"],
        )
        for model, group, shape in shapes
    ]

    with serve.Server(config, adapters, output / "serve.log") as server:
        settings = {
            "config": config,
            "server_command": server.recorded_command(),
            "cache_config": cost.cache_config(cost.read_metrics(server.base_url)),
        }
        for spec in specs:
            job.sample(server.base_url, spec, problems, output / spec.run_id, settings)

    execution = config["execution"]
    rows, items, first_run, prompts_equal, prompts_seen = [], [], [], 0, 0
    by_id = {problem.problem_id: problem for problem in problems}
    for spec in specs:
        run_directory = output / spec.run_id
        started = time.perf_counter()
        job.evaluate(run_directory, problems, execution["timeout_seconds"], execution["workers"])
        rows.append(job_row(run_directory, time.perf_counter() - started))
        for reply in read_jsonl(run_directory / "responses.jsonl"):
            prompts_seen += 1
            prompts_equal += reply["prompt_text"] == expected_prompt(by_id[reply["problem_id"]])
        samples = read_jsonl(run_directory / "samples.jsonl")
        samples = [sample for sample in samples if sample["code"] is not None]
        first_run += align.saved_rows(samples)
        for sample in samples:
            problem = by_id[sample["problem_id"]]
            tests = (*problem.public_tests, *problem.private_tests())
            items.append(align.Item(align.sample_identifier(sample), sample["code"], tests))
    agreement = align.check(
        items, execution["timeout_seconds"], execution["workers"], first_run=first_run
    )
    (output / "comparisons.jsonl").write_text("".join(json.dumps(row) + "\n" for row in agreement))

    headers = [
        "Job", "Problems", "Samples", "Without code", "Cut off at max_tokens", "Delivered, pass",
        "Any candidate passes", "Generation s", "Tokens (client)", "Tokens (server)", "Tokens/s",
        "KV cache peak", "Preemptions", "Requests running, mean", "Prefix cache hits (tokens)",
        "Evaluation s",
    ]  # fmt: skip
    table = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    table += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    text = (
        "# Job rehearsal\n\n"
        "Built by `make rehearse-job`. It checks that a job runs end to end; it is not a result, "
        "and its timings are not measurements.\n\n"
        f"{len(problems)} LiveCodeBench problems dated before "
        f"{config['data']['lcb']['min_contest_date']} (the latest "
        f"{arguments.problems_per_style} of each style), so none is in dev or test. "
        f"Server: `{' '.join(settings['server_command'])}`. Cache: {settings['cache_config']}.\n\n"
        + "\n".join(table)
        + "\n\nPrompts the server rendered exactly as expected: "
        + f"{prompts_equal} of {prompts_seen}.\n\n"
        "## Agreement of the two evaluators on these samples\n\n" + align.summary(agreement)
    )
    (output / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
