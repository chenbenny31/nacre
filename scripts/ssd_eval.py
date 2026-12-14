"""Score models on LiveCodeBench with the prompt and the decoding of the simple self-distillation
paper (arXiv 2604.01193), graded in our own sandbox. A study outside the registered plan.

    .venv/bin/python scripts/ssd_eval.py --plan configs/ssd_check.yaml --session runs/<date>-<what>
"""

import argparse
import concurrent.futures
import csv
import datetime
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre import gen, official, pilot, prompts, serve  # noqa: E402
from nacre.data import lcb  # noqa: E402

# The paper's two splits, by contest month: v5 is 374 problems and v6 is 131.
V5_MONTHS = ("2024-08", "2025-02")
V6_MONTHS = ("2025-02", "2025-05")
REHEARSAL_PROBLEMS_PER_STYLE = 3
REHEARSAL_SAMPLES = 2
# The paper's rule for code in a reply: a fenced block that is closed; it grades the last one.
CODE_BLOCK = re.compile(r"```(?:[a-zA-Z]*)\n(.*?)```", re.DOTALL)
# One official job holds at most this much test data: its test processes are copies of the
# process that holds the tests, and each of them has a 4 GiB address-space limit.
OFFICIAL_BATCH_BYTES = 256 * 1024 * 1024

# The paper's evaluation prompt, one user message. The stray quote and the open fence of the
# second form are in its code (apple/ml-ssd, evaluation/benchmark.py) and are kept.
PAPER_INSTRUCTION = prompts.INSTRUCTION
# The 3B model answers the main study's prompt with the program alone; this one asks it to
# reason first, the way the paper's 4B model writes on its own.
REASONING_INSTRUCTION = (
    "You will be given a question (problem specification) and will generate a correct Python "
    "program that matches the specification and passes all tests. First reason step by step: "
    "restate the problem, work through the examples, choose an algorithm and check its "
    "complexity against the limits. Then write the complete program in one Python code block."
)
PAPER_WITHOUT_STARTER_CODE = prompts.WITHOUT_STARTER_CODE + "\n```python\n  # YOUR CODE HERE\n```"
PAPER_WITH_STARTER_CODE = prompts.WITH_STARTER_CODE + '"\n```python\n{starter_code}\n'


def paper_messages(problem: lcb.LcbProblem) -> list[dict]:
    if problem.style == "stdin":
        answer_format = PAPER_WITHOUT_STARTER_CODE
    else:
        answer_format = PAPER_WITH_STARTER_CODE.format(starter_code=problem.starter_code)
    content = f"{PAPER_INSTRUCTION}\n\nQuestion: {problem.content}\n\n{answer_format}"
    return [{"role": "user", "content": content}]


def messages(problem: lcb.LcbProblem, prompt_style: str) -> list[dict]:
    if prompt_style == "paper":
        return paper_messages(problem)
    chat = prompts.messages(problem.content, problem.starter_code)
    if prompt_style == "main-reason":
        chat[-1] = {**chat[-1], "content": with_reasoning(chat[-1]["content"])}
    return chat


def with_reasoning(user_text: str) -> str:
    """The main study's prompt with its "nothing but the program" line asking for reasoning."""
    if prompts.INSTRUCTION not in user_text:
        raise ValueError("the prompt does not hold the main study's instruction")
    return user_text.replace(prompts.INSTRUCTION, REASONING_INSTRUCTION)


def month(problem: lcb.LcbProblem) -> str:
    return problem.contest_date.strftime("%Y-%m")


def in_months(problem: lcb.LcbProblem, months: tuple[str, str]) -> bool:
    return months[0] <= month(problem) <= months[1]


def chosen_by_plan(problem: lcb.LcbProblem, source: dict, listed: set[str] | None) -> bool:
    """A split list of the main study, a date before which to take all, or a range of months."""
    if listed is not None:
        return problem.problem_id in listed
    if "before" in source:
        return problem.contest_date.replace(tzinfo=None) < datetime.datetime.fromisoformat(
            source["before"]
        )
    return in_months(problem, (source["first_month"], source["last_month"]))


def read_problems(plan: dict, rehearsal: bool) -> list[lcb.LcbProblem]:
    source = plan["problems"]
    listed = None
    if "list" in source:
        listing = json.loads((REPO_ROOT / source["list"]).read_text())
        listed = {entry["problem_id"] for entry in listing["problems"]}
    problems = sorted(
        (
            problem
            for problem in lcb.read_problems(REPO_ROOT / "data" / "raw" / "lcb", source["files"])
            if chosen_by_plan(problem, source, listed)
        ),
        key=lambda problem: (problem.contest_date, problem.problem_id),
    )
    if not rehearsal:
        return problems
    chosen = []
    for style in ("functional", "stdin"):
        of_style = [problem for problem in problems if problem.style == style]
        chosen += of_style[:REHEARSAL_PROBLEMS_PER_STYLE]
    return chosen


def complete(
    base_url: str, model: str, request_messages: list[dict], seed: int, decoding: dict, plan: dict
) -> gen.Reply:
    """gen.complete with top_k, which the paper's decoding needs and the main study never sent."""
    body = {
        "model": model,
        "messages": request_messages,
        "n": plan["samples"],
        "max_tokens": plan["max_tokens"],
        "seed": seed,
        "return_token_ids": True,
        "return_prompt_text": True,
        **decoding,
    }
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=gen.REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise RuntimeError(f"the server refused a request: {error.code} {detail}") from error
    choices = sorted(payload["choices"], key=lambda choice: choice["index"])
    return gen.Reply(
        prompt_text=payload["prompt_text"],
        prompt_tokens=payload["usage"]["prompt_tokens"],
        seconds=time.perf_counter() - started,
        samples=tuple(
            gen.Sample(
                response_text=choice["message"]["content"] or "",
                finish_reason=choice["finish_reason"],
                completion_tokens=len(choice["token_ids"]),
            )
            for choice in choices
        ),
    )


def complete_streamed(
    base_url: str, model: str, request_messages: list[dict], seed: int, decoding: dict, plan: dict
) -> dict:
    """One sample, read as it is written, so a reply that repeats itself can be stopped.

    The paper's distilled checkpoint does not end its turn: it writes its answer again and again
    up to the token limit. The reply is closed once it holds `stop_after_code_blocks` blocks.
    """
    body = {
        "model": model,
        "messages": request_messages,
        "max_tokens": plan["max_tokens"],
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        **decoding,
    }
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    enough_blocks = plan.get("stop_after_code_blocks")
    text, finish_reason, usage = "", None, {}
    try:
        with urllib.request.urlopen(request, timeout=gen.REQUEST_TIMEOUT_SECONDS) as response:
            for line in response:
                line = line.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[len("data: ") :])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    piece = choice["delta"].get("content") or ""
                    text += piece
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if enough_blocks and "`" in piece:
                        if len(CODE_BLOCK.findall(text)) >= enough_blocks:
                            finish_reason = "code_blocks"
                if finish_reason == "code_blocks":
                    # Leaving the response closes the connection, and the server drops the request.
                    break
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise RuntimeError(f"the server refused a request: {error.code} {detail}") from error
    return {
        "response_text": text,
        "finish_reason": finish_reason,
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
    }


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    # Written beside the target and moved, so a crash never leaves half a file under its name.
    partial = path.with_name(path.name + ".partial")
    partial.write_text("".join(json.dumps(row) + "\n" for row in rows))
    partial.replace(path)


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def sample_cell(
    base_url: str, cell: dict, plan: dict, problems: list[lcb.LcbProblem], directory: pathlib.Path
) -> None:
    """One streamed request per sample. Writes responses.jsonl and cell.json."""
    directory.mkdir(parents=True, exist_ok=True)
    decoding = plan["decodings"][cell["decoding"]]
    prompt_style = cell.get("prompt", "paper")
    concurrent_sequences = cell.get("concurrent_sequences", plan["concurrent_sequences"])
    # A best-of-n cell draws more samples than the plan's default.
    samples = cell.get("samples", plan["samples"])
    # A cell may have a smaller token limit than the plan, to fit many long samples in the time.
    plan = {**plan, "max_tokens": cell.get("max_tokens", plan["max_tokens"])}
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_sequences) as pool:
        futures = [
            [
                pool.submit(
                    complete_streamed,
                    base_url,
                    cell["model"],
                    messages(problem, prompt_style),
                    # A seed of its own for every sample of every problem.
                    gen.request_seed(plan["seed"] * 100 + sample_index, index),
                    decoding,
                    plan,
                )
                for sample_index in range(samples)
            ]
            for index, problem in enumerate(problems)
        ]
        replies = [[future.result() for future in of_problem] for of_problem in futures]
    seconds = time.perf_counter() - started
    write_jsonl(
        directory / "responses.jsonl",
        [
            {
                "problem_id": problem.problem_id,
                "prompt_tokens": of_problem[0]["prompt_tokens"],
                "samples": [
                    {key: value for key, value in one_sample.items() if key != "prompt_tokens"}
                    for one_sample in of_problem
                ],
            }
            for problem, of_problem in zip(problems, replies)
        ],
    )
    record = {
        "cell": cell["id"],
        "server": cell["server"],
        "model": cell["model"],
        "decoding": cell["decoding"],
        "temperature": decoding["temperature"],
        "top_k": decoding.get("top_k", ""),
        "top_p": decoding.get("top_p", ""),
        "prompt": prompt_style,
        "problems": len(problems),
        "samples_per_problem": samples,
        "max_tokens": plan["max_tokens"],
        "stop_after_code_blocks": plan.get("stop_after_code_blocks") or "",
        "seed": plan["seed"],
        "generation_seconds": round(seconds, 1),
        "prompt_tokens": sum(of_problem[0]["prompt_tokens"] for of_problem in replies),
        "completion_tokens": sum(
            one_sample["completion_tokens"] for of_problem in replies for one_sample in of_problem
        ),
    }
    (directory / "cell.json").write_text(json.dumps(record, indent=1) + "\n")


def official_in_batches(
    jobs, batch_bytes: int, timeout_seconds: int, workers: int
) -> list[list[official.OfficialResult]]:
    """official.official_results over jobs that are made one at a time, a batch to a call."""
    results, batch, held = [], [], 0
    for candidates, tests in jobs:
        size = sum(len(test.input) + len(test.expected) for test in tests)
        if batch and held + size > batch_bytes:
            results += official.official_results(batch, timeout_seconds, workers)
            batch, held = [], 0
        batch.append((candidates, tests))
        held += size
    if batch:
        results += official.official_results(batch, timeout_seconds, workers)
    return results


def score_cell(
    cell_id: str, problems: list[lcb.LcbProblem], directory: pathlib.Path, execution: dict
) -> None:
    """Grade every sample on all tests with the official evaluator. Writes samples.csv.

    A reply that repeats itself holds several blocks, so the last and the first are both graded.
    """
    by_id = {problem.problem_id: problem for problem in problems}
    replies = read_jsonl(directory / "responses.jsonl")
    blocks = [
        [CODE_BLOCK.findall(one_sample["response_text"]) for one_sample in reply["samples"]]
        for reply in replies
    ]
    jobs = (
        (
            # The evaluator wants as many candidates for every problem; "" stands for no code.
            # The last blocks of all samples come first, then the first blocks.
            [found[-1] if found else "" for found in problem_blocks]
            + [found[0] if found else "" for found in problem_blocks],
            [
                *by_id[reply["problem_id"]].public_tests,
                *by_id[reply["problem_id"]].private_tests(),
            ],
        )
        for reply, problem_blocks in zip(replies, blocks)
    )
    graded = official_in_batches(
        jobs, OFFICIAL_BATCH_BYTES, execution["timeout_seconds"], execution["workers"]
    )
    rows = []
    for reply, problem_blocks, problem_results in zip(replies, blocks, graded):
        problem = by_id[reply["problem_id"]]
        of_last, of_first = (
            problem_results[: len(problem_blocks)],
            problem_results[len(problem_blocks) :],
        )
        for sample_index, (one_sample, found, result, first_result) in enumerate(
            zip(reply["samples"], problem_blocks, of_last, of_first)
        ):
            rows.append(
                {
                    "cell": cell_id,
                    "problem_id": problem.problem_id,
                    "contest_month": month(problem),
                    "difficulty": problem.difficulty,
                    "style": problem.style,
                    "in_v5": int(in_months(problem, V5_MONTHS)),
                    "in_v6": int(in_months(problem, V6_MONTHS)),
                    "sample_index": sample_index,
                    "finish_reason": one_sample["finish_reason"],
                    "completion_tokens": one_sample["completion_tokens"],
                    "code_blocks": len(found),
                    "distinct_code_blocks": len(set(found)),
                    "has_code": int(bool(found)),
                    "passed": int(bool(found) and result.passed),
                    "passed_first_block": int(bool(found) and first_result.passed),
                    "failure": "no_code" if not found else (result.failure or ""),
                }
            )
    partial = directory / "samples.csv.partial"
    with open(partial, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(directory / "samples.csv")


def server_for(name: str, plan: dict, session: pathlib.Path) -> serve.Server:
    entry, serving = plan["servers"][name], plan["serving"]
    adapters = {
        adapter: REPO_ROOT / "adapters" / directory
        for adapter, directory in entry.get("adapters", {}).items()
    }
    config = {
        "model": {"repo": entry["repo"], "revision": entry["revision"]},
        "serving": {
            "port": serving["port"],
            "gpu_memory_utilization": serving["gpu_memory_utilization"],
        },
        "training": {"lora": {"rank": serving["max_lora_rank"]}},
    }
    server = serve.Server(config, adapters, session / f"serve-{name}.log")
    # Without a limit the server reserves the cache for the model's full context and refuses.
    server.command += ["--max-model-len", str(serving["max_model_len"])]
    return server


def write_cells(session: pathlib.Path, plan: dict) -> None:
    records = [
        json.loads((session / cell["id"] / "cell.json").read_text())
        for cell in plan["cells"]
        if (session / cell["id"] / "cell.json").exists()
    ]
    with open(session / "cells.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(plan: dict, session: pathlib.Path, problems: list[lcb.LcbProblem]) -> None:
    servers = list(dict.fromkeys(cell["server"] for cell in plan["cells"]))
    # Grading is CPU work, so one cell is graded while the next is being sampled.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as grader:
        grading = []

        def grade(cell: dict) -> None:
            directory = session / cell["id"]
            if not (directory / "samples.csv").exists():
                grading.append(
                    grader.submit(score_cell, cell["id"], problems, directory, plan["execution"])
                )

        for name in servers:
            cells = [cell for cell in plan["cells"] if cell["server"] == name]
            waiting = [
                cell for cell in cells if not (session / cell["id"] / "responses.jsonl").exists()
            ]
            for cell in cells:
                if cell not in waiting:
                    grade(cell)
            if not waiting:
                continue
            with server_for(name, plan, session) as server:
                for cell in waiting:
                    sample_cell(server.base_url, cell, plan, problems, session / cell["id"])
                    write_cells(session, plan)
                    grade(cell)
        for future in grading:
            future.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="the YAML file with servers and cells")
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument(
        "--rehearsal", action="store_true", help="a few problems and two samples; code check only"
    )
    parser.add_argument(
        "--resume", action="store_true", help="go on with a session that stopped before its end"
    )
    arguments = parser.parse_args()
    with open(arguments.plan) as handle:
        plan = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session).resolve()
    has_run = (session / "env.txt").exists()
    if has_run and not arguments.resume:
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    if not arguments.rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    if arguments.rehearsal:
        plan["samples"] = REHEARSAL_SAMPLES
    session.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    if has_run:
        with open(session / "env.txt", "a") as handle:
            handle.write(f"resumed_utc: {now}\n")
    else:
        (session / "env.txt").write_text(pilot.environment({}))
        (session / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    problems = read_problems(plan, arguments.rehearsal)
    run(plan, session, problems)


if __name__ == "__main__":
    main()
