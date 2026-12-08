"""Give the replies of a finished session of scripts/ssd_eval.py that were cut off at the token
limit more tokens: the model goes on from the text it wrote. Each budget becomes a cell of a new
session in the form scripts/ssd_summary.py reads. A study outside the registered plan.

    .venv/bin/python scripts/ssd_extend.py --plan configs/ssd_budget.yaml \
        --session runs/<date>-<what> --budget 8192
"""

import argparse
import concurrent.futures
import datetime
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402

from nacre import gen, pilot  # noqa: E402

REHEARSAL_PROBLEMS = 12
REHEARSAL_CONTINUATION_TOKENS = 256
# A reply cut inside a character ends with this mark; the model writes the character again.
BROKEN_CHARACTER = "\ufffd"
KEPT_OF_A_CONTINUATION = ("response_text", "finish_reason", "completion_tokens")
# Text that is split into tokens again can come out a few tokens longer than it was written.
CONTEXT_MARGIN_TOKENS = 64


def cell_name(cell_id: str, budget: int) -> str:
    return f"{cell_id}-{budget}"


def continue_streamed(
    base_url: str,
    token_ids: list[int],
    written: str,
    max_tokens: int,
    seed: int,
    decoding: dict,
    enough_blocks: int,
) -> dict:
    """More tokens after `token_ids`, read as they come; closed at `enough_blocks` blocks."""
    body = {
        "model": "base",
        "prompt": token_ids,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        **decoding,
    }
    request = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    text, finish_reason, usage = written, None, {}
    try:
        with urllib.request.urlopen(request, timeout=gen.REQUEST_TIMEOUT_SECONDS) as response:
            for line in response:
                line = line.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[len("data: ") :])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    piece = choice.get("text") or ""
                    text += piece
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if "`" in piece and len(ssd_eval.CODE_BLOCK.findall(text)) >= enough_blocks:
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
        "continuation_tokens": usage.get("completion_tokens", 0),
    }


def first_cells(plan: dict, source: pathlib.Path, session: pathlib.Path, problem_ids: set) -> None:
    """The source session's replies at its own token limit, as the cells of the first budget."""
    source_plan = yaml.safe_load((source / "plan.yaml").read_text())
    for cell_id in plan["extend"]:
        directory = session / cell_name(cell_id, source_plan["max_tokens"])
        directory.mkdir(parents=True, exist_ok=True)
        replies = [
            {**reply, "samples": reply["samples"][: plan["samples"]]}
            for reply in ssd_eval.read_jsonl(source / cell_id / "responses.jsonl")
            if reply["problem_id"] in problem_ids
        ]
        ssd_eval.write_jsonl(directory / "responses.jsonl", replies)
        record = json.loads((source / cell_id / "cell.json").read_text())
        record.update(
            cell=directory.name,
            problems=len(replies),
            samples_per_problem=plan["samples"],
            # The source's time covers all of its samples, so none is given for this share.
            generation_seconds="",
            prompt_tokens=sum(reply["prompt_tokens"] for reply in replies),
            completion_tokens=sum(
                one_sample["completion_tokens"]
                for reply in replies
                for one_sample in reply["samples"]
            ),
            continued_replies=0,
            continuation_tokens=0,
        )
        (directory / "cell.json").write_text(json.dumps(record, indent=1) + "\n")


def extend_cell(
    base_url: str,
    cell: dict,
    plan: dict,
    source_plan: dict,
    problems: list,
    previous: pathlib.Path,
    directory: pathlib.Path,
    budget: int,
    step_index: int,
    context: int,
    rehearsal: bool,
) -> None:
    """Continue every reply of `previous` that was cut off. Writes responses.jsonl and cell.json."""
    from transformers import AutoTokenizer

    entry = source_plan["servers"][cell["server"]]
    tokenizer = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
    decoding = source_plan["decodings"][cell["decoding"]]
    by_id = {problem.problem_id: (index, problem) for index, problem in enumerate(problems)}
    replies = ssd_eval.read_jsonl(previous / "responses.jsonl")
    directory.mkdir(parents=True, exist_ok=True)
    # Finished continuations are kept as they come, so a stopped step goes on where it was.
    log_path = directory / "continued.jsonl"
    finished = {}
    if log_path.exists():
        for row in ssd_eval.read_jsonl(log_path):
            finished[(row["problem_id"], row["sample_index"])] = row

    def one(reply: dict, sample_index: int) -> dict:
        index, problem = by_id[reply["problem_id"]]
        one_sample = reply["samples"][sample_index]
        written = one_sample["response_text"].rstrip(BROKEN_CHARACTER)
        prompt = tokenizer.apply_chat_template(
            ssd_eval.messages(problem, cell.get("prompt", "paper")),
            tokenize=False,
            add_generation_prompt=True,
        )
        token_ids = tokenizer(prompt + written, add_special_tokens=False)["input_ids"]
        wanted = budget - one_sample["completion_tokens"]
        if rehearsal:
            wanted = min(wanted, REHEARSAL_CONTINUATION_TOKENS)
        room = context - len(token_ids)
        started = time.perf_counter()
        if room < 1:
            # The server's context is full: the reply stays as it is, cut off.
            result = {"response_text": written, "finish_reason": "length", "continuation_tokens": 0}
        else:
            result = continue_streamed(
                base_url,
                token_ids,
                written,
                min(wanted, room),
                gen.request_seed(
                    source_plan["seed"] * 100 + 50 + 10 * step_index + sample_index, index
                ),
                decoding,
                source_plan["stop_after_code_blocks"],
            )
        return {
            "problem_id": reply["problem_id"],
            "sample_index": sample_index,
            "response_text": result["response_text"],
            "finish_reason": result["finish_reason"],
            "completion_tokens": one_sample["completion_tokens"] + result["continuation_tokens"],
            "continuation_tokens": result["continuation_tokens"],
            # How the text written so far splits into tokens when read again.
            "context_tokens": len(token_ids),
            "seconds": round(time.perf_counter() - started, 1),
        }

    waiting = [
        (reply, sample_index)
        for reply in replies
        for sample_index, one_sample in enumerate(reply["samples"])
        if one_sample["finish_reason"] == "length"
        and (reply["problem_id"], sample_index) not in finished
    ]
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan["concurrent_sequences"]) as pool:
        futures = [pool.submit(one, reply, sample_index) for reply, sample_index in waiting]
        with open(log_path, "a") as log_file:
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                finished[(row["problem_id"], row["sample_index"])] = row
                log_file.write(json.dumps(row) + "\n")
                log_file.flush()
    seconds = time.perf_counter() - started

    extended = []
    for reply in replies:
        samples = []
        for sample_index, one_sample in enumerate(reply["samples"]):
            row = finished.get((reply["problem_id"], sample_index))
            samples.append(
                one_sample
                if row is None
                else {key: row[key] for key in KEPT_OF_A_CONTINUATION}
            )
        extended.append({**reply, "samples": samples})
    ssd_eval.write_jsonl(directory / "responses.jsonl", extended)
    record = json.loads((previous / "cell.json").read_text())
    record.update(
        cell=directory.name,
        max_tokens=budget,
        generation_seconds=round(seconds, 1),
        completion_tokens=sum(
            one_sample["completion_tokens"] for reply in extended for one_sample in reply["samples"]
        ),
        continued_replies=len(finished),
        continuation_tokens=sum(row["continuation_tokens"] for row in finished.values()),
    )
    (directory / "cell.json").write_text(json.dumps(record, indent=1) + "\n")
    log_path.unlink()


def session_plan(plan: dict, source_plan: dict) -> dict:
    """The plan as scripts/ssd_summary.py reads it: one cell for every budget of every cell."""
    of_source = {cell["id"]: cell for cell in source_plan["cells"]}
    cells = [
        {**of_source[cell_id], "id": cell_name(cell_id, budget)}
        for budget in [source_plan["max_tokens"], *plan["budgets"]]
        for cell_id in plan["extend"]
    ]
    return {
        **plan,
        "cells": cells,
        "servers": source_plan["servers"],
        "decodings": source_plan["decodings"],
        "problems": source_plan["problems"],
    }


def run(plan: dict, session: pathlib.Path, budget: int, rehearsal: bool) -> None:
    source = REPO_ROOT / plan["source"]
    source_plan = yaml.safe_load((source / "plan.yaml").read_text())
    problems = ssd_eval.read_problems(source_plan, False)
    if rehearsal:
        problems = problems[:REHEARSAL_PROBLEMS]
    full_plan = session_plan(plan, source_plan)
    budgets = [source_plan["max_tokens"], *plan["budgets"]]
    step_index = budgets.index(budget)
    if step_index == 0:
        raise SystemExit(f"{budget} is the source session's own limit; give a larger budget")
    of_source = {cell["id"]: cell for cell in source_plan["cells"]}

    # The server's context is the longest prompt with a whole reply of this budget, no more:
    # the cache that the card has left for it changes with what the desktop holds.
    longest_prompt = max(
        reply["prompt_tokens"]
        for cell_id in plan["extend"]
        for reply in ssd_eval.read_jsonl(source / cell_id / "responses.jsonl")
    )
    context = longest_prompt + budget + CONTEXT_MARGIN_TOKENS
    serving = {**plan["serving"], "max_model_len": context}

    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    step = (
        f"step_utc: {now} budget {budget} max_model_len {context} "
        f"gpu_memory_utilization {serving['gpu_memory_utilization']}\n"
    )
    if (session / "env.txt").exists():
        with open(session / "env.txt", "a") as handle:
            handle.write(step)
    else:
        session.mkdir(parents=True, exist_ok=True)
        (session / "env.txt").write_text(pilot.environment({}) + step)
        (session / "plan.yaml").write_text(yaml.safe_dump(full_plan, sort_keys=False))
        first_cells(plan, source, session, {problem.problem_id for problem in problems})

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as grader:
        grading = []

        def grade(directory: pathlib.Path) -> None:
            if not (directory / "samples.csv").exists():
                grading.append(
                    grader.submit(
                        ssd_eval.score_cell, directory.name, problems, directory, plan["execution"]
                    )
                )

        for cell_id in plan["extend"]:
            grade(session / cell_name(cell_id, budgets[0]))
        for name in dict.fromkeys(of_source[cell_id]["server"] for cell_id in plan["extend"]):
            waiting = [
                cell_id
                for cell_id in plan["extend"]
                if of_source[cell_id]["server"] == name
                and not (session / cell_name(cell_id, budget) / "responses.jsonl").exists()
            ]
            if not waiting:
                continue
            for cell_id in waiting:
                previous = session / cell_name(cell_id, budgets[step_index - 1])
                if not (previous / "responses.jsonl").exists():
                    raise SystemExit(f"{previous} is missing; run the smaller budget first")
            server = ssd_eval.server_for(name, {**full_plan, "serving": serving}, session)
            # Fewer sequences at once leave more of the card to the cache.
            server.command += ["--max-num-seqs", str(plan["concurrent_sequences"])]
            with server:
                for cell_id in waiting:
                    previous = session / cell_name(cell_id, budgets[step_index - 1])
                    directory = session / cell_name(cell_id, budget)
                    extend_cell(
                        server.base_url, of_source[cell_id], plan, source_plan, problems,
                        previous, directory, budget, step_index, context, rehearsal,
                    )  # fmt: skip
                    ssd_eval.write_cells(session, full_plan)
                    grade(directory)
            # One log for every step: the next start of this server would write over it.
            server.log_path.rename(session / f"serve-{name}-{budget}.log")
        for future in grading:
            future.result()
    ssd_eval.write_cells(session, full_plan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="the YAML file with the source and budgets")
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument("--budget", required=True, type=int, help="a budget of the plan, in tokens")
    parser.add_argument(
        "--rehearsal", action="store_true", help="a few problems and tokens; code check only"
    )
    arguments = parser.parse_args()
    with open(arguments.plan) as handle:
        plan = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session).resolve()
    if not arguments.rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    run(plan, session, arguments.budget, arguments.rehearsal)


if __name__ == "__main__":
    main()
