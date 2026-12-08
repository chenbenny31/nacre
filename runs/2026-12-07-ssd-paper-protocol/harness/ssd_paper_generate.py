"""Generate replies to LiveCodeBench problems the way the paper's released code does (apple/ml-ssd,
evaluation/benchmark.py): its prompt through the model's chat template, its sampling parameters,
and no stop but the end-of-sequence token. The official evaluator grades them here;
scripts/ssd_paper_grade.py grades them again with the paper's grader. A study outside the
registered plan.

    .venv/bin/python scripts/ssd_paper_generate.py --plan configs/ssd_paper_protocol.yaml \
        --session runs/<date>-<what>/replies --split v6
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
import ssd_paper_grade  # noqa: E402

from nacre import gen  # noqa: E402

REHEARSAL_TOKENS = 512
# Of each problem style.
REHEARSAL_PROBLEMS = 3
# The server counts a prompt's tokens itself; a few may come on top of the tokenizer's count.
CONTEXT_MARGIN_TOKENS = 16


def paper_prompts(benchmark, examples: list[dict], tokenizer) -> list[str]:
    """The prompts as LiveCodeBenchV6.generate builds them."""
    prompts = []
    for example in examples:
        if example["is_stdin"]:
            prompt_text = benchmark.LCB_PROMPT_WITHOUT_STARTER_CODE.format(
                problem_description=example["prompt"]
            )
        else:
            prompt_text = benchmark.LCB_PROMPT_WITH_STARTER_CODE.format(
                problem_description=example["prompt"], entry_point=example["entry_point"]
            )
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return prompts


def end_token_ids(entry: dict, tokenizer) -> list[int]:
    """The tokens that end a reply in the paper's run: its code names the tokenizer's, and the
    engine it calls adds the ones of the model's generation config. Our server reads no
    generation config, so they are sent with every request."""
    from transformers import GenerationConfig

    of_model = GenerationConfig.from_pretrained(entry["repo"], revision=entry["revision"])
    listed = of_model.eos_token_id
    listed = [listed] if isinstance(listed, int) else list(listed or [])
    return list(dict.fromkeys([tokenizer.eos_token_id, *listed]))


def complete_streamed(base_url: str, prompt: str, request: dict) -> dict:
    """One reply to a prompt that already holds the chat template, read as it is written."""
    body = {
        "model": "base",
        "prompt": prompt,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        **request,
    }
    http_request = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    text, finish_reason, usage = "", None, {}
    try:
        with urllib.request.urlopen(http_request, timeout=gen.REQUEST_TIMEOUT_SECONDS) as response:
            for line in response:
                line = line.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[len("data: ") :])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    text += choice.get("text") or ""
                    finish_reason = choice.get("finish_reason") or finish_reason
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise RuntimeError(f"the server refused a request: {error.code} {detail}") from error
    return {
        "response_text": text,
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def read_examples(plan: dict, utils, problem_ids: list[str]) -> list[dict]:
    """The benchmark rows of the problems, as the paper's map_to_example gives them."""
    places = ssd_paper_grade.row_places(plan["problems"], set(problem_ids))
    examples = []
    for problem_id in problem_ids:
        path, offset, length = places[problem_id]
        with open(path, "rb") as handle:
            handle.seek(offset)
            # The hidden tests stay packed: making a prompt does not read them.
            examples.append(utils.map_to_example(json.loads(handle.read(length))))
    return examples


def sample_cell(
    base_url: str,
    cell: dict,
    plan: dict,
    waiting: list[tuple[str, int, str]],
    stop_token_ids: list[int],
    max_tokens: int,
    log_path: pathlib.Path,
) -> float:
    """One request for every waiting sample; each goes to the log as it ends. Returns seconds."""
    decoding = plan["decodings"][cell["decoding"]]

    def one(problem_id: str, sample_index: int, prompt: str) -> dict:
        started = time.perf_counter()
        request = {
            "max_tokens": max_tokens,
            # The paper's code gives every prompt of a repeat the same seed: its first plus i.
            "seed": plan["seed"] + sample_index,
            "stop_token_ids": stop_token_ids,
            **decoding,
        }
        reply = complete_streamed(base_url, prompt, request)
        return {
            "problem_id": problem_id,
            "sample_index": sample_index,
            **reply,
            "seconds": round(time.perf_counter() - started, 1),
        }

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=cell["concurrent_sequences"]) as pool:
        futures = [pool.submit(one, *entry) for entry in waiting]
        with open(log_path, "a") as log_file:
            for future in concurrent.futures.as_completed(futures):
                log_file.write(json.dumps(future.result()) + "\n")
                log_file.flush()
    return time.perf_counter() - started


def read_finished(directory: pathlib.Path) -> dict[tuple[str, int], dict]:
    """The replies a cell holds: its responses.jsonl and the log of a run that is not folded in."""
    finished = {}
    if (directory / "responses.jsonl").exists():
        for row in ssd_eval.read_jsonl(directory / "responses.jsonl"):
            for sample_index, one_sample in enumerate(row["samples"]):
                finished[(row["problem_id"], sample_index)] = {
                    **one_sample,
                    "prompt_tokens": row["prompt_tokens"],
                }
    if (directory / "replies.log.jsonl").exists():
        for row in ssd_eval.read_jsonl(directory / "replies.log.jsonl"):
            finished[(row["problem_id"], row["sample_index"])] = row
    return finished


def run(plan: dict, session: pathlib.Path, split: str, rehearsal: bool) -> None:
    from transformers import AutoTokenizer

    directory = ssd_paper_grade.paper_code(plan)
    sys.path.insert(0, str(directory))
    from evaluation import benchmark, livecodebench_utils

    every_problem = ssd_eval.read_problems(plan, False)
    every_example = dict(
        zip(
            [problem.problem_id for problem in every_problem],
            read_examples(
                plan, livecodebench_utils, [problem.problem_id for problem in every_problem]
            ),
        )
    )
    problems = [
        problem
        for problem in every_problem
        if split == "all" or ssd_eval.in_months(problem, ssd_eval.V6_MONTHS)
    ]
    if rehearsal:
        problems = [
            problem
            for style in ("functional", "stdin")
            for problem in [one for one in problems if one.style == style][:REHEARSAL_PROBLEMS]
        ]
    problem_ids = [problem.problem_id for problem in problems]
    examples = [every_example[problem_id] for problem_id in problem_ids]
    max_tokens = REHEARSAL_TOKENS if rehearsal else plan["max_tokens"]

    session.mkdir(parents=True, exist_ok=True)
    if not (session / "env.txt").exists():
        (session / "env.txt").write_text(ssd_paper_grade.environment(plan, directory))
        (session / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))

    # The official evaluator runs when no server does: its time limit is per test.
    to_grade = []
    for cell in plan["cells"]:
        entry = plan["servers"][cell["server"]]
        tokenizer = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
        prompts = paper_prompts(benchmark, examples, tokenizer)
        cell_directory = session / cell["id"]
        cell_directory.mkdir(exist_ok=True)
        finished = read_finished(cell_directory)
        waiting = [
            (problem_id, sample_index, prompt)
            for sample_index in range(plan["samples"])
            for problem_id, prompt in zip(problem_ids, prompts)
            if (problem_id, sample_index) not in finished
        ]
        seconds = 0.0
        if waiting:
            # The context is the longest prompt of the plan with a whole reply, no more:
            # the cache that the card has left for it changes with what the desktop holds.
            longest_prompt = max(
                len(tokenizer(prompt)["input_ids"])
                for prompt in paper_prompts(benchmark, list(every_example.values()), tokenizer)
            )
            context = longest_prompt + plan["max_tokens"] + CONTEXT_MARGIN_TOKENS
            serving = {**plan["serving"], "max_model_len": context}
            stop_token_ids = end_token_ids(entry, tokenizer)
            now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            with open(session / "env.txt", "a") as handle:
                handle.write(
                    f"step_utc: {now} cell {cell['id']} split {split} samples "
                    f"{plan['samples']} waiting {len(waiting)} max_tokens {max_tokens} "
                    f"max_model_len {context} gpu_memory_utilization "
                    f"{serving['gpu_memory_utilization']} stop_token_ids {stop_token_ids}\n"
                )
            server = ssd_eval.server_for(
                cell["server"], {**plan, "serving": serving}, session
            )
            # Fewer sequences at once leave more of the card to the cache.
            server.command += ["--max-num-seqs", str(cell["concurrent_sequences"])]
            with server:
                seconds = sample_cell(
                    server.base_url, cell, plan, waiting, stop_token_ids, max_tokens,
                    cell_directory / "replies.log.jsonl",
                )  # fmt: skip
            # One log for every start: the next start of this server would write over it.
            stamp = now.replace(":", "").replace("+0000", "Z")
            server.log_path.rename(session / f"serve-{cell['id']}-{stamp}.log")
            finished = read_finished(cell_directory)

        held = [
            problem
            for problem in every_problem
            if all(
                (problem.problem_id, sample_index) in finished
                for sample_index in range(plan["samples"])
            )
        ]
        rows = [
            {
                "problem_id": problem.problem_id,
                "prompt_tokens": finished[(problem.problem_id, 0)]["prompt_tokens"],
                "samples": [
                    {
                        key: finished[(problem.problem_id, sample_index)][key]
                        for key in ("response_text", "finish_reason", "completion_tokens")
                    }
                    for sample_index in range(plan["samples"])
                ],
            }
            for problem in held
        ]
        ssd_eval.write_jsonl(cell_directory / "responses.jsonl", rows)
        (cell_directory / "replies.log.jsonl").unlink(missing_ok=True)
        earlier = 0.0
        if (cell_directory / "cell.json").exists():
            earlier = json.loads((cell_directory / "cell.json").read_text())[
                "generation_seconds"
            ]
        decoding = plan["decodings"][cell["decoding"]]
        record = {
            "cell": cell["id"],
            "server": cell["server"],
            "model": cell["model"],
            "decoding": cell["decoding"],
            "temperature": decoding["temperature"],
            "top_k": decoding.get("top_k", ""),
            "top_p": decoding.get("top_p", ""),
            "prompt": "paper",
            "problems": len(rows),
            "samples_per_problem": plan["samples"],
            "max_tokens": max_tokens,
            "stop_after_code_blocks": "",
            "seed": plan["seed"],
            "generation_seconds": round(earlier + seconds, 1),
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "completion_tokens": sum(
                one_sample["completion_tokens"] for row in rows for one_sample in row["samples"]
            ),
        }
        (cell_directory / "cell.json").write_text(json.dumps(record, indent=1) + "\n")
        ssd_eval.write_cells(session, plan)
        if waiting or not (cell_directory / "samples.csv").exists():
            to_grade.append((cell["id"], held, cell_directory))
    for cell_id, held, cell_directory in to_grade:
        ssd_eval.score_cell(cell_id, held, cell_directory, plan["execution"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="the YAML file with the cells")
    parser.add_argument("--session", required=True, help="directory the replies go to")
    parser.add_argument(
        "--split", choices=["v6", "all"], default="all", help="the problems of this start"
    )
    parser.add_argument(
        "--rehearsal", action="store_true", help="a few problems and tokens; code check only"
    )
    arguments = parser.parse_args()
    with open(arguments.plan) as handle:
        plan = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session).resolve()
    if not arguments.rehearsal and not (session.parent / "predictions.md").exists():
        raise SystemExit(f"write {session.parent / 'predictions.md'} before the run")
    run(plan, session, arguments.split, arguments.rehearsal)


if __name__ == "__main__":
    main()
