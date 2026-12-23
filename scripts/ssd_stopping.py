"""Where the gain of the paper's distilled 4B model comes from: its weights, the text it reads
back, or not stopping. Works on the saved replies of runs/2026-12-07-ssd-paper-protocol. A study
outside the registered plan.

    .venv/bin/python scripts/ssd_stopping.py {read,swap,bare,grade,summary} --session <dir>
"""

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import random
import re
import statistics
import sys
import urllib.request

import numpy
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402
import ssd_paper_generate  # noqa: E402
import ssd_paper_grade  # noqa: E402

from nacre import execute  # noqa: E402
from nacre.data.splits import table  # noqa: E402

SOURCE = REPO_ROOT / "runs/2026-12-07-ssd-paper-protocol"
PLAN = REPO_ROOT / "configs/ssd_paper_protocol.yaml"
MODELS = {"base": "qwen3-4b", "distilled": "simplesd-4b"}
# The rule of the paper's code (has_code), kept as a pattern to get the blocks' places.
BLOCK = re.compile(r"```(?:[a-zA-Z]*)\n(.*?)```", re.DOTALL)
# Temperature, top-k, top-p: each model's evaluation sampling and the recipe's training sampling.
SAMPLINGS = {"base": (0.7, 20, 0.8), "distilled": (1.1, 20, 0.8), "training": (1.6, 20, 0.8)}
WRITER_SAMPLING = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "n": 4, "seed": 0}
WRITER_TOKENS = 2048
CONTEXT_TOKENS = 15_872
POSITIONS_AT_ONCE = 512
RESAMPLES = 10_000
# How bare-prompt replies of the base model were seen to open.
OPENING = "We are given"
TOKEN_LIMITS = (1024, 2048, 4096, 6144, 8192, 10240, 12288)
REHEARSAL_PROBLEMS = 3


def saved_replies(limit: int | None) -> dict[str, dict[str, str]]:
    replies = {}
    for model in MODELS:
        rows = ssd_eval.read_jsonl(SOURCE / "replies" / model / "responses.jsonl")
        replies[model] = {row["problem_id"]: row["samples"][0]["response_text"] for row in rows}
    kept = sorted(replies["base"])[:limit]
    return {model: {one: texts[one] for one in kept} for model, texts in replies.items()}


def prompts_and_tokenizer(plan: dict, problem_ids: list[str]):
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ssd_paper_grade.paper_code(plan)))
    from evaluation import benchmark, livecodebench_utils

    entry = plan["servers"][MODELS["base"]]
    tokenizer = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
    examples = ssd_paper_generate.read_examples(plan, livecodebench_utils, problem_ids)
    prompts = ssd_paper_generate.paper_prompts(benchmark, examples, tokenizer)
    return dict(zip(problem_ids, prompts)), tokenizer


def end_probabilities(logits, end_ids: list[int]) -> dict[str, list[float]]:
    """Per position: the end tokens' probability at temperature 1 and under each sampling."""
    import torch

    logits = logits.float()
    found = {"raw": torch.softmax(logits, dim=-1)[:, end_ids].sum(dim=-1)}
    top = torch.topk(logits, max(k for _, k, _ in SAMPLINGS.values()), dim=-1)
    is_end = torch.isin(top.indices, torch.tensor(end_ids, device=logits.device))
    for name, (temperature, _, top_p) in SAMPLINGS.items():
        shares = torch.softmax(top.values / temperature, dim=-1)
        # Top-p keeps a token while the mass before it is under the limit.
        kept = shares * (shares.cumsum(dim=-1) - shares < top_p)
        found[name] = (kept * is_end).sum(dim=-1) / kept.sum(dim=-1)
    return {name: values.tolist() for name, values in found.items()}


def read(plan: dict, session: pathlib.Path, limit: int | None) -> None:
    """Both models read both sets of replies; end probabilities after 0, 1, ... reply tokens."""
    import torch
    from transformers import AutoModelForCausalLM

    replies = saved_replies(limit)
    prompts, tokenizer = prompts_and_tokenizer(plan, list(replies["base"]))
    end_ids = ssd_paper_generate.end_token_ids(plan["servers"][MODELS["base"]], tokenizer)
    for reader, server in MODELS.items():
        entry = plan["servers"][server]
        network = AutoModelForCausalLM.from_pretrained(
            entry["repo"], revision=entry["revision"], dtype=torch.bfloat16, device_map={"": 0}
        ).eval()
        columns = {}
        for writer, texts in replies.items():
            for problem_id, text in texts.items():
                prompt_ids = tokenizer(prompts[problem_id], add_special_tokens=False)["input_ids"]
                reply_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                with torch.no_grad():
                    # The full table of logits does not fit the card for a long reply.
                    hidden = network.model(
                        input_ids=torch.tensor([prompt_ids + reply_ids], device="cuda"),
                        use_cache=False,
                    ).last_hidden_state[0, len(prompt_ids) - 1 :]
                    pieces = [
                        end_probabilities(network.lm_head(piece), end_ids)
                        for piece in hidden.split(POSITIONS_AT_ONCE)
                    ]
                for name in pieces[0]:
                    columns[f"{writer}|{problem_id}|{name}"] = numpy.array(
                        [value for piece in pieces for value in piece[name]], dtype=numpy.float32
                    )
            print(f"{reader} has read the replies of {writer}", flush=True)
        numpy.savez_compressed(session / f"end-{reader}.npz", **columns)
        del network
        torch.cuda.empty_cache()


def swap(plan: dict, session: pathlib.Path, limit: int | None) -> None:
    """Each model writes the first code block after its own reasoning and after the other's."""
    replies = saved_replies(limit)
    prompts, _ = prompts_and_tokenizer(plan, list(replies["base"]))
    requests = []
    for reasoner, texts in replies.items():
        for problem_id, text in texts.items():
            block = BLOCK.search(text)
            if block and all(BLOCK.search(replies[model][problem_id]) for model in MODELS):
                prefix = prompts[problem_id] + text[: block.start(1)]
                requests.append((reasoner, problem_id, prefix))

    for writer, server_name in MODELS.items():
        serving = {**plan["serving"], "max_model_len": CONTEXT_TOKENS}
        server = ssd_eval.server_for(server_name, {**plan, "serving": serving}, session)
        server.command += ["--max-num-seqs", "16"]

        def one(request: tuple[str, str, str]) -> dict:
            reasoner, problem_id, prompt = request
            body = {"model": "base", "prompt": prompt, "max_tokens": WRITER_TOKENS,
                    "stop": ["```"], **WRITER_SAMPLING}  # fmt: skip
            http_request = urllib.request.Request(
                f"{server.base_url}/v1/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(http_request, timeout=1800) as response:
                choices = json.loads(response.read())["choices"]
            return {
                "writer": writer, "reasoner": reasoner, "problem_id": problem_id,
                "codes": [choice["text"] for choice in choices],
                "finish_reasons": [choice["finish_reason"] for choice in choices],
            }  # fmt: skip

        with server, concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(one, requests))
        ssd_eval.write_jsonl(session / f"swap-{writer}.jsonl", rows)
        print(f"{writer} has written {len(rows)} x {WRITER_SAMPLING['n']} blocks", flush=True)


def without_closing_fence(prompt: str, text: str) -> str:
    """The reply without the fence that closes a code block its prompt left open."""
    stripped = text.lstrip()
    if prompt.count("```") % 2 == 1 and stripped.startswith("```\n"):
        return stripped[len("```\n") :]
    return text


def close_at_second_block(base_url: str, prompt: str, stop_token_ids: list[int]) -> dict:
    """One streamed reply, closed once it holds two closed code blocks."""
    body = {"model": "base", "prompt": prompt, "max_tokens": 12_288, "seed": 0, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "stop_token_ids": stop_token_ids, "temperature": 0.7, "top_k": 20,
            "top_p": 0.8}  # fmt: skip
    http_request = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    text, finish_reason, tokens = "", None, 0
    with urllib.request.urlopen(http_request, timeout=7200) as response:
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[len("data: ") :])
            tokens = (event.get("usage") or {}).get("completion_tokens", tokens)
            for choice in event.get("choices", []):
                text += choice.get("text") or ""
                finish_reason = choice.get("finish_reason") or finish_reason
            own = without_closing_fence(prompt, text)
            if "```" in text[-8:] and len(BLOCK.findall(own)) >= 2:
                finish_reason = "two_blocks"
                break
    return {
        "response_text": without_closing_fence(prompt, text),
        "closed_prompt_fence": without_closing_fence(prompt, text) != text,
        "finish_reason": finish_reason,
        "tokens": tokens,
    }


def bare(plan: dict, session: pathlib.Path, limit: int | None) -> None:
    """The untrained base model on the evaluation prompt without the chat format."""
    problem_ids = list(saved_replies(limit)["base"])
    prompts, tokenizer = prompts_and_tokenizer(plan, problem_ids)
    opening, closing = tokenizer.apply_chat_template(
        [{"role": "user", "content": "PROMPT"}], tokenize=False, add_generation_prompt=True
    ).split("PROMPT")
    end_ids = ssd_paper_generate.end_token_ids(plan["servers"][MODELS["base"]], tokenizer)
    path = session / "bare.log.jsonl"
    done = {row["problem_id"] for row in ssd_eval.read_jsonl(path)} if path.exists() else set()
    serving = {**plan["serving"], "max_model_len": CONTEXT_TOKENS}
    server = ssd_eval.server_for(MODELS["base"], {**plan, "serving": serving}, session)
    server.log_path = session / "serve-bare.log"
    server.command += ["--max-num-seqs", "4"]

    def one(problem_id: str) -> dict:
        prompt = prompts[problem_id]
        assert prompt.startswith(opening) and prompt.endswith(closing)
        prompt = prompt[len(opening) : len(prompt) - len(closing)]
        reply = close_at_second_block(server.base_url, prompt, end_ids)
        return {"problem_id": problem_id, **reply}

    with server, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        waiting = [pool.submit(one, key) for key in problem_ids if key not in done]
        with open(path, "a") as log_file:
            for future in concurrent.futures.as_completed(waiting):
                log_file.write(json.dumps(future.result()) + "\n")
                log_file.flush()


def digest(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()[:16]


def grade(plan: dict, session: pathlib.Path, limit: int | None, part: str) -> None:
    """Every distinct block once, with the paper's grader: the saved replies' or the swap's."""
    codes = {}
    if part == "saved":
        for texts in saved_replies(limit).values():
            for problem_id, text in texts.items():
                for block in BLOCK.finditer(text):
                    codes[f"{problem_id}#{digest(block.group(1))}"] = block.group(1)
    elif part == "bare":
        for row in ssd_eval.read_jsonl(session / "bare.log.jsonl"):
            for block in BLOCK.finditer(row["response_text"]):
                codes[f"{row['problem_id']}#{digest(block.group(1))}"] = block.group(1)
    else:
        for writer in MODELS:
            for row in ssd_eval.read_jsonl(session / f"swap-{writer}.jsonl"):
                for code in row["codes"]:
                    codes[f"{row['problem_id']}#{digest(code)}"] = code
    places = ssd_paper_grade.row_places(plan["problems"], {key.split("#")[0] for key in codes})
    # Each block stands as a problem of its own: one that times out holds a worker for minutes,
    # and the workers share out problems.
    job = {
        "cells": {"blocks": {key: [f"```python\n{code}\n```"] for key, code in codes.items()}},
        "rows": {key: places[key.split("#")[0]] for key in codes},
        "workers": plan["execution"]["workers"],
        "memory_bytes": execute.MEMORY_BYTES,
    }
    print(len(codes), "blocks to grade", flush=True)
    graded = ssd_paper_grade.grade(
        job, session / f"work-{part}", ssd_paper_grade.paper_code(plan),
        session / f"grade-{part}.log",
    )  # fmt: skip
    results = {key: graded[key]["cells"]["blocks"][0]["last"] for key in codes}
    (session / f"passed-{part}.json").write_text(json.dumps(results, indent=0) + "\n")


def stopped_by(hazard: numpy.ndarray, block_ends: list[int], block_passed: list[bool]):
    """Expected pass rate and tokens of a text that stops after t tokens with chance hazard[t].

    What is left at the end of the text stops there."""
    survival = numpy.concatenate([[1.0], numpy.cumprod(1 - hazard[:-1])])
    stop = survival * hazard
    stop[-1] = survival[-1]
    graded = numpy.zeros(len(hazard))
    for end, passed in zip(block_ends, block_passed):
        graded[end:] = passed
    return float((stop * graded).sum()), float((stop * numpy.arange(len(hazard))).sum())


def interval(values: list[float]) -> str:
    rng = random.Random(0)
    means = sorted(
        statistics.fmean(rng.choices(values, k=len(values))) for _ in range(RESAMPLES)
    )
    low, high = means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]
    return f"{100 * statistics.fmean(values):+.1f} | {100 * low:+.1f} to {100 * high:+.1f}"


def passed_within(row: dict, column: str, limit: int) -> int:
    """Whether a reply cut at `limit` tokens passes, closed at its second code block."""
    first = row[f"{column}_first_block_tokens"]
    if first == "" or first > limit:
        return 0
    second_fits = row[f"{column}_two_blocks_tokens"] <= limit
    return row[f"{column}_{'two_blocks' if second_fits else 'first_block'}_passed"]


def bare_summary(session: pathlib.Path, rows: list[dict], tokenizer) -> list[str]:
    """The untrained base model without the chat format, beside both models' saved replies."""
    graded = json.loads((session / "passed-bare.json").read_text())
    replies = {row["problem_id"]: row for row in ssd_eval.read_jsonl(session / "bare.log.jsonl")}
    for row in rows:
        reply = replies[row["problem_id"]]
        text = reply["response_text"]
        blocks = list(BLOCK.finditer(text))[:2]
        codes = [block.group(1) for block in blocks]
        results = [graded[f"{row['problem_id']}#{digest(code)}"]["passed"] for code in codes]
        row["bare_two_blocks_passed"] = int(bool(results) and results[-1])
        row["bare_first_block_passed"] = int(bool(results) and results[0])
        row["bare_two_blocks_tokens"] = reply["tokens"]
        until = text[: blocks[0].end()] if blocks else ""
        length = len(tokenizer(until, add_special_tokens=False)["input_ids"])
        row["bare_first_block_tokens"] = length if blocks else ""
        row["bare_opens_given"] = int(OPENING in text[:300])

    def line(name: str, column: str) -> list[str]:
        def share(what: str) -> str:
            return f"{100 * statistics.fmean(row[f'{column}_{what}'] for row in rows):.1f}"

        lengths = [row[f"{column}_two_blocks_tokens"] for row in rows]
        without = sum(row[f"{column}_first_block_tokens"] == "" for row in rows)
        return [name, share("two_blocks_passed"), share("first_block_passed"),
                f"{statistics.fmean(lengths):,.0f}", str(without),
                share("opens_given")]  # fmt: skip

    def within(column: str, limit: int) -> str:
        return f"{100 * statistics.fmean(passed_within(row, column, limit) for row in rows):.1f}"

    def against(other: str) -> list[int]:
        return [row["bare_two_blocks_passed"] - row[f"{other}_two_blocks_passed"] for row in rows]

    return [
        "## The untrained base model without the chat format\n",
        table(
            ["Cell", "Pass rate, %", "First block, %", "Tokens, mean", "No closed block",
             f'Opens with "{OPENING}", %'],
            [line("base, chat format", "base"), line("base, bare prompt", "bare"),
             line("distilled, chat format", "distilled")],
        ),
        table(
            ["Comparison, points", "Estimate", "95% interval"],
            [["base: bare minus chat", *interval(against("base")).split(" | ")],
             ["bare base minus distilled", *interval(against("distilled")).split(" | ")]],
        ),
        "Every reply counts as closed at its second closed code block. 2 more intervals.\n",
        "## Pass rate by token limit, %\n",
        "Computed after the run, from the same replies cut at each limit. Not tested.\n",
        table(
            ["Cell", *[f"{limit:,}" for limit in TOKEN_LIMITS]],
            [
                [name, *[within(column, limit) for limit in TOKEN_LIMITS]]
                for name, column in [("base, chat format", "base"), ("base, bare prompt", "bare"),
                                     ("distilled, chat format", "distilled")]
            ],
        ),
    ]  # fmt: skip


def summary(plan: dict, session: pathlib.Path, limit: int | None) -> str:
    replies = saved_replies(limit)
    problem_ids = list(replies["base"])
    _, tokenizer = prompts_and_tokenizer(plan, problem_ids)
    results = {}
    for part in ("saved", "swap"):
        results.update(json.loads((session / f"passed-{part}.json").read_text()))
    passed = {key: result["passed"] for key, result in results.items()}
    ends = {reader: numpy.load(session / f"end-{reader}.npz") for reader in MODELS}

    def median_end(reader: str, column: str) -> str:
        # The last position of a base reply is where the base model ended it.
        values = [ends[reader][f"base|{one}|{column}"][-1] for one in problem_ids]
        low = sum(value < 0.1 for value in values)
        return f"{statistics.median(values):.3g} | {statistics.fmean(values):.3f} | {low}"

    rows = []
    for problem_id in problem_ids:
        row = {"problem_id": problem_id}
        for writer in MODELS:
            text = replies[writer][problem_id]
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            char_ends = [end for _, end in offsets["offset_mapping"]]
            blocks = list(BLOCK.finditer(text))
            # A block counts once the token that closes it is written.
            block_ends = [
                next(i for i, end in enumerate(char_ends) if end >= block.end()) + 1
                for block in blocks
            ]
            block_passed = [passed[f"{problem_id}#{digest(block.group(1))}"] for block in blocks]
            row[f"{writer}_passed"] = int(bool(block_passed) and block_passed[-1])
            row[f"{writer}_tokens"] = len(char_ends)
            row[f"{writer}_first_block_tokens"] = block_ends[0] if block_ends else ""
            row[f"{writer}_first_block_passed"] = int(bool(block_passed) and block_passed[0])
            row[f"{writer}_two_blocks_passed"] = int(bool(block_passed) and block_passed[:2][-1])
            closed = len(blocks) > 1
            row[f"{writer}_two_blocks_tokens"] = block_ends[1] if closed else len(char_ends)
            row[f"{writer}_opens_given"] = int(OPENING in text[:300])
            hazard = ends["base"][f"{writer}|{problem_id}|base"].astype(float)
            share, tokens = stopped_by(hazard, block_ends, block_passed)
            row[f"{writer}_base_stop_passed"] = round(share, 4)
            row[f"{writer}_base_stop_tokens"] = round(tokens, 1)
        rows.append(row)
    for writer in MODELS:
        for swapped in ssd_eval.read_jsonl(session / f"swap-{writer}.jsonl"):
            keys = [f"{swapped['problem_id']}#{digest(code)}" for code in swapped["codes"]]
            row = next(one for one in rows if one["problem_id"] == swapped["problem_id"])
            row[f"swap_{swapped['reasoner']}_reasoning_{writer}_writes"] = statistics.fmean(
                passed[key] for key in keys
            )
    bare_part = []
    if (session / "passed-bare.json").exists():
        bare_part = bare_summary(session, rows, tokenizer)
    ssd_paper_grade.write_csv(session / "problems.csv", rows)

    def mean(column: str) -> str:
        return f"{100 * statistics.fmean(row[column] for row in rows):.1f}"

    def tokens(column: str) -> str:
        return f"{statistics.fmean(row[column] for row in rows):,.0f}"

    swapped = [row for row in rows if "swap_base_reasoning_base_writes" in row]

    def cell(reasoner: str, writer: str) -> str:
        column = f"swap_{reasoner}_reasoning_{writer}_writes"
        return f"{100 * statistics.fmean(row[column] for row in swapped):.1f}"

    def swap_effect(first: tuple[str, str], second: tuple[str, str]) -> list[float]:
        names = [f"swap_{one}_reasoning_{writer}_writes" for one, writer in (first, second)]
        return [row[names[0]] - row[names[1]] for row in swapped]

    reasoning = [
        (one + other) / 2
        for one, other in zip(
            swap_effect(("distilled", "base"), ("base", "base")),
            swap_effect(("distilled", "distilled"), ("base", "distilled")),
        )
    ]
    writing = [
        (one + other) / 2
        for one, other in zip(
            swap_effect(("base", "distilled"), ("base", "base")),
            swap_effect(("distilled", "distilled"), ("distilled", "base")),
        )
    ]
    return "\n".join(
        [
            "# Where the 4B self-distillation gain comes from\n",
            "Built by `scripts/ssd_stopping.py summary` from the files of this session. Do not "
            f"edit. {len(rows)} problems, one saved reply a model.\n",
            "## End-token probability where the base model's replies ended\n",
            table(
                ["Model", "Sampling", "Median", "Mean", f"Under 0.1, of {len(rows)}"],
                [
                    ["base", "temperature 1", *median_end("base", "raw").split(" | ")],
                    ["base", "recipe's training", *median_end("base", "training").split(" | ")],
                    ["distilled", "temperature 1", *median_end("distilled", "raw").split(" | ")],
                    ["distilled", "its evaluation",
                     *median_end("distilled", "distilled").split(" | ")],
                ],
            ),  # fmt: skip
            "## Stopping\n",
            table(
                ["Text", "Stopping", "Pass rate, %", "Tokens, mean"],
                [
                    ["base", "own", mean("base_passed"), tokens("base_tokens")],
                    ["base", "base model's, computed", mean("base_base_stop_passed"),
                     tokens("base_base_stop_tokens")],
                    ["distilled", "own", mean("distilled_passed"), tokens("distilled_tokens")],
                    ["distilled", "base model's, computed", mean("distilled_base_stop_passed"),
                     tokens("distilled_base_stop_tokens")],
                    ["base", "after the first block", mean("base_first_block_passed"), ""],
                    ["distilled", "after the first block",
                     mean("distilled_first_block_passed"), ""],
                ],
            ),  # fmt: skip
            f"## Swap, first code block, {len(swapped)} problems, "
            f"{WRITER_SAMPLING['n']} samples, pass rate %\n",
            table(
                ["Reasoning by", "Code by base", "Code by distilled"],
                [[one, cell(one, "base"), cell(one, "distilled")] for one in MODELS],
            ),
            "## Differences, points\n",
            table(
                ["Comparison", "Estimate", "95% interval"],
                [
                    [name, *interval(values).split(" | ")]
                    for name, values in [
                        ("total gain: distilled minus base",
                         [row["distilled_passed"] - row["base_passed"] for row in rows]),
                        ("gain left with the base model's stopping",
                         [row["distilled_base_stop_passed"] - row["base_passed"] for row in rows]),
                        ("gain lost with the base model's stopping",
                         [row["distilled_passed"] - row["distilled_base_stop_passed"]
                          for row in rows]),
                        ("distilled model's reasoning, writers averaged", reasoning),
                        ("distilled model writes, reasonings averaged", writing),
                    ]
                ],
            ),  # fmt: skip
            f"Problems are resampled {RESAMPLES:,} times. 5 intervals are looked at here.\n",
            *bare_part,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["read", "swap", "bare", "grade", "summary"])
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument("--part", choices=["saved", "swap", "bare"], help="which blocks to grade")
    parser.add_argument("--rehearsal", action="store_true", help="three problems; code check only")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session).resolve()
    if not arguments.rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    session.mkdir(parents=True, exist_ok=True)
    plan = yaml.safe_load(PLAN.read_text())
    limit = REHEARSAL_PROBLEMS if arguments.rehearsal else None
    if arguments.step == "summary":
        text = summary(plan, session, limit)
        (session / "summary.md").write_text(text)
        print(text)
    elif arguments.step == "grade":
        grade(plan, session, limit, arguments.part)
    else:
        {"read": read, "swap": swap, "bare": bare}[arguments.step](plan, session, limit)


if __name__ == "__main__":
    main()
