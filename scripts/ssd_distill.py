"""The simple self-distillation recipe (arXiv 2604.01193) at local scale: one unverified reply
per prompt, sampled hot with truncation, then QLoRA on those replies with checkpoints on the way.
A study outside the registered plan.

    .venv/bin/python scripts/ssd_distill.py sample --plan configs/ssd_recipe.yaml \
        --session runs/<date>-<what> --model coder-3b
    .venv/bin/python scripts/ssd_distill.py train --plan configs/ssd_recipe.yaml \
        --session runs/<date>-<what> --model coder-3b
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import pathlib
import random
import sys
import time

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402
import ssd_paper_generate  # noqa: E402

from nacre import gen, prompts  # noqa: E402

REHEARSAL_PROMPTS = 48
# The vocabulary logits of a long sequence do not fit the card, so the loss takes them in pieces.
POSITIONS_AT_ONCE = 256
# The server counts a prompt's tokens itself; a few may come on top of the tokenizer's count.
CONTEXT_MARGIN_TOKENS = 16
# The paper's two training prompts (apple/ml-ssd, data_generation/templates), one user message.
STDIN_FORMAT = (
    prompts.WITHOUT_STARTER_CODE
    + "\n\nThe final solution should be formatted as:\n```python\n# YOUR CODE HERE\n```"
)
FUNCTION_FORMAT = prompts.WITH_STARTER_CODE + "\n```python\n{starter_code}\n```"


def training_prompt(question: str, starter_code: str) -> str:
    if starter_code.strip():
        answer_format = FUNCTION_FORMAT.format(starter_code=starter_code)
    else:
        answer_format = STDIN_FORMAT
    return f"{prompts.INSTRUCTION}\n\nQuestion: {question}\n\n{answer_format}"


def bare_prompt(prompt: str) -> str:
    """The text the paper's generate.py gives the engine: its template, with no chat template.

    Its template for stdin problems ends with a newline, which the user message of a training
    row does not have.
    """
    return prompt + "\n" if prompt.endswith(STDIN_FORMAT) else prompt


def read_prompts(source: dict) -> list[dict]:
    """The unique problems of the prompt pool, by the statement with its whitespace normalized.

    Only problems with a solution marked as passed are kept: that gives 10,167, one fewer than
    the paper's count; all problems of the seed set would be 37,848.
    """
    import huggingface_hub
    import pyarrow.parquet

    root = pathlib.Path(
        huggingface_hub.snapshot_download(
            source["dataset"],
            repo_type="dataset",
            revision=source["revision"],
            allow_patterns=[f"{source['directory']}/*"],
            local_files_only=True,
        )
    )
    seen, unique = set(), []
    for path in sorted((root / source["directory"]).glob("*.parquet")):
        columns = ["question", "starter_code", "is_passed"]
        for row in pyarrow.parquet.read_table(path, columns=columns).to_pylist():
            question = row["question"] or ""
            key = " ".join(question.split())
            if not row["is_passed"] or not key or key in seen:
                continue
            seen.add(key)
            unique.append(
                {
                    "prompt_id": hashlib.sha256(key.encode()).hexdigest()[:16],
                    "prompt": training_prompt(question, row["starter_code"] or ""),
                    "question": question,
                    "starter_code": row["starter_code"] or "",
                }
            )
    if "count" in source:
        # A random share of the pool, the same one for the same seed.
        unique = random.Random(source["seed"]).sample(unique, source["count"])
    return unique


def sample(plan: dict, session: pathlib.Path, model: str, rehearsal: bool) -> None:
    directory = session / model
    if (directory / "responses.jsonl").exists():
        raise SystemExit(f"{directory} has been sampled; the saved replies are the record")
    directory.mkdir(parents=True, exist_ok=True)
    generation = plan["generation"]
    pool = read_prompts(plan["prompts"])
    if rehearsal:
        pool = pool[:REHEARSAL_PROMPTS]
    decoding = {
        key: generation[key]
        for key in ("temperature", "top_k", "top_p", "repetition_penalty")
        if key in generation
    }
    request = {"samples": 1, "max_tokens": generation["max_tokens"]}
    # The paper's released code samples from the template's text alone; stage 3 sent it as a chat.
    bare = generation.get("prompt_format") == "bare"
    reasoned = generation.get("prompt_format") == "reason"
    # The main study's own chat prompt, the one its test cells are asked with.
    plain = generation.get("prompt_format") == "plain"
    serving = plan["serving"]
    if bare:
        from transformers import AutoTokenizer

        entry_of_model = plan["servers"][model]
        tokenizer = AutoTokenizer.from_pretrained(
            entry_of_model["repo"], revision=entry_of_model["revision"]
        )
        end_token_ids = ssd_paper_generate.end_token_ids(entry_of_model, tokenizer)
        longest_prompt = max(
            len(tokenizer(bare_prompt(entry["prompt"]))["input_ids"]) for entry in pool
        )
        context = longest_prompt + generation["max_tokens"] + CONTEXT_MARGIN_TOKENS
        serving = {**serving, "max_model_len": context}

    def one(index: int, entry: dict) -> dict:
        messages = [{"role": "user", "content": entry["prompt"]}]
        if reasoned:
            # Sampled with the request to reason; trained below on the plain prompt.
            messages = [
                {"role": "system", "content": prompts.SYSTEM},
                {"role": "user", "content": ssd_eval.with_reasoning(entry["prompt"])},
            ]
        if plain:
            messages = prompts.messages(entry["question"], entry["starter_code"])
        seed = gen.request_seed(generation["seed"], index)
        try:
            if bare:
                bare_request = {
                    "max_tokens": generation["max_tokens"],
                    "seed": seed,
                    "stop_token_ids": end_token_ids,
                    **decoding,
                }
                return {
                    **entry,
                    **ssd_paper_generate.complete_streamed(
                        server.base_url, bare_prompt(entry["prompt"]), bare_request
                    ),
                }
            reply = ssd_eval.complete(server.base_url, "base", messages, seed, decoding, request)
        except RuntimeError as error:
            # A prompt longer than the server's context is refused; it is counted, not retried.
            return {**entry, "refused": str(error)[:200]}
        [only] = reply.samples
        return {
            **entry,
            "response_text": only.response_text,
            "finish_reason": only.finish_reason,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": only.completion_tokens,
        }

    started = time.perf_counter()
    server = ssd_eval.server_for(model, {**plan, "serving": serving}, session)
    # A model with a larger cache for a token holds fewer replies at once, so it may name its own.
    workers = plan["servers"][model].get(
        "concurrent_sequences", generation["concurrent_sequences"]
    )
    # Fewer sequences at once leave more of the card to the cache.
    server.command += ["--max-num-seqs", str(workers)]
    with server:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as threads:
            with open(directory / "replies.log.jsonl", "w") as log_file:
                # A reply goes to the log as it ends: a stopped run of many hours leaves a record.
                def logged(index: int, entry: dict) -> dict:
                    row = one(index, entry)
                    log_file.write(json.dumps(row) + "\n")
                    log_file.flush()
                    return row

                rows = list(threads.map(logged, range(len(pool)), pool))
        seconds = time.perf_counter() - started
    ssd_eval.write_jsonl(directory / "responses.jsonl", rows)
    (directory / "replies.log.jsonl").unlink()

    # The paper's post-processing: empty replies go, then the shortest tenth of the rest.
    answered = [row for row in rows if row.get("response_text", "").strip()]
    whole = answered
    if generation.get("drop_cut_off"):
        # A reply cut off at the limit stops inside its reasoning; it would teach that stop.
        whole = [row for row in answered if row["finish_reason"] != "length"]
    lengths = sorted(len(row["response_text"].strip()) for row in whole)
    cut = min(int(len(lengths) * generation["drop_shortest_percent"] / 100), len(lengths) - 1)
    shortest_kept = lengths[cut] if lengths else 0
    kept = [row for row in whole if len(row["response_text"].strip()) >= shortest_kept]

    def prompt_messages(row: dict) -> list[dict]:
        if plain:
            return prompts.messages(row["question"], row["starter_code"])
        system = [{"role": "system", "content": prompts.SYSTEM}] if reasoned else []
        return [*system, {"role": "user", "content": row["prompt"]}]

    ssd_eval.write_jsonl(
        directory / "train.jsonl",
        [
            {
                "prompt_id": row["prompt_id"],
                "messages": [
                    *prompt_messages(row),
                    {"role": "assistant", "content": row["response_text"].strip()},
                ],
                "cut_off": row["finish_reason"] == "length",
            }
            for row in kept
        ],
    )
    record = {
        "model": model,
        "prompts": len(pool),
        "refused": sum("refused" in row for row in rows),
        "empty": len(rows) - sum("refused" in row for row in rows) - len(answered),
        "cut_off_at_max_tokens": sum(row.get("finish_reason") == "length" for row in rows),
        "without_code_fence": sum("```" not in row["response_text"] for row in answered),
        "dropped_as_cut_off": len(answered) - len(whole),
        "dropped_as_shortest": len(whole) - len(kept),
        "shortest_kept_characters": shortest_kept,
        "kept": len(kept),
        "kept_cut_off": sum(row["finish_reason"] == "length" for row in kept),
        "max_model_len": serving["max_model_len"],
        "completion_tokens": sum(row.get("completion_tokens", 0) for row in rows),
        "kept_completion_tokens": sum(row["completion_tokens"] for row in kept),
        "sample_seconds": round(seconds, 1),
        "concurrent_sequences": workers,
        "generation": generation,
    }
    (directory / "sample.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key != "generation"}))


def encode_prefix(
    tokenizer, row: dict, max_length: int, reply_max_tokens: int | None = None
) -> tuple[list[int], list[int]] | None:
    """The main study's encode for replies that are cut off or longer than the card can train on.

    A reply cut off at the sampling limit gets no end mark, and a sequence over max_length keeps
    its first tokens: the loss is then the paper's, on the positions that are kept.
    """
    from nacre.distill import train as main_train

    prompt = tokenizer.apply_chat_template(
        row["messages"][:-1], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    end_mark = "" if row.get("cut_off") else main_train.END_OF_TURN
    reply_ids = tokenizer(row["messages"][-1]["content"] + end_mark, add_special_tokens=False)[
        "input_ids"
    ]
    if reply_max_tokens is not None and len(reply_ids) > reply_max_tokens:
        # A shorter training context: the reply's first tokens, and no end mark after them.
        reply_ids = reply_ids[:reply_max_tokens]
    if len(prompt_ids) >= max_length:
        return None
    token_ids = (prompt_ids + reply_ids)[:max_length]
    labels = ([main_train.IGNORED] * len(prompt_ids) + reply_ids)[:max_length]
    return token_ids, labels


def add_gradient(network, token_ids: list[int], labels: list[int], weight: float, dtype) -> float:
    """Add the gradient of `weight` times the loss of one sequence; returns the loss.

    The loss is the model's own, the mean over the reply tokens. The last hidden states are cut
    from the graph, the head reads a piece of positions at a time, and the gradient gathered at
    the hidden states then goes back through the layers once.
    """
    import torch

    from nacre.distill.train import IGNORED

    causal = network.get_base_model()
    with torch.autocast("cuda", dtype=dtype):
        body_output = causal.model(input_ids=torch.tensor([token_ids], device="cuda"))
    # The state at position i predicts token i + 1.
    states = body_output.last_hidden_state[0, :-1]
    targets = torch.tensor(labels[1:], device="cuda")
    counted = int((targets != IGNORED).sum())
    leaf = states.detach().requires_grad_(True)
    loss = 0.0
    for start in range(0, len(leaf), POSITIONS_AT_ONCE):
        piece = slice(start, start + POSITIONS_AT_ONCE)
        if not (targets[piece] != IGNORED).any():
            continue
        with torch.autocast("cuda", dtype=dtype):
            logits = causal.lm_head(leaf[piece])
        piece_loss = torch.nn.functional.cross_entropy(
            logits.float(), targets[piece], ignore_index=IGNORED, reduction="sum"
        )
        (weight * piece_loss / counted).backward()
        loss += piece_loss.item() / counted
    states.backward(leaf.grad)
    return loss


def train(plan: dict, session: pathlib.Path, model: str, rehearsal: bool) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from nacre.distill import train as main_train

    training, entry = plan["training"], plan["servers"][model]
    quantization, lora = training["quantization"], training["lora"]
    # A session names its adapters apart from those of an earlier one on the same model.
    prefix = training.get("adapter_prefix", "ssd")
    if rehearsal:
        prefix = f"rehearsal-{prefix}"
    directory = session / model
    record_directory = session / f"train-{model}"
    if (record_directory / "train.json").exists():
        raise SystemExit(f"{record_directory} holds a finished training run")
    record_directory.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(entry["repo"], revision=entry["revision"])
    rows = ssd_eval.read_jsonl(directory / "train.jsonl")
    if training.get("over_max_length") == "prefix":
        encoded = [
            encode_prefix(
                tokenizer, row, training["max_length"], training.get("reply_max_tokens")
            )
            for row in rows
        ]
    else:
        encoded = [
            main_train.encode(tokenizer, row["messages"], training["max_length"]) for row in rows
        ]
    examples = [example for example in encoded if example is not None]
    over_max_length = len(encoded) - len(examples)
    if rehearsal:
        # The longest sequences first: a rehearsal also shows whether training fits the card.
        examples = sorted(examples, key=lambda example: -len(example[0]))[:32]

    compute_dtype = getattr(torch, quantization["compute_dtype"])
    torch.manual_seed(training["seed"])
    network = AutoModelForCausalLM.from_pretrained(
        entry["repo"],
        revision=entry["revision"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization["quant_type"],
            bnb_4bit_use_double_quant=quantization["double_quant"],
            bnb_4bit_compute_dtype=compute_dtype,
        ),
        device_map={"": 0},
    )
    network = prepare_model_for_kbit_training(
        network, use_gradient_checkpointing=training["gradient_checkpointing"]
    )
    network = get_peft_model(
        network,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=lora["rank"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
        ),
    )
    parameters = [parameter for parameter in network.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    accumulation = training["gradient_accumulation"]
    order = main_train.visiting_order(len(examples), training["epochs"], training["seed"])
    total_steps = math.ceil(len(order) / accumulation)
    warmup_steps = max(1, round(total_steps * training["warmup_ratio"]))
    # A checkpoint after each listed number of sequences and at the end of every epoch.
    wanted = {*training["checkpoint_sequences"]}
    wanted |= {len(examples) * (epoch + 1) for epoch in range(training["epochs"])}
    checkpoint_steps = {
        min(total_steps, math.ceil(sequences / accumulation)): sequences
        for sequences in sorted(wanted)
        if sequences <= len(order)
    }

    network.train()
    torch.cuda.reset_peak_memory_stats()
    checkpoints, losses = [], []
    started = time.perf_counter()
    with open(record_directory / "log.jsonl", "w") as log_file:
        for step in range(total_steps):
            rate = main_train.learning_rate(
                step, total_steps, warmup_steps, training["learning_rate"]
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            sequences = order[step * accumulation : (step + 1) * accumulation]
            step_loss = 0.0
            for index in sequences:
                token_ids, labels = examples[index]
                loss = add_gradient(network, token_ids, labels, 1 / len(sequences), compute_dtype)
                step_loss += loss / len(sequences)
            torch.nn.utils.clip_grad_norm_(parameters, training["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(step_loss)
            seconds = round(time.perf_counter() - started, 1)
            log_file.write(
                json.dumps(
                    {"step": step, "loss": round(step_loss, 4), "learning_rate": rate,
                     "seconds": seconds}
                )
                + "\n"
            )
            log_file.flush()
            if step + 1 in checkpoint_steps:
                name = f"{prefix}-{model}-{checkpoint_steps[step + 1]}"
                network.save_pretrained(REPO_ROOT / "adapters" / name)
                checkpoints.append(
                    {
                        "adapter": name,
                        "sequences": min((step + 1) * accumulation, len(order)),
                        "optimizer_steps": step + 1,
                        "train_seconds": seconds,
                    }
                )
    edge = max(1, len(losses) // 10)
    record = {
        "model": model,
        "examples": len(examples),
        "examples_over_max_length": over_max_length,
        "epochs": training["epochs"],
        "optimizer_steps": total_steps,
        "tokens": sum(len(token_ids) for token_ids, _ in examples),
        "reply_tokens": sum(
            sum(label != main_train.IGNORED for label in labels) for _, labels in examples
        ),
        "loss_first_tenth": sum(losses[:edge]) / edge,
        "loss_last_tenth": sum(losses[-edge:]) / edge,
        "train_seconds": round(time.perf_counter() - started, 1),
        "peak_memory_mebibytes": round(torch.cuda.max_memory_allocated() / main_train.MEBIBYTE),
        "checkpoints": checkpoints,
        "training": training,
    }
    (record_directory / "train.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key != "training"}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["sample", "train"])
    parser.add_argument("--plan", required=True)
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument("--model", required=True, help="a name under `servers` in the plan")
    parser.add_argument(
        "--rehearsal", action="store_true", help="a few prompts and steps; code check only"
    )
    arguments = parser.parse_args()
    with open(arguments.plan) as handle:
        plan = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session).resolve()
    if not arguments.rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    session.mkdir(parents=True, exist_ok=True)
    if arguments.step == "sample":
        sample(plan, session, arguments.model, arguments.rehearsal)
    else:
        train(plan, session, arguments.model, arguments.rehearsal)


if __name__ == "__main__":
    main()
