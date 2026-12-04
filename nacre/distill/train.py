"""QLoRA on the model's own replies, with the loss on the reply only (design §7.3)."""

import argparse
import hashlib
import json
import math
import pathlib
import time

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from nacre.execute import REPO_ROOT

END_OF_TURN = "<|im_end|>"
# The label value that the loss leaves out.
IGNORED = -100
MEBIBYTE = 2**20


def encode(tokenizer, messages: list[dict], max_length: int) -> tuple[list[int], list[int]] | None:
    """Token ids of one exchange and its labels: the reply and its end mark, nothing before.

    The prompt and the reply are tokenized apart, as they are when the model generates.
    None when the exchange is longer than max_length.
    """
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    reply = messages[-1]["content"] + END_OF_TURN
    reply_ids = tokenizer(reply, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(reply_ids) > max_length:
        return None
    return prompt_ids + reply_ids, [IGNORED] * len(prompt_ids) + reply_ids


def learning_rate(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    """Linear warm-up to the peak, then a cosine down to zero."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def visiting_order(examples: int, epochs: int, seed: int) -> list[int]:
    """Every example once per epoch, in a new random order each epoch."""
    generator = torch.Generator().manual_seed(seed)
    order = []
    for _ in range(epochs):
        order += torch.randperm(examples, generator=generator).tolist()
    return order


def train(config: dict, examples: list, output: pathlib.Path, log_path: pathlib.Path) -> dict:
    """One training run; returns what the cost and freeze records need."""
    training = config["training"]
    quantization, lora = training["quantization"], training["lora"]
    if training["batch_size"] != 1:
        raise ValueError("this loop feeds one sequence at a time; see configs/pilot.yaml")
    compute_dtype = getattr(torch, quantization["compute_dtype"])
    torch.manual_seed(training["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["repo"],
        revision=config["model"]["revision"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization["quant_type"],
            bnb_4bit_use_double_quant=quantization["double_quant"],
            bnb_4bit_compute_dtype=compute_dtype,
        ),
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=training["gradient_checkpointing"]
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=lora["rank"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
        ),
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    accumulation = training["gradient_accumulation"]
    order = visiting_order(len(examples), training["epochs"], training["seed"])
    total_steps = math.ceil(len(order) / accumulation)
    warmup_steps = max(1, round(total_steps * training["warmup_ratio"]))

    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    started = time.perf_counter()
    with open(log_path, "w") as log_file:
        for step in range(total_steps):
            rate = learning_rate(step, total_steps, warmup_steps, training["learning_rate"])
            for group in optimizer.param_groups:
                group["lr"] = rate
            sequences = order[step * accumulation : (step + 1) * accumulation]
            step_loss = 0.0
            for index in sequences:
                token_ids, labels = examples[index]
                with torch.autocast("cuda", dtype=compute_dtype):
                    loss = model(
                        input_ids=torch.tensor([token_ids], device="cuda"),
                        labels=torch.tensor([labels], device="cuda"),
                    ).loss
                # Every sequence weighs the same in a step, whatever its reply's length.
                (loss / len(sequences)).backward()
                step_loss += loss.item() / len(sequences)
            torch.nn.utils.clip_grad_norm_(parameters, training["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(step_loss)
            row = {
                "step": step,
                "loss": round(step_loss, 4),
                "learning_rate": rate,
                "seconds": round(time.perf_counter() - started, 1),
            }
            log_file.write(json.dumps(row) + "\n")
            log_file.flush()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    model.save_pretrained(output)
    weights = (output / "adapter_model.safetensors").read_bytes()
    edge = max(1, len(losses) // 10)
    return {
        "train_seconds": round(seconds, 1),
        "examples": len(examples),
        "epochs": training["epochs"],
        "optimizer_steps": total_steps,
        "tokens": sum(len(token_ids) for token_ids, _ in examples),
        "reply_tokens": sum(sum(label != IGNORED for label in labels) for _, labels in examples),
        "learning_rate": training["learning_rate"],
        "loss_first_tenth": sum(losses[:edge]) / edge,
        "loss_last_tenth": sum(losses[-edge:]) / edge,
        "peak_memory_mebibytes": round(torch.cuda.max_memory_allocated() / MEBIBYTE),
        "adapter_sha256": hashlib.sha256(weights).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--session", required=True, help="directory of the distillation session")
    parser.add_argument("--data", required=True, help="train.jsonl or train_ctrl.jsonl there")
    parser.add_argument("--name", required=True, help="adapter name, a directory under adapters/")
    parser.add_argument(
        "--half-learning-rate",
        action="store_true",
        help="design §7.4's single retry after a failed dev check",
    )
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    if arguments.half_learning_rate:
        config["training"]["learning_rate"] /= 2
    session = pathlib.Path(arguments.session)
    output = REPO_ROOT / "adapters" / arguments.name
    if output.exists():
        raise SystemExit(f"{output} exists; an adapter is trained once under its name")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["repo"], revision=config["model"]["revision"]
    )
    with open(session / arguments.data) as handle:
        rows = [json.loads(line) for line in handle]
    encoded = [
        encode(tokenizer, row["messages"], config["training"]["max_length"]) for row in rows
    ]
    examples = [example for example in encoded if example is not None]
    record_directory = session / f"train-{arguments.name}"
    record_directory.mkdir(parents=True, exist_ok=True)
    record = train(config, examples, output, record_directory / "log.jsonl")
    record.update(
        name=arguments.name,
        data=arguments.data,
        examples_over_max_length=len(encoded) - len(examples),
        training=config["training"],
    )
    (record_directory / "train.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: value for key, value in record.items() if key != "training"}, indent=1))


if __name__ == "__main__":
    main()
