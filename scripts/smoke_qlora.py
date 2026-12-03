"""Run a few QLoRA steps on worst-case batches to see whether training fits on this card."""

import argparse
import pathlib
import time

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MICRO_BATCHES = 8
MEBIBYTE = 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--output", required=True, help="directory for the adapter")
    parser.add_argument("--no-gradient-checkpointing", action="store_true", help="for sizing")
    parser.add_argument("--batch-size", type=int, help="overrides the config, for sizing")
    parser.add_argument("--length", type=int, help="overrides the config, for sizing")
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    training = config["training"]
    quantization = training["quantization"]
    lora = training["lora"]

    torch.manual_seed(training["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["repo"],
        revision=config["model"]["revision"],
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization["quant_type"],
            bnb_4bit_use_double_quant=quantization["double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, quantization["compute_dtype"]),
        ),
        device_map={"": 0},
    )
    loaded_mebibytes = torch.cuda.memory_allocated() / MEBIBYTE
    gradient_checkpointing = (
        training["gradient_checkpointing"] and not arguments.no_gradient_checkpointing
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=gradient_checkpointing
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
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=training["learning_rate"],
    )

    # Every sequence is at the maximum length, which no real batch exceeds.
    batch_shape = (
        arguments.batch_size or training["batch_size"],
        arguments.length or training["max_length"],
    )
    accumulation = training["gradient_accumulation"]
    print(f"gradient checkpointing      {gradient_checkpointing}")
    print(f"batch                       {batch_shape[0]} x {batch_shape[1]} tokens")
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        for micro_batch in range(MICRO_BATCHES):
            token_ids = torch.randint(1000, 150000, batch_shape, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=token_ids, labels=token_ids).loss
            (loss / accumulation).backward()
            if (micro_batch + 1) % accumulation == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
    except torch.OutOfMemoryError as error:
        print(f"OUT OF MEMORY               {str(error).split('. GPU 0')[0]}")
        raise SystemExit(1)
    torch.cuda.synchronize()
    seconds_per_micro_batch = (time.perf_counter() - started) / MICRO_BATCHES

    model.save_pretrained(arguments.output)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(f"trainable parameters        {trainable:,}")
    print(f"4-bit model loaded          {loaded_mebibytes:,.0f} MiB")
    print(f"peak allocated              {torch.cuda.max_memory_allocated() / MEBIBYTE:,.0f} MiB")
    print(f"peak reserved               {torch.cuda.max_memory_reserved() / MEBIBYTE:,.0f} MiB")
    print(f"card total                  {total_bytes / MEBIBYTE:,.0f} MiB")
    print(f"seconds per micro-batch     {seconds_per_micro_batch:.2f}")
    print(f"last loss                   {loss.item():.3f}")
    print(f"adapter saved to            {arguments.output}")


if __name__ == "__main__":
    main()
