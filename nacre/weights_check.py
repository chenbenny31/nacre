"""The adapter on 4-bit base weights, as it was trained, against bf16 ones, as it is served
(design §7.5)."""

import argparse
import dataclasses
import datetime
import importlib.metadata
import json
import pathlib
import random
import time

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from nacre import eval_test, freeze, gen, job, pilot, prompts
from nacre.data import lcb
from nacre.eval_dev import DISTILLED
from nacre.execute import REPO_ROOT
from nacre.pilot_summary import read_jsonl

# Design §7.5: this many dev problems.
PROBLEMS = 30
SUBSET_SEED = 0
ENGINE = "transformers"
# The base weights of each arm: 4-bit as in training, bf16 as nacre/serve.py loads them.
ARMS = ("4bit", "bf16")
SERVED_DTYPE = torch.bfloat16


def subset(
    problems: list[lcb.LcbProblem], size: int, seed: int
) -> list[tuple[int, lcb.LcbProblem]]:
    """A fixed random part of the list; each problem keeps its index in the whole list."""
    names = sorted(problem.problem_id for problem in problems)
    chosen = set(random.Random(seed).sample(names, min(size, len(names))))
    return [
        (index, problem) for index, problem in enumerate(problems) if problem.problem_id in chosen
    ]


def run_id(arm: str, seed: int) -> str:
    return f"{ENGINE}-{arm}-s{seed}"


def served_selections(
    reference: pathlib.Path, seed: int, problem_ids: list[str]
) -> list[dict]:
    """What the served adapter delivered for these problems in a session that ran before."""
    path = reference / f"{DISTILLED}-single-s{seed}" / "selections.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing; the served replies are compared with these")
    by_id = {selection["problem_id"]: selection for selection in read_jsonl(path)}
    missing = [problem_id for problem_id in problem_ids if problem_id not in by_id]
    if missing:
        raise SystemExit(f"{path} does not hold {len(missing)} of the problems")
    return [by_id[problem_id] for problem_id in problem_ids]


def load(config: dict, adapter: pathlib.Path, arm: str):
    """The base model with the arm's weights and the adapter on top."""
    if arm == "4bit":
        quantization = config["training"]["quantization"]
        weights = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=quantization["quant_type"],
                bnb_4bit_use_double_quant=quantization["double_quant"],
                bnb_4bit_compute_dtype=getattr(torch, quantization["compute_dtype"]),
            )
        }
    else:
        weights = {"dtype": SERVED_DTYPE}
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["repo"],
        revision=config["model"]["revision"],
        device_map={"": 0},
        **weights,
    )
    return PeftModel.from_pretrained(model, adapter).eval()


def generate(
    model, tokenizer, messages: list[dict], seed: int, sampling: gen.Sampling
) -> gen.Reply:
    """One sampled reply, in the form the server's client returns it."""
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").to("cuda")
    prompt_tokens = inputs["input_ids"].shape[1]
    torch.manual_seed(seed)
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=SERVED_DTYPE):
        output = model.generate(
            **inputs,
            do_sample=True,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            # The server runs on vLLM's defaults, not the model's: no top-k, no repetition penalty.
            top_k=0,
            repetition_penalty=1.0,
            max_new_tokens=sampling.max_tokens,
        )
    seconds = time.perf_counter() - started
    reply_ids = output[0, prompt_tokens:].tolist()
    end_ids = model.generation_config.eos_token_id
    end_ids = end_ids if isinstance(end_ids, list) else [end_ids]
    ended = bool(reply_ids) and reply_ids[-1] in end_ids
    one_sample = gen.Sample(
        response_text=tokenizer.decode(reply_ids, skip_special_tokens=True),
        finish_reason="stop" if ended else "length",
        completion_tokens=len(reply_ids),
    )
    return gen.Reply(
        prompt_text=prompt_text, prompt_tokens=prompt_tokens, seconds=seconds, samples=(one_sample,)
    )


def sample(
    run_directory: pathlib.Path,
    spec: job.JobSpec,
    numbered: list[tuple[int, lcb.LcbProblem]],
    model,
    tokenizer,
    settings: dict,
) -> None:
    """One reply per problem, in the files a served job leaves, so job.evaluate scores them."""
    run_directory.mkdir(parents=True)
    job_settings = {"job": dataclasses.asdict(spec), **settings}
    (run_directory / "config.json").write_text(json.dumps(job_settings, indent=1) + "\n")
    rows = []
    for index, problem in numbered:
        seed = gen.request_seed(spec.seed, index)
        messages = prompts.messages(problem.content, problem.starter_code)
        reply = generate(model, tokenizer, messages, seed, spec.sampling)
        rows.append(
            {
                "problem_id": problem.problem_id,
                "problem_index": index,
                "request_seed": seed,
                "request_seconds": round(reply.seconds, 3),
                "prompt_tokens": reply.prompt_tokens,
                "prompt_text": reply.prompt_text,
                "samples": [dataclasses.asdict(one_sample) for one_sample in reply.samples],
            }
        )
    (run_directory / "responses.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    print(f"{spec.run_id}: {sum(row['request_seconds'] for row in rows):.0f} s", flush=True)


def environment(adapter: pathlib.Path) -> str:
    lines = [
        f"{package}: {importlib.metadata.version(package)}"
        for package in ("peft", "bitsandbytes")
    ]
    return pilot.environment({DISTILLED: adapter}) + "\n".join(lines) + "\n"


def run(
    config: dict,
    session: pathlib.Path,
    numbered: list[tuple[int, lcb.LcbProblem]],
    adapter: pathlib.Path,
    split: str,
) -> None:
    """Both arms answer every problem once per seed; then both evaluators score the replies."""
    session.mkdir(parents=True, exist_ok=True)
    (session / "env.txt").write_text(environment(adapter))
    shape = config["sampling"]["single"]
    sampling = gen.Sampling(
        samples=shape["n"],
        temperature=shape["temperature"],
        top_p=shape["top_p"],
        max_tokens=shape["max_tokens"],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["repo"], revision=config["model"]["revision"]
    )
    specs = []
    for arm in ARMS:
        model = load(config, adapter, arm)
        for seed in config["sampling"]["seeds"]:
            spec = job.JobSpec(
                run_id=run_id(arm, seed),
                split=split,
                model=DISTILLED,
                group="single",
                seed=seed,
                sampling=sampling,
                concurrent_sequences=1,
                mode=ENGINE,
            )
            settings = {"base_weights": arm, "subset_seed": SUBSET_SEED, "config": config}
            sample(session / spec.run_id, spec, numbered, model, tokenizer, settings)
            specs.append(spec)
        # The next arm needs the card's memory.
        del model
        torch.cuda.empty_cache()
    problems = [problem for _, problem in numbered]
    execution = config["execution"]
    for spec in specs:
        job.evaluate(
            session / spec.run_id, problems, execution["timeout_seconds"], execution["workers"]
        )
    pilot.check_agreement(session, [spec.run_id for spec in specs], problems, execution)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument(
        "--reference-session",
        required=True,
        help="the session whose served single-sample jobs of the adapter are compared",
    )
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="problems from before the cut-off date and the rehearsal adapter; code check only",
    )
    arguments = parser.parse_args()
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    session = pathlib.Path(arguments.session)
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    source = frozen["data"]["lcb"]
    raw_directory = REPO_ROOT / "data" / "raw" / "lcb"
    adapters_directory = REPO_ROOT / "adapters"
    splits_directory = REPO_ROOT / "data" / "splits"
    if arguments.rehearsal:
        problems = lcb.latest_before(
            lcb.read_problems(raw_directory, source["files"]),
            datetime.datetime.fromisoformat(source["min_contest_date"]),
            pilot.REHEARSAL_PROBLEMS_PER_STYLE,
        )
        adapter = adapters_directory / "rehearsal"
        split = "rehearsal"
    else:
        if not (session / "predictions.md").exists():
            raise SystemExit(f"write {session / 'predictions.md'} before the run")
        changed = eval_test.changed_since_freeze(REPO_ROOT)
        if changed:
            raise SystemExit("changed since the freeze: " + ", ".join(changed))
        eval_test.check_inputs(frozen, adapters_directory, splits_directory)
        listed = frozen["pinned"]["splits"]["lcb_dev.json"]
        if freeze.sha256(splits_directory / "lcb_dev.json") != listed:
            raise SystemExit("data/splits/lcb_dev.json is not the list that was frozen")
        problems = lcb.read_split(splits_directory, raw_directory, source["files"], "dev")
        adapter = adapters_directory / DISTILLED
        split = "dev"
    numbered = subset(problems, PROBLEMS, SUBSET_SEED)
    # Asked for now, so a missing reference stops the session before the GPU work.
    for seed in frozen["sampling"]["seeds"]:
        served_selections(
            pathlib.Path(arguments.reference_session),
            seed,
            [problem.problem_id for _, problem in numbered],
        )
    run(frozen, session, numbered, adapter, split)


if __name__ == "__main__":
    main()
