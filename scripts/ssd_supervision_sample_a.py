"""Gate B of the 3B supervision study, step 1: condition A's training replies.

One new reply of the base model for each of A's problems, at the setting of the main study's saved
APPS replies (0.8 / top-p 0.95, up to 2,000 tokens), seed 1. A trains on them unchecked; their
test results are only counted. The replies take the form of gate A's: code alone, comments
removed, within the trainer's length.

    .venv/bin/python scripts/ssd_supervision_sample_a.py --audit <audit> --out <directory>
"""

import argparse
import json
import pathlib
import statistics
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402
import ssd_supervision_common as common  # noqa: E402
from nacre import extract, pilot  # noqa: E402
from nacre.distill import filter as distill_filter  # noqa: E402
from nacre.distill import sample  # noqa: E402

SEED = 1
REHEARSAL_PROBLEMS = 6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, help="gate A's directory")
    parser.add_argument("--out", required=True, help="directory for A's replies and train_A.jsonl")
    parser.add_argument("--rehearsal", action="store_true", help="a few problems; code check")
    arguments = parser.parse_args()
    config = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())
    audit = pathlib.Path(arguments.audit)
    out = pathlib.Path(arguments.out).resolve()
    if (out / "train_A.jsonl").exists():
        raise SystemExit(f"{out} already holds A's replies")
    out.mkdir(parents=True, exist_ok=True)
    lists = json.loads((audit / "problems.json").read_text())
    problems = {problem.problem_id: problem for problem in sample.eligible_problems(config)}
    chosen = [problems[problem_id] for problem_id in lists["A"]]
    if arguments.rehearsal:
        chosen = chosen[:REHEARSAL_PROBLEMS]
    sampling = config["sampling"]["train"]
    plan = {
        "servers": {
            "coder-3b": {
                "repo": config["model"]["repo"],
                "revision": config["model"]["revision"],
            }
        },
        "serving": {
            "port": config["serving"]["port"],
            # The desktop holds about 6 GB of the card now; 0.69 no longer fits beside it.
            "gpu_memory_utilization": 0.55,
            "max_model_len": 6144,
            "max_lora_rank": 16,
        },
        "decodings": {
            "sample": {"temperature": sampling["temperature"], "top_p": sampling["top_p"]}
        },
        "samples": 1,
        "max_tokens": sampling["max_tokens"],
        "seed": SEED,
        "concurrent_sequences": 64,
    }
    cell = {
        "id": "A", "server": "coder-3b", "model": "base", "decoding": "sample", "prompt": "main"
    }
    (out / "env.txt").write_text(pilot.environment({}))
    (out / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    with ssd_eval.server_for("coder-3b", plan, out) as server:
        ssd_eval.sample_cell(server.base_url, cell, plan, chosen, out / "replies")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["repo"], revision=config["model"]["revision"]
    )
    by_id = {problem.problem_id: problem for problem in chosen}
    max_length = config["training"]["max_length"]
    timeout_seconds = config["execution"]["timeout_seconds"]
    rows, outcomes = [], []
    for reply in ssd_eval.read_jsonl(out / "replies" / "responses.jsonl"):
        problem = by_id[reply["problem_id"]]
        one_sample = reply["samples"][0]
        code = extract.extract_code(one_sample["response_text"])
        outcome = {
            "problem_id": problem.problem_id,
            "finish_reason": one_sample["finish_reason"],
            "completion_tokens": one_sample["completion_tokens"],
            "has_code": code is not None,
            "passed": None,
            "stripped": None,
            "fits": None,
        }
        outcomes.append(outcome)
        if code is None:
            continue
        outcome["passed"] = distill_filter.passes(code, list(problem.tests), timeout_seconds)
        reply_text, outcome["stripped"] = common.normalize(code)
        messages = common.training_messages(problem, reply_text)
        outcome["fits"] = common.fits(tokenizer, messages, max_length)
        if outcome["fits"]:
            row = {"problem_id": problem.problem_id, "source": "own unchecked"}
            rows.append({**row, "messages": messages})
    with open(out / "train_A.jsonl", "w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    ssd_eval.write_jsonl(out / "outcomes.jsonl", outcomes)
    tokens = [len(tokenizer(row["messages"][-1]["content"])["input_ids"]) for row in rows]
    with_code = [outcome for outcome in outcomes if outcome["has_code"]]
    record = {
        "problems": len(outcomes),
        "with_code": len(with_code),
        "passing": sum(bool(outcome["passed"]) for outcome in with_code),
        "stripped": sum(bool(outcome["stripped"]) for outcome in with_code),
        "over_length": sum(outcome["fits"] is False for outcome in with_code),
        "cut_off": sum(outcome["finish_reason"] == "length" for outcome in outcomes),
        "training_rows": len(rows),
        "reply_tokens_total": sum(tokens),
        "reply_tokens_mean": round(statistics.mean(tokens), 1) if tokens else None,
    }
    (out / "a.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
