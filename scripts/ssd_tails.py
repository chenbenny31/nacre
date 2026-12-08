"""Compare the next-token distributions of a base model and a distilled one on the same text:
the mass outside the 20 likeliest tokens and the entropy, where the base model is sure of the
next token and where it is not. The self-distillation paper (arXiv 2604.01193) names this as
its mechanism. A study outside the registered plan.

    .venv/bin/python scripts/ssd_tails.py measure --plan configs/ssd_tails.yaml --session <dir>
    .venv/bin/python scripts/ssd_tails.py summary --session <dir>
"""

import argparse
import csv
import pathlib
import sys

import numpy
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_eval  # noqa: E402

from nacre import pilot  # noqa: E402
from nacre.data.splits import table  # noqa: E402

HEAD_TOKENS = 20
NUCLEUS = 0.8
METRICS = ("top1", "entropy", "tail_mass", "head_entropy", "nucleus_tokens")
# Positions are grouped by how likely the base model holds its first choice.
SURE, OPEN = 0.9, 0.5
GROUPS = {
    f"sure, base top-1 at least {SURE}": lambda top1: top1 >= SURE,
    "between": lambda top1: (top1 >= OPEN) & (top1 < SURE),
    f"open, base top-1 under {OPEN}": lambda top1: top1 < OPEN,
    "all positions": lambda top1: top1 >= 0,
}
RESAMPLES = 10_000
REHEARSAL_PROBLEMS = 4
# The full vocabulary is sorted at every position, so positions go through in pieces.
POSITIONS_AT_ONCE = 256


def measures(logits) -> dict[str, list[float]]:
    """Per position, from the logits of one sequence at temperature 1."""
    import torch

    probabilities = torch.softmax(logits.float(), dim=-1)
    ordered = torch.sort(probabilities, dim=-1, descending=True).values
    head = ordered[:, :HEAD_TOKENS]
    head_share = head / head.sum(dim=-1, keepdim=True)
    values = {
        "top1": ordered[:, 0],
        "entropy": -(probabilities * torch.log(probabilities.clamp_min(1e-30))).sum(dim=-1),
        "tail_mass": 1 - head.sum(dim=-1),
        "head_entropy": -(head_share * torch.log(head_share.clamp_min(1e-30))).sum(dim=-1),
        # How many tokens nucleus sampling at 0.8 would keep.
        "nucleus_tokens": (ordered.cumsum(dim=-1) < NUCLEUS).sum(dim=-1) + 1,
    }
    return {name: column.tolist() for name, column in values.items()}


def run_model(network, sequences: list[tuple[list[int], int]]) -> list[dict[str, numpy.ndarray]]:
    """The measures at every reply position of every sequence, the model reading the text."""
    import torch

    results = []
    for token_ids, prompt_length in sequences:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = network(input_ids=torch.tensor([token_ids], device="cuda")).logits[0]
        # The logits at position i are the distribution of token i + 1.
        pieces = [
            measures(piece) for piece in logits[prompt_length - 1 : -1].split(POSITIONS_AT_ONCE)
        ]
        results.append(
            {
                name: numpy.array([value for piece in pieces for value in piece[name]])
                for name in METRICS
            }
        )
    return results


def measure_pair(name: str, pair: dict, plan: dict, session: pathlib.Path, limit: int) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = pair["base"]
    tokenizer = AutoTokenizer.from_pretrained(base["repo"], revision=base["revision"])
    problems = {problem.problem_id: problem for problem in ssd_eval.read_problems(plan, False)}
    sequences, problem_ids = [], []
    for reply in ssd_eval.read_jsonl(REPO_ROOT / pair["text"] / "responses.jsonl"):
        text = reply["samples"][0]["response_text"]
        if "```" not in text or len(sequences) == limit:
            continue
        prompt = tokenizer.apply_chat_template(
            ssd_eval.messages(problems[reply["problem_id"]], "paper"),
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        reply_ids = tokenizer(text, add_special_tokens=False)["input_ids"][: plan["reply_tokens"]]
        sequences.append((prompt_ids + reply_ids, len(prompt_ids)))
        problem_ids.append(reply["problem_id"])

    def load(entry: dict):
        return AutoModelForCausalLM.from_pretrained(
            entry["repo"], revision=entry["revision"], dtype=torch.bfloat16, device_map={"": 0}
        ).eval()

    network = load(base)
    of_base = run_model(network, sequences)
    if "adapter" in pair:
        network = PeftModel.from_pretrained(network, REPO_ROOT / "adapters" / pair["adapter"])
    else:
        del network
        torch.cuda.empty_cache()
        network = load(pair["distilled"])
    of_distilled = run_model(network.eval(), sequences)
    del network
    torch.cuda.empty_cache()

    # One row for every problem and group: the means over the group's positions in that reply.
    with open(session / f"groups-{name}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["pair", "problem_id", "group", "positions"]
            + [f"base_{metric}" for metric in METRICS]
            + [f"distilled_{metric}" for metric in METRICS]
        )
        for problem_id, base_row, distilled_row in zip(problem_ids, of_base, of_distilled):
            for group, chosen in GROUPS.items():
                mask = chosen(base_row["top1"])
                if not mask.any():
                    continue
                writer.writerow(
                    [name, problem_id, group, int(mask.sum())]
                    + [f"{base_row[metric][mask].mean():.6g}" for metric in METRICS]
                    + [f"{distilled_row[metric][mask].mean():.6g}" for metric in METRICS]
                )


def measure(plan: dict, session: pathlib.Path, rehearsal: bool) -> None:
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    if not rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    session.mkdir(parents=True, exist_ok=True)
    (session / "env.txt").write_text(pilot.environment({}))
    (session / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    limit = REHEARSAL_PROBLEMS if rehearsal else plan["problems_per_pair"]
    for name, pair in plan["pairs"].items():
        measure_pair(name, pair, plan, session, limit)


def interval(per_problem: numpy.ndarray) -> tuple[float, float]:
    generator = numpy.random.default_rng(0)
    drawn = generator.integers(0, len(per_problem), size=(RESAMPLES, len(per_problem)))
    low, high = numpy.percentile(per_problem[drawn].mean(axis=1), [2.5, 97.5])
    return low, high


def summary(session: pathlib.Path) -> str:
    plan = yaml.safe_load((session / "plan.yaml").read_text())
    rows = []
    for name in plan["pairs"]:
        with open(session / f"groups-{name}.csv", newline="") as handle:
            records = list(csv.DictReader(handle))
        all_positions = sum(
            int(record["positions"]) for record in records if record["group"] == "all positions"
        )
        for group in GROUPS:
            of_group = [record for record in records if record["group"] == group]
            positions = numpy.array([int(record["positions"]) for record in of_group])
            for metric in ("tail_mass", "entropy", "head_entropy", "nucleus_tokens"):
                base = numpy.array([float(record[f"base_{metric}"]) for record in of_group])
                distilled = numpy.array(
                    [float(record[f"distilled_{metric}"]) for record in of_group]
                )
                # A problem's value is the mean over its positions in the group.
                per_problem = distilled - base
                low, high = interval(per_problem)
                rows.append(
                    [
                        name,
                        group,
                        len(of_group),
                        f"{100 * positions.sum() / all_positions:.1f}%",
                        metric,
                        f"{(base * positions).sum() / positions.sum():.4g}",
                        f"{(distilled * positions).sum() / positions.sum():.4g}",
                        f"{per_problem.mean():+.4g}",
                        f"{low:+.4g} to {high:+.4g}",
                    ]
                )
    headers = [
        "Pair", "Positions", "Problems", "Share of positions", "Measure", "Base", "Distilled",
        "Distilled minus base, mean over problems", "95% interval",
    ]  # fmt: skip
    return "\n".join(
        [
            "# Next-token distributions summary\n\n"
            "Built by `scripts/ssd_tails.py summary` from the CSV files of this session. "
            "Do not edit.\n",
            "## Conditions\n\n```text\n" + (session / "env.txt").read_text() + "```\n",
            "## Base against distilled, on the base model's own replies\n\n"
            + table(headers, rows)
            + f"\nBoth models read the same text, a reply of the base model, at temperature 1. "
            f"Tail mass is the probability outside the {HEAD_TOKENS} likeliest tokens. Head "
            f"entropy is the entropy, in nats, among those {HEAD_TOKENS}. Nucleus tokens is how "
            f"many tokens sampling with top-p {NUCLEUS} would keep. The Base and Distilled "
            f"columns are means over positions; the difference is the mean over problems of a "
            f"problem's own mean, and problems are resampled {RESAMPLES:,} times.\n",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["measure", "summary"])
    parser.add_argument("--plan")
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument("--rehearsal", action="store_true", help="four problems; code check only")
    arguments = parser.parse_args()
    session = pathlib.Path(arguments.session).resolve()
    if arguments.step == "measure":
        with open(arguments.plan) as handle:
            plan = yaml.safe_load(handle)
        measure(plan, session, arguments.rehearsal)
    else:
        text = summary(session)
        (session / "summary.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
