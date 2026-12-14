"""Build summary.md for stage 8 of the self-distillation study: Qwen3-1.7B thinking against
answering directly (the gate), then sampled on the paper's prompts with thinking on, an adapter
trained on those replies, and its pass rates on the main study's test split, alone and as best of
8.

    .venv/bin/python scripts/ssd_think_summary.py --study runs/<date>-<what>
"""

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ssd_reason_summary  # noqa: E402

from nacre.data.splits import table  # noqa: E402

MODEL = "qwen3-1.7b"
THINKING_END = "</think>"


def percent(count: int, total: int) -> str:
    return ssd_reason_summary.ssd_summary.percent(count, total)


def sampling_parts(study: pathlib.Path) -> list[str]:
    path = study / "sample" / MODEL / "sample.json"
    if not path.exists():
        return []
    record = json.loads(path.read_text())
    with open(path.parent / "train.jsonl") as handle:
        replies = [json.loads(line)["messages"][-1]["content"] for line in handle]
    return [
        "## Sampling",
        "",
        table(
            [
                "Prompts", "Refused", "Cut off at max_tokens", "Without a code fence", "Kept",
                "Completion tokens, mean", "Kept reply tokens, mean",
                "Kept replies that close their thinking", "Seconds",
            ],
            [
                [
                    record["prompts"],
                    record["refused"],
                    record["cut_off_at_max_tokens"],
                    record["without_code_fence"],
                    record["kept"],
                    f"{record['completion_tokens'] / max(1, record['prompts']):.0f}",
                    f"{record['kept_completion_tokens'] / max(1, record['kept']):.0f}",
                    percent(sum(THINKING_END in reply for reply in replies), len(replies)),
                    f"{record['sample_seconds']:.0f}",
                ]
            ],
        ),
        "",
    ]


def thinking_parts(study: pathlib.Path, session_name: str) -> list[str]:
    rows = []
    for path in sorted((study / session_name).glob("*/responses.jsonl")):
        texts = [
            sample["response_text"]
            for reply in ssd_reason_summary.ssd_summary_replies(path.parent)
            for sample in reply["samples"]
        ]
        record = json.loads((path.parent / "cell.json").read_text())
        rows.append(
            [
                path.parent.name,
                record["max_tokens"],
                len(texts),
                percent(sum(THINKING_END in text for text in texts), len(texts)),
                f"{record['completion_tokens'] / max(1, len(texts)):.0f}",
                f"{record['generation_seconds']:.0f}",
                f"{record['completion_tokens'] / max(1, record['generation_seconds']):.0f}",
            ]
        )
    if not rows:
        return []
    return [
        "Thinking and speed:",
        "",
        table(
            [
                "Cell", "max_tokens", "Replies", "Close their thinking",
                "Completion tokens, mean", "Generation, s", "Tokens per second",
            ],
            rows,
        ),
        "",
    ]


def summary(study: pathlib.Path) -> str:
    gate = ssd_reason_summary.evaluation_parts(study, "gate")
    evaluation = ssd_reason_summary.evaluation_parts(study, "eval")
    parts = [
        "# Self-distillation of Qwen3-1.7B, thinking: summary",
        "",
        "Built by `scripts/ssd_think_summary.py` from the files of this study. Do not edit.",
        "",
    ]
    if gate:
        parts += ["# Gate", "", *gate, *thinking_parts(study, "gate")]
    parts += [*sampling_parts(study), *ssd_reason_summary.training_parts(study), ""]
    if evaluation:
        parts += ["# Evaluation", "", *evaluation, *thinking_parts(study, "eval")]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, help="directory of the study")
    arguments = parser.parse_args()
    study = pathlib.Path(arguments.study).resolve()
    (study / "summary.md").write_text(summary(study))


if __name__ == "__main__":
    main()
