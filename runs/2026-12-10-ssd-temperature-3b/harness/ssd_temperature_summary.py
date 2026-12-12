"""Build summary.md for stage 6 of the self-distillation study: the 3B model sampled on the main
study's prompt at three temperatures, an adapter trained on each set of replies, and their pass
rates on the main study's test split, alone and as best of 8.

    .venv/bin/python scripts/ssd_temperature_summary.py --study runs/<date>-<what>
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


def sampling_parts(study: pathlib.Path) -> list[str]:
    rows = []
    for path in sorted(study.glob("sample-*/coder-3b/sample.json")):
        record = json.loads(path.read_text())
        with open(path.parent / "train.jsonl") as handle:
            replies = [json.loads(line)["messages"][-1]["content"] for line in handle]
        rows.append(
            [
                path.parts[-3],
                record["generation"]["temperature"],
                record["prompts"],
                record["refused"],
                record["cut_off_at_max_tokens"],
                record["without_code_fence"],
                record["kept"],
                f"{record['completion_tokens'] / max(1, record['prompts']):.0f}",
                f"{record['kept_completion_tokens'] / max(1, record['kept']):.0f}",
                ssd_reason_summary.ssd_summary.percent(
                    sum(map(ssd_reason_summary.reasons_first, replies)), len(replies)
                ),
                f"{record['sample_seconds']:.0f}",
            ]
        )
    if not rows:
        return []
    return [
        "## Sampling",
        "",
        table(
            [
                "Run", "Temperature", "Prompts", "Refused", "Cut off at max_tokens",
                "Without a code fence", "Kept", "Completion tokens, mean",
                "Kept reply tokens, mean", "Kept replies that reason first", "Seconds",
            ],
            rows,
        ),
        "Reasons first: 300 or more characters before the first code fence.",
        "",
    ]


def summary(study: pathlib.Path) -> str:
    parts = [
        "# Self-distillation of the 3B model at three sampling temperatures: summary",
        "",
        "Built by `scripts/ssd_temperature_summary.py` from the files of this study. Do not edit.",
        "",
        *sampling_parts(study),
        *ssd_reason_summary.training_parts(study),
        "",
        *ssd_reason_summary.evaluation_parts(study),
    ]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, help="directory of the study")
    arguments = parser.parse_args()
    study = pathlib.Path(arguments.study).resolve()
    (study / "summary.md").write_text(summary(study))


if __name__ == "__main__":
    main()
