"""Build summary.md for stage 7 of the self-distillation study: the 3B model's replies to earlier
LiveCodeBench problems, reasoning first and plain, kept when they pass every test, the adapters
trained on them and their pass rates on the main study's test split, alone and as best of 8.

    .venv/bin/python scripts/ssd_verified_summary.py --study runs/<date>-<what>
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

DIFFICULTIES = ("easy", "medium", "hard")


def harvest_parts(study: pathlib.Path) -> list[str]:
    rows = []
    for path in sorted(study.glob("train-*/coder-3b/build.json")):
        record = json.loads(path.read_text())
        [source] = record["sources"]
        with open(path.parent / "train.jsonl") as handle:
            replies = [json.loads(line)["messages"][-1]["content"] for line in handle]
        rows.append(
            [
                path.parts[-3],
                source["problems"],
                source["samples"],
                source["samples_passing"],
                source["problems_with_a_pass"],
                " / ".join(
                    f"{source['by_difficulty'][level]['with_a_pass']} of "
                    f"{source['by_difficulty'][level]['problems']}"
                    for level in DIFFICULTIES
                ),
                len(record["statement_overlaps"]),
                record["training_samples"],
                record["training_problems"],
                " / ".join(
                    str(record["training_by_difficulty"].get(level, 0)) for level in DIFFICULTIES
                ),
                ssd_reason_summary.ssd_summary.percent(
                    sum(map(ssd_reason_summary.reasons_first, replies)), len(replies)
                ),
            ]
        )
    if not rows:
        return []
    return [
        "## Harvest and training sets",
        "",
        table(
            [
                "Run", "Problems", "Samples", "Samples passing", "Problems with a pass",
                "With a pass: easy / medium / hard", "Problems overlapping dev or test",
                "Training replies", "Training problems",
                "Training replies: easy / medium / hard", "Training replies that reason first",
            ],
            rows,
        ),
        "A reply passes when its last closed block passes every public and hidden test in the "
        "official evaluator. At most 4 distinct programs a problem; problems whose statement "
        "overlaps a dev or test problem are left out.",
        "",
    ]


def summary(study: pathlib.Path) -> str:
    parts = [
        "# Self-distillation of the 3B model on its passing replies: summary",
        "",
        "Built by `scripts/ssd_verified_summary.py` from the files of this study. Do not edit.",
        "",
        *harvest_parts(study),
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
