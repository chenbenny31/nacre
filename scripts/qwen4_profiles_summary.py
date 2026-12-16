"""Build summary.md for a qwen4_profiles session from attempts.csv and requests.csv."""

import csv
import statistics
import sys
from pathlib import Path


def number(text: str) -> float | None:
    return float(text) if text not in ("", None) else None


def median(values) -> str:
    kept = [value for value in values if value is not None]
    return f"{statistics.median(kept):.2f}" if kept else "–"


def main(session: Path) -> None:
    attempts = list(csv.DictReader(open(session / "attempts.csv")))
    requests = list(csv.DictReader(open(session / "requests.csv")))
    lines = [f"# Qwen4 Q4_K_M on llama.cpp: three caps ({session.name})", "",
             "Built by scripts/qwen4_profiles_summary.py from attempts.csv and requests.csv.",
             "Descriptive only: no comparison between profiles is tested.", "",
             "## Every server start", "",
             "| Profile | Attempt | Start | Host layers | Cap GPU/host GiB | Outcome | Start s "
             "| Cache | GPU peak GiB | Within GPU cap | Host PSS peak | Mapped file peak "
             "| Combined peak | Disk reads GiB | Incomplete samples |",
             "|" + " --- |" * 15]
    for row in attempts:
        lines.append(
            f"| {row['profile']} | {row['attempt']} | {row['start']} | {row['host_layers']} "
            f"| {row['gpu_cap_gib']}/{row['host_cap_gib']} | {row['outcome']} "
            f"| {row['start_seconds'] or '–'} | {row['cache_state']} "
            f"| {row['gpu_peak_gib'] or '–'} "
            f"| {row['within_gpu_cap'] or '–'} | {row['host_peak_gib'] or '–'} "
            f"| {row['mapped_file_peak_gib'] or '–'} | {row['host_combined_peak_gib'] or '–'} "
            f"| {row['device_read_gib'] or '–'} | {row['incomplete_samples']} |")
    lines += ["", "## Requests by profile and start", "",
              "| Profile | Start | Requests | Errors | Median first token s "
              "| Median first answer token s | Median decode tok/s | Finish reasons |",
              "|" + " --- |" * 8]
    groups = {}
    for row in requests:
        groups.setdefault((row["profile"], row["start"]), []).append(row)
    for (profile, start), rows in groups.items():
        reasons = {}
        for row in rows:
            reason = row["finish_reason"] or "none"
            reasons[reason] = reasons.get(reason, 0) + 1
        answered = sum(1 for row in rows if row["first_answer_seconds"])
        lines.append(
            f"| {profile} | {start} | {len(rows)} | {sum(1 for row in rows if row['error'])} "
            f"| {median(number(row['first_token_seconds']) for row in rows)} "
            f"| {median(number(row['first_answer_seconds']) for row in rows)} "
            f"({answered} answered) "
            f"| {median(number(row['decode_tokens_per_second']) for row in rows)} "
            f"| {', '.join(f'{key} {count}' for key, count in sorted(reasons.items()))} |")
    (session / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
