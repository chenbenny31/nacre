"""Does the constrained 8/16 GiB placement hold the full frozen workload?

Phase 1 measured it with replies of at most 2,048 tokens. This run sends the pilot's requests that
hit the 32,768-token limit, in order and with their seeds, to one server, and records memory, disk
reads and speed after each. Development tasks only; nothing is graded. Writes requests.csv,
settings.json, meters.json and summary.md.
"""

import argparse
import csv
import json
import time
from pathlib import Path

from nacre.backends import Workload
from nacre.gen import Sampling
from scripts.qwen4_profiles import REPO_ROOT
from scripts.repo_audit import load_repos
from scripts.repo_pilot import CONTEXT_TOKENS, WORKLOAD, pick, prompts, start_backend

GIB = 2**30


def long_requests(pilot: Path, audit: Path) -> list[dict]:
    """The pilot's requests whose replies were cut, each with the seed it had there."""
    tasks = pick([json.loads(line) for line in (audit / "tasks.jsonl").read_text().splitlines()],
                 seed=0)
    repos = {repo.name: repo for repo in load_repos(sorted({task["repo"] for task in tasks}))}
    cut = {(row["task"], row["arm"]) for row in csv.DictReader(open(pilot / "results.csv"))
           if row["finish_reason"] == "length"}
    return [{**request, "seed": seed} for seed, request in enumerate(prompts(repos, tasks))
            if (request["task"], request["arm"]) in cut]


def measure(backend, request: dict, deadline: float) -> dict:
    """One request; a reply still running at the deadline is closed and recorded as such."""
    before = backend.meters().device_read_bytes
    started = time.monotonic_ns()
    first, tokens, outcome, chunks, last = None, None, "deadline", 0, started
    for event in backend.generate(request["messages"], seed=request["seed"]):
        last = event.received_ns
        if event.kind == "finish":
            outcome, tokens = event.finish_reason, event.completion_tokens
            break
        first = first or event.received_ns
        chunks += 1
        if time.monotonic() > deadline:
            break
    reading = backend.meters()
    # Streamed chunks stand in for tokens when the reply never finished.
    tokens = tokens or chunks
    return {"task": request["task"], "arm": request["arm"], "outcome": outcome, "tokens": tokens,
            "seconds": round((last - started) / 1e9, 1),
            "first_token_seconds": round((first - started) / 1e9, 2),
            "decode_tokens_per_second": round(tokens / ((last - first) / 1e9), 1),
            "disk_read_gib": round((reading.device_read_bytes - before) / GIB, 2),
            "gpu_peak_gib": round(reading.gpu_sampled_peak_bytes / GIB, 2),
            "host_peak_gib": round(reading.host_peak_bytes / GIB, 2),
            "host_combined_peak_gib": round(reading.host_combined_peak_bytes / GIB, 2)}


def summarize(rows: list[dict], planned: int, error: str | None, cap, session: Path) -> None:
    lines = [f"# Constrained placement at the full workload ({session.name})", "",
             "Built by scripts/qwen4_constrained_check.py from requests.csv. The pilot's requests "
             "that hit the output limit, sent in order to one server. Memory is the peak so far, "
             "so it only grows. Descriptive; no test.", "",
             f"Cap: GPU {cap.gpu_bytes / GIB:.0f} GiB, host {cap.host_bytes / GIB:.0f} GiB. "
             f"Requests finished: {sum(row['outcome'] != 'deadline' for row in rows)} of "
             f"{planned}. Server error: {error or 'none'}.", "",
             "| # | Request | Ended | Tokens | Minutes | First token s | Decode tok/s "
             "| Disk read GiB | GPU peak GiB | Host peak GiB | Host peak with mapped files GiB |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for number, row in enumerate(rows, 1):
        lines.append(f"| {number} | {row['task']} {row['arm']} | {row['outcome']} "
                     f"| {row['tokens']} | {row['seconds'] / 60:.1f} "
                     f"| {row['first_token_seconds']} | {row['decode_tokens_per_second']} "
                     f"| {row['disk_read_gib']} | {row['gpu_peak_gib']} | {row['host_peak_gib']} "
                     f"| {row['host_combined_peak_gib']} |")
    (session / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--pilot", type=Path, default=REPO_ROOT / "runs/2026-12-16-repo-pilot")
    parser.add_argument("--audit", type=Path, default=REPO_ROOT / "runs/2026-12-16-repo-audit")
    parser.add_argument("--hours", type=float, default=3.0, help="stop after this long")
    parser.add_argument("--limit", type=int, help="first N requests only, for a rehearsal")
    parser.add_argument("--max-tokens", type=int, help="a smaller output limit, for a rehearsal")
    arguments = parser.parse_args()
    session = arguments.session
    if not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    requests = long_requests(arguments.pilot, arguments.audit)[:arguments.limit]
    workload = WORKLOAD
    if arguments.max_tokens:
        workload = Workload(CONTEXT_TOKENS, 1, "low", Sampling(1, 1.0, 0.95, arguments.max_tokens),
                            top_k=20)
    deadline = time.monotonic() + arguments.hours * 3600
    # Page cache left by an earlier server is not charged to this one's cap, so start cold.
    backend, host_layers, cap = start_backend(session, "constrained", workload, evict=True)
    rows, error = [], None
    try:
        (session / "settings.json").write_text(json.dumps(
            {"plan_host_layers": host_layers, "allowance": [cap.gpu_bytes, cap.host_bytes],
             "context_tokens": CONTEXT_TOKENS, "max_tokens": workload.sampling.max_tokens,
             "hours": arguments.hours,
             "requests": [[request["task"], request["arm"], request["seed"]]
                          for request in requests],
             "effective": dict(backend.effective_settings())}, indent=1) + "\n")
        with open(session / "requests.csv", "w", newline="") as handle:
            for request in requests:
                if time.monotonic() > deadline:
                    break
                try:
                    row = measure(backend, request, deadline)
                except (OSError, RuntimeError) as failure:
                    # An out-of-memory kill ends the stream; the run stops there and says so.
                    error = f"{type(failure).__name__} on request {len(rows) + 1}"
                    break
                if not rows:
                    writer = csv.DictWriter(handle, list(row))
                    writer.writeheader()
                rows.append(row)
                writer.writerow(row)
                handle.flush()
    finally:
        backend.stop()
    (session / "meters.json").write_text(json.dumps(backend.meters().__dict__, indent=1) + "\n")
    summarize(rows, len(requests), error, cap, session)


if __name__ == "__main__":
    main()
