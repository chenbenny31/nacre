"""E0: Qwen4 reply lengths at one reasoning effort on the LiveCodeBench dev split, then pass@1.

Generation first, on the placement the profile run chose for a cap; grading after the server
stops, so the sandbox has a quiet CPU. Writes replies.jsonl, results.csv and summary.md.
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import yaml

from nacre import execute, extract, machine, manifest
from nacre.backends import Allowance, Placement, Plan, Workload, llama_cpp
from nacre.data import lcb
from nacre.gen import Sampling
from nacre.prompts import messages as problem_messages
from scripts.qwen4_profiles import REPO_ROOT, shard_paths

GIB = 1 << 30
MAX_TOKENS = 32768
# Room for the prompt beside the longest reply.
CONTEXT_TOKENS = 36864
# Output limits considered for freezing, smallest first.
LIMITS = (8192, 12288, 16384, 24576, 32768)
# The frozen limit is the smallest whose truncation share on dev is at most this.
TRUNCATION_TARGET = 0.05


def workload(effort: str) -> Workload:
    return Workload(CONTEXT_TOKENS, 1, effort,
                    Sampling(samples=1, temperature=1.0, top_p=0.95, max_tokens=MAX_TOKENS),
                    top_k=20)


def chosen_placement(profiles: Path, profile: str) -> tuple[int, Allowance]:
    for row in csv.DictReader(open(profiles / "attempts.csv")):
        if row["profile"] == profile and row["attempt"] == "chosen":
            cap = Allowance(round(float(row["gpu_cap_gib"]) * GIB),
                            round(float(row["host_cap_gib"]) * GIB))
            return int(row["host_layers"]), cap
    raise SystemExit(f"no chosen placement for {profile} in {profiles}")


def generate(backend, problems, replies_path: Path) -> None:
    done = set()
    if replies_path.exists():
        done = {json.loads(line)["problem_id"] for line in replies_path.read_text().splitlines()}
    with open(replies_path, "a") as replies:
        for index, problem in enumerate(problems):
            if problem.problem_id in done:
                continue
            started = time.monotonic_ns()
            reasoning, answer, finish, first_answer = [], [], None, None
            for event in backend.generate(
                    problem_messages(problem.content, problem.starter_code), seed=index):
                if event.kind == "reasoning":
                    reasoning.append(event.text)
                elif event.kind == "answer":
                    first_answer = first_answer or event.received_ns
                    answer.append(event.text)
                else:
                    finish = event
            replies.write(json.dumps({
                "problem_id": problem.problem_id, "difficulty": problem.difficulty,
                "finish_reason": finish.finish_reason,
                "completion_tokens": finish.completion_tokens,
                "seconds": (finish.received_ns - started) / 1e9,
                "first_answer_seconds": (first_answer - started) / 1e9 if first_answer else None,
                "reasoning": "".join(reasoning), "answer": "".join(answer)}) + "\n")
            replies.flush()


def grade(problems, replies_path: Path, results_path: Path, timeout: int, workers: int) -> list:
    replies = {reply["problem_id"]: reply
               for reply in map(json.loads, replies_path.read_text().splitlines())}
    codes = [extract.extract_code(replies[problem.problem_id]["answer"]) for problem in problems]
    jobs = [(code, [*problem.public_tests, *problem.private_tests()])
            for problem, code in zip(problems, codes) if code is not None]
    outcomes = iter(execute.run_tests_many(jobs, timeout, workers))
    rows = []
    for problem, code in zip(problems, codes):
        reply = replies[problem.problem_id]
        results = next(outcomes) if code is not None else []
        rows.append({"problem_id": problem.problem_id, "difficulty": problem.difficulty,
                     "finish_reason": reply["finish_reason"],
                     "completion_tokens": reply["completion_tokens"],
                     "seconds": f"{reply['seconds']:.1f}",
                     "has_code": code is not None,
                     "passed": code is not None and all(result.passed for result in results)})
    with open(results_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows: list, session: Path, placement: str, effort: str) -> None:
    tokens = sorted(int(row["completion_tokens"]) for row in rows)
    total = len(rows)

    def quantile(share):
        return tokens[min(total - 1, int(share * total))]

    lines = [f"# E0: Qwen4 reply lengths at effort {effort}, LiveCodeBench dev "
             f"({session.name})", "",
             "Built by scripts/qwen4_e0.py from replies.jsonl and results.csv. "
             f"Placement: {placement}. One sample per problem; descriptive, no test.", "",
             f"- Problems: {total}. Passed: {sum(row['passed'] for row in rows)} of {total}.",
             f"- Stopped at the {MAX_TOKENS}-token limit: "
             f"{sum(row['finish_reason'] == 'length' for row in rows)} of {total}.",
             f"- Reply tokens: median {statistics.median(tokens):.0f}, 90th percentile "
             f"{quantile(0.9)}, 95th {quantile(0.95)}, largest {tokens[-1]}.",
             f"- Median seconds per reply: "
             f"{statistics.median(float(row['seconds']) for row in rows):.0f}; generation in all: "
             f"{sum(float(row['seconds']) for row in rows) / 3600:.2f} hours.", "",
             "| Output limit | Replies that would be cut | Share "
             "| Passed replies that would be cut |",
             "| --- | --- | --- | --- |"]
    frozen = None
    for limit in LIMITS:
        cut = [row for row in rows if int(row["completion_tokens"]) >= limit
               or row["finish_reason"] == "length"]
        share = len(cut) / total
        if frozen is None and share <= TRUNCATION_TARGET:
            frozen = limit
        lines.append(f"| {limit} | {len(cut)} of {total} | {share:.0%} "
                     f"| {sum(row['passed'] for row in cut)} |")
    lines += ["", f"Rule fixed before the run: freeze the smallest limit whose share is at most "
              f"{TRUNCATION_TARGET:.0%}. Result: "
              + (f"**{frozen} tokens**." if frozen else "no limit up to 32768 meets it."), "",
              "| Difficulty | Problems | Passed | Median tokens |", "| --- | --- | --- | --- |"]
    for difficulty in ("easy", "medium", "hard"):
        group = [row for row in rows if row["difficulty"] == difficulty]
        if group:
            median = statistics.median(int(row["completion_tokens"]) for row in group)
            lines.append(f"| {difficulty} | {len(group)} | {sum(row['passed'] for row in group)} "
                         f"| {median:.0f} |")
    (session / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--profiles", type=Path,
                        default=REPO_ROOT / "runs/2026-12-15-qwen4-profiles")
    parser.add_argument("--profile", default="standard")
    parser.add_argument("--limit", type=int, help="first N problems only, for a rehearsal")
    parser.add_argument("--effort", default="high", choices=("high", "low"))
    arguments = parser.parse_args()
    session = arguments.session
    if not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    frozen = yaml.safe_load((REPO_ROOT / "configs/frozen.yaml").read_text())
    problems = lcb.read_split(REPO_ROOT / "data/splits", REPO_ROOT / "data/raw/lcb",
                              frozen["data"]["lcb"]["files"], "dev")[:arguments.limit]
    pinned = manifest.load(REPO_ROOT / "catalog/qwen4-35b-a3b-q4_k_m.json")
    host_layers, cap = chosen_placement(arguments.profiles, arguments.profile)
    [gpu] = machine.gpus()
    plan = Plan(manifest.digest(pinned), "llama.cpp", pinned.engine.tag, gpu.uuid, cap,
                workload(arguments.effort),
                (Placement("dense", "gpu", "gpu"),
                 Placement("experts", "split", "cpu", host_layers=host_layers),
                 Placement("ngram-embedding", "file", "cpu")), mtp=False)
    placement = f"{arguments.profile} cap, experts of the first {host_layers} layers on the host"
    backend = llama_cpp.LlamaCpp(pinned, shard_paths(pinned), 8210, session / "serve.log")
    backend.start(plan)
    try:
        (session / "settings.json").write_text(json.dumps(
            {"effort": arguments.effort, "plan_host_layers": host_layers,
             "allowance": [cap.gpu_bytes, cap.host_bytes],
             "effective": dict(backend.effective_settings())}, indent=1) + "\n")
        generate(backend, problems, session / "replies.jsonl")
    finally:
        backend.stop()
    reading = backend.meters()
    (session / "meters.json").write_text(json.dumps(reading.__dict__, indent=1) + "\n")
    execution = frozen["execution"]
    rows = grade(problems, session / "replies.jsonl", session / "results.csv",
                 execution["timeout_seconds"], execution["workers"])
    summarize(rows, session, placement, arguments.effort)


if __name__ == "__main__":
    main()
