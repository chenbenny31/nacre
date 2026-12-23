"""Phase 2 pilot: a direct answer against an answer plus retrieval, on development tasks only.

Qwen4 on the standard placement, at the frozen effort and output limit, one sample per task and
arm. Grading runs after the server stops. Writes replies.jsonl, results.csv and summary.md.
"""

import argparse
import collections
import concurrent.futures
import csv
import json
import math
import random
import shutil
import statistics
import time
from pathlib import Path

from nacre import machine, manifest
from nacre.backends import Placement, Plan, Workload, llama_cpp
from nacre.engines import DATA
from nacre.gen import Sampling
from nacre.repo_bench import check, history, prompt, retrieve, source
from scripts.qwen4_e0 import chosen_placement
from scripts.qwen4_profiles import REPO_ROOT, shard_paths
from scripts.repo_audit import load_repos

ARMS = ("direct", "retrieval")
FILE_CHARS = 10000
RETRIEVAL_CHARS = 10000
MAX_TOKENS = 32768
# The frozen output limit plus room for a prompt of about 8,192 tokens.
CONTEXT_TOKENS = 40960
PORT = 8230
TASKS_PER_REPO = 12
# Tasks from one commit are related; a few per commit keep the pilot from resting on one.
TASKS_PER_COMMIT = 2
WORKLOAD = Workload(CONTEXT_TOKENS, 1, "low",
                    Sampling(samples=1, temperature=1.0, top_p=0.95, max_tokens=MAX_TOKENS),
                    top_k=20)


def task_id(task: dict) -> str:
    return f"{task['repo']}:{task['commit'][:12]}:{task['qualname']}"


def pick(tasks: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = []
    for name in sorted({task["repo"] for task in tasks}):
        group = [task for task in tasks if task["repo"] == name and task["side"] == "development"]
        rng.shuffle(group)
        per_commit = collections.Counter()
        for task in group:
            if per_commit[task["commit"]] < TASKS_PER_COMMIT and \
                    sum(per_commit.values()) < TASKS_PER_REPO:
                per_commit[task["commit"]] += 1
                picked.append(task)
    return picked


def parent(repo: check.Repo, task: dict) -> str:
    """The task's parent commit, what its author saw."""
    return history.git(repo.path, "rev-parse", f"{task['commit']}^1").strip()


def prompts(repos: dict, tasks: list[dict], index_at=parent) -> list[dict]:
    """One request per task and arm, with the index at index_at(repo, task). The target itself,
    in any version, is never retrieved."""
    indexes, requests = {}, []
    for task in tasks:
        repo = repos[task["repo"]]
        snapshot = index_at(repo, task)
        if (repo.name, snapshot) not in indexes:
            texts = retrieve.read_tree(repo.path, snapshot, repo.package)
            indexes[repo.name, snapshot] = retrieve.Index(retrieve.chunks(texts, check.is_test))
        text = history.show(repo.path, task["commit"], task["path"])
        file_window = prompt.window(text, task["qualname"], FILE_CHARS)
        query = task["qualname"] + "\n" + source.definition(
            source.stub(text, task["qualname"], prompt.REMOVED), task["qualname"])
        retrieved = indexes[repo.name, snapshot].search(
            query, RETRIEVAL_CHARS, {(task["path"], task["qualname"])})
        for arm in ARMS:
            chosen = retrieved if arm == "retrieval" else []
            requests.append({"task": task_id(task), "arm": arm,
                             "messages": prompt.messages(task["path"], task["qualname"],
                                                         file_window, chosen),
                             "retrieved": [f"{chunk.path}:{chunk.qualname}" for chunk in chosen]})
    return requests


def generate(backend, requests: list[dict], replies_path: Path) -> None:
    done = set()
    if replies_path.exists():
        done = {(reply["task"], reply["arm"])
                for reply in map(json.loads, replies_path.read_text().splitlines())}
    with open(replies_path, "a") as replies:
        for seed, request in enumerate(requests):
            if (request["task"], request["arm"]) in done:
                continue
            started = time.monotonic_ns()
            reasoning, answer, finish = [], [], None
            for event in backend.generate(request["messages"], seed=seed):
                if event.kind == "reasoning":
                    reasoning.append(event.text)
                elif event.kind == "answer":
                    answer.append(event.text)
                else:
                    finish = event
            replies.write(json.dumps({
                "task": request["task"], "arm": request["arm"],
                "retrieved": request["retrieved"], "finish_reason": finish.finish_reason,
                "prompt_tokens": finish.prompt_tokens,
                "completion_tokens": finish.completion_tokens,
                "seconds": (finish.received_ns - started) / 1e9,
                "reasoning": "".join(reasoning), "answer": "".join(answer)}) + "\n")
            replies.flush()


def grade_commit(repo: check.Repo, commit: str, graded: list[tuple[dict, dict]],
                 scratch: Path) -> list[dict]:
    tree = scratch / commit[:12]
    shutil.rmtree(tree, ignore_errors=True)
    check.materialize(repo, commit, tree)
    rows = []
    try:
        for task, reply in graded:
            path = tree / task["path"]
            text = path.read_text()
            written = prompt.definition(reply["answer"], task["qualname"])
            passed = False
            if written is not None:
                path.write_text(source.replace(text, task["qualname"], written))
                try:
                    outcomes = check.run_tests(repo, tree, task["tests"])
                    passed = all(outcome == "passed" for outcome in outcomes.values())
                finally:
                    path.write_text(text)
            rows.append({"task": reply["task"], "repo": task["repo"], "arm": reply["arm"],
                         "finish_reason": reply["finish_reason"],
                         "prompt_tokens": reply["prompt_tokens"],
                         "completion_tokens": reply["completion_tokens"],
                         "seconds": round(reply["seconds"], 2),
                         "has_code": written is not None, "passed": passed})
    finally:
        shutil.rmtree(tree, ignore_errors=True)
    return rows


def grade(repos: dict, tasks: list[dict], replies_path: Path, session: Path) -> list[dict]:
    by_id = {task_id(task): task for task in tasks}
    groups = collections.defaultdict(list)
    for reply in map(json.loads, replies_path.read_text().splitlines()):
        task = by_id[reply["task"]]
        groups[task["repo"], task["commit"]].append((task, reply))
    scratch = DATA / "scratch" / "repo-pilot" / session.name
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(grade_commit, repos[name], commit, graded, scratch)
                   for (name, commit), graded in groups.items()]
        return sorted((row for future in futures for row in future.result()),
                      key=lambda row: (row["task"], row["arm"]))


def summarize(rows: list[dict], session: Path, audit: Path, meters) -> None:
    by_task = collections.defaultdict(dict)
    for row in rows:
        by_task[row["task"]][row["arm"]] = row["passed"]
    pairs = list(by_task.values())
    count = len(pairs)
    both = sum(pair["direct"] and pair["retrieval"] for pair in pairs)
    direct_only = sum(pair["direct"] and not pair["retrieval"] for pair in pairs)
    retrieval_only = sum(pair["retrieval"] and not pair["direct"] for pair in pairs)
    lines = [f"# Repo pilot: direct answer against answer plus retrieval ({session.name})", "",
             "Built by scripts/repo_pilot.py from replies.jsonl and results.csv. Development "
             "tasks only, one sample per task and arm, Qwen4 at effort low. Descriptive; "
             "no test.", "",
             "| Arm | Passed | No code | Hit the output limit | Median prompt tokens "
             "| Median reply tokens | Median s | Total s |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        lines.append(
            f"| {arm} | {sum(row['passed'] for row in group)} of {len(group)} "
            f"| {sum(not row['has_code'] for row in group)} "
            f"| {sum(row['finish_reason'] == 'length' for row in group)} "
            f"| {statistics.median(row['prompt_tokens'] for row in group):.0f} "
            f"| {statistics.median(row['completion_tokens'] for row in group):.0f} "
            f"| {statistics.median(row['seconds'] for row in group):.0f} "
            f"| {sum(row['seconds'] for row in group):.0f} |")
    lines += ["", "| Repo | Tasks | Direct passed | Retrieval passed |",
              "| --- | --- | --- | --- |"]
    for name in sorted({row["repo"] for row in rows}):
        group = [row for row in rows if row["repo"] == name]
        lines.append(f"| {name} | {len(group) // 2} "
                     f"| {sum(row['passed'] for row in group if row['arm'] == 'direct')} "
                     f"| {sum(row['passed'] for row in group if row['arm'] == 'retrieval')} |")
    discordant = (direct_only + retrieval_only) / count
    held_out = sum(1 for line in (audit / "tasks.jsonl").read_text().splitlines()
                   if json.loads(line)["side"] == "held-out")
    mean_seconds = statistics.mean(row["seconds"] for row in rows)
    # Paired difference at 80% power and two-sided 5%: (1.96 + 0.84) * sqrt(discordant / n).
    detectable = 2.8 * math.sqrt(discordant / held_out) if held_out else float("nan")
    lines += ["", f"Paired by task, {count} tasks: both passed {both}, direct only "
              f"{direct_only}, retrieval only {retrieval_only}, neither "
              f"{count - both - direct_only - retrieval_only}.", "",
              "Estimate for the final comparison, from this pilot and the audit:", "",
              f"- Held-out tasks in the audit: {held_out}.",
              f"- GPU time at one sample per task and arm: about "
              f"{held_out * 2 * mean_seconds / 3600:.1f} hours "
              f"({mean_seconds:.0f} s mean per reply here).",
              f"- With the pilot's discordant share ({discordant:.0%}), the smallest paired "
              f"difference that n = {held_out} detects at 80% power is about "
              f"{detectable:.0%} of tasks.", "",
              f"Server peaks: GPU {meters.gpu_sampled_peak_bytes / 2**30:.2f} GiB, host combined "
              f"{(meters.host_combined_peak_bytes or 0) / 2**30:.2f} GiB."]
    (session / "summary.md").write_text("\n".join(lines) + "\n")


def start_backend(session: Path, profile: str, workload: Workload, evict: bool = False):
    """Qwen4 on the chosen placement of a phase 1 profile; returns the running backend."""
    pinned = manifest.load(REPO_ROOT / "catalog/qwen4-35b-a3b-q4_k_m.json")
    host_layers, cap = chosen_placement(REPO_ROOT / "runs/2026-12-15-qwen4-profiles", profile)
    [gpu] = machine.gpus()
    plan = Plan(manifest.digest(pinned), "llama.cpp", pinned.engine.tag, gpu.uuid, cap, workload,
                (Placement("dense", "gpu", "gpu"),
                 Placement("experts", "split", "cpu", host_layers=host_layers),
                 Placement("ngram-embedding", "file", "cpu")), mtp=False)
    backend = llama_cpp.LlamaCpp(pinned, shard_paths(pinned), PORT, session / "serve.log")
    backend.start(plan, evict)
    return backend, host_layers, cap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--audit", type=Path, default=REPO_ROOT / "runs/2026-12-16-repo-audit")
    parser.add_argument("--profile", default="standard")
    parser.add_argument("--limit", type=int, help="first N tasks only, for a rehearsal")
    parser.add_argument("--max-tokens", type=int, help="a smaller output limit, for a rehearsal")
    arguments = parser.parse_args()
    session = arguments.session
    if not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    tasks = pick([json.loads(line) for line in
                  (arguments.audit / "tasks.jsonl").read_text().splitlines()], seed=0)
    tasks = tasks[:arguments.limit]
    repos = {repo.name: repo for repo in load_repos(sorted({task["repo"] for task in tasks}))}
    requests = prompts(repos, tasks)
    workload = WORKLOAD
    if arguments.max_tokens:
        workload = Workload(CONTEXT_TOKENS, 1, "low", Sampling(1, 1.0, 0.95, arguments.max_tokens),
                            top_k=20)
    backend, host_layers, cap = start_backend(session, arguments.profile, workload)
    try:
        (session / "settings.json").write_text(json.dumps(
            {"tasks": [task_id(task) for task in tasks], "plan_host_layers": host_layers,
             "allowance": [cap.gpu_bytes, cap.host_bytes], "context_tokens": CONTEXT_TOKENS,
             "max_tokens": workload.sampling.max_tokens,
             "heads": {name: repo.head for name, repo in repos.items()},
             "effective": dict(backend.effective_settings())}, indent=1) + "\n")
        generate(backend, requests, session / "replies.jsonl")
    finally:
        backend.stop()
    reading = backend.meters()
    (session / "meters.json").write_text(json.dumps(reading.__dict__, indent=1) + "\n")
    rows = grade(repos, tasks, session / "replies.jsonl", session)
    with open(session / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, session, arguments.audit, reading)


if __name__ == "__main__":
    main()
