"""Phase 2 final comparison: a direct answer against an answer plus retrieval, on held-out tasks.

Every held-out task from the audit, both arms, SAMPLES samples each, on the frozen workload. The
index is fixed at the development snapshot, as the design requires for historical tasks.
Requests go sample by sample, with a task's two arms next to each other, so a stopped run is
still paired and balanced. Writes replies.jsonl, results.csv and summary.md.
"""

import argparse
import collections
import concurrent.futures
import csv
import json
import shutil
import statistics
import time
from pathlib import Path

from nacre.backends import Meters, Workload
from nacre.engines import DATA
from nacre.gen import Sampling
from nacre.repo_bench import check, compare, prompt, source
from scripts.qwen4_profiles import REPO_ROOT
from scripts.repo_audit import load_repos
from scripts.repo_pilot import ARMS, CONTEXT_TOKENS, WORKLOAD, prompts, start_backend, task_id

# Fixed by the pilot's rule: its discordant share left 11 points detectable at one sample.
SAMPLES = 3
# Fixed in the audit's predictions.
MIN_TASKS = 30
MIN_COMMITS = 15


def snapshot(repo: check.Repo, task: dict) -> str:
    return task["snapshot"]


def ordered(requests: list[dict], samples: int) -> list[dict]:
    return [{**request, "sample": sample} for sample in range(samples) for request in requests]


def generate(backend, requests: list[dict], replies_path: Path) -> None:
    done = set()
    if replies_path.exists():
        done = {(reply["task"], reply["arm"], reply["sample"])
                for reply in map(json.loads, replies_path.read_text().splitlines())}
    with open(replies_path, "a") as replies:
        for seed, request in enumerate(requests):
            if (request["task"], request["arm"], request["sample"]) in done:
                continue
            started = time.monotonic_ns()
            reasoning, answer, finish, first_token, first_answer = [], [], None, None, None
            for event in backend.generate(request["messages"], seed=seed):
                if event.kind in ("reasoning", "answer"):
                    first_token = first_token or event.received_ns
                if event.kind == "reasoning":
                    reasoning.append(event.text)
                elif event.kind == "answer":
                    first_answer = first_answer or event.received_ns
                    answer.append(event.text)
                else:
                    finish = event
            replies.write(json.dumps({
                "task": request["task"], "arm": request["arm"], "sample": request["sample"],
                "retrieved": request["retrieved"], "finish_reason": finish.finish_reason,
                "prompt_tokens": finish.prompt_tokens,
                "completion_tokens": finish.completion_tokens,
                "seconds": (finish.received_ns - started) / 1e9,
                "first_token_seconds": first_token and (first_token - started) / 1e9,
                "first_answer_seconds": first_answer and (first_answer - started) / 1e9,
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
            rows.append({"task": reply["task"], "repo": task["repo"], "commit": task["commit"],
                         "arm": reply["arm"], "sample": reply["sample"],
                         "finish_reason": reply["finish_reason"],
                         "prompt_tokens": reply["prompt_tokens"],
                         "completion_tokens": reply["completion_tokens"],
                         "seconds": round(reply["seconds"], 2),
                         "first_token_seconds": reply["first_token_seconds"],
                         "first_answer_seconds": reply["first_answer_seconds"],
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
    scratch = DATA / "scratch" / "repo-final" / session.name
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(grade_commit, repos[name], commit, graded, scratch)
                   for (name, commit), graded in groups.items()]
        return sorted((row for future in futures for row in future.result()),
                      key=lambda row: (row["task"], row["arm"], row["sample"]))


def share(interval: compare.Interval) -> str:
    return f"{interval.estimate:.1%} [{interval.low:.1%}, {interval.high:.1%}]"


def signed(interval: compare.Interval) -> str:
    return f"{interval.estimate:+.1%} [{interval.low:+.1%}, {interval.high:+.1%}]"


def quantile(values: list[float], share: float) -> float:
    ordered_values = sorted(values)
    return ordered_values[min(len(ordered_values) - 1, int(share * len(ordered_values)))]


def summarize(rows: list[dict], session: Path, meters) -> None:
    # A run stopped early keeps whole sample rounds only, so every task has the same samples.
    tasks = {row["task"] for row in rows}
    per_round = collections.Counter(row["sample"] for row in rows)
    kept = {sample for sample, count in per_round.items() if count == len(ARMS) * len(tasks)}
    rows = [row for row in rows if row["sample"] in kept]
    rates = compare.task_rates(rows, ARMS)
    samples = len(kept)
    lines = [f"# Repo final comparison: direct answer against answer plus retrieval "
             f"({session.name})", "",
             "Built by scripts/repo_final.py from replies.jsonl and results.csv. Held-out tasks "
             f"only, Qwen4 at effort low, samples per task and arm: {samples}. Intervals are 95% "
             "percentile bootstraps over commits, drawn within each repo. First-token times come "
             "from the first sample only; later samples can hit the server's prompt cache.", "",
             "| Arm | Replies | pass@1 [95% interval] | No code | Hit the output limit "
             "| Median prompt tokens | Median reply tokens | Median first token s "
             "| Median first answer s | p95 reply s | Median decode tok/s |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        interval = compare.bootstrap([(rate["repo"], rate["commit"], rate[arm])
                                      for rate in rates.values()])
        started = [row["first_token_seconds"] for row in group
                   if row["first_token_seconds"] is not None and row["sample"] == 0]
        answered = [row["first_answer_seconds"] for row in group
                    if row["first_answer_seconds"] is not None]
        decode = [row["completion_tokens"] / (row["seconds"] - row["first_token_seconds"])
                  for row in group if row["first_token_seconds"] is not None
                  and row["seconds"] > row["first_token_seconds"]]
        lines.append(
            f"| {arm} | {len(group)} | {share(interval)} "
            f"| {sum(not row['has_code'] for row in group) / len(group):.1%} "
            f"| {sum(row['finish_reason'] == 'length' for row in group) / len(group):.1%} "
            f"| {statistics.median(row['prompt_tokens'] for row in group):.0f} "
            f"| {statistics.median(row['completion_tokens'] for row in group):.0f} "
            f"| {statistics.median(started):.2f} "
            f"| {statistics.median(answered) if answered else float('nan'):.0f} "
            f"| {quantile([row['seconds'] for row in group], 0.95):.0f} "
            f"| {statistics.median(decode) if decode else float('nan'):.0f} |")
    lines += ["", "Retrieval minus direct, per task averaged over samples:", "",
              "| Scope | Tasks | Commits | Difference [95% interval] |",
              "| --- | --- | --- | --- |"]
    differences = [(rate["repo"], rate["commit"], rate["retrieval"] - rate["direct"])
                   for rate in rates.values()]
    pooled = compare.bootstrap(differences)
    enough = pooled.tasks >= MIN_TASKS and pooled.commits >= MIN_COMMITS
    lines.append(f"| pooled | {pooled.tasks} | {pooled.commits} | "
                 f"{signed(pooled) if enough else 'not enough tests to decide'} |")
    for name in sorted({rate["repo"] for rate in rates.values()}):
        own = compare.bootstrap([value for value in differences if value[0] == name])
        lines.append(f"| {name} | {own.tasks} | {own.commits} | "
                     f"{signed(own) if own.tasks >= MIN_TASKS else 'not enough tests to decide'}"
                     " |")
    total_seconds = sum(row["seconds"] for row in rows)
    lines += ["", f"Tasks passed at least once, out of {len(rates)}: direct "
              f"{sum(rate['direct'] > 0 for rate in rates.values())}, retrieval "
              f"{sum(rate['retrieval'] > 0 for rate in rates.values())}.", "",
              f"Generation: {total_seconds / 3600:.1f} hours for {len(rows)} replies.", "",
              f"Server peaks: GPU {meters.gpu_sampled_peak_bytes / 2**30:.2f} GiB, host "
              f"{(meters.host_peak_bytes or 0) / 2**30:.2f} GiB, host combined with mapped "
              f"files {(meters.host_combined_peak_bytes or 0) / 2**30:.2f} GiB."]
    (session / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--audit", type=Path, default=REPO_ROOT / "runs/2026-12-16-repo-audit")
    parser.add_argument("--profile", default="standard")
    parser.add_argument("--limit", type=int, help="first N tasks only, for a rehearsal")
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--max-tokens", type=int, help="a smaller output limit, for a rehearsal")
    parser.add_argument("--grade-only", action="store_true",
                        help="grade the replies so far, after a run was stopped")
    arguments = parser.parse_args()
    session = arguments.session
    if not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    tasks = [task for task in map(json.loads,
                                  (arguments.audit / "tasks.jsonl").read_text().splitlines())
             if task["side"] == "held-out"][:arguments.limit]
    repos = {repo.name: repo for repo in load_repos(sorted({task["repo"] for task in tasks}))}
    requests = ordered(prompts(repos, tasks, index_at=snapshot), arguments.samples)
    workload = WORKLOAD
    if arguments.max_tokens:
        workload = Workload(CONTEXT_TOKENS, 1, "low", Sampling(1, 1.0, 0.95, arguments.max_tokens),
                            top_k=20)
    if arguments.grade_only:
        finish(repos, tasks, session, Meters(**json.loads((session / "meters.json").read_text())))
        return
    backend, host_layers, cap = start_backend(session, arguments.profile, workload)
    try:
        (session / "settings.json").write_text(json.dumps(
            {"tasks": [task_id(task) for task in tasks], "samples": arguments.samples,
             "plan_host_layers": host_layers, "allowance": [cap.gpu_bytes, cap.host_bytes],
             "context_tokens": CONTEXT_TOKENS, "max_tokens": workload.sampling.max_tokens,
             "snapshots": {name: task["snapshot"] for task in tasks for name in [task["repo"]]},
             "effective": dict(backend.effective_settings())}, indent=1) + "\n")
        generate(backend, requests, session / "replies.jsonl")
    finally:
        backend.stop()
    reading = backend.meters()
    (session / "meters.json").write_text(json.dumps(reading.__dict__, indent=1) + "\n")
    finish(repos, tasks, session, reading)


def finish(repos: dict, tasks: list[dict], session: Path, meters: Meters) -> None:
    rows = grade(repos, tasks, session / "replies.jsonl", session)
    with open(session / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, session, meters)


if __name__ == "__main__":
    main()
