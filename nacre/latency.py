"""Latency mode: one query at a time, from the request to the delivered solution (design §8.1)."""

import argparse
import datetime
import json
import pathlib
import time

import yaml

from nacre import cost, eval_test, execute, extract, freeze, gen, pilot, prompts, select, serve
from nacre.analyze import PLAN
from nacre.data import lcb
from nacre.execute import REPO_ROOT

# A Latin square: each strategy holds each position once, and answers before each other
# strategy in two of the four orders. The order of a problem is its index modulo four.
ORDERS = (
    ("S0", "S1", "S2", "S3"),
    ("S3", "S2", "S1", "S0"),
    ("S1", "S0", "S3", "S2"),
    ("S2", "S3", "S0", "S1"),
)
SERVER_COUNTERS = ("prefix_cache_queries", "prefix_cache_hits", "preemptions")


def read_server(base_url: str) -> dict | None:
    """The server's counters and histograms now; None when the reading fails."""
    try:
        return cost.metric_values(cost.read_metrics(base_url))
    except cost.READ_ERRORS:
        return None


def growth(before: dict | None, after: dict | None) -> tuple[dict, dict]:
    """What the server counted between two readings: counters, and each histogram's parts."""
    if before is None or after is None:
        return dict.fromkeys(SERVER_COUNTERS), {}

    def grown(name: str, bound: str | None = None) -> float:
        return after.get((name, bound), 0.0) - before.get((name, bound), 0.0)

    counters = {field: grown(cost.COUNTERS[field]) for field in SERVER_COUNTERS}
    histograms = {
        field: {
            "buckets": {
                bound: grown(name, bound) for name, bound in after if name == f"{histogram}_bucket"
            },
            # The buckets are wide, so a mean needs the histogram's own sum and count.
            "sum": grown(f"{histogram}_sum"),
            "count": grown(f"{histogram}_count"),
        }
        for field, histogram in cost.HISTOGRAMS.items()
    }
    return counters, histograms


def deliver(reply: gen.Reply, problem: lcb.LcbProblem, execution: dict) -> select.Selection:
    """What a user waits for after the 8 replies: their public tests, and the choice."""
    codes = [extract.extract_code(sample.response_text) for sample in reply.samples]
    with_code = [index for index, code in enumerate(codes) if code is not None]
    results = execute.run_tests_many(
        [(codes[index], list(problem.public_tests)) for index in with_code],
        execution["timeout_seconds"],
        execution["workers"],
    )
    candidates = [None] * len(codes)
    for index, candidate_results in zip(with_code, results):
        candidates[index] = candidate_results
    return select.select(candidates)


def query(
    base_url: str, strategy: str, problem: lcb.LcbProblem, seed: int, frozen: dict
) -> tuple[dict, gen.Reply]:
    """One timed query. Nothing but the request and the public tests is inside the timing."""
    model, group = PLAN[strategy]
    shape = frozen["sampling"][group]
    sampling = gen.Sampling(
        samples=shape["n"],
        temperature=shape["temperature"],
        top_p=shape["top_p"],
        max_tokens=shape["max_tokens"],
    )
    messages = prompts.messages(problem.content, problem.starter_code)
    before = read_server(base_url)
    reply = gen.complete(base_url, model, messages, seed, sampling)
    public_test_seconds, selection = None, None
    if group == "multi":
        started = time.perf_counter()
        selection = deliver(reply, problem, frozen["execution"])
        public_test_seconds = time.perf_counter() - started
    counters, histograms = growth(before, read_server(base_url))
    tokens = [sample.completion_tokens for sample in reply.samples]
    row = {
        "problem_id": problem.problem_id,
        "difficulty": problem.difficulty,
        "style": problem.style,
        "strategy": strategy,
        "model": model,
        "group": group,
        "request_seed": seed,
        "generation_seconds": round(reply.seconds, 4),
        # A single sample is delivered as it is, so no public test runs for it.
        "public_test_seconds": None if selection is None else round(public_test_seconds, 4),
        "wait_seconds": round(reply.seconds + (public_test_seconds or 0.0), 4),
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": sum(tokens),
        "longest_completion_tokens": max(tokens),
        "cut_off": sum(sample.finish_reason == "length" for sample in reply.samples),
        "selected_index": None if selection is None else selection.selected_index,
        "branch": None if selection is None else selection.branch,
        **counters,
        "histograms": histograms,
    }
    return row, reply


def run(
    frozen: dict,
    session: pathlib.Path,
    problems: list[lcb.LcbProblem],
    adapters: dict[str, pathlib.Path],
    split: str,
) -> None:
    """Every problem is answered by the four strategies one after another, in a turning order."""
    session.mkdir(parents=True, exist_ok=True)
    (session / "env.txt").write_text(pilot.environment(adapters))
    seed = frozen["test"]["latency_seed"]
    served = list(dict.fromkeys(model for model, _ in PLAN.values()))
    with serve.Server(frozen, adapters, session / "serve.log") as server:
        settings = {
            "split": split,
            "seed": seed,
            "orders": ORDERS,
            "config": frozen,
            "server_command": server.recorded_command(),
            "cache_config": cost.cache_config(cost.read_metrics(server.base_url)),
        }
        (session / "config.json").write_text(json.dumps(settings, indent=1) + "\n")
        # The server's own warm-up ends on another adapter. vLLM loads an adapter when a request
        # names one that is not loaded, so each model answers once more before anything is timed.
        for model in served:
            gen.complete(
                server.base_url, model, serve.WARM_UP_MESSAGES, 0, serve.WARM_UP_SAMPLING
            )
        with (
            open(session / "latency.jsonl", "w") as rows_file,
            open(session / "responses.jsonl", "w") as replies_file,
            cost.Meter(server.base_url, session / "metrics_ts.jsonl") as meter,
        ):
            for problem_index, problem in enumerate(problems):
                answered = set()
                order = ORDERS[problem_index % len(ORDERS)]
                for position, strategy in enumerate(order):
                    row, reply = query(
                        server.base_url,
                        strategy,
                        problem,
                        gen.request_seed(seed, problem_index),
                        frozen,
                    )
                    # The prompt of a problem may still be in the server's prefix cache.
                    row.update(
                        problem_index=problem_index,
                        position=position,
                        prompt_seen=row["model"] in answered,
                    )
                    answered.add(row["model"])
                    rows_file.write(json.dumps(row) + "\n")
                    rows_file.flush()
                    reply_row = {
                        "problem_id": problem.problem_id,
                        "strategy": strategy,
                        "prompt_text": reply.prompt_text,
                        "samples": [sample.response_text for sample in reply.samples],
                    }
                    replies_file.write(json.dumps(reply_row) + "\n")
                print(f"{problem_index + 1} of {len(problems)} problems", flush=True)
    session_row = {
        "run_id": session.name,
        "split": split,
        "mode": "latency",
        "seed": seed,
        "problems": len(problems),
        "session_seconds": round(meter.seconds, 3),
        **meter.record(),
    }
    (session / "costs.jsonl").write_text(json.dumps(session_row) + "\n")


def scoring_in_progress(registry_path: pathlib.Path) -> bool:
    """Scoring the test split fills the CPU, and the public tests of a query are timed here."""
    if not registry_path.exists():
        return False
    registry = json.loads(registry_path.read_text())
    return any(entry["state"] == eval_test.IN_PROGRESS for entry in registry.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of this latency session")
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="problems from before the cut-off date and the rehearsal adapter; code check only",
    )
    arguments = parser.parse_args()
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    session = pathlib.Path(arguments.session)
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    source = frozen["data"]["lcb"]
    raw_directory = REPO_ROOT / "data" / "raw" / "lcb"
    adapters_directory = REPO_ROOT / "adapters"
    splits_directory = REPO_ROOT / "data" / "splits"
    if arguments.rehearsal:
        problems = lcb.latest_before(
            lcb.read_problems(raw_directory, source["files"]),
            datetime.datetime.fromisoformat(source["min_contest_date"]),
            pilot.REHEARSAL_PROBLEMS_PER_STYLE,
        )
        adapters = {name: adapters_directory / "rehearsal" for name in frozen["adapters"]}
        split = "rehearsal"
    else:
        if not (session / "predictions.md").exists():
            raise SystemExit(f"write {session / 'predictions.md'} before the run")
        changed = eval_test.changed_since_freeze(REPO_ROOT)
        if changed:
            raise SystemExit("changed since the freeze: " + ", ".join(changed))
        if scoring_in_progress(eval_test.REGISTRY_PATH):
            raise SystemExit("the test session has cells in progress; this needs a quiet CPU")
        eval_test.check_inputs(frozen, adapters_directory, splits_directory)
        listed = frozen["pinned"]["splits"]["lcb_latency.json"]
        if freeze.sha256(splits_directory / "lcb_latency.json") != listed:
            raise SystemExit("data/splits/lcb_latency.json is not the list that was frozen")
        problems = lcb.read_split(splits_directory, raw_directory, source["files"], "latency")
        adapters = {name: adapters_directory / name for name in frozen["adapters"]}
        split = "latency"
    run(frozen, session, problems, adapters, split)


if __name__ == "__main__":
    main()
