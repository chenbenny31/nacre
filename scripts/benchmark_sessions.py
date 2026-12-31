"""Paired maintainer sessions. The CLI previews the order and can check local inputs.

python -m scripts.benchmark_sessions --candidates A B C --case latency.chat
python -m scripts.benchmark_sessions --candidates A B --tokenizer /local/tokenizer-directory

For live measurement call run() with factories for the deployments under test.
Each factory builds a fresh, stopped backend and its plan for the requested workload.
Cold and warm starts require the adapter to supply the exact local weight files.
For a budget sweep pass budget_sweep=True and vary one memory cap on one build.
"""

import argparse
import json
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from nacre.backends import Backend, Plan, Workload
from scripts import benchmark_isolation as isolation
from scripts import benchmark_prompts as prompts
from scripts import benchmark_protocol as protocol

Candidate = Callable[[Workload, Path], tuple[Backend, Plan]]


def schedule(names, config=None, case=None):
    """Keep the order within a pair fixed across workloads and rotate it each round."""
    return _order(names, protocol.trials(config), case)


def _order(names, trials, case):
    names = tuple(names)
    if not names or len(set(names)) != len(names) or not all(n.strip() for n in names):
        raise ValueError("Provide unique candidate labels")
    result = []
    for trial in trials:
        if case is None or case == trial.case:
            start = (trial.round - 1) % len(names)
            result.append((trial, names[start:] + names[:start]))
    if not result:
        raise ValueError(f"Unknown benchmark case {case}")
    return result


def _write(file, **fields):
    print(json.dumps(fields, allow_nan=False), file=file, flush=True)


def budget_axis(deployments, budgets):
    """Check the same invariants before launch and again when reading saved results."""
    if deployments.keys() != budgets.keys() or len(budgets) < 2:
        raise ValueError("A budget sweep needs at least two labeled deployments")
    builds = {(p["manifest_digest"], p["engine"], p["version"], p["mtp"]) for p in deployments.values()}
    if len(builds) != 1:
        raise ValueError("Keep the build, engine, version and MTP setting fixed in a budget sweep")
    unified = next(iter(budgets.values()))["unified"]
    for cap in budgets.values():
        gpu, host = cap["gpu_bytes"], cap["host_bytes"]
        if (type(unified) is not bool or cap["unified"] is not unified
                or type(host) is not int or host <= 0 or type(gpu) is not int
                or (gpu != 0 if unified else gpu <= 0)):
            raise ValueError("Invalid or mixed memory allowances")
    sizes = {key: {cap[key] for cap in budgets.values()} for key in ("gpu_bytes", "host_bytes")}
    varying = [key for key, values in sizes.items() if len(values) > 1]
    if len(varying) != 1 or len(sizes[varying[0]]) != len(budgets):
        raise ValueError("Vary exactly one memory cap with a distinct value for every candidate")
    return varying[0]


@contextmanager
def _server(backend, plan):
    try:
        started = time.monotonic()
        backend.start(plan)
        yield time.monotonic() - started
    finally:
        backend.stop()


def run(candidates: Mapping[str, Candidate], reference, output: Path, *,
        config=None, dataset=None, case=None, budget_sweep=False):
    """Compare on one device. Only an explicit budget sweep may vary the allowance."""
    if output.exists():
        raise FileExistsError(output)
    policy, trials = protocol.load(config)
    order = _order(candidates, trials, case)
    batches = prompts.prepare([t for t, _ in order], reference, dataset)
    tokenizer_id = prompts.tokenizer_id(reference)
    sessions = []
    pinned = {}
    device = None
    for (trial, names), requests in zip(order, batches, strict=True):
        for position, name in enumerate(names, 1):
            number = len(sessions) + 1
            backend, plan = candidates[name](trial.workload, output / f"server-{number}.log")
            device = device or (plan.gpu_uuid, plan.allowance)
            if (device[0] != plan.gpu_uuid or plan.workload != trial.workload
                    or (not budget_sweep and device[1] != plan.allowance)):
                raise ValueError(f"{name} changed the device, budget or workload")
            weights = tuple(backend.weights)
            previous, shards = pinned.setdefault(name, (plan, weights))
            if replace(previous, workload=trial.workload) != plan or shards != weights:
                raise ValueError(f"{name} changed its deployment between trials")
            capabilities = backend.capabilities()
            if (capabilities.engine, capabilities.version) != (plan.engine, plan.version):
                raise ValueError(f"{name} backend differs from its planned engine or version")
            sessions.append((number, name, position, backend, plan, weights, requests))

    budgets = None
    if budget_sweep:
        if len({paths for _, paths in pinned.values()}) != 1:
            raise ValueError("Keep the local weight files fixed in a budget sweep")
        plans = {name: asdict(plan) for name, (plan, _) in pinned.items()}
        budgets = {name: plan["allowance"] for name, plan in plans.items()}
        axis = budget_axis(plans, budgets)
        largest_name = max(budgets, key=lambda name: budgets[name][axis])
        largest = pinned[largest_name][0].allowance

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (
        (output / "sessions.jsonl").open("x") as log,
        (output / "warmups.jsonl").open("x") as warmups,
        (output / "measurements.jsonl").open("x") as measurements,
        (output / "responses.jsonl").open("x") as replies,
    ):
        _write(log, event="isolation", policy=asdict(policy), budgets=budgets)
        baseline = None
        for number, name, position, backend, plan, weights, requests in sessions:
            identity = dict(session=number, candidate=name, position=position)
            trial = requests[0].trial
            _write(log, **identity, event="start", case=trial.case, round=trial.round)
            try:
                # Require the same available headroom even when the smaller cap goes first.
                probe = replace(plan, allowance=largest) if budget_sweep else plan
                prepared = isolation.prepare(probe, weights, policy, baseline)
                baseline = baseline or prepared.recovered
                _write(log, **identity, event="prepared", **asdict(prepared))
                with _server(backend, plan) as seconds:
                    observed = backend.meters().cache_state
                    prepared.cache.check_start(observed, policy)
                    _write(log, **identity, event="ready", startup_seconds=seconds, backend_cache_state=observed)
                    for step, request in enumerate(requests):
                        row, answer = protocol.measure(
                            backend, plan, request.trial, [dict(m) for m in request.messages],
                            tokenizer=reference.backend_tokenizer, tokenizer_id=tokenizer_id,
                            phase=request.phase)
                        row.update(cache_mode=policy.cache_mode, backend_cache_state=row["cache_state"],
                                   cache_state=prepared.cache.state, resident_share=prepared.cache.resident_share)
                        warmup = request.phase == "warmup"
                        _write(warmups if warmup else measurements, **identity, step=step, **row)
                        if request.phase == "quality":
                            _write(replies, **identity, step=step, answer=answer)
                        if row["memory_status"] == "over_budget":
                            raise RuntimeError(f"{name} exceeded its memory budget")
                        if (row["status"] in ("failed", "missing_usage", "token_mismatch", "unexpected_finish")
                                or warmup and row["status"] != "complete"):
                            raise RuntimeError(f"{name} {request.phase} failed ({row['status']})")
                # The next preflight checks recovery between sessions. Also check the final stop.
                if number == len(sessions):
                    recovered = isolation.wait_for_recovery(probe, policy, baseline)
                    _write(log, **identity, event="released", **asdict(recovered))
            except BaseException as exc:
                detail = str(exc) if isinstance(exc, isolation.IsolationError) else None
                _write(log, **identity, event="aborted", error=type(exc).__name__, reason=detail)
                raise
            _write(log, **identity, event="finished")
        _write(log, event="complete", sessions=len(sessions))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", nargs="+", required=True, help="labels in first-round order")
    parser.add_argument("--case", help="restrict the preview to one workload")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="check all rendered lengths using local files")
    args = parser.parse_args(argv)
    try:
        policy, trials = protocol.load(args.config)
        order = _order(args.candidates, trials, args.case)
        if args.tokenizer:
            from transformers import AutoTokenizer

            reference = AutoTokenizer.from_pretrained(
                str(args.tokenizer.resolve(strict=True)), local_files_only=True, trust_remote_code=False)
            batches = prompts.prepare([t for t, _ in order], reference, args.dataset)
            print(f"Checked {sum(map(len, batches))} inputs per candidate with {prompts.tokenizer_id(reference)}")
        elif args.dataset:
            parser.error("--dataset requires --tokenizer to check the inputs")
    except (ImportError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Preview only. Cache mode {policy.cache_mode}. No inference.")
    for trial, names in order:
        print(f"Round {trial.round}  {trial.case:<24} {' -> '.join(names)}")


if __name__ == "__main__":
    main()
