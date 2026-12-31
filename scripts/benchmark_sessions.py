"""Paired maintainer sessions. The CLI previews the order and can check local inputs.

python -m scripts.benchmark_sessions --candidates A B C --case latency.chat
python -m scripts.benchmark_sessions --candidates A B --tokenizer /local/tokenizer-directory

For live measurement call run() with factories for the deployments under test.
Each factory builds a fresh, stopped backend and its plan for the requested workload.
"""

import argparse
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

from nacre.backends import Backend, Plan, Workload
from scripts import benchmark_prompts as prompts
from scripts import benchmark_protocol as protocol

Candidate = Callable[[Workload, Path], tuple[Backend, Plan]]


def schedule(names, config=None, case=None):
    """Keep the order within a pair fixed across workloads and rotate it each round."""
    names = tuple(names)
    if not names or len(set(names)) != len(names) or not all(n.strip() for n in names):
        raise ValueError("Provide unique candidate labels")
    result = []
    for trial in protocol.trials(config):
        if case is None or case == trial.case:
            start = (trial.round - 1) % len(names)
            result.append((trial, names[start:] + names[:start]))
    if not result:
        raise ValueError(f"Unknown benchmark case {case}")
    return result


def _write(file, **fields):
    print(json.dumps(fields, allow_nan=False), file=file, flush=True)


def run(candidates: Mapping[str, Candidate], reference, output: Path, *,
        config=None, dataset=None, case=None):
    """Compare one device and allowance. Keep warm-ups and private replies out of timings."""
    if output.exists():
        raise FileExistsError(output)
    order = schedule(candidates, config, case)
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
            if device != (plan.gpu_uuid, plan.allowance) or plan.workload != trial.workload:
                raise ValueError(f"{name} changed the device, budget or workload")
            if replace(pinned.setdefault(name, plan), workload=trial.workload) != plan:
                raise ValueError(f"{name} changed its deployment between trials")
            capabilities = backend.capabilities()
            if (capabilities.engine, capabilities.version) != (plan.engine, plan.version):
                raise ValueError(f"{name} backend differs from its planned engine or version")
            sessions.append((number, name, position, backend, plan, requests))

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (
        (output / "sessions.jsonl").open("x") as log,
        (output / "warmups.jsonl").open("x") as warmups,
        (output / "measurements.jsonl").open("x") as measurements,
        (output / "responses.jsonl").open("x") as replies,
    ):
        for number, name, position, backend, plan, requests in sessions:
            identity = dict(session=number, candidate=name, position=position)
            trial = requests[0].trial
            _write(log, **identity, event="start", case=trial.case, round=trial.round)
            try:
                started = time.monotonic()
                backend.start(plan)
                _write(log, **identity, event="ready", startup_seconds=time.monotonic() - started)
                for step, request in enumerate(requests):
                    row, answer = protocol.measure(
                        backend, plan, request.trial, [dict(m) for m in request.messages],
                        tokenizer=reference.backend_tokenizer, tokenizer_id=tokenizer_id,
                        phase=request.phase)
                    warmup = request.phase == "warmup"
                    _write(warmups if warmup else measurements, **identity, step=step, **row)
                    if request.phase == "quality":
                        _write(replies, **identity, step=step, answer=answer)
                    if row["memory_status"] == "over_budget":
                        raise RuntimeError(f"{name} exceeded its memory budget")
                    if (row["status"] in ("failed", "missing_usage", "token_mismatch", "unexpected_finish")
                            or warmup and row["status"] != "complete"):
                        raise RuntimeError(f"{name} {request.phase} failed ({row['status']})")
            except BaseException as exc:
                _write(log, **identity, event="aborted", error=type(exc).__name__)
                raise
            finally:
                backend.stop()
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
        order = schedule(args.candidates, args.config, args.case)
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
    print("Preview only. No inference.")
    for trial, names in order:
        print(f"Round {trial.round}  {trial.case:<24} {' -> '.join(names)}")


if __name__ == "__main__":
    main()
