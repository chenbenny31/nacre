"""Shared, single-user maintainer trials. Preview with python -m scripts.benchmark_protocol.

The caller owns the pinned prompt set, reference tokenizer and server lifetime.
Keep raw answers for grading separate from the shareable trial records.
"""

import argparse
import hashlib
import http.client
import json
import re
import time
import tomllib
from bisect import bisect_left
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from nacre.backends import Backend, Plan, Workload
from nacre.gen import Sampling
from nacre.resources import data_file
from scripts.benchmark_isolation import Policy


@dataclass(frozen=True)
class Trial:
    case: str
    round: int
    seed: int
    input_tokens: int | None
    visible_target: int | None
    workload: Workload


@dataclass(frozen=True)
class RequestMetrics:
    first_token_seconds: float | None = None
    first_answer_seconds: float | None = None
    target_seconds: float | None = None
    seconds: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    visible_tokens: int | None = None
    decode_tps: float | None = None
    finish_reason: str | None = None


def _positive(n):
    return type(n) is int and n > 0


def load(path=None) -> tuple[Policy, list[Trial]]:
    """Validate the entire protocol before a maintainer starts any backend."""
    with (path or data_file("benchmark.toml")).open("rb") as source:
        config = tomllib.load(source)
    required = {"schema", "seeds", "context_tokens", "temperature", "top_p",
                "reasoning_effort", "measurement", "latency", "quality", "isolation"}
    if set(config) != required or not _positive(config["schema"]) or config["schema"] != 1:
        raise ValueError("Expected benchmark schema 1 and its declared fields")
    # Older schema-1 protocols predate the reserve. Keep their workload schedule,
    # but use the current catalog's headroom on a new launch.
    isolation = config["isolation"]
    if path is not None and isinstance(isolation, dict) and "ram_reserve_mib" not in isolation:
        with data_file("benchmark.toml").open("rb") as defaults:
            isolation["ram_reserve_mib"] = tomllib.load(defaults)["isolation"]["ram_reserve_mib"]
    try:
        policy = Policy(**isolation)
    except TypeError as error:
        raise ValueError("Invalid isolation policy fields") from error
    seeds, context = config["seeds"], config["context_tokens"]
    temp, top_p, effort = config["temperature"], config["top_p"], config["reasoning_effort"]
    if (not isinstance(seeds, list) or not seeds
            or not all(type(s) is int and 0 <= s < 2**31 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Use distinct nonnegative 31-bit seeds")
    if (not _positive(context) or type(temp) not in (int, float) or not 0 <= temp <= 2
            or type(top_p) not in (int, float) or not 0 < top_p <= 1
            or not isinstance(effort, str) or not effort.strip()):
        raise ValueError("Invalid benchmark context or sampling settings")
    metrics = config["measurement"]
    if (not isinstance(metrics, dict) or set(metrics) != {"visible_tokens", "request_fields"}
            or not _positive(metrics["visible_tokens"])
            or metrics["request_fields"] != [field.name for field in fields(RequestMetrics)]):
        raise ValueError("Invalid measurement schema or visible_tokens target")

    cases = []
    for mode in ("latency", "quality"):
        target = metrics["visible_tokens"] if mode == "latency" else None
        if not isinstance(config[mode], dict) or not config[mode]:
            raise ValueError(f"Missing {mode} cases")
        for name, spec in config[mode].items():
            if (not name.strip() or not isinstance(spec, dict)
                    or spec.keys() - {"input_tokens", "max_tokens"}
                    or not _positive(spec.get("max_tokens"))
                    or not _positive(spec.get("input_tokens", 1))):
                raise ValueError(f"Invalid {mode} case {name!r}")
            limit = spec["max_tokens"]
            if limit < (target or 1) or limit + spec.get("input_tokens", 1) > context:
                raise ValueError(f"{name} cannot fit the target or context")
            workload = Workload(context, 1, effort, Sampling(1, temp, top_p, limit))
            cases.append((f"{mode}.{name}", spec.get("input_tokens"), target, workload))
    schedule = [Trial(name, i, seed, size, target, workload)
                for i, seed in enumerate(seeds, 1) for name, size, target, workload in cases]
    return policy, schedule


def trials(path=None) -> list[Trial]:
    return load(path)[1]


def _timing(events, started, trial, tokenizer):
    """Use the reference tokenizer's character offsets, even across chunk boundaries."""
    first = visible = finish = None
    parts, ends, times = [], [], []
    previous = started
    for event in events:
        if (finish or event.sample_index != 0 or event.received_ns < previous
                or event.kind not in ("reasoning", "answer", "finish")):
            return "failed", RequestMetrics(), ""
        previous = event.received_ns
        seconds = (previous - started) / 1e9
        if event.kind == "finish":
            finish = event
            continue
        if first is None and event.text:
            first = seconds
        if event.kind == "answer" and event.text:
            if visible is None and event.text.strip():
                visible = seconds
            parts.append(event.text)
            ends.append((ends[-1] if ends else 0) + len(event.text))
            times.append(seconds)
    if finish is None:
        return "failed", RequestMetrics(), ""

    answer = "".join(parts)
    offsets = tokenizer.encode(answer, add_special_tokens=False).offsets
    target = trial.visible_target
    reached = None
    if target and len(offsets) >= target and visible is not None:
        reached = max(visible, times[bisect_left(ends, offsets[target - 1][1])])
    inputs, generated = finish.prompt_tokens, finish.completion_tokens
    rate = None
    if _positive(generated) and generated > 1 and first is not None and seconds > first:
        rate = (generated - 1) / (seconds - first)
    limit = trial.workload.sampling.max_tokens
    if not _positive(inputs) or not _positive(generated):
        status = "missing_usage"
    elif ((trial.input_tokens is not None and inputs != trial.input_tokens)
          or generated > limit or inputs + limit > trial.workload.context_tokens):
        status = "token_mismatch"
    elif finish.finish_reason not in ("length", "stop"):
        status = "unexpected_finish"
    elif visible is None:
        status = "no_answer"
    elif target and reached is None:
        status = "short"
    elif not target and finish.finish_reason != "stop":
        status = "truncated"
    else:
        status = "complete"
    metrics = RequestMetrics(first_token_seconds=first, first_answer_seconds=visible,
                             target_seconds=reached, seconds=seconds, prompt_tokens=inputs,
                             completion_tokens=generated, visible_tokens=len(offsets),
                             decode_tps=rate, finish_reason=finish.finish_reason)
    return status, metrics, answer


def _memory_status(before, meters, allowance):
    """Peaks cover the server lifetime. A stale peak can disqualify a run but cannot clear it."""
    peaks = [(meters.host_combined_peak_bytes, allowance.host_bytes)]
    if not allowance.unified:
        peaks.append((meters.gpu_sampled_peak_bytes, allowance.gpu_bytes))
    if any(value is not None and value > cap for value, cap in peaks):
        return "over_budget"
    if (meters.samples <= before.samples or meters.incomplete_samples
            or meters.host_current_bytes is None or any(not _positive(value) for value, _ in peaks)):
        return "unknown"
    return "within_samples"


def prompt_sha256(messages):
    """Use the same message representation for offline replay and live measurements."""
    prompt = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(prompt).hexdigest()


def _separation(events, answer):
    """Report stream structure without retaining the reasoning text."""
    if re.search(r"</?think>", answer, re.IGNORECASE):
        return "markup"
    saw_reasoning = saw_answer = False
    for event in events:
        if not event.text.strip():
            continue
        if event.kind == "reasoning":
            if saw_answer:
                return "interleaved"
            saw_reasoning = True
        elif event.kind == "answer":
            saw_answer = True
    if not saw_reasoning:
        return "missing"
    return "separated" if saw_answer else "reasoning_only"


def measure(backend: Backend, plan: Plan, trial: Trial, messages, *, tokenizer,
            tokenizer_id: str, phase: str):
    """Run one request. Supply a pinned tokenizers.Tokenizer and its revision or digest."""
    if plan.workload != trial.workload:
        raise ValueError("The backend plan changes the benchmark workload")
    if not tokenizer_id.strip() or not phase.strip() or not messages:
        raise ValueError("Specify the reference tokenizer, session phase and messages")
    if tokenizer.padding is not None or tokenizer.truncation is not None:
        raise ValueError("Reference token counts require padding and truncation disabled")
    capabilities = backend.capabilities()
    if (capabilities.engine, capabilities.version) != (plan.engine, plan.version):
        raise ValueError("The backend does not match the planned engine and version")
    row = dict(schema=1, trial=asdict(trial), phase=phase, tokenizer=tokenizer_id,
               prompt_sha256=prompt_sha256(messages), engine=plan.engine,
               version=plan.version, manifest_digest=plan.manifest_digest, mtp=plan.mtp,
               placement=[asdict(p) for p in plan.placement], allowance=asdict(plan.allowance))
    before = backend.meters()
    started = time.monotonic_ns()
    try:
        events = list(backend.generate(messages, trial.seed))
    except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
        # A failed stream stays in the denominator. Avoid logging raw server responses.
        row["error"] = type(exc).__name__
        events = []
    after = backend.meters()
    row["status"], metrics, answer = _timing(events, started, trial, tokenizer)
    if trial.visible_target is None and trial.workload.reasoning_effort not in (None, "off"):
        row["reasoning_status"] = _separation(events, answer)
    row.update(asdict(metrics), memory_status=_memory_status(before, after, plan.allowance),
               gpu_sampled_peak_bytes=after.gpu_sampled_peak_bytes,
               host_combined_peak_bytes=after.host_combined_peak_bytes,
               incomplete_samples=after.incomplete_samples, cache_state=after.cache_state,
               device_read_bytes=after.reads_since(before))
    return row, answer


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preview single-user trials without starting a server")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    try:
        schedule = trials(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for trial in schedule:
        print(json.dumps(asdict(trial)))


if __name__ == "__main__":
    main()
