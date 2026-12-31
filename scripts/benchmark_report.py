"""Compare one completed maintainer run offline. Supply the original TOMLs if customized.

python -m scripts.benchmark_report RUN_DIR --baseline A
python -m scripts.benchmark_report RUN_DIR --json
"""

import argparse
import json
import math
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median

from nacre.resources import data_file
from scripts import benchmark_sessions


def _read(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _schedule(log, config, dataset):
    """Rebuild the complete schedule, including the rotation between rounds."""
    if (not log or log[0]["event"] != "isolation" or log[-1]["event"] != "complete"
            or any(e["event"] == "aborted" for e in log)):
        raise ValueError("Expected a completed benchmark run")
    starts = [e for e in log if e["event"] == "start"]
    names = list(dict.fromkeys(s["candidate"] for s in starts))
    cases = {s["case"] for s in starts}
    order = benchmark_sessions.schedule(names, config, next(iter(cases)) if len(cases) == 1 else None)
    count = len(order) * len(names)
    expected = list(range(1, count + 1))
    if (log[-1]["sessions"] != count or [e["session"] for e in log if e["event"] == "released"] != [count]
            or any([e["session"] for e in log if e["event"] == event] != expected
                   for event in ("start", "prepared", "ready", "finished"))):
        raise ValueError("Incomplete session schedule")
    with (dataset or data_file("benchmark_prompts.toml")).open("rb") as file:
        sustained = tomllib.load(file)["sustained_requests"]
    if type(sustained) is not int or sustained < 1:
        raise ValueError("Invalid sustained request count")

    number = 0
    for trial, rotated in order:
        phases = ["warm"] + ["sustained"] * sustained if trial.visible_target else ["quality"]
        for position, name in enumerate(rotated, 1):
            number += 1
            start = starts[number - 1]
            identity = dict(session=number, candidate=name, position=position)
            if (any(start[k] != v for k, v in identity.items())
                    or (start["case"], start["round"]) != (trial.case, trial.round)):
                raise ValueError(f"Unexpected session order at {number}")
            yield trial, identity, phases


def paired(directory, config=None, dataset=None, *, budget_sweep=False):
    """Only compare matching requests. A missing step invalidates the run."""
    log = _read(directory / "sessions.jsonl")
    schedule = list(_schedule(log, config, dataset))
    budgets = log[0].get("budgets")
    if budget_sweep != (budgets is not None):
        raise ValueError("Use benchmark_budgets for a budget sweep and benchmark_report for a fixed budget")
    mode = log[0]["policy"]["cache_mode"]
    rows = {}
    for row in _read(directory / "measurements.jsonl"):
        key = row["session"], row["step"]
        if key in rows:
            raise ValueError(f"Duplicate measurement {key}")
        rows[key] = row
    if (1, 1) not in rows:
        raise ValueError("Missing first measurement")
    if budgets is None:
        budgets = {identity["candidate"]: rows[1, 1]["allowance"] for _, identity, _ in schedule}
    tokenizer = rows[1, 1]["tokenizer"]
    groups = defaultdict(lambda: defaultdict(list))
    deployments, inputs = {}, {}
    for trial, identity, phases in schedule:
        number, name = identity["session"], identity["candidate"]
        expected = asdict(trial)
        for step, phase in enumerate(phases, 1):
            row = rows.pop((number, step), None)
            if row is None or any(row[k] != v for k, v in identity.items()) or row["phase"] != phase:
                raise ValueError(f"Missing or mislabeled measurement at session {number}, step {step}")
            if trial.input_tokens is None:
                expected["input_tokens"] = row["trial"]["input_tokens"]
            key = trial.case, trial.round, step
            prompt = row["prompt_sha256"], expected["input_tokens"]
            if (row["schema"] != 1 or row["trial"] != expected or row["tokenizer"] != tokenizer
                    or row["allowance"] != budgets[name] or row["cache_mode"] != mode
                    or (mode != "natural" and row["cache_state"] != mode)
                    or inputs.setdefault(key, prompt) != prompt):
                raise ValueError(f"Unpaired workload, budget or cache at session {number}, step {step}")
            if row["status"] == "complete" and (row["prompt_tokens"] != expected["input_tokens"]
                                                 or row["visible_tokens"] < (trial.visible_target or 1)):
                raise ValueError(f"Inconsistent token counts at session {number}, step {step}")
            deployment = {k: row[k] for k in ("engine", "version", "manifest_digest", "placement", "mtp")}
            if deployments.setdefault(name, deployment) != deployment:
                raise ValueError(f"Deployment changed for {name}")
            groups[trial.case, phase][name].append(row)
    if rows:
        raise ValueError("Unexpected measurements outside the schedule")
    for name, deployment in deployments.items():
        starts = [e for e in log if e["event"] == "ready" and e["candidate"] == name]
        deployment["startup_median_s"] = _metric(starts, "startup_seconds", median)
    return deployments, budgets, mode, groups


def _metric(rows, field, aggregate):
    values = [r[field] for r in rows]
    if None in values:
        return None
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"Invalid {field}")
    return aggregate(values)


def _p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _summary(rows, control):
    target = rows[0]["trial"]["visible_target"]
    statuses = Counter(r["status"] for r in rows)
    complete = statuses["complete"] == len(rows)
    change = None
    # Each ratio uses the same seed, prompt and position in the conversation.
    if target and all(r["status"] == "complete" and r["memory_status"] == "within_samples"
                      for batch in (rows, control) for r in batch):
        if any(not _metric(batch, "target_seconds", min) for batch in (rows, control)):
            raise ValueError("Missing or zero time to the visible target")
        change = median(r["target_seconds"] / c["target_seconds"] - 1
                        for r, c in zip(rows, control, strict=True))
    return dict(requests=len(rows), completed=statuses["complete"], statuses=statuses,
                memory_unverified=sum(r["memory_status"] != "within_samples" for r in rows),
                visible_target=target, paired_change=change,
                first_answer_median_s=_metric(rows, "first_answer_seconds", median),
                decode_median_tps=_metric(rows, "decode_tps", median),
                target_median_s=_metric(rows, "target_seconds", median) if complete and target else None,
                target_p95_s=_metric(rows, "target_seconds", _p95) if complete and target else None,
                end_to_end_p95_s=_metric(rows, "seconds", _p95),
                gpu_peak_bytes=_metric(rows, "gpu_sampled_peak_bytes", max),
                host_peak_bytes=_metric(rows, "host_combined_peak_bytes", max),
                device_read_bytes=_metric(rows, "device_read_bytes", sum))


def check_comparison(spec, deployments):
    """Use the same definition before launch and when reopening a saved result."""
    if spec["candidates"] != list(deployments) or spec["kind"] not in ("engine", "deployment"):
        raise ValueError("Comparison label disagrees with the recorded sessions")
    if spec["kind"] == "engine":
        runs = list(deployments.values())
        if (len({d["engine"] for d in runs}) != len(runs)
                or any(d[k] != runs[0][k] for d in runs for k in ("manifest_digest", "placement", "mtp"))):
            raise ValueError("Engine comparisons require distinct engines with identical pins and placement")


def report(directory, *, config=None, dataset=None, baseline=None):
    deployments, budgets, mode, groups = paired(directory, config, dataset)
    if baseline is None:
        baseline = next(iter(deployments))
    if baseline not in deployments:
        raise ValueError(f"Unknown baseline {baseline}")
    results = [dict(case=case, phase=phase, candidate=name, **_summary(group[name], group[baseline]))
               for (case, phase), group in groups.items() for name in deployments]
    data = dict(cache_mode=mode, allowance=budgets[baseline], deployments=deployments,
                baseline=baseline, results=results)
    comparison = directory / "comparison.json"
    if comparison.exists():
        spec = json.loads(comparison.read_text())
        check_comparison(spec, deployments)
        if ((spec["vram_gib"] << 30) != data["allowance"]["gpu_bytes"]
                or (spec["ram_gib"] << 30) != data["allowance"]["host_bytes"]):
            raise ValueError("Comparison budgets disagree with the recorded sessions")
        data["comparison"] = spec
    return data


def _show(data):
    def fmt(n, spec=".3f"):
        return "-" if n is None else format(n, spec)

    if comparison := data.get("comparison"):
        print(f"{comparison['name']} | {comparison['kind']} comparison")
    print(f"Baseline {data['baseline']} | {data['cache_mode']} cache | Negative paired change is faster")
    print("First answer and time to the visible token target in seconds. Quality counts indicate completion only.")
    print("No paired change for incomplete answers or unverified memory samples (Mem?). Peaks in GiB.")
    print(f"{'Workload':<21} {'Phase':<9} {'Candidate':<12} {'Done':>7} {'Mem?':>5} "
          f"{'First':>8} {'Target':>7} {'Median':>8} {'p95':>8} {'Paired':>8} {'GPU':>6} {'Host':>6}")
    for r in data["results"]:
        done = f"{r['completed']}/{r['requests']}"
        peaks = [fmt(r[k] / (1 << 30) if r[k] is not None else None, ".2f")
                 for k in ("gpu_peak_bytes", "host_peak_bytes")]
        print(f"{r['case']:<21} {r['phase']:<9} {r['candidate']:<12} {done:>7} "
              f"{r['memory_unverified']:>5} {fmt(r['first_answer_median_s']):>8} "
              f"{r['visible_target'] or '-':>7} {fmt(r['target_median_s']):>8} "
              f"{fmt(r['target_p95_s']):>8} {fmt(r['paired_change'], '+.1%'):>8} "
              f"{peaks[0]:>6} {peaks[1]:>6}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", help="candidate label, defaults to the first candidate in round one")
    parser.add_argument("--config", type=Path, help="original benchmark.toml")
    parser.add_argument("--dataset", type=Path, help="original benchmark_prompts.toml")
    parser.add_argument("--json", action="store_true", help="include deployment, memory and disk metrics")
    args = parser.parse_args(argv)
    try:
        data = report(args.directory, config=args.config, dataset=args.dataset, baseline=args.baseline)
        if args.json:
            print(json.dumps(data, indent=2, allow_nan=False))
        else:
            _show(data)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
