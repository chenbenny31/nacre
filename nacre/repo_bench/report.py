"""Cost and quality of sequential repository requests, live or from stored results."""

import csv
import json
import math
import statistics
from pathlib import Path

from nacre.repo_bench import compare

# Same pooled thresholds as the repo audit. Small runs still give timing and counts.
MIN_TASKS = 30
MIN_COMMITS = 15
FIELDS = (
    "task", "repo", "commit", "arm", "sample", "finish_reason", "prompt_tokens",
    "completion_tokens", "seconds", "first_token_seconds", "first_answer_seconds",
    "has_code", "passed", "grading_seconds",
)


def read_rows(path: Path) -> list[dict]:
    """Also accepts the phase 2 CSV, which did not time test execution."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(FIELDS[:-1]) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks columns {', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            try:
                if not all(row[k] for k in ("task", "repo", "commit", "arm", "finish_reason")):
                    raise ValueError("incomplete row")
                for key in ("passed", "has_code"):
                    row[key] = {"True": True, "False": False}[row[key]]
                for key in ("sample", "prompt_tokens", "completion_tokens"):
                    if key != "sample" and row[key] == "":
                        row[key] = None
                    else:
                        row[key] = int(row[key])
                        if row[key] < 0:
                            raise ValueError(f"negative {key}")
                for key in ("seconds", "first_token_seconds", "first_answer_seconds",
                            "grading_seconds"):
                    if key != "seconds" and row.get(key) in ("", None):
                        row[key] = None
                    else:
                        row[key] = float(row[key])
                        if not math.isfinite(row[key]) or row[key] < 0:
                            raise ValueError(f"invalid {key}")
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid benchmark result at {path}:{reader.line_num}") from exc
            rows.append(row)
        return rows


def checked_keys(rows: list[dict], settings: dict, *, partial: bool = False) -> set:
    """Only complete, balanced rounds can be reported. Never count retries twice."""
    keys = {(r["task"], r["arm"], r["sample"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate task, arm and sample in benchmark results")
    if not rows and not partial:
        raise ValueError("No benchmark results to report")
    tasks = set(settings.get("tasks", [r["task"] for r in rows]))
    arms = set(settings.get("arms", [r["arm"] for r in rows]))
    samples = settings.get("samples", max((r["sample"] for r in rows), default=-1) + 1)
    if any(t not in tasks or a not in arms or not 0 <= i < samples for t, a, i in keys):
        raise ValueError("Results do not match this benchmark's settings")
    if not partial and len(keys) != len(tasks) * len(arms) * samples:
        raise ValueError("Incomplete benchmark. Resume the run before reporting it.")
    if len({(r["task"], r["repo"], r["commit"]) for r in rows}) > len(tasks):
        raise ValueError("Task identifiers refer to inconsistent commits")
    return keys


def _median(values):
    return statistics.median(values) if values else None


def _bounds(values: list[tuple[str, str, float]]) -> dict:
    result = compare.bootstrap(values)
    return dict(estimate=result.estimate, low=result.low, high=result.high)


def _metrics(group: list[dict], dedicated_gpu: bool) -> dict:
    # Each row is one request with one sample. Charge all failures and truncations.
    times = sorted(r["seconds"] for r in group)
    seconds = math.fsum(times)
    n = len(group)
    passed = sum(r["passed"] for r in group)
    decode = [(r["completion_tokens"] - 1) / (r["seconds"] - r["first_token_seconds"])
              for r in group if r["first_token_seconds"] is not None
              and r["seconds"] > r["first_token_seconds"] and (r["completion_tokens"] or 0) > 1]
    grading = [r.get("grading_seconds") for r in group]
    tokens = [r["completion_tokens"] for r in group]
    return dict(
        requests=n, passed=passed, generation_seconds=seconds,
        mean_seconds=seconds / n, median_seconds=statistics.median(times),
        p95_seconds=times[math.ceil(0.95 * n) - 1],
        seconds_per_pass=seconds / passed if passed else None,
        # A dedicated single GPU is billed for elapsed generation time even during CPU offload.
        gpu_seconds_per_request=seconds / n if dedicated_gpu else None,
        gpu_seconds_per_pass=seconds / passed if dedicated_gpu and passed else None,
        grading_seconds=math.fsum(grading) if None not in grading else None,
        median_first_token_seconds=_median([r["first_token_seconds"] for r in group
                                           if r["first_token_seconds"] is not None
                                           and r["sample"] == 0]),
        median_first_answer_seconds=_median([r["first_answer_seconds"] for r in group
                                            if r["first_answer_seconds"] is not None]),
        mean_output_tokens=statistics.mean(tokens) if None not in tokens else None,
        median_decode_tokens_per_second=_median(decode),
        truncated=sum(r["finish_reason"] == "length" for r in group),
        no_code=sum(not r["has_code"] for r in group),
    )


def summarize(rows: list[dict], settings: dict, dedicated_gpu: bool = False) -> dict:
    checked_keys(rows, settings)
    arms = tuple(sorted({r["arm"] for r in rows}))
    rates = compare.task_rates(rows, arms)
    commits = len({(r["repo"], r["commit"]) for r in rows})
    enough = len(rates) >= MIN_TASKS and commits >= MIN_COMMITS
    result = dict(tasks=len(rates), commits=commits, samples=len(rows) // len(rates) // len(arms),
                  enough_tests=enough, dedicated_gpu=dedicated_gpu, arms={})
    for arm in arms:
        metrics = _metrics([r for r in rows if r["arm"] == arm], dedicated_gpu)
        metrics["pass_at_1"] = _bounds([(r["repo"], r["commit"], r[arm])
                                        for r in rates.values()]) if enough else None
        result["arms"][arm] = metrics
    if enough and set(arms) == {"direct", "retrieval"}:
        result["retrieval_minus_direct"] = _bounds([
            (r["repo"], r["commit"], r["retrieval"] - r["direct"]) for r in rates.values()])
    return result


def from_run(directory: Path, dedicated_gpu: bool = False) -> dict:
    settings = directory / "settings.json"
    config = json.loads(settings.read_text()) if settings.exists() else {}
    result = summarize(read_rows(directory / "results.csv"), config, dedicated_gpu)
    meters = directory / "meters.json"
    if meters.exists():
        data = json.loads(meters.read_text())
        result["meters"] = {k: data.get(k) for k in ("gpu_sampled_peak_bytes", "host_peak_bytes",
                                                     "host_combined_peak_bytes")}
    return result


def _num(value, unit="s"):
    return "n/a" if value is None else f"{value:,.2f}{unit}"


def render(result: dict) -> str:
    lines = [f"{result['tasks']} tasks across {result['commits']} commits  |  "
             f"{result['samples']} sample(s) per task and strategy"]
    if not result["enough_tests"]:
        lines.append(f"Preview only — not enough tests to decide "
                     f"(need {MIN_TASKS} tasks across {MIN_COMMITS} commits).")
    for arm, m in result["arms"].items():
        n = m["requests"]
        score = f"{arm}  |  {m['passed']}/{n} passed"
        if ci := m["pass_at_1"]:
            score += (f"  |  pass@1 {ci['estimate']:.1%} "
                      f"(95% CI {ci['low']:.1%} to {ci['high']:.1%})")
        lines += [
            "", score,
            f"  Generation    {_num(m['mean_seconds'])} mean   "
            f"{_num(m['median_seconds'])} p50   {_num(m['p95_seconds'])} p95   "
            f"{_num(m['generation_seconds'] / 3600, ' h')} total",
            f"  Median wait   {_num(m['median_first_token_seconds'])} to first token   "
            f"{_num(m['median_first_answer_seconds'])} to first answer token",
        ]
        if result["dedicated_gpu"]:
            lines.append(f"  GPU time      {_num(m['gpu_seconds_per_request'])}/request   "
                         f"{_num(m['gpu_seconds_per_pass'])}/pass")
        else:
            lines.append(f"  Generation    {_num(m['seconds_per_pass'])} per pass")
        lines += [
            f"  Quality       {m['truncated']}/{n} truncated   {m['no_code']}/{n} without code",
            f"  Diagnostics   {_num(m['mean_output_tokens'], '')} mean output tokens   "
            f"{_num(m['median_decode_tokens_per_second'], ' tok/s')} median decode",
        ]
        if m["grading_seconds"] is not None:
            lines.append(f"  Grading       {_num(m['grading_seconds'])} total, timed separately")
    if diff := result.get("retrieval_minus_direct"):
        lines += ["", f"Retrieval minus direct  {100 * diff['estimate']:+.1f} pp "
                  f"(95% CI {100 * diff['low']:+.1f} to {100 * diff['high']:+.1f})"]
    if meters := result.get("meters"):
        def gib(key):
            value = meters.get(key)
            return _num(value / 2**30 if value is not None else None, " GiB")
        lines += ["", f"Recorded server peaks  GPU {gib('gpu_sampled_peak_bytes')}   "
                  f"host {gib('host_peak_bytes')}   with mapped files "
                  f"{gib('host_combined_peak_bytes')}"]
    lines += ["", "Generation time includes failed replies and excludes setup and grading."]
    if result["dedicated_gpu"]:
        lines.append("GPU time assumes one dedicated GPU for each sequential request.")
    return "\n".join(lines)
