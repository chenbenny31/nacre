"""Write configs/frozen.yaml, the one file the test split is run from (design §12)."""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import subprocess

import yaml

from nacre import align, cost, eval_dev_summary, pilot_summary
from nacre.eval_dev import DISTILLED
from nacre.execute import REPO_ROOT
from nacre.pilot_summary import read_jsonl

FROZEN_PATH = REPO_ROOT / "configs" / "frozen.yaml"
TAG = "frozen"
PACKAGES = ("vllm", "torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets")
SPLIT_FILES = ("lcb_dev.json", "lcb_test.json", "lcb_latency.json", "apps_eligible.json")
HEADER = (
    "# Written by `python -m nacre.freeze` on {date}. Do not edit.\n"
    "# The test split is run from this file only, at the commit tagged `frozen` (design §12).\n"
)


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_record(
    name: str, role: str, training_sessions: list[pathlib.Path], adapters_directory: pathlib.Path
) -> dict:
    """An adapter's hash and training settings, taken from the session that trained it."""
    records = [session / f"train-{name}" / "train.json" for session in training_sessions]
    records = [path for path in records if path.exists()]
    if len(records) != 1:
        raise SystemExit(f"{name}: {len(records)} training records in the sessions given, not 1")
    record = json.loads(records[0].read_text())
    found = sha256(adapters_directory / name / "adapter_model.safetensors")
    if found != record["adapter_sha256"]:
        raise SystemExit(f"adapters/{name} is not the adapter that {records[0].parent} trained")
    return {
        "role": role,
        "sha256": found,
        "trained_in": records[0].parent.parent.name,
        "data": record["data"],
        "train_seconds": record["train_seconds"],
        "training": record["training"],
    }


def choices(found: eval_dev_summary.Decisions, timing: dict, blocking: dict[str, int]) -> dict:
    """What the dev and timing sessions fix for the test split, or the reason not to freeze."""
    if not found.kept:
        raise SystemExit("the distilled model is below the keep margin on dev (design §7.4)")
    for session_name, differences in blocking.items():
        if differences:
            raise SystemExit(f"{session_name}: the evaluators differ on {differences} samples")
    if timing["missed_readings"]:
        raise SystemExit("a timing job missed readings; read its summary and decide by hand")
    if timing["single"] is None or timing["multi"] is None:
        raise SystemExit("the timing session chose no concurrency for one kind of job")
    if timing["fill_ratio"] is None:
        raise SystemExit("the timing session has no one-pass job at the chosen concurrency")
    return {
        "multi_temperature": found.temperature,
        "concurrent_sequences": {"single": timing["single"], "multi": timing["multi"]},
        # A job of test size that is not as full as a long one does not give the cost.
        "single_cost": "timing" if pilot_summary.fill_differs(timing["fill_ratio"]) else "scored",
    }


def frozen(
    config: dict,
    pilot_session: pathlib.Path,
    eval_dev_session: pathlib.Path,
    timing_session: pathlib.Path,
    distill_session: pathlib.Path,
    training_sessions: list[pathlib.Path],
    adapters_directory: pathlib.Path,
    splits_directory: pathlib.Path,
) -> dict:
    found = eval_dev_summary.decisions(eval_dev_session, pilot_session)
    timing = pilot_summary.timing_choices(timing_session)
    blocking = {
        session.name: align.blocking(read_jsonl(session / "comparisons.jsonl"))
        for session in (pilot_session, eval_dev_session)
    }
    chosen = choices(found, timing, blocking)
    sampling, serving = config["sampling"], config["serving"]
    multi = {key: value for key, value in sampling["multi"].items() if key != "temperatures"}
    adapters = {
        name: adapter_record(name, role, [distill_session, *training_sessions], adapters_directory)
        for name, role in config["test"]["adapters"].items()
    }
    distill = json.loads((distill_session / "distill.json").read_text())
    [first_job, *_] = json.loads((timing_session / "jobs.json").read_text())
    cache = json.loads((timing_session / first_job["run_id"] / "config.json").read_text())[
        "cache_config"
    ]
    eligible = json.loads((splits_directory / "apps_eligible.json").read_text())
    return {
        "model": config["model"],
        "data": {"lcb": config["data"]["lcb"]},
        "lcb_runner": config["lcb_runner"],
        "sampling": {
            "single": sampling["single"],
            "multi": {**multi, "temperature": chosen["multi_temperature"]},
            "seeds": sampling["seeds"],
        },
        "execution": config["execution"],
        "serving": {
            "port": serving["port"],
            "gpu_memory_utilization": serving["gpu_memory_utilization"],
            "kv_cache_memory_bytes": serving["kv_cache_memory_bytes"],
            "concurrent_sequences": chosen["concurrent_sequences"],
        },
        # The server reads the LoRA rank here; each adapter's own settings are under adapters.
        "training": config["training"],
        "test": {
            "models": ["base", *adapters],
            "single_cost": chosen["single_cost"],
            "cost_passes": config["pilot"]["single_passes"],
            "latency_seed": config["test"]["latency_seed"],
        },
        "adapters": adapters,
        # Design §8.3. The control's training is not part of C, and nothing was retrained.
        "one_time_cost": {
            "sample_seconds": distill["sample_seconds"],
            "filter_seconds": distill["filter_seconds"],
            "train_seconds": adapters[DISTILLED]["train_seconds"],
            "dev_seconds": round(found.dev_seconds, 3),
            "retry_seconds": 0.0,
        },
        "decided_from": {
            "pilot": pilot_session.name,
            "eval_dev": eval_dev_session.name,
            "timing": timing_session.name,
            "distill": distill_session.name,
            "dev_pass_rate": {
                "base": round(found.base_rate, 4),
                "distilled": round(found.distilled_rate, 4),
                "control": round(found.control_rate, 4),
            },
            "short_to_long_seconds_per_request": round(timing["fill_ratio"], 3),
            "prefix_caching": cache["enable_prefix_caching"],
            "kv_cache_size_tokens": int(cache["kv_cache_size_tokens"]),
            "apps_min_tests": eligible["rule"]["min_tests"],
        },
        "pinned": {
            "splits": {name: sha256(splits_directory / name) for name in SPLIT_FILES},
            "requirements_sha256": sha256(REPO_ROOT / "requirements.txt"),
            "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
            "server_metrics": sorted(
                {*cost.COUNTERS.values(), *cost.GAUGES.values(), *cost.HISTOGRAMS.values()}
            ),
        },
    }


def render(values: dict, date: datetime.date) -> str:
    body = yaml.safe_dump(values, sort_keys=False, allow_unicode=True, width=100)
    return HEADER.format(date=date.isoformat()) + "\n" + body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--pilot-session", required=True, type=pathlib.Path)
    parser.add_argument("--eval-dev-session", required=True, type=pathlib.Path)
    parser.add_argument("--timing-session", required=True, type=pathlib.Path)
    parser.add_argument("--distill-session", required=True, type=pathlib.Path)
    parser.add_argument(
        "--training-session",
        action="append",
        default=[],
        type=pathlib.Path,
        help="another session that trained an adapter of the test split",
    )
    arguments = parser.parse_args()
    tagged = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}"],
        capture_output=True,
        cwd=REPO_ROOT,
    )
    if tagged.returncode == 0:
        raise SystemExit(f"a commit is tagged `{TAG}` already; the freeze is written once")
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    values = frozen(
        config,
        arguments.pilot_session,
        arguments.eval_dev_session,
        arguments.timing_session,
        arguments.distill_session,
        arguments.training_session,
        REPO_ROOT / "adapters",
        REPO_ROOT / "data" / "splits",
    )
    text = render(values, datetime.date.today())
    FROZEN_PATH.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
