"""The test split: every cell of model x sampling x seed is run once (design §4.4, §11)."""

import argparse
import datetime
import json
import os
import pathlib
import subprocess

import yaml

from nacre import cost, freeze, gen, job, pilot, serve
from nacre.data import lcb
from nacre.execute import REPO_ROOT

REGISTRY_PATH = REPO_ROOT / "runs" / "test_registry.json"
# Nothing under these may differ from the tagged commit. Files added after it are not looked at.
FROZEN_PATHS = ("configs", "nacre", "data/splits", "requirements.txt")
NOT_STARTED, IN_PROGRESS, DONE = "not_started", "in_progress", "done"
# A cost job sends other request seeds than the scored job of its seed.
COST_SEED_OFFSET = 100


def plan(frozen: dict, split: str) -> list[pilot.Planned]:
    """Every job in the order it runs: seed by seed, with the models' order reversed for every
    other seed, so that no model is always sampled first.

    A cost job sends the problems several times and is not scored; it is planned only when a
    single-sample job of test size does not keep the GPU full.
    """
    sampling, test = frozen["sampling"], frozen["test"]
    sequences = frozen["serving"]["concurrent_sequences"]

    def spec(run_id: str, model: str, group: str, seed: int, scored: bool) -> job.JobSpec:
        shape = sampling[group]
        return job.JobSpec(
            run_id=run_id,
            split=split if scored else f"{split}-timing",
            model=model,
            group=group,
            seed=seed,
            sampling=gen.Sampling(
                samples=shape["n"],
                temperature=shape["temperature"],
                top_p=shape["top_p"],
                max_tokens=shape["max_tokens"],
            ),
            concurrent_sequences=sequences[group],
        )

    planned = []
    for position, seed in enumerate(sampling["seeds"]):
        for model in test["models"][:: -1 if position % 2 else 1]:
            planned += [
                pilot.Planned(spec(f"{model}-{group}-s{seed}", model, group, seed, True), 1, True)
                for group in ("single", "multi")
            ]
            if test["single_cost"] == "timing":
                cost_spec = spec(
                    f"{model}-cost-s{seed}", model, "single", COST_SEED_OFFSET + seed, False
                )
                planned.append(pilot.Planned(cost_spec, test["cost_passes"], False))
    return planned


def changed_since_freeze(repository: pathlib.Path) -> list[str]:
    """Frozen files whose working copy differs from the tagged commit."""
    in_tag = subprocess.run(
        ["git", "cat-file", "-e", f"{freeze.TAG}:configs/frozen.yaml"],
        capture_output=True,
        cwd=repository,
    )
    if in_tag.returncode != 0:
        raise SystemExit(f"no commit tagged `{freeze.TAG}` holds configs/frozen.yaml")
    changed = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=MDRT", freeze.TAG, "--", *FROZEN_PATHS],
        capture_output=True,
        text=True,
        check=True,
        cwd=repository,
    )
    return changed.stdout.split()


def check_inputs(
    frozen: dict, adapters_directory: pathlib.Path, splits_directory: pathlib.Path
) -> None:
    """The adapters and the problem list on disk are the ones that were frozen."""
    for name, record in frozen["adapters"].items():
        weights = adapters_directory / name / "adapter_model.safetensors"
        if freeze.sha256(weights) != record["sha256"]:
            raise SystemExit(f"adapters/{name} is not the adapter that was frozen")
    listed = frozen["pinned"]["splits"]["lcb_test.json"]
    if freeze.sha256(splits_directory / "lcb_test.json") != listed:
        raise SystemExit("data/splits/lcb_test.json is not the list that was frozen")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: pathlib.Path, value) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(partial, path)


def run(
    frozen: dict,
    session: pathlib.Path,
    problems: list[lcb.LcbProblem],
    adapters: dict[str, pathlib.Path],
    split: str,
    registry_path: pathlib.Path,
) -> None:
    """Run what the registry does not show as done. A cell that was interrupted goes on from
    its saved replies; a cell that is done is never run again."""
    planned = plan(frozen, split)
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    for item in planned:
        entry = registry.setdefault(
            item.spec.run_id, {"state": NOT_STARTED, "run": None, "started": None, "finished": None}
        )
        if entry["run"] not in (None, f"{session.name}/{item.spec.run_id}"):
            raise SystemExit(f"{item.spec.run_id} was started as {entry['run']}; a cell runs once")
    todo = [item for item in planned if registry[item.spec.run_id]["state"] != DONE]
    if not todo:
        raise SystemExit("every cell of the test split is done; none is run again")

    def mark(run_id: str, state: str) -> None:
        entry = registry[run_id]
        entry["state"] = state
        if entry["started"] is None:
            entry.update(run=f"{session.name}/{run_id}", started=_now())
        if state == DONE:
            entry["finished"] = _now()
        _write_json(registry_path, registry)

    # A session that is resumed adds a block for its new start.
    with open(session / "env.txt", "a") as handle:
        handle.write(pilot.environment(adapters))
    jobs = [
        {"run_id": item.spec.run_id, "passes": item.passes, "scored": item.scored}
        for item in planned
    ]
    _write_json(session / "jobs.json", jobs)
    unsampled = [
        item for item in todo if not (session / item.spec.run_id / "responses.jsonl").exists()
    ]
    if unsampled:
        with serve.Server(frozen, adapters, session / "serve.log") as server:
            settings = {
                "config": frozen,
                "server_command": server.recorded_command(),
                "cache_config": cost.cache_config(cost.read_metrics(server.base_url)),
            }
            for item in unsampled:
                mark(item.spec.run_id, IN_PROGRESS)
                job.sample(
                    server.base_url,
                    item.spec,
                    problems * item.passes,
                    session / item.spec.run_id,
                    {**settings, "passes": item.passes},
                )
    # Scoring is CPU work; it starts only after the last timed job has ended.
    execution = frozen["execution"]
    for item in todo:
        if item.scored:
            job.evaluate(
                session / item.spec.run_id,
                problems,
                execution["timeout_seconds"],
                execution["workers"],
            )
        mark(item.spec.run_id, DONE)
        print(f"{_now()} done: {item.spec.run_id}", flush=True)
    scored = [item.spec.run_id for item in planned if item.scored]
    pilot.check_agreement(session, scored, problems, execution)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of the test session")
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="problems from before the cut-off date and the rehearsal adapter; code check only",
    )
    arguments = parser.parse_args()
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    session = pathlib.Path(arguments.session)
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
        # One small adapter stands in for all; a rehearsal has its own registry.
        adapters = {name: adapters_directory / "rehearsal" for name in frozen["adapters"]}
        split, registry_path = "rehearsal", session / "test_registry.json"
    else:
        if not (session / "predictions.md").exists():
            raise SystemExit(f"write {session / 'predictions.md'} before the run")
        changed = changed_since_freeze(REPO_ROOT)
        if changed:
            raise SystemExit("changed since the freeze: " + ", ".join(changed))
        check_inputs(frozen, adapters_directory, splits_directory)
        problems = lcb.read_split(splits_directory, raw_directory, source["files"], "test")
        adapters = {name: adapters_directory / name for name in frozen["adapters"]}
        split, registry_path = "test", REGISTRY_PATH
    session.mkdir(parents=True, exist_ok=True)
    run(frozen, session, problems, adapters, split, registry_path)


if __name__ == "__main__":
    main()
