"""Dev evaluation of the trained adapters: the keep check and T8 (design §7.4, §5.2)."""

import argparse
import datetime
import json
import pathlib

import yaml

from nacre import cost, gen, job, pilot, serve
from nacre.data import lcb
from nacre.execute import REPO_ROOT

DISTILLED, CONTROL = "distilled", "ctrl"


def plan(config: dict, split: str) -> list[job.JobSpec]:
    """Every dev job after training. The pilot holds the base model's seed-1 jobs already."""
    sampling, full = config["sampling"], config["serving"]["concurrent_sequences"]
    seeds = sampling["seeds"]

    def spec(model: str, group: str, seed: int, temperature: float, label: str) -> job.JobSpec:
        shape = sampling[group]
        return job.JobSpec(
            run_id=f"{model}-{group}-{label}",
            split=split,
            model=model,
            group=group,
            seed=seed,
            sampling=gen.Sampling(
                samples=shape["n"],
                temperature=temperature,
                top_p=shape["top_p"],
                max_tokens=shape["max_tokens"],
            ),
            concurrent_sequences=full,
        )

    single_temperature = sampling["single"]["temperature"]
    planned = [
        spec(serve.BASE_MODEL_NAME, "single", seed, single_temperature, f"s{seed}")
        for seed in seeds[1:]
    ]
    for model in (DISTILLED, CONTROL):
        planned += [
            spec(model, "single", seed, single_temperature, f"s{seed}") for seed in seeds
        ]
    # T8 is chosen from the base and the distilled model only, so the control needs no sweep.
    planned += [
        spec(DISTILLED, "multi", seeds[0], temperature, f"t{temperature}")
        for temperature in sampling["multi"]["temperatures"]
    ]
    return planned


def run(
    config: dict,
    session: pathlib.Path,
    problems: list[lcb.LcbProblem],
    adapters: dict[str, pathlib.Path],
    split: str,
) -> None:
    planned = plan(config, split)
    (session / "env.txt").write_text(pilot.environment(adapters))
    jobs = [{"run_id": spec.run_id, "passes": 1, "scored": True} for spec in planned]
    (session / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
    with serve.Server(config, adapters, session / "serve.log") as server:
        settings = {
            "config": config,
            "server_command": server.recorded_command(),
            "cache_config": cost.cache_config(cost.read_metrics(server.base_url)),
        }
        for spec in planned:
            job.sample(server.base_url, spec, problems, session / spec.run_id, settings)
    execution = config["execution"]
    for spec in planned:
        job.evaluate(
            session / spec.run_id, problems, execution["timeout_seconds"], execution["workers"]
        )
    pilot.check_agreement(session, [spec.run_id for spec in planned], problems, execution)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="problems from before the cut-off date and the rehearsal adapter; code check only",
    )
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session)
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    source = config["data"]["lcb"]
    raw_directory = REPO_ROOT / "data" / "raw" / "lcb"
    adapters_directory = REPO_ROOT / "adapters"
    if arguments.rehearsal:
        problems = lcb.latest_before(
            lcb.read_problems(raw_directory, source["files"]),
            datetime.datetime.fromisoformat(source["min_contest_date"]),
            pilot.REHEARSAL_PROBLEMS_PER_STYLE,
        )
        # One small adapter stands in for both; a rehearsal only checks that the jobs run.
        adapters = {name: adapters_directory / "rehearsal" for name in (DISTILLED, CONTROL)}
        split = "rehearsal"
    else:
        if not (session / "predictions.md").exists():
            raise SystemExit(f"write {session / 'predictions.md'} before the run")
        splits_directory = REPO_ROOT / "data" / "splits"
        problems = lcb.read_split(splits_directory, raw_directory, source["files"], "dev")
        adapters = {name: adapters_directory / name for name in (DISTILLED, CONTROL)}
        split = "dev"
    session.mkdir(parents=True, exist_ok=True)
    run(config, session, problems, adapters, split)


if __name__ == "__main__":
    main()
