"""Sample replies of the base model for the eligible APPS problems (design §7.1)."""

import argparse
import json
import pathlib
import random

import yaml

from nacre import cost, gen, job, pilot, serve
from nacre.data import apps
from nacre.execute import REPO_ROOT

RUN_ID = "sample"
REHEARSAL_PROBLEMS = 12


def eligible_problems(config: dict) -> list[apps.AppsProblem]:
    """The problems of data/splits/apps_eligible.json, in the order of that list."""
    listing = json.loads((REPO_ROOT / "data" / "splits" / "apps_eligible.json").read_text())
    wanted = [entry["problem_id"] for entry in listing["problems"]]
    wanted_ids = set(wanted)
    raw_path = REPO_ROOT / "data" / "raw" / "apps" / config["data"]["apps"]["files"][0]
    found = {
        problem.problem_id: problem
        for problem in apps.read_problems(raw_path)
        if problem.problem_id in wanted_ids
    }
    return [found[problem_id] for problem_id in wanted]


def trial_problems(problems: list[apps.AppsProblem], count: int, seed: int) -> list:
    """A random subset for the trial, in the order of the full list."""
    chosen = set(random.Random(seed).sample(range(len(problems)), min(count, len(problems))))
    return [problem for index, problem in enumerate(problems) if index in chosen]


def run(config: dict, session: pathlib.Path, problems: list[apps.AppsProblem]) -> None:
    train = config["sampling"]["train"]
    spec = job.JobSpec(
        run_id=RUN_ID,
        split="apps",
        model=serve.BASE_MODEL_NAME,
        group="train",
        seed=train["seed"],
        sampling=gen.Sampling(
            samples=train["n"],
            temperature=train["temperature"],
            top_p=train["top_p"],
            max_tokens=train["max_tokens"],
        ),
        concurrent_sequences=config["serving"]["concurrent_sequences"],
    )
    # The same server shape as every other timed job: LoRA enabled, base model asked.
    smoke_adapter = REPO_ROOT / "adapters" / "smoke"
    adapters = {"smoke": smoke_adapter} if smoke_adapter.exists() else {}
    (session / "env.txt").write_text(pilot.environment(adapters))
    with serve.Server(config, adapters, session / "serve.log") as server:
        settings = {
            "config": config,
            "server_command": server.recorded_command(),
            "cache_config": cost.cache_config(cost.read_metrics(server.base_url)),
        }
        job.sample(server.base_url, spec, problems, session / RUN_ID, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument("--trial", action="store_true", help="design §12's random subset only")
    parser.add_argument("--rehearsal", action="store_true", help="a dozen problems; code check")
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session)
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    if not arguments.rehearsal and not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    problems = eligible_problems(config)
    distill = config["distill"]
    if arguments.rehearsal:
        problems = trial_problems(problems, REHEARSAL_PROBLEMS, distill["trial_seed"])
    elif arguments.trial:
        problems = trial_problems(problems, distill["trial_problems"], distill["trial_seed"])
    session.mkdir(parents=True, exist_ok=True)
    run(config, session, problems)


if __name__ == "__main__":
    main()
