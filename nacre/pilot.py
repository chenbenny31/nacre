"""The pilot on dev: four scored jobs, then rounds of timing jobs (design §12)."""

import argparse
import dataclasses
import datetime
import importlib.metadata
import json
import pathlib
import platform
import subprocess

import yaml

from nacre import align, cost, gen, job, serve
from nacre.data import lcb
from nacre.execute import REPO_ROOT

REHEARSAL_PROBLEMS_PER_STYLE = 6
REHEARSAL_ROUNDS = 2


@dataclasses.dataclass(frozen=True)
class Planned:
    spec: job.JobSpec
    # How many times the problem list is sent; a timing job sends it several times.
    passes: int
    scored: bool


TIMING_SPLIT = "timing"


def plan(config: dict, split: str, timing_only: bool = False) -> list[Planned]:
    """Every job of the pilot, in the order it runs. Scored jobs are of the given split.

    A timing-only session repeats the timing rounds under a new serving condition and
    leaves the scored jobs, whose replies are already on record, alone.
    """
    sampling, serving, pilot = config["sampling"], config["serving"], config["pilot"]
    full = serving["concurrent_sequences"]
    single = gen.Sampling(
        samples=sampling["single"]["n"],
        temperature=sampling["single"]["temperature"],
        top_p=sampling["single"]["top_p"],
        max_tokens=sampling["single"]["max_tokens"],
    )

    def multi(temperature: float) -> gen.Sampling:
        return gen.Sampling(
            samples=sampling["multi"]["n"],
            temperature=temperature,
            top_p=sampling["multi"]["top_p"],
            max_tokens=sampling["multi"]["max_tokens"],
        )

    def spec(
        run_id: str,
        shape: gen.Sampling,
        seed: int,
        concurrent_sequences: int,
        scored: bool,
        passes: int = 1,
    ) -> Planned:
        job_spec = job.JobSpec(
            run_id=run_id,
            split=split if scored else TIMING_SPLIT,
            model=serve.BASE_MODEL_NAME,
            group="single" if shape.samples == 1 else "multi",
            seed=seed,
            sampling=shape,
            concurrent_sequences=concurrent_sequences,
        )
        return Planned(job_spec, passes, scored)

    planned = [spec("s0", single, pilot["seed"], full, True)]
    planned += [
        spec(f"s1-t{temperature}", multi(temperature), pilot["seed"], full, True)
        for temperature in sampling["multi"]["temperatures"]
    ]
    for round_number in range(1, pilot["timing_rounds"] + 1):
        # One seed per round: the jobs of a round send the same requests, and no scored one.
        seed = 100 + round_number
        name = f"r{round_number}"
        sweep_shape = multi(pilot["multi_temperature"])
        # A one-pass job is as short as a single-sample job on test. It runs at every point,
        # so it is compared with the several-pass job of the same concurrency.
        timing = [
            spec(f"{name}-once-c{sequences}", single, seed, sequences, False)
            for sequences in pilot["single_concurrency"]
        ]
        passes = pilot["single_passes"]
        timing += [
            spec(f"{name}-single-c{sequences}", single, seed, sequences, False, passes)
            for sequences in pilot["single_concurrency"]
        ]
        timing += [
            spec(f"{name}-multi-c{sequences}", sweep_shape, seed, sequences, False)
            for sequences in serving["concurrency_sweep"]
        ]
        # The order reverses every round, so no job is always early or always late.
        planned += timing if round_number % 2 else timing[::-1]
    return [item for item in planned if not (timing_only and item.scored)]


def _output(command: list[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT)
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def environment(adapters: dict) -> str:
    """What the session ran on. No host or user name: the file may be published."""
    now = datetime.datetime.now(datetime.timezone.utc)
    changed = _output(["git", "status", "--porcelain", "--untracked-files=no"])
    if changed != "unavailable":
        changed = str(len(changed.splitlines()))
    gpu_fields = "name,driver_version,memory.total,memory.used"
    lines = [
        f"time_utc: {now.isoformat(timespec='seconds')}",
        f"commit: {_output(['git', 'rev-parse', 'HEAD'])}",
        f"tracked_files_changed: {changed}",
        f"python: {platform.python_version()}",
        f"kernel: {platform.release()}",
        # memory.used here is what the desktop holds before the server starts.
        f"gpu: {_output(['nvidia-smi', f'--query-gpu={gpu_fields}', '--format=csv,noheader'])}",
        f"served_adapters: {', '.join(adapters) or 'none'}",
    ]
    lines += [
        f"{package}: {importlib.metadata.version(package)}"
        for package in ("vllm", "torch", "transformers")
    ]
    return "\n".join(lines) + "\n"


def check_agreement(
    session: pathlib.Path, run_ids: list[str], problems: list[lcb.LcbProblem], execution: dict
) -> None:
    """Both evaluators have run in the scored jobs; a sample they differ on runs once more."""
    all_tests = {}
    items, first_run = [], []
    for run_id in run_ids:
        with open(session / run_id / "samples.jsonl") as handle:
            samples = [json.loads(line) for line in handle]
        samples = [sample for sample in samples if sample["code"] is not None]
        first_run += align.saved_rows(samples)
        for sample in samples:
            problem_id = sample["problem_id"]
            if problem_id not in all_tests:
                [problem] = [one for one in problems if one.problem_id == problem_id]
                all_tests[problem_id] = (*problem.public_tests, *problem.private_tests())
            items.append(
                align.Item(align.sample_identifier(sample), sample["code"], all_tests[problem_id])
            )
    rows = align.check(
        items, execution["timeout_seconds"], execution["workers"], first_run=first_run
    )
    (session / "comparisons.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def run(
    config: dict,
    session: pathlib.Path,
    problems: list[lcb.LcbProblem],
    timing_problems: list[lcb.LcbProblem],
    split: str,
    timing_only: bool = False,
) -> None:
    """Scored jobs sample `problems`; timing jobs sample `timing_problems` and are not scored."""
    planned = plan(config, split, timing_only)
    # The test runs will serve adapters, so the pilot's server has LoRA enabled as well.
    smoke_adapter = REPO_ROOT / "adapters" / "smoke"
    adapters = {"smoke": smoke_adapter} if smoke_adapter.exists() else {}
    (session / "env.txt").write_text(environment(adapters))
    jobs = [
        {"run_id": item.spec.run_id, "passes": item.passes, "scored": item.scored}
        for item in planned
    ]
    (session / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
    with serve.Server(config, adapters, session / "serve.log") as server:
        settings = {
            "config": config,
            "server_command": server.recorded_command(),
            "cache_config": cost.cache_config(cost.read_metrics(server.base_url)),
        }
        for item in planned:
            job.sample(
                server.base_url,
                item.spec,
                (problems if item.scored else timing_problems) * item.passes,
                session / item.spec.run_id,
                {**settings, "passes": item.passes},
            )
    # Scoring is CPU work; it starts only after the last timed job has ended.
    execution = config["execution"]
    scored = [item.spec.run_id for item in planned if item.scored]
    for run_id in scored:
        job.evaluate(
            session / run_id, problems, execution["timeout_seconds"], execution["workers"]
        )
    if scored:
        check_agreement(session, scored, problems, execution)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--session", required=True, help="directory of this pilot session")
    parser.add_argument(
        "--timing-only", action="store_true", help="the timing rounds without the scored jobs"
    )
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="problems from before the cut-off date and fewer rounds; checks the code only",
    )
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session)
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    source = config["data"]["lcb"]
    raw_directory = REPO_ROOT / "data" / "raw" / "lcb"
    if arguments.rehearsal:
        config["pilot"]["timing_rounds"] = REHEARSAL_ROUNDS
        config["pilot"]["timing_problems_per_style"] = REHEARSAL_PROBLEMS_PER_STYLE
    elif not (session / "predictions.md").exists():
        raise SystemExit(f"write {session / 'predictions.md'} before the run")
    timing_problems = lcb.latest_before(
        lcb.read_problems(raw_directory, source["files"]),
        datetime.datetime.fromisoformat(source["min_contest_date"]),
        config["pilot"]["timing_problems_per_style"],
    )
    if arguments.rehearsal:
        # A rehearsal scores nothing from dev either.
        problems, split = timing_problems, "rehearsal"
    else:
        splits_directory = REPO_ROOT / "data" / "splits"
        problems = lcb.read_split(splits_directory, raw_directory, source["files"], "dev")
        split = "dev"
    session.mkdir(parents=True, exist_ok=True)
    run(config, session, problems, timing_problems, split, arguments.timing_only)


if __name__ == "__main__":
    main()
