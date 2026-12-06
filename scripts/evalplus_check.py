"""Regression check on HumanEval+ and MBPP+ with EvalPlus's own pipeline (design §4.3).

Greedy pass@1 of the base model and of the distilled adapter, both asked through the server of
the test session. EvalPlus runs from its own environment, .venv-evalplus. Its evaluator
executes model-written code, so it runs inside bwrap without network.
"""

import argparse
import pathlib
import subprocess
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre import eval_test, freeze, pilot, serve  # noqa: E402
from nacre.eval_dev import DISTILLED  # noqa: E402

EVALPLUS = REPO_ROOT / ".venv-evalplus" / "bin"
# EvalPlus keeps its problem files in the user's cache directory; here they stay with the raw data.
CACHE = REPO_ROOT / "data" / "raw" / "evalplus"
DATASETS = ("humaneval", "mbpp")
MODELS = (serve.BASE_MODEL_NAME, DISTILLED)
RESULTS = "evalplus_results"
# A rehearsal keeps this many tasks of each benchmark; EvalPlus refuses a partial set of
# replies, so it is given shorter problem files instead.
REHEARSAL_TASKS = 12
OVERRIDES = {"humaneval": "HUMANEVAL_OVERRIDE_PATH", "mbpp": "MBPP_OVERRIDE_PATH"}
DESCRIBE = """
import importlib.metadata as metadata
from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.data.humaneval import HUMANEVAL_PLUS_VERSION
from evalplus.data.mbpp import MBPP_PLUS_VERSION
print(f"evalplus: {metadata.version('evalplus')}")
print(f"humaneval_plus: {HUMANEVAL_PLUS_VERSION}, {len(get_human_eval_plus())} problems")
print(f"mbpp_plus: {MBPP_PLUS_VERSION}, {len(get_mbpp_plus())} problems")
from evalplus.data.humaneval import _ready_human_eval_plus_path
from evalplus.data.mbpp import _ready_mbpp_plus_path
print(f"file humaneval {_ready_human_eval_plus_path()}")
print(f"file mbpp {_ready_mbpp_plus_path()}")
"""


def environment(problem_files: dict[str, str]) -> dict:
    """EvalPlus's settings: a local server needs no key, and nothing is written under home."""
    return {
        **{OVERRIDES[dataset]: path for dataset, path in problem_files.items()},
        "PATH": f"{EVALPLUS}:/usr/bin:/bin",
        "OPENAI_API_KEY": "none",
        "XDG_CACHE_HOME": str(CACHE),
        "HF_HOME": str(CACHE / "huggingface"),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }


def samples_path(session: pathlib.Path, dataset: str, model: str) -> pathlib.Path:
    """Where EvalPlus puts the greedy replies of one model asked through an OpenAI-style server."""
    return session / RESULTS / dataset / f"{model}_openai_temp_0.0.jsonl"


def run(command: list[str], session: pathlib.Path, directory: pathlib.Path) -> None:
    shortened = {
        dataset: str(path)
        for dataset in DATASETS
        if (path := session / f"{dataset}_rehearsal.jsonl").exists()
    }
    with open(session / "evalplus.log", "a") as log_file:
        log_file.write("$ " + " ".join(command[-8:]) + "\n")
        log_file.flush()
        subprocess.run(
            command,
            check=True,
            cwd=directory,
            env=environment(shortened),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )


def sample(session: pathlib.Path, base_url: str, dataset: str, model: str) -> None:
    command = [
        str(EVALPLUS / "evalplus.codegen"),
        "--model", model,
        "--dataset", dataset,
        "--backend", "openai",
        "--base_url", f"{base_url}/v1",
        "--greedy",
        "--root", str(session / RESULTS),
    ]  # fmt: skip
    run(command, session, session)


def evaluate(session: pathlib.Path, dataset: str, model: str) -> None:
    """EvalPlus's evaluator on one file of replies, without network and with two writable places."""
    results = session / RESULTS
    command = [
        "bwrap",
        "--unshare-net",
        "--unshare-pid",
        "--die-with-parent",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        # The expected outputs of the reference solutions are cached beside the problems.
        "--bind", str(CACHE), str(CACHE),
        "--bind", str(results), str(results),
        "--",
        str(EVALPLUS / "evalplus.evaluate"),
        "--dataset", dataset,
        "--samples", str(samples_path(session, dataset, model)),
    ]  # fmt: skip
    run(command, session, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="a dozen tasks of each benchmark and the rehearsal adapter; code check only",
    )
    arguments = parser.parse_args()
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    session = pathlib.Path(arguments.session).resolve()
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    adapters_directory = REPO_ROOT / "adapters"
    if arguments.rehearsal:
        adapters = {name: adapters_directory / "rehearsal" for name in frozen["adapters"]}
    else:
        if not (session / "predictions.md").exists():
            raise SystemExit(f"write {session / 'predictions.md'} before the run")
        changed = eval_test.changed_since_freeze(REPO_ROOT)
        if changed:
            raise SystemExit("changed since the freeze: " + ", ".join(changed))
        eval_test.check_inputs(frozen, adapters_directory, REPO_ROOT / "data" / "splits")
        adapters = {name: adapters_directory / name for name in frozen["adapters"]}
    session.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    # The problem files are fetched here, before anything runs without network.
    described = subprocess.run(
        [str(EVALPLUS / "python"), "-c", DESCRIBE],
        check=True,
        capture_output=True,
        text=True,
        env={**environment({}), "HF_HUB_OFFLINE": "0"},
    ).stdout
    lines = [line for line in described.splitlines() if ": " in line]
    (session / "env.txt").write_text(pilot.environment(adapters) + "\n".join(lines) + "\n")
    if arguments.rehearsal:
        for line in described.splitlines():
            if line.startswith("file "):
                _, dataset, source = line.split(" ", 2)
                kept = pathlib.Path(source).read_text().splitlines()[:REHEARSAL_TASKS]
                (session / f"{dataset}_rehearsal.jsonl").write_text("\n".join(kept) + "\n")
    with serve.Server(frozen, adapters, session / "serve.log") as server:
        for dataset in DATASETS:
            for model in MODELS:
                sample(session, server.base_url, dataset, model)
                print(f"sampled: {dataset}, {model}", flush=True)
    # The model-written code runs only after the server has stopped.
    for dataset in DATASETS:
        for model in MODELS:
            evaluate(session, dataset, model)
            print(f"evaluated: {dataset}, {model}", flush=True)


if __name__ == "__main__":
    main()
