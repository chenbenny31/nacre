"""Diagnostic outside the design's plan: does one placeholder-only training example make the
control adapter answer with the placeholder?

Stages: prepare (two training files), run (dev jobs for three control adapters), summary.
The two adapters are trained between prepare and run with `python -m nacre.distill.train`.
"""

import argparse
import collections
import datetime
import hashlib
import json
import pathlib
import random
import shutil
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre import align, cost, gen, job, pilot, prompts, serve  # noqa: E402
from nacre.data import lcb  # noqa: E402
from nacre.data.splits import table  # noqa: E402
from nacre.extract import extract_code  # noqa: E402

PLACEHOLDER = "# YOUR CODE HERE"
ORIGINAL, SWAPPED, REPEAT = "ctrl", "ctrl-swapped", "ctrl-repeat"
DATA_FILES = {SWAPPED: "train_ctrl_swapped.jsonl", REPEAT: "train_ctrl_repeat.jsonl"}
# Fixed in predictions.md: placeholder-only replies out of the 156 of one adapter.
ECHO_GONE_AT_MOST = 2
ECHO_REMAINS_AT_LEAST = 8


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def file_hash(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_echo(response_text: str) -> bool:
    """The reply's code is nothing but the placeholder line of the prompt."""
    code = extract_code(response_text)
    return code is not None and code.strip() == PLACEHOLDER


def next_draw(problem_rows: list[dict], texts: dict, seed: int, max_tokens: int) -> dict:
    """The reply the control's draw takes next for this problem, by the rules of mark_control."""
    order = sorted(problem_rows, key=lambda row: row["sample_index"])
    random.Random(f"{seed}-{order[0]['problem_id']}").shuffle(order)
    seen = {row["reply_hash"] for row in order if row["control"]}
    for row in order:
        fits = row["prompt_tokens"] + row["completion_tokens"] <= max_tokens
        text = texts[(row["problem_id"], row["sample_index"])]
        if not row["control"] and fits and row["reply_hash"] not in seen and not is_echo(text):
            return row
    raise SystemExit(f"no other reply to draw for {order[0]['problem_id']}")


def prepare(config: dict, session: pathlib.Path, distill_session: pathlib.Path) -> None:
    """Same examples in the same order; only the placeholder-only replies are swapped."""
    assert PLACEHOLDER in prompts.messages("", "")[-1]["content"]
    source = distill_session / "train_ctrl.jsonl"
    examples = read_jsonl(source)
    filtered = collections.defaultdict(list)
    for row in read_jsonl(distill_session / "filtered.jsonl"):
        filtered[row["problem_id"]].append(row)
    texts = {
        (reply["problem_id"], index): one["response_text"]
        for reply in read_jsonl(distill_session / "sample" / "responses.jsonl")
        for index, one in enumerate(reply["samples"])
    }
    swaps = []
    for example in examples:
        if not is_echo(example["messages"][-1]["content"]):
            continue
        drawn = next_draw(
            filtered[example["problem_id"]],
            texts,
            config["distill"]["control_seed"],
            config["training"]["max_length"],
        )
        swaps.append(
            {
                "problem_id": example["problem_id"],
                "removed_sample_index": example["sample_index"],
                "drawn_sample_index": drawn["sample_index"],
                "drawn_reply_passes_its_tests": drawn["passed"],
            }
        )
        example["sample_index"] = drawn["sample_index"]
        example["messages"][-1]["content"] = texts[(drawn["problem_id"], drawn["sample_index"])]
    session.mkdir(parents=True, exist_ok=True)
    write_jsonl(session / DATA_FILES[SWAPPED], examples)
    shutil.copyfile(source, session / DATA_FILES[REPEAT])
    record = {
        "source": {"session": distill_session.name, "sha256": file_hash(source)},
        "swaps": swaps,
        "files": {
            name: {
                "examples": len(read_jsonl(session / name)),
                "placeholder_only": sum(
                    is_echo(row["messages"][-1]["content"]) for row in read_jsonl(session / name)
                ),
                "sha256": file_hash(session / name),
            }
            for name in DATA_FILES.values()
        },
    }
    (session / "data.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


def plan(config: dict, split: str) -> list[job.JobSpec]:
    """One sample per problem for seeds 1 to 3, as the dev evaluation ran the control."""
    shape = config["sampling"]["single"]
    return [
        job.JobSpec(
            run_id=f"{model}-single-s{seed}",
            split=split,
            model=model,
            group="single",
            seed=seed,
            sampling=gen.Sampling(
                samples=shape["n"],
                temperature=shape["temperature"],
                top_p=shape["top_p"],
                max_tokens=shape["max_tokens"],
            ),
            concurrent_sequences=config["serving"]["concurrent_sequences"],
        )
        for model in (ORIGINAL, SWAPPED, REPEAT)
        for seed in config["sampling"]["seeds"]
    ]


def run(config: dict, session: pathlib.Path, rehearsal: bool) -> None:
    if (session / "env.txt").exists():
        raise SystemExit(f"{session} holds a session that has run; use a new directory")
    source = config["data"]["lcb"]
    raw_directory = REPO_ROOT / "data" / "raw" / "lcb"
    adapters_directory = REPO_ROOT / "adapters"
    names = (ORIGINAL, SWAPPED, REPEAT)
    if rehearsal:
        problems = lcb.latest_before(
            lcb.read_problems(raw_directory, source["files"]),
            datetime.datetime.fromisoformat(source["min_contest_date"]),
            pilot.REHEARSAL_PROBLEMS_PER_STYLE,
        )
        adapters = {name: adapters_directory / "rehearsal" for name in names}
        split = "rehearsal"
    else:
        if not (session / "predictions.md").exists():
            raise SystemExit(f"write {session / 'predictions.md'} before the run")
        problems = lcb.read_split(REPO_ROOT / "data" / "splits", raw_directory, source["files"], "dev")
        adapters = {name: adapters_directory / name for name in names}
        split = "dev"
    session.mkdir(parents=True, exist_ok=True)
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


def counts(directories: list[pathlib.Path]) -> dict:
    """Per job and per problem: placeholder-only replies, passing replies, cut-off replies."""
    result = {"echoes": [], "passes": [], "cut_off": [], "samples": 0}
    result["problem_echoes"], result["problem_passes"] = collections.Counter(), collections.Counter()
    result["difficulty"] = {}
    for directory in directories:
        samples = read_jsonl(directory / "samples.jsonl")
        echoes = [sample for sample in samples if is_echo(sample["response_text"])]
        passing = [sample for sample in samples if sample["official_pass"]]
        result["echoes"].append(len(echoes))
        result["passes"].append(len(passing))
        result["cut_off"].append(sum(sample["finish_reason"] == "length" for sample in samples))
        result["samples"] += len(samples)
        result["problem_echoes"].update(sample["problem_id"] for sample in echoes)
        result["problem_passes"].update(sample["problem_id"] for sample in passing)
        result["difficulty"].update({sample["problem_id"]: sample["difficulty"] for sample in samples})
    return result


def reading(echoes: int) -> str:
    if echoes <= ECHO_GONE_AT_MOST:
        return "gone"
    if echoes >= ECHO_REMAINS_AT_LEAST:
        return "remains"
    return "unclear"


def per_seed(values: list[int]) -> str:
    return " / ".join(str(value) for value in values)


def summary(
    session: pathlib.Path,
    eval_dev_session: pathlib.Path,
    pilot_session: pathlib.Path,
    distill_session: pathlib.Path,
) -> str:
    seeds = (1, 2, 3)

    def single(directory: pathlib.Path, model: str) -> list[pathlib.Path]:
        return [directory / f"{model}-single-s{seed}" for seed in seeds]

    base_jobs = [pilot_session / "s0", *single(eval_dev_session, "base")[1:]]
    models = [
        ("base", f"{pilot_session.name}, {eval_dev_session.name}", counts(base_jobs)),
        ("distilled", eval_dev_session.name, counts(single(eval_dev_session, "distilled"))),
        (ORIGINAL, eval_dev_session.name, counts(single(eval_dev_session, ORIGINAL))),
        (f"{ORIGINAL}, sampled again", "this session", counts(single(session, ORIGINAL))),
        (SWAPPED, "this session", counts(single(session, SWAPPED))),
        (REPEAT, "this session", counts(single(session, REPEAT))),
    ]
    count_rows = [
        [
            name,
            where,
            per_seed(one["echoes"]),
            f"{sum(one['echoes'])} of {one['samples']}",
            per_seed(one["passes"]),
            f"{sum(one['passes'])} of {one['samples']}",
            per_seed(one["cut_off"]),
        ]
        for name, where, one in models
    ]
    echo_problems = sorted({problem for _, _, one in models for problem in one["problem_echoes"]})
    problem_rows = [
        [problem, models[0][2]["difficulty"].get(problem, "")]
        + [f"{one['problem_echoes'][problem]} / {one['problem_passes'][problem]}" for _, _, one in models]
        for problem in echo_problems
    ]
    other_rows = [
        [
            name,
            sum(count for problem, count in one["problem_passes"].items() if problem in echo_problems),
            sum(count for problem, count in one["problem_passes"].items() if problem not in echo_problems),
        ]
        for name, _, one in models
    ]

    data = json.loads((session / "data.json").read_text())
    swap_lines = [
        f"- `{swap['problem_id']}`: sample {swap['removed_sample_index']} (placeholder only) "
        f"replaced by sample {swap['drawn_sample_index']}, the next one the control's draw "
        f"takes; that reply {'passes' if swap['drawn_reply_passes_its_tests'] else 'fails'} "
        "its tests."
        for swap in data["swaps"]
    ]
    data_rows = [
        ["train_ctrl.jsonl", ORIGINAL, len(read_jsonl(distill_session / "train_ctrl.jsonl")),
         sum(is_echo(row["messages"][-1]["content"]) for row in read_jsonl(distill_session / "train_ctrl.jsonl"))],
    ]  # fmt: skip
    data_rows += [
        [DATA_FILES[name], name, data["files"][DATA_FILES[name]]["examples"],
         data["files"][DATA_FILES[name]]["placeholder_only"]]
        for name in (SWAPPED, REPEAT)
    ]  # fmt: skip
    training_rows = []
    for name, directory in ((ORIGINAL, distill_session), (SWAPPED, session), (REPEAT, session)):
        record = json.loads((directory / f"train-{name}" / "train.json").read_text())
        training_rows.append(
            [
                name,
                record["data"],
                f"{record['train_seconds']:.0f}",
                f"{record['loss_first_tenth']:.3f}",
                f"{record['loss_last_tenth']:.3f}",
                record["peak_memory_mebibytes"],
                record["adapter_sha256"][:12],
            ]
        )

    again = {
        (sample["seed"], sample["problem_id"]): sample["response_text"]
        for directory in single(session, ORIGINAL)
        for sample in read_jsonl(directory / "samples.jsonl")
    }
    before = {
        (sample["seed"], sample["problem_id"]): sample["response_text"]
        for directory in single(eval_dev_session, ORIGINAL)
        for sample in read_jsonl(directory / "samples.jsonl")
    }
    same_text = sum(again.get(key) == text for key, text in before.items())

    by_name = {name: one for name, _, one in models}
    readings = [
        f"- `{name}`: {sum(by_name[name]['echoes'])} of {by_name[name]['samples']} replies are "
        f"only the placeholder: **{reading(sum(by_name[name]['echoes']))}**."
        for name in (f"{ORIGINAL}, sampled again", SWAPPED, REPEAT)
    ]
    model_headers = [name for name, _, _ in models]
    return "\n".join(
        [
            "# Control diagnostic summary\n\n"
            "Built by `python scripts/diagnose_control.py summary` from this session, the dev "
            f"evaluation session `{eval_dev_session.name}`, the pilot session "
            f"`{pilot_session.name}` and the distillation session `{distill_session.name}`. "
            "Do not edit.\n\n"
            "This session is outside the design's plan. Its adapters are not used for A1.\n",
            "## Conditions\n\n```text\n" + (session / "env.txt").read_text() + "```\n",
            "## Training data\n\n"
            + table(["File", "Adapter", "Examples", "Placeholder-only replies"], data_rows)
            + "\n"
            + "\n".join(swap_lines)
            + "\n",
            "## Training runs\n\n"
            + table(
                ["Adapter", "Data", "Seconds", "Loss, first tenth", "Loss, last tenth",
                 "Peak MiB", "Adapter sha256"],
                training_rows,
            ),  # fmt: skip
            "## Dev, one sample, seeds 1 / 2 / 3\n\n"
            + table(
                ["Model", "Sampled in", "Placeholder-only replies", "Total",
                 "Passing replies", "Total", "Cut off at max_tokens"],
                count_rows,
            ),  # fmt: skip
            "## Reading\n\n"
            f"Fixed before the run: at most {ECHO_GONE_AT_MOST} placeholder-only replies is "
            f"\"gone\", {ECHO_REMAINS_AT_LEAST} or more is \"remains\".\n\n"
            + "\n".join(readings)
            + "\n",
            "## Problems where an adapter gave the placeholder\n\n"
            "Each cell: placeholder-only replies / passing replies, out of 3 seeds.\n\n"
            + table(["Problem", "Difficulty", *model_headers], problem_rows),
            f"## Passing replies on those {len(echo_problems)} problems and on the others\n\n"
            + table(["Model", "On those problems", "On the other problems"], other_rows),
            "## The same adapter and seeds in two sessions\n\n"
            f"Of the {len(before)} replies of `{ORIGINAL}` in the dev evaluation, {same_text} "
            "came back with the same text here.\n",
            "## Agreement of the two evaluators\n\n"
            + align.summary(read_jsonl(session / "comparisons.jsonl")),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "summary"))
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--session", required=True, help="directory of this session")
    parser.add_argument("--distill-session", help="session with train_ctrl.jsonl and its replies")
    parser.add_argument("--eval-dev-session", help="session with the first dev jobs of ctrl")
    parser.add_argument("--pilot-session", help="session with the base model's seed-1 dev job")
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="problems from before the cut-off date and the rehearsal adapter; code check only",
    )
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session)
    if arguments.stage == "prepare":
        prepare(config, session, pathlib.Path(arguments.distill_session))
    elif arguments.stage == "run":
        run(config, session, arguments.rehearsal)
    else:
        text = summary(
            session,
            pathlib.Path(arguments.eval_dev_session),
            pathlib.Path(arguments.pilot_session),
            pathlib.Path(arguments.distill_session),
        )
        (session / "summary.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
