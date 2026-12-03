"""Keep the replies that pass their problem's tests, then deduplicate, cap and cut (design §7.2)."""

import argparse
import collections
import concurrent.futures
import hashlib
import json
import pathlib
import random
import re
import time

import yaml

from nacre import execute, extract, prompts
from nacre.data import lcb
from nacre.data.splits import AUDIT_MIN_TESTS, table
from nacre.distill import sample
from nacre.execute import REPO_ROOT, Test

SHINGLE_WORDS = 5
# A training statement that shares this share of its word 5-grams with an evaluation one is
# reported as a near duplicate.
NEAR_DUPLICATE_SHARE = 0.5
OUTCOMES = ("no_code", "failed", "duplicate", "over_cap", "too_long", "kept")


def passes(code: str, tests: list[Test], timeout_seconds: int) -> bool:
    results = execute.run_tests(code, tests, timeout_seconds, stop_at_first_failure=True)
    return len(results) == len(tests) and all(result.passed for result in results)


def judge(code: str, tests: list[Test], timeout_seconds: int) -> tuple[bool, bool | None]:
    """Whether the code passes the first half of the tests, and then the second half.

    A problem with fewer than AUDIT_MIN_TESTS tests is not split: all of them count as the
    first half. The second half is None when it does not exist or the first half failed.
    """
    if len(tests) < AUDIT_MIN_TESTS:
        return passes(code, tests, timeout_seconds), None
    if not passes(code, tests[0::2], timeout_seconds):
        return False, None
    return True, passes(code, tests[1::2], timeout_seconds)


def judge_replies(
    replies: list[dict], problems: dict, timeout_seconds: int, workers: int
) -> tuple[list[dict], float]:
    """One row per sampled reply with what its problem's tests said, and the seconds it took."""
    rows, with_code = [], []
    for reply in replies:
        problem = problems[reply["problem_id"]]
        for sample_index, one_sample in enumerate(reply["samples"]):
            text = one_sample["response_text"]
            code = extract.extract_code(text)
            rows.append(
                {
                    "problem_id": problem.problem_id,
                    "sample_index": sample_index,
                    "difficulty": problem.difficulty,
                    "style": problem.style,
                    "tests": len(problem.tests),
                    "prompt_tokens": reply["prompt_tokens"],
                    "completion_tokens": one_sample["completion_tokens"],
                    "finish_reason": one_sample["finish_reason"],
                    "has_code": code is not None,
                    # Replies without code are told apart by their text.
                    "reply_hash": extract.code_hash(code)
                    if code is not None
                    else hashlib.sha256(text.encode()).hexdigest(),
                    "passed_first_half": False,
                    "passed_second_half": None,
                }
            )
            if code is not None:
                with_code.append((rows[-1], code, list(problem.tests)))
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(judge, code, tests, timeout_seconds) for _, code, tests in with_code]
        for (row, _, _), future in zip(with_code, futures):
            row["passed_first_half"], row["passed_second_half"] = future.result()
    seconds = time.perf_counter() - started
    for row in rows:
        row["passed"] = row["passed_first_half"] and row["passed_second_half"] is not False
    return rows, seconds


def mark_training(rows: list[dict], max_per_problem: int, max_tokens: int) -> None:
    """Design §7.2 steps 2 to 4 in their order: deduplicate, cap, then cut by length."""
    seen = collections.defaultdict(set)
    taken = collections.Counter()
    for row in sorted(rows, key=lambda row: (row["problem_id"], row["sample_index"])):
        problem_id = row["problem_id"]
        if not row["has_code"]:
            row["outcome"] = "no_code"
        elif not row["passed"]:
            row["outcome"] = "failed"
        elif row["reply_hash"] in seen[problem_id]:
            row["outcome"] = "duplicate"
        elif taken[problem_id] >= max_per_problem:
            row["outcome"] = "over_cap"
        else:
            taken[problem_id] += 1
            too_long = row["prompt_tokens"] + row["completion_tokens"] > max_tokens
            row["outcome"] = "too_long" if too_long else "kept"
        if row["has_code"] and row["passed"]:
            seen[problem_id].add(row["reply_hash"])


def mark_control(rows: list[dict], seed: int, max_tokens: int) -> None:
    """Design §11 A1: as many replies per problem as were kept, drawn without the test results."""
    by_problem = collections.defaultdict(list)
    for row in rows:
        row["control"] = False
        by_problem[row["problem_id"]].append(row)
    for problem_id, problem_rows in by_problem.items():
        wanted = sum(row["outcome"] == "kept" for row in problem_rows)
        order = sorted(problem_rows, key=lambda row: row["sample_index"])
        random.Random(f"{seed}-{problem_id}").shuffle(order)
        seen = set()
        for row in order:
            if sum(one["control"] for one in problem_rows) == wanted:
                break
            # The same rules as for the filtered set: no duplicate, nothing over the length.
            fits = row["prompt_tokens"] + row["completion_tokens"] <= max_tokens
            row["control"] = fits and row["reply_hash"] not in seen
            seen.add(row["reply_hash"])


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[start : start + SHINGLE_WORDS]) for start in range(len(words))}


def statement_overlaps(training: dict[str, str], evaluation: dict[str, str]) -> list[dict]:
    """Training statements that repeat an evaluation statement, exactly or nearly (design §4.4)."""
    holders = collections.defaultdict(set)
    evaluation_shingles = {name: _shingles(text) for name, text in evaluation.items()}
    for name, shingles in evaluation_shingles.items():
        for shingle in shingles:
            holders[shingle].add(name)
    overlaps = []
    for name, text in training.items():
        shingles = _shingles(text)
        shared = collections.Counter(
            other for shingle in shingles for other in holders.get(shingle, ())
        )
        for other, count in shared.items():
            share = count / len(shingles | evaluation_shingles[other])
            if share >= NEAR_DUPLICATE_SHARE:
                overlaps.append(
                    {"training": name, "evaluation": other, "exact": share == 1.0, "share": share}
                )
    return overlaps


def statistics_of(rows: list[dict]) -> dict:
    outcomes = collections.Counter(row["outcome"] for row in rows)
    kept = [row for row in rows if row["outcome"] == "kept"]
    control = [row for row in rows if row["control"]]
    audited = [row for row in rows if row["tests"] >= AUDIT_MIN_TESTS]
    first_half = [row for row in audited if row["passed_first_half"]]
    second_half_failed = sum(row["passed_second_half"] is False for row in first_half)
    kept_per_problem = collections.Counter(row["problem_id"] for row in kept)
    return {
        "problems_sampled": len({row["problem_id"] for row in rows}),
        "samples": len(rows),
        "outcomes": {outcome: outcomes[outcome] for outcome in OUTCOMES},
        "samples_passing": sum(row["passed"] for row in rows),
        "problems_with_a_passing_sample": len({row["problem_id"] for row in rows if row["passed"]}),
        "problems_in_training_set": len(kept_per_problem),
        "problems_with_two_kept": sum(count == 2 for count in kept_per_problem.values()),
        "training_samples": len(kept),
        "training_completion_tokens": sum(row["completion_tokens"] for row in kept),
        "training_by_difficulty": dict(collections.Counter(row["difficulty"] for row in kept)),
        "control_samples": len(control),
        "control_completion_tokens": sum(row["completion_tokens"] for row in control),
        "control_by_difficulty": dict(collections.Counter(row["difficulty"] for row in control)),
        "control_samples_passing": sum(row["passed"] for row in control),
        "audit_problems": len({row["problem_id"] for row in audited}),
        "audit_samples_passing_first_half": len(first_half),
        "audit_of_those_failing_second_half": second_half_failed,
        "completion_tokens_mean": sum(row["completion_tokens"] for row in rows) / len(rows),
        "samples_cut_off": sum(row["finish_reason"] == "length" for row in rows),
    }


def summary(stats: dict, config: dict) -> str:
    def share(part: int, whole: int) -> str:
        return f"{part} ({part / whole:.1%})" if whole else f"{part}"

    samples = stats["samples"]
    training = stats["training_samples"]
    minimum = config["distill"]["min_training_samples"]
    enough = "at least" if training >= minimum else "FEWER THAN"
    funnel = [[name, share(stats["outcomes"][name], samples)] for name in OUTCOMES]
    sets = [
        ["Samples", training, stats["control_samples"]],
        [
            "Completion tokens",
            stats["training_completion_tokens"],
            stats["control_completion_tokens"],
        ],
        *(
            [
                f"Difficulty: {level}",
                stats["training_by_difficulty"].get(level, 0),
                stats["control_by_difficulty"].get(level, 0),
            ]
            for level in sorted(stats["training_by_difficulty"] | stats["control_by_difficulty"])
        ),
        ["Samples that pass their tests", training, stats["control_samples_passing"]],
    ]
    first_half = stats["audit_samples_passing_first_half"]
    overlaps = stats["statement_overlaps"]
    return (
        "# Distillation data\n\n"
        "Built by `python -m nacre.distill.filter` from this session's samples. Do not edit.\n\n"
        f"Sampling took {stats['sample_seconds']:.0f} GPU-seconds (T_sample) for "
        f"{stats['problems_sampled']} problems; running the tests took "
        f"{stats['filter_seconds']:.0f} wall-clock seconds on {stats['workers']} workers "
        f"(T_filter). A reply has {stats['completion_tokens_mean']:.0f} completion tokens on "
        f"average; {share(stats['samples_cut_off'], samples)} were cut off at max_tokens.\n\n"
        "## What became of each sampled reply\n\n"
        + table(["Outcome", "Samples"], funnel)
        + f"\n{share(stats['samples_passing'], samples)} samples pass all tests of their problem; "
        f"{share(stats['problems_with_a_passing_sample'], stats['problems_sampled'])} problems "
        f"have such a sample. The training set has {training} samples from "
        f"{stats['problems_in_training_set']} problems, {enough} the {minimum} that "
        "design §7.2 asks for.\n\n"
        "## Filtered set and matched control\n\n"
        + table(["", "Filtered (S2)", "Control (A1)"], sets)
        + "\n## Filter audit\n\n"
        f"On the {stats['audit_problems']} problems with {AUDIT_MIN_TESTS} or more tests, "
        f"{first_half} samples pass the even-numbered half of the tests; "
        f"{share(stats['audit_of_those_failing_second_half'], first_half)} of them fail the "
        "other half. This is not an upper bound on wrong solutions in the training set.\n\n"
        "## Overlap with the evaluation problems\n\n"
        f"Of the training problems' statements, {sum(one['exact'] for one in overlaps)} equal "
        f"a dev or test statement and {sum(not one['exact'] for one in overlaps)} share at "
        f"least {NEAR_DUPLICATE_SHARE:.0%} of their word {SHINGLE_WORDS}-grams with one.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--session", required=True, help="directory of the sampling session")
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    session = pathlib.Path(arguments.session)
    run_directory = session / sample.RUN_ID
    with open(run_directory / "responses.jsonl") as handle:
        replies = [json.loads(line) for line in handle]
    [cost_row] = [json.loads(line) for line in open(run_directory / "costs.jsonl")]
    problems = {problem.problem_id: problem for problem in sample.eligible_problems(config)}
    execution, distill = config["execution"], config["distill"]
    max_tokens = config["training"]["max_length"]

    rows, filter_seconds = judge_replies(
        replies, problems, execution["timeout_seconds"], execution["workers"]
    )
    mark_training(rows, distill["max_per_problem"], max_tokens)
    mark_control(rows, distill["control_seed"], max_tokens)
    (session / "filtered.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    texts = {
        (reply["problem_id"], index): one["response_text"]
        for reply in replies
        for index, one in enumerate(reply["samples"])
    }
    for file_name, chosen in (("train.jsonl", "outcome"), ("train_ctrl.jsonl", "control")):
        with open(session / file_name, "w") as handle:
            for row in rows:
                if row[chosen] in ("kept", True):
                    problem = problems[row["problem_id"]]
                    messages = prompts.messages(problem.content, problem.starter_code)
                    reply_text = texts[(row["problem_id"], row["sample_index"])]
                    messages.append({"role": "assistant", "content": reply_text})
                    entry = {"problem_id": row["problem_id"], "sample_index": row["sample_index"]}
                    handle.write(json.dumps({**entry, "messages": messages}) + "\n")

    source = config["data"]["lcb"]
    raw_directory = REPO_ROOT / "data" / "raw" / "lcb"
    evaluation = {
        problem.problem_id: problem.content
        for name in ("dev", "test")
        for problem in lcb.read_split(
            REPO_ROOT / "data" / "splits", raw_directory, source["files"], name
        )
    }
    in_training = {row["problem_id"] for row in rows if row["outcome"] == "kept"}
    training = {f"apps-{problem_id}": problems[problem_id].content for problem_id in in_training}
    stats = {
        **statistics_of(rows),
        "sample_seconds": cost_row["generation_seconds"],
        "filter_seconds": round(filter_seconds, 1),
        "workers": execution["workers"],
        "statement_overlaps": statement_overlaps(training, evaluation),
    }
    (session / "distill.json").write_text(json.dumps(stats, indent=1) + "\n")
    text = summary(stats, config)
    (session / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
