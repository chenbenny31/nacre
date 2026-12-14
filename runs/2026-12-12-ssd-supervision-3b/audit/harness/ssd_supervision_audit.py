"""Gate A of the 3B supervision study: reserve held-out problems, verify references, build B to E.

CPU only. Reads the main study's saved APPS replies (runs/2026-12-03-distill) and the APPS
reference solutions; writes the problem lists, the training files and audit/summary.md.
See handout-ssd-supervision-3b.md, section 4.
"""

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import random
import statistics
import sys
import time

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import ssd_supervision_common as common  # noqa: E402
from nacre import extract
from nacre.data import lcb
from nacre.data.splits import table
from nacre.distill import filter as distill_filter
from nacre.distill import sample
from nacre.execute import REPO_ROOT

SEED = 6
HELD_OUT_PER_GROUP = 40
MIN_PROBLEMS = 150
LENGTH_BINS = 5
GROUPS = ("frequent", "rare", "unsolved")


def group_of(passing: int) -> str | None:
    if passing >= 6:
        return "frequent"
    if 1 <= passing <= 3:
        return "rare"
    if passing == 0:
        return "unsolved"
    return None


def first_passing_reference(problem, fitting: list[int], timeout_seconds: int) -> tuple:
    """Index of the first fitting reference that passes every test, and how many were run."""
    for runs, index in enumerate(fitting, start=1):
        if distill_filter.passes(problem.solutions[index], list(problem.tests), timeout_seconds):
            return index, runs
    return None, len(fitting)


def statement_words(problem) -> int:
    return len(problem.content.split())


def length_bins(lengths: list[int]) -> list[float]:
    """Inner boundaries of LENGTH_BINS equal-count bins."""
    return statistics.quantiles(lengths, n=LENGTH_BINS)


def bin_of(length: int, boundaries: list[float]) -> int:
    return sum(length > boundary for boundary in boundaries)


def matched_draw(pool: list, wanted_per_bin: collections.Counter, boundaries, rng) -> tuple:
    """Draw from pool as many problems per length bin as wanted; return them and the shortfall."""
    by_bin = collections.defaultdict(list)
    for problem in pool:
        by_bin[bin_of(statement_words(problem), boundaries)].append(problem)
    chosen, shortfall = [], 0
    for length_bin in range(LENGTH_BINS):
        candidates = sorted(by_bin[length_bin], key=lambda problem: problem.problem_id)
        rng.shuffle(candidates)
        wanted = wanted_per_bin[length_bin]
        chosen.extend(candidates[:wanted])
        shortfall += max(0, wanted - len(candidates))
    return chosen, shortfall


def training_row(problem, reply: str, source: str) -> dict:
    messages = common.training_messages(problem, reply)
    return {"problem_id": problem.problem_id, "source": source, "messages": messages}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    parser.add_argument("--distill", default=str(REPO_ROOT / "runs" / "2026-12-03-distill"))
    parser.add_argument("--out", required=True, help="the audit directory")
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    distill = pathlib.Path(arguments.distill)
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    timeout_seconds = config["execution"]["timeout_seconds"]
    workers = config["execution"]["workers"]
    max_length = config["training"]["max_length"]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    model = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["repo"], revision=model["revision"])

    problems = {problem.problem_id: problem for problem in sample.eligible_problems(config)}
    passing = collections.Counter()
    passing_replies = collections.defaultdict(list)
    seen_hashes = collections.defaultdict(set)
    for line in open(distill / "filtered.jsonl"):
        row = json.loads(line)
        passing[row["problem_id"]] += row["passed"]
        if row["passed"] and row["reply_hash"] not in seen_hashes[row["problem_id"]]:
            seen_hashes[row["problem_id"]].add(row["reply_hash"])
            passing_replies[row["problem_id"]].append(row["sample_index"])
    texts = {}
    for line in open(distill / "sample" / "responses.jsonl"):
        reply = json.loads(line)
        for index, one in enumerate(reply["samples"]):
            texts[(reply["problem_id"], index)] = one["response_text"]

    # Introductory function problems only: the other kinds are too few in the rare group to match.
    groups = collections.defaultdict(list)
    counts_all = collections.Counter()
    for problem_id, problem in problems.items():
        group = group_of(passing[problem_id])
        counts_all[group] += 1
        if group and problem.difficulty == "introductory" and problem.style == "functional":
            groups[group].append(problem)
    for group in GROUPS:
        groups[group].sort(key=lambda problem: problem.problem_id)

    rng = random.Random(f"{SEED}-held-out")
    held_out = []
    for group in GROUPS:
        held_out.extend(rng.sample(groups[group], HELD_OUT_PER_GROUP))
    held_out_ids = {problem.problem_id for problem in held_out}

    source = config["data"]["lcb"]
    test_problems = lcb.read_split(
        REPO_ROOT / "data" / "splits", REPO_ROOT / "data" / "raw" / "lcb", source["files"], "test"
    )
    evaluation = {f"lcb-{problem.problem_id}": problem.content for problem in test_problems}
    evaluation |= {f"apps-{problem.problem_id}": problem.content for problem in held_out}
    candidates = {
        f"apps-{problem.problem_id}": problem.content
        for group in GROUPS
        for problem in groups[group]
        if problem.problem_id not in held_out_ids
    }
    overlaps = distill_filter.statement_overlaps(candidates, evaluation)
    overlapping = {int(one["training"].removeprefix("apps-")) for one in overlaps}
    pools = {
        group: [
            problem
            for problem in groups[group]
            if problem.problem_id not in held_out_ids and problem.problem_id not in overlapping
        ]
        for group in GROUPS
    }

    # References are tried in their listed order; the first that fits the trainer's length and
    # passes every test is used. Lengths are measured first: the tokenizer is not shared by threads.
    to_verify = pools["rare"] + pools["unsolved"]
    fitting, too_long = {}, collections.Counter()
    for problem in to_verify:
        fitting[problem.problem_id] = []
        for index, solution in enumerate(problem.solutions):
            reply, _ = common.normalize(solution)
            if common.fits(tokenizer, common.training_messages(problem, reply), max_length):
                fitting[problem.problem_id].append(index)
            else:
                too_long[problem.problem_id] += 1
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        verified = dict(
            zip(
                [problem.problem_id for problem in to_verify],
                pool.map(
                    lambda problem: first_passing_reference(
                        problem, fitting[problem.problem_id], timeout_seconds
                    ),
                    to_verify,
                ),
            )
        )
    verify_seconds = time.perf_counter() - started
    def passed_over(problem) -> bool:
        """A reference listed before the one used was too long to be run."""
        used = verified[problem.problem_id][0]
        listed_before = range(used if used is not None else 0)
        return any(index not in fitting[problem.problem_id] for index in listed_before)

    skipped_for_length = sorted(
        problem.problem_id for problem in to_verify if passed_over(problem)
    )

    def has_reference(problem) -> bool:
        return verified[problem.problem_id][0] is not None

    rare_with_reference = [problem for problem in pools["rare"] if has_reference(problem)]
    unsolved_with_reference = [problem for problem in pools["unsolved"] if has_reference(problem)]

    # A, C and D share these problems; B and E are drawn to C's statement lengths.
    shared = rare_with_reference
    count = len(shared)
    boundaries = length_bins([statement_words(problem) for problem in shared])
    wanted_per_bin = collections.Counter(
        bin_of(statement_words(problem), boundaries) for problem in shared
    )
    frequent_chosen, frequent_short = matched_draw(
        pools["frequent"], wanted_per_bin, boundaries, random.Random(f"{SEED}-frequent")
    )
    unsolved_chosen, unsolved_short = matched_draw(
        unsolved_with_reference, wanted_per_bin, boundaries, random.Random(f"{SEED}-unsolved")
    )

    reply_rng = random.Random(f"{SEED}-replies")

    stripped = collections.Counter()
    unstripped_tokens = collections.defaultdict(list)

    def counted(name: str, code: str) -> str:
        reply, was_stripped = common.normalize(code)
        stripped[name] += was_stripped
        as_written = common.fenced(code)
        unstripped_tokens[name].append(len(tokenizer(as_written)["input_ids"]))
        return reply

    def own_reply(problem, name: str) -> str:
        index = reply_rng.choice(passing_replies[problem.problem_id])
        return counted(name, extract.extract_code(texts[(problem.problem_id, index)]))

    def reference(problem, name: str) -> str:
        return counted(name, problem.solutions[verified[problem.problem_id][0]])

    sets = {
        "B": [
            training_row(problem, own_reply(problem, "B"), "own passing")
            for problem in frequent_chosen
        ],
        "C": [training_row(problem, own_reply(problem, "C"), "own passing") for problem in shared],
        "D": [training_row(problem, reference(problem, "D"), "reference") for problem in shared],
        "E": [
            training_row(problem, reference(problem, "E"), "reference")
            for problem in unsolved_chosen
        ],
    }
    over_length = {
        name: sum(not common.fits(tokenizer, row["messages"], max_length) for row in rows)
        for name, rows in sets.items()
    }
    for name, rows in sets.items():
        with open(out / f"train_{name}.jsonl", "w") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in rows)
    problem_lists = {
        "held_out": sorted(held_out_ids),
        "held_out_by_group": {
            group: sorted(
                problem.problem_id
                for problem in held_out
                if group_of(passing[problem.problem_id]) == group
            )
            for group in GROUPS
        },
        "A": sorted(problem.problem_id for problem in shared),
        "B": sorted(problem.problem_id for problem in frequent_chosen),
        "C": sorted(problem.problem_id for problem in shared),
        "D": sorted(problem.problem_id for problem in shared),
        "E": sorted(problem.problem_id for problem in unsolved_chosen),
    }
    (out / "problems.json").write_text(json.dumps(problem_lists, indent=1) + "\n")

    def reply_tokens(rows: list[dict]) -> list[int]:
        return [len(tokenizer(row["messages"][-1]["content"])["input_ids"]) for row in rows]

    set_rows = []
    for name, chosen in (
        ("A", shared),
        ("B", frequent_chosen),
        ("C", shared),
        ("D", shared),
        ("E", unsolved_chosen),
    ):
        words = [statement_words(problem) for problem in chosen]
        if name == "A":
            tokens_text = ["sampled in gate B"] * 5
        else:
            tokens = reply_tokens(sets[name])
            tokens_text = [
                sum(unstripped_tokens[name]),
                sum(tokens),
                f"{statistics.mean(tokens):.0f}",
                f"{stripped[name]} of {len(tokens)}",
                over_length[name],
            ]
        set_rows.append(
            [
                name,
                len(chosen),
                *tokens_text,
                f"{statistics.median(words):.0f}",
                f"{statistics.mean(words):.0f}",
            ]
        )

    tried = [verified[problem.problem_id][1] for problem in to_verify]
    rare_no_reference = len(pools["rare"]) - len(rare_with_reference)
    audit = {
        "seed": SEED,
        "counts_all_styles": {str(group): counts for group, counts in counts_all.items()},
        "introductory_functional": {group: len(groups[group]) for group in GROUPS},
        "held_out": len(held_out),
        "overlapping_dropped": len(overlapping),
        "overlaps": overlaps,
        "pools_after_drop": {group: len(pools[group]) for group in GROUPS},
        "rare_with_reference": len(rare_with_reference),
        "rare_without_reference": rare_no_reference,
        "unsolved_with_reference": len(unsolved_with_reference),
        "references_tried": sum(tried),
        "verify_seconds": round(verify_seconds, 1),
        "workers": workers,
        "length_boundaries_words": boundaries,
        "shortfall": {"B": frequent_short, "E": unsolved_short},
        "per_problem": 1,
        "max_length": max_length,
        "references_too_long": dict(too_long),
        "longer_reference_listed_before_used": skipped_for_length,
        "comments_stripped": dict(stripped),
        "reply_tokens_with_comments": {
            name: sum(counts) for name, counts in unstripped_tokens.items()
        },
        "over_length": over_length,
        "problems_per_condition": count,
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=1) + "\n")

    verdict = (
        f"N = {count} problems a condition, one example each."
        if count >= MIN_PROBLEMS
        and not frequent_short
        and not unsolved_short
        and not any(over_length.values())
        else f"N = {count}; below {MIN_PROBLEMS} or a matched draw fell short: Benny decides."
    )
    rare_total = len(pools["rare"])
    earlier = json.loads((distill / "distill.json").read_text())
    text = (
        "# 3B supervision study, gate A: data audit\n\n"
        "Built by `scripts/ssd_supervision_audit.py` from the main study's saved APPS replies "
        "(`runs/2026-12-03-distill`) and the APPS reference solutions. Do not edit.\n\n"
        f"{verdict}\n\n"
        "## Groups\n\n"
        "Replies of the base model, 8 a problem, 0.8 / top-p 0.95. Training and held-out "
        "problems are introductory function problems only.\n\n"
        + table(
            ["Group", "Passing of 8", "Problems, all kinds", "Introductory function problems",
             "Held out", "Dropped as near duplicates", "Left for training"],
            [
                [
                    group,
                    {"frequent": "6 to 8", "rare": "1 to 3", "unsolved": "0"}[group],
                    counts_all[group],
                    len(groups[group]),
                    HELD_OUT_PER_GROUP,
                    sum(
                        problem.problem_id in overlapping
                        for problem in groups[group]
                        if problem.problem_id not in held_out_ids
                    ),
                    len(pools[group]),
                ]
                for group in GROUPS
            ],
        )
        + f"\nNear duplicates: a training statement sharing at least "
        f"{distill_filter.NEAR_DUPLICATE_SHARE:.0%} of its word 5-grams with one of the 226 test "
        f"problems or the {len(held_out)} held-out problems. {len(overlaps)} such pairs, "
        f"{len(overlapping)} training problems dropped.\n\n"
        "## Reference solutions\n\n"
        + table(
            ["Group", "Problems", "With a reference that passes every test", "Without"],
            [
                ["rare", rare_total, len(rare_with_reference), rare_no_reference],
                [
                    "unsolved",
                    len(pools["unsolved"]),
                    len(unsolved_with_reference),
                    len(pools["unsolved"]) - len(unsolved_with_reference),
                ],
            ],
        )
        + f"\n{sum(tried)} references run, in {verify_seconds:.0f} s on {workers} workers. The "
        f"first that passes and fits the trainer's {max_length} tokens is used; "
        f"{sum(too_long.values())} references are longer and were not run. Problems where a "
        f"longer reference listed before the one used was not run: {len(skipped_for_length)} "
        f"({', '.join(map(str, skipped_for_length)) or 'none'}). Rare problems without a "
        f"reference: {rare_no_reference / rare_total:.0%} (stop above 33%).\n\n"
        "## Training sets\n\n"
        "One example a problem. A, C and D share their problems. B and E are drawn at random to "
        f"C's statement lengths in {LENGTH_BINS} equal-count bins (shortfall: B {frequent_short}, "
        f"E {unsolved_short}). Every reply is the code alone in one python block, its comments "
        "removed with Python's tokenizer where the syntax tree stays the same; a reply whose tree "
        f"would change keeps its comments. Over length: sequences longer than {max_length} tokens, "
        "which the trainer would drop.\n\n"
        + table(
            ["Condition", "Problems", "Reply tokens with comments, total",
             "Reply tokens, total", "Reply tokens, mean", "Stripped, syntax tree unchanged",
             "Over length",
             "Statement words, median", "Statement words, mean"],
            set_rows,
        )
        + "\n## Grading time from earlier sessions\n\n"
        f"The main study's filter ran the tests of {earlier['samples']:,} APPS replies in "
        f"{earlier['filter_seconds']:.0f} s on {earlier['workers']} workers "
        "(`runs/2026-12-03-distill/distill.json`).\n"
    )
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
