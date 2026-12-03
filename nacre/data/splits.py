"""Write the problem lists under data/splits and a summary of their counts (make splits)."""

import argparse
import collections
import datetime
import json
import pathlib

import yaml

from nacre.data import apps, lcb

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
# Design §7.2 audits the filter on problems with at least this many tests.
AUDIT_MIN_TESTS = 10


def listing(header: dict, problems: list[dict]) -> str:
    """JSON with one problem per line, so a change to a list shows up line by line."""
    header_lines = "".join(
        f" {json.dumps(key)}: {json.dumps(value)},\n" for key, value in header.items()
    )
    problem_lines = ",\n".join("  " + json.dumps(problem) for problem in problems)
    return "{\n" + header_lines + ' "problems": [\n' + problem_lines + "\n ]\n}\n"


def write_fixed(path: pathlib.Path, text: str) -> None:
    # The lists never change once written (design §4.2), so a different result is an error.
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} exists and differs from this run's result; not overwriting it")
    path.write_text(text)


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def lcb_entry(problem: lcb.LcbProblem) -> dict:
    return {
        "problem_id": problem.problem_id,
        "contest_date": problem.contest_date.isoformat(),
        "platform": problem.platform,
        "contest_id": problem.contest_id,
        "difficulty": problem.difficulty,
        "style": problem.style,
    }


def write_lcb(config: dict, splits_directory: pathlib.Path) -> str:
    source = config["data"]["lcb"]
    rows_read = 0

    def counted(problems):
        nonlocal rows_read
        for problem in problems:
            rows_read += 1
            yield problem

    min_contest_date = datetime.datetime.fromisoformat(source["min_contest_date"])
    dev, test = lcb.split_dev_test(
        counted(lcb.read_problems(REPO_ROOT / "data" / "raw" / "lcb", source["files"])),
        min_contest_date,
        source["dev_size"],
    )
    latency = lcb.latency_subset(test, source["latency_size"], source["latency_seed"])
    origin = {"repo": source["repo"], "revision": source["revision"], "files": source["files"]}
    rule = {"min_contest_date": source["min_contest_date"], "dev_size": source["dev_size"]}
    named = {"dev": dev, "test": test, "latency": latency}
    headers = {
        "dev": {"source": origin, "rule": rule, "split": "dev"},
        "test": {"source": origin, "rule": rule, "split": "test"},
        "latency": {
            "source": "lcb_test.json",
            "size": source["latency_size"],
            "seed": source["latency_seed"],
        },
    }
    for name, problems in named.items():
        entries = [lcb_entry(problem) for problem in problems]
        write_fixed(splits_directory / f"lcb_{name}.json", listing(headers[name], entries))

    errata_text = (REPO_ROOT / "third_party" / "LiveCodeBench" / "ERRATA.md").read_text()
    errata = lcb.errata_names(errata_text)
    flagged = [
        f"`{problem.problem_id}` ({name})"
        for name in ("dev", "test")
        for problem in named[name]
        if lcb.in_errata(problem, errata)
    ]
    size_rows = [
        ["Rows read", rows_read],
        [f"Dated {source['min_contest_date']} or later", len(dev) + len(test)],
        ["Dev", len(dev)],
        ["Test", len(test)],
        ["Latency subset of test", len(latency)],
    ]
    span_rows = [
        [
            name,
            len({problem.contest for problem in named[name]}),
            named[name][0].contest_date.date(),
            named[name][-1].contest_date.date(),
        ]
        for name in ("dev", "test")
    ]
    mix_rows = []
    for name, problems in named.items():
        difficulty = collections.Counter(problem.difficulty for problem in problems)
        style = collections.Counter(problem.style for problem in problems)
        levels = [difficulty[level] for level in ("easy", "medium", "hard")]
        mix_rows.append([name, *levels, style["functional"], style["stdin"]])
    return (
        "## LiveCodeBench\n\n"
        f"Source: `{source['repo']}` at `{source['revision'][:12]}`, "
        f"files {', '.join(source['files'])}.\n\n"
        + table(["", "Problems"], size_rows)
        + "\n"
        + table(["Split", "Contests", "First contest", "Last contest"], span_rows)
        + "\n"
        + table(["Split", "easy", "medium", "hard", "functional", "stdin"], mix_rows)
        + "\n"
        + "Problems named in lcb_runner's ERRATA.md, which stay in the lists: "
        + (", ".join(flagged) if flagged else "none")
        + ".\n"
    )


def write_apps(config: dict, splits_directory: pathlib.Path) -> str:
    source = config["data"]["apps"]
    problems = list(apps.read_problems(REPO_ROOT / "data" / "raw" / "apps" / source["files"][0]))
    test_counts = [len(problem.tests) for problem in problems]
    min_tests = apps.choose_min_tests(test_counts)
    eligible = [problem for problem in problems if len(problem.tests) >= min_tests]
    entries = [
        {
            "problem_id": problem.problem_id,
            "difficulty": problem.difficulty,
            "style": problem.style,
            "tests": len(problem.tests),
        }
        for problem in eligible
    ]
    origin = {"repo": source["repo"], "revision": source["revision"], "files": source["files"]}
    header = {"source": origin, "rule": {"min_tests": min_tests}}
    write_fixed(splits_directory / "apps_eligible.json", listing(header, entries))

    def with_at_least(threshold: int) -> int:
        return sum(count >= threshold for count in test_counts)

    difficulty = collections.Counter(problem.difficulty for problem in eligible)
    style = collections.Counter(problem.style for problem in eligible)
    audited = sum(len(problem.tests) >= AUDIT_MIN_TESTS for problem in eligible)
    without_starter = sum(
        problem.style == "functional" and not problem.starter_code.strip() for problem in eligible
    )
    size_rows = [
        ["Rows read", len(problems)],
        ["With no test", len(problems) - with_at_least(1)],
        [f"With {apps.FALLBACK_MIN_TESTS} or more tests", with_at_least(apps.FALLBACK_MIN_TESTS)],
        [f"With {apps.PREFERRED_MIN_TESTS} or more tests", with_at_least(apps.PREFERRED_MIN_TESTS)],
        ["Threshold used", min_tests],
        ["Eligible", len(eligible)],
        [f"Eligible with {AUDIT_MIN_TESTS} or more tests (covered by the filter audit)", audited],
        ["Eligible, functional", style["functional"]],
        ["Eligible, stdin", style["stdin"]],
        ["Eligible, functional, without starter code", without_starter],
    ]
    difficulty_rows = [[name, count] for name, count in difficulty.most_common()]
    return (
        "## APPS\n\n"
        f"Source: `{source['repo']}` at `{source['revision'][:12]}`, {source['files'][0]}.\n\n"
        + table(["", "Problems"], size_rows)
        + "\n"
        + table(["Difficulty of eligible problems", "Problems"], difficulty_rows)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)
    splits_directory = REPO_ROOT / "data" / "splits"
    splits_directory.mkdir(parents=True, exist_ok=True)
    summary = (
        "# Splits\n\n"
        "Built by `make splits` from the revisions in `configs/pilot.yaml`. Do not edit.\n\n"
        + write_lcb(config, splits_directory)
        + "\n"
        + write_apps(config, splits_directory)
    )
    (splits_directory / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
