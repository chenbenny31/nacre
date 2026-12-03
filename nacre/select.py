"""Choose one of the candidates from their public-test results (design §5.3)."""

import dataclasses

from nacre.execute import TestResult


@dataclasses.dataclass(frozen=True)
class Selection:
    selected_index: int
    # "all_pass", "most_pass", or "none" when no candidate holds code.
    branch: str


def select(public_results: list[list[TestResult] | None]) -> Selection:
    """public_results[i] is candidate i's result on every public test, None if it holds no code.

    Nothing else comes in: the hidden tests cannot influence the choice.
    """
    if all(results is None for results in public_results):
        return Selection(selected_index=0, branch="none")
    passed_counts = [
        -1 if results is None else sum(result.passed for result in results)
        for results in public_results
    ]
    for index, results in enumerate(public_results):
        if results is not None and passed_counts[index] == len(results):
            return Selection(selected_index=index, branch="all_pass")
    # index() returns the lowest index among the candidates that passed the most.
    return Selection(selected_index=passed_counts.index(max(passed_counts)), branch="most_pass")
