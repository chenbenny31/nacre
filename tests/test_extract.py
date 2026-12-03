import sys

import pytest

from nacre import extract
from nacre.execute import LCB_RUNNER_ROOT

REPLIES = [
    "no fence at all",
    "```python\nvalue = 1\n```",
    "Here it is:\n```python\nvalue = 1\n```\nand shorter:\n```\nvalue = 2\n```\n",
    # Cut off inside the second block: the official rule returns the prose between the fences.
    "```python\nvalue = 1\n```\nexplanation\n```python\nvalue = 2",
    "only an inline ```fence``` on one line",
    "one opened ```python\nvalue = 1\n",
    "```python\n\n```",
]


@pytest.mark.parametrize("reply", REPLIES)
def test_extraction_is_the_official_rule(monkeypatch, reply):
    monkeypatch.syspath_prepend(str(LCB_RUNNER_ROOT))
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.utils.extraction_utils import extract_code

    official = extract_code(reply, LMStyle.CodeQwenInstruct)
    ours = extract.extract_code(reply)
    # The official function returns "" for both a reply without code and an empty block.
    assert (ours or "") == official
    sys.modules.pop("lcb_runner.utils.extraction_utils", None)


def test_the_last_block_is_taken_and_a_reply_without_two_fences_holds_no_code():
    assert extract.extract_code(REPLIES[2]) == "value = 2"
    assert extract.extract_code(REPLIES[0]) is None
    assert extract.extract_code(REPLIES[5]) is None
    assert extract.extract_code(REPLIES[6]) == ""


def test_code_hash_ignores_comments_and_layout_only():
    plain = "def add(left, right):\n    return left + right\n"
    commented = "def add(left, right):  # sum\n\n    return (left + right)\n"
    other = "def add(left, right):\n    return right + left\n"
    assert extract.code_hash(plain) == extract.code_hash(commented)
    assert extract.code_hash(plain) != extract.code_hash(other)


def test_code_that_does_not_parse_is_hashed_as_written():
    assert extract.code_hash("def add(:") == extract.code_hash("def add(:")
    assert extract.code_hash("def add(:") != extract.code_hash("def add(: ")
