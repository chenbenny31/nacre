import json

import pytest

from nacre.data import splits


def test_listing_is_json_with_one_problem_per_line():
    text = splits.listing({"split": "dev"}, [{"problem_id": "a"}, {"problem_id": "b"}])
    problems = [{"problem_id": "a"}, {"problem_id": "b"}]
    assert json.loads(text) == {"split": "dev", "problems": problems}
    assert '  {"problem_id": "a"},\n  {"problem_id": "b"}\n' in text


def test_listing_without_problems_is_still_json():
    assert json.loads(splits.listing({"split": "dev"}, [])) == {"split": "dev", "problems": []}


def test_write_fixed_accepts_the_same_text_and_refuses_a_different_one(tmp_path):
    path = tmp_path / "list.json"
    splits.write_fixed(path, "first")
    splits.write_fixed(path, "first")
    with pytest.raises(SystemExit):
        splits.write_fixed(path, "second")
    assert path.read_text() == "first"
