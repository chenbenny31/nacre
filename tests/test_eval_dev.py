import json

import yaml

from nacre import eval_dev, eval_dev_summary
from nacre.execute import REPO_ROOT


def write_selections(path, passed_by_problem):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"problem_id": name, "selected_pass": passed} for name, passed in passed_by_problem.items()
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_the_plan_covers_the_seeds_the_pilot_left_and_both_adapters():
    config = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())
    run_ids = [spec.run_id for spec in eval_dev.plan(config, "dev")]
    assert run_ids == [
        "base-single-s2", "base-single-s3",
        "distilled-single-s1", "distilled-single-s2", "distilled-single-s3",
        "ctrl-single-s1", "ctrl-single-s2", "ctrl-single-s3",
        "distilled-multi-t0.2", "distilled-multi-t0.6", "distilled-multi-t1.0",
    ]  # fmt: skip
    by_id = {spec.run_id: spec for spec in eval_dev.plan(config, "dev")}
    assert by_id["distilled-multi-t0.6"].sampling.samples == 8
    assert by_id["distilled-multi-t0.6"].seed == 1
    assert by_id["ctrl-single-s3"].sampling.temperature == 0.2


def test_the_pass_rate_averages_seeds_within_a_problem_first(tmp_path):
    files = [
        write_selections(tmp_path / "one" / "selections.jsonl", {"a": True, "b": False}),
        write_selections(tmp_path / "two" / "selections.jsonl", {"a": True, "b": True}),
        write_selections(tmp_path / "three" / "selections.jsonl", {"a": False, "b": False}),
    ]
    assert eval_dev_summary.pass_rate(files) == (2 / 3 + 1 / 3) / 2


def test_the_distilled_model_stays_unless_it_is_more_than_the_margin_below():
    assert eval_dev_summary.keeps(0.15, 0.17)
    assert eval_dev_summary.keeps(0.14, 0.17)
    assert not eval_dev_summary.keeps(0.139, 0.17)


def test_t8_is_the_best_mean_of_both_models_and_a_tie_goes_to_the_lower():
    base = {0.2: 0.23, 0.6: 0.25, 1.0: 0.23}
    assert eval_dev_summary.choose_temperature(base, {0.2: 0.20, 0.6: 0.20, 1.0: 0.30}) == 1.0
    assert eval_dev_summary.choose_temperature(base, {0.2: 0.27, 0.6: 0.25, 1.0: 0.20}) == 0.2
    assert eval_dev_summary.best_temperature(base) == 0.6
