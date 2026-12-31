import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from nacre.resources import data_file
from scripts import benchmark_prompts as prompts
from scripts.benchmark_protocol import trials


class Reference:
    """A local word tokenizer with a nonzero chat template overhead."""

    chat_template = "role content"
    padding = truncation = None

    @property
    def backend_tokenizer(self):
        return self

    def to_str(self):
        return "words"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        offsets = [m.span() for m in re.finditer(r"\S+", text)]
        return SimpleNamespace(ids=range(len(offsets)), offsets=offsets)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt,
                            reasoning_effort, enable_thinking):
        assert add_generation_prompt and not tokenize
        assert reasoning_effort == "off" and not enable_thinking
        return " ".join(m["role"] + " " + m["content"] for m in messages) + " assistant"


def test_reproducible_trials_include_template_and_isolate_warmup():
    reference = Reference()
    sessions = prompts.prepare(trials(), reference)
    assert len(sessions) == 21
    for session in sessions:
        warmup, *timed = session
        assert warmup.phase == "warmup" and warmup.trial.visible_target is None
        if timed[0].phase == "quality":
            assert len(timed) == 1 and timed[0].trial.visible_target is None
        else:
            assert [r.phase for r in timed] == ["warm"] + ["sustained"] * 8
            assert len({str(r.messages) for r in timed}) == 9
        for req in session:
            assert req.trial.input_tokens == sum(len(m["content"].split()) + 1 for m in req.messages) + 1
    assert sessions[0][1].trial.input_tokens == 128
    assert sessions[4][1].trial.input_tokens == 12288
    assert sessions[0][1].messages != sessions[7][1].messages
    assert sessions[::-1] == prompts.prepare(reversed(trials()), reference)
    conversation = sessions[5][1:]
    assert [len(r.messages) for r in conversation] == list(range(1, 18, 2))
    assert all(r.messages == conversation[-1].messages[:len(r.messages)] for r in conversation)


def test_alternate_prompt_names_and_sustained_count(tmp_path):
    path = tmp_path / "custom.toml"
    path.write_text(data_file("benchmark_prompts.toml").read_text()
                    .replace("latency.quick", "latency.new").replace("requests = 8", "requests = 2"))
    ref = Reference()
    batch, = prompts.prepare([replace(trials()[0], case="latency.new")], ref, path)
    assert len(batch) == 4
    digest = prompts.tokenizer_id(ref)
    ref.chat_template = "different"
    assert digest != prompts.tokenizer_id(ref)


def test_bad_inputs_abort_before_measuring():
    ref = Reference()
    for trial in (replace(trials()[0], input_tokens=3), replace(trials()[0], case="latency.typo"),
                  replace(trials()[-1], round=4)):
        with pytest.raises(ValueError):
            prompts.prepare([trial], ref)
    ref.truncation = {"max_length": 128}
    with pytest.raises(ValueError, match="truncation"):
        prompts.prepare(trials(), ref)
