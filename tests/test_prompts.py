import importlib.util
import sys
import types

import pytest
import yaml

from nacre import prompts
from nacre.execute import LCB_RUNNER_ROOT, REPO_ROOT

STARTER = "class Solution:\n    def add(self, left: int, right: int) -> int:\n        "


@pytest.fixture(scope="module")
def official_prompt():
    """lcb_runner's own prompt builder; its module reads files relative to its checkout."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.chdir(LCB_RUNNER_ROOT)
    monkeypatch.syspath_prepend(str(LCB_RUNNER_ROOT))
    # Loaded by path: the package's __init__ imports names the installed anthropic no longer has.
    specification = importlib.util.spec_from_file_location(
        "lcb_code_generation", LCB_RUNNER_ROOT / "lcb_runner" / "prompts" / "code_generation.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    from lcb_runner.lm_styles import LMStyle

    monkeypatch.undo()
    sys.path.insert(0, str(LCB_RUNNER_ROOT))

    def build(content: str, starter_code: str) -> str:
        question = types.SimpleNamespace(question_content=content, starter_code=starter_code)
        return module.format_prompt_generation(question, LMStyle.CodeQwenInstruct)

    yield build
    sys.path.remove(str(LCB_RUNNER_ROOT))


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    model = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())["model"]
    return transformers.AutoTokenizer.from_pretrained(
        model["repo"], revision=model["revision"], local_files_only=True
    )


@pytest.mark.parametrize("starter_code", ["", STARTER])
def test_the_chat_template_renders_our_messages_to_the_official_prompt(
    official_prompt, tokenizer, starter_code
):
    content = "Add two numbers.\n\nInput\nTwo integers.\n\nOutput\nTheir sum."
    rendered = tokenizer.apply_chat_template(
        prompts.messages(content, starter_code), tokenize=False, add_generation_prompt=True
    )
    assert rendered == official_prompt(content, starter_code)


def test_the_two_problem_styles_get_their_own_format_instruction():
    [_, with_starter] = prompts.messages("statement", STARTER)
    [system, without_starter] = prompts.messages("statement", "")
    assert system == {"role": "system", "content": "You are a helpful assistant."}
    assert STARTER in with_starter["content"]
    assert "# YOUR CODE HERE" in without_starter["content"]
    assert "stdin" in without_starter["content"] and "stdin" not in with_starter["content"]
