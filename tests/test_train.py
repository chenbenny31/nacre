import pytest
import yaml

from nacre.execute import REPO_ROOT

train = pytest.importorskip("nacre.distill.train")

MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "\nAdd two numbers.\n\n"},
    {"role": "assistant", "content": "```python\nprint(1 + 2)\n```"},
]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    model = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())["model"]
    return AutoTokenizer.from_pretrained(
        model["repo"], revision=model["revision"], local_files_only=True
    )


def test_only_the_reply_and_its_end_mark_carry_labels(tokenizer):
    token_ids, labels = train.encode(tokenizer, MESSAGES, max_length=2048)
    prompt = tokenizer.apply_chat_template(MESSAGES[:2], tokenize=False, add_generation_prompt=True)
    prompt_length = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    assert labels[:prompt_length] == [train.IGNORED] * prompt_length
    assert labels[prompt_length:] == token_ids[prompt_length:]
    assert tokenizer.decode(token_ids[prompt_length:]) == "```python\nprint(1 + 2)\n```<|im_end|>"
    assert token_ids[-1] == tokenizer.eos_token_id
    # What the model is given is exactly the prompt the server renders at inference.
    assert tokenizer.decode(token_ids[:prompt_length]) == prompt


def test_an_exchange_over_the_maximum_length_is_left_out(tokenizer):
    token_ids, _ = train.encode(tokenizer, MESSAGES, max_length=2048)
    assert train.encode(tokenizer, MESSAGES, max_length=len(token_ids)) is not None
    assert train.encode(tokenizer, MESSAGES, max_length=len(token_ids) - 1) is None


def test_the_learning_rate_warms_up_linearly_then_follows_a_cosine_to_zero():
    rates = [train.learning_rate(step, 100, 4, peak=1e-4) for step in range(100)]
    assert rates[:4] == pytest.approx([0.25e-4, 0.5e-4, 0.75e-4, 1e-4])
    assert rates[4] == pytest.approx(1e-4)
    assert rates[52] == pytest.approx(0.5e-4)
    assert rates[-1] < 1e-7 and all(left >= right for left, right in zip(rates[4:], rates[5:]))


def test_every_epoch_visits_each_example_once_in_its_own_order():
    order = train.visiting_order(examples=10, epochs=2, seed=42)
    assert sorted(order[:10]) == sorted(order[10:]) == list(range(10))
    assert order[:10] != order[10:]
    assert train.visiting_order(10, 2, 42) == order
