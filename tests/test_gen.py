import pytest

from nacre import gen

SAMPLING = gen.Sampling(samples=3, temperature=0.6, top_p=0.95, max_tokens=2000)
MESSAGES = [{"role": "user", "content": "question"}]


def test_request_seed_is_the_run_seed_times_a_million_plus_the_problem_index():
    assert gen.request_seed(2, 17) == 2_000_017


def test_complete_sends_the_sampling_settings_and_orders_the_samples(fake_vllm):
    fake_vllm.replies[5] = ["first", "second", "third"]
    reply = gen.complete(fake_vllm.base_url, "base", MESSAGES, 5, SAMPLING)
    [body] = fake_vllm.bodies
    names = ("model", "n", "temperature", "top_p", "max_tokens", "seed")
    assert [body[name] for name in names] == ["base", 3, 0.6, 0.95, 2000, 5]
    assert "stop" not in body
    assert [sample.response_text for sample in reply.samples] == ["first", "second", "third"]
    # Tokens are counted per sample, from the token ids the server returns.
    assert [sample.completion_tokens for sample in reply.samples] == [1, 2, 3]
    assert (reply.prompt_text, reply.prompt_tokens) == ("rendered question", 7)


def test_a_refused_request_raises(fake_vllm):
    fake_vllm.fail_with = 404
    with pytest.raises(RuntimeError, match="404 no such model"):
        gen.complete(fake_vllm.base_url, "missing", MESSAGES, 1, SAMPLING)


def test_generate_keeps_the_order_and_the_number_of_sequences_in_flight(fake_vllm):
    fake_vllm.delay_seconds = 0.05
    prompts = [(MESSAGES, seed) for seed in range(12)]
    for seed in range(12):
        fake_vllm.replies[seed] = [f"reply {seed}"] * 3
    replies = gen.generate(fake_vllm.base_url, "base", prompts, SAMPLING, concurrent_sequences=9)
    assert [reply.samples[0].response_text for reply in replies] == [
        f"reply {seed}" for seed in range(12)
    ]
    # Nine sequences at three per request are three requests at a time.
    assert fake_vllm.most_in_flight == 3
