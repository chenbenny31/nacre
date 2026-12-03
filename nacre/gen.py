"""Client for the vLLM server: one chat request per problem, many in flight (design §5.2, §8.1)."""

import concurrent.futures
import dataclasses
import json
import time
import urllib.error
import urllib.request

# In a full job a request can wait in the server's queue for a long time before it starts.
REQUEST_TIMEOUT_SECONDS = 3600
SEED_STRIDE = 1_000_000


@dataclasses.dataclass(frozen=True)
class Sampling:
    samples: int
    temperature: float
    top_p: float
    max_tokens: int


@dataclasses.dataclass(frozen=True)
class Sample:
    response_text: str
    finish_reason: str
    completion_tokens: int


@dataclasses.dataclass(frozen=True)
class Reply:
    """What the server returned for one request: the prompt as it rendered it, and the samples."""

    prompt_text: str
    prompt_tokens: int
    seconds: float
    samples: tuple[Sample, ...]


def request_seed(run_seed: int, problem_index: int) -> int:
    return run_seed * SEED_STRIDE + problem_index


def complete(
    base_url: str, model: str, messages: list[dict], seed: int, sampling: Sampling
) -> Reply:
    body = {
        "model": model,
        "messages": messages,
        "n": sampling.samples,
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_tokens": sampling.max_tokens,
        "seed": seed,
        # vLLM extensions: usage counts tokens per request, these give them per sample.
        "return_token_ids": True,
        "return_prompt_text": True,
    }
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise RuntimeError(f"the server refused a request: {error.code} {detail}") from error
    seconds = time.perf_counter() - started
    choices = sorted(payload["choices"], key=lambda choice: choice["index"])
    return Reply(
        prompt_text=payload["prompt_text"],
        prompt_tokens=payload["usage"]["prompt_tokens"],
        seconds=seconds,
        samples=tuple(
            Sample(
                response_text=choice["message"]["content"] or "",
                finish_reason=choice["finish_reason"],
                completion_tokens=len(choice["token_ids"]),
            )
            for choice in choices
        ),
    )


def generate(
    base_url: str,
    model: str,
    prompts: list[tuple[list[dict], int]],
    sampling: Sampling,
    concurrent_sequences: int,
) -> list[Reply]:
    """One request per (messages, seed), keeping about concurrent_sequences sequences in flight."""
    concurrent_requests = max(1, concurrent_sequences // sampling.samples)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_requests) as pool:
        futures = [
            pool.submit(complete, base_url, model, messages, seed, sampling)
            for messages, seed in prompts
        ]
        return [future.result() for future in futures]
