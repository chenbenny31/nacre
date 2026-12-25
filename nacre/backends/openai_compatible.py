"""One streamed OpenAI-style chat request, as events. vLLM, SGLang and llama.cpp all speak it."""

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

from nacre.backends import Event, Workload

# A request can wait in the server's queue for a long time before it starts.
REQUEST_TIMEOUT_SECONDS = 3600


def request_body(
    model: str, messages: Sequence[Mapping[str, str]], seed: int, workload: Workload
) -> dict:
    sampling = workload.sampling
    body = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "n": sampling.samples,
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_tokens": sampling.max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    # Sent only when set, so the server never receives a value the workload did not ask for.
    if workload.top_k is not None:
        body["top_k"] = workload.top_k
    if workload.reasoning_effort is not None:
        body["reasoning_effort"] = workload.reasoning_effort
    return body


def events(
    lines: Iterable[bytes], samples: int, clock: Callable[[], int] = time.monotonic_ns
) -> Iterator[Event]:
    """Finish events wait for the usage chunk, which arrives after every choice has ended.

    A stream that reports an error, stops before [DONE] or drops a sample raises, so a
    benchmark never counts a partial reply as a short one."""
    finished = {}
    completion_tokens = prompt_tokens = None
    done = False
    for line in lines:
        received_ns = clock()
        text = line.decode().strip()
        if not text.startswith("data:"):
            continue
        data = text.removeprefix("data:").strip()
        if data == "[DONE]":
            done = True
            break
        chunk = json.loads(data)
        # Servers report a failure inside an HTTP 200 stream once it has started.
        if "error" in chunk or chunk.get("object") == "error":
            raise RuntimeError(f"the server failed mid-stream: {json.dumps(chunk)[:500]}")
        if chunk.get("usage"):
            completion_tokens = chunk["usage"].get("completion_tokens")
            prompt_tokens = chunk["usage"].get("prompt_tokens")
        for choice in chunk.get("choices") or []:
            index = choice["index"]
            delta = choice.get("delta") or {}
            # vLLM names the field "reasoning"; SGLang and llama.cpp use "reasoning_content".
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning:
                yield Event(received_ns, index, "reasoning", reasoning)
            if delta.get("content"):
                yield Event(received_ns, index, "answer", delta["content"])
            if choice.get("finish_reason"):
                finished[index] = (received_ns, choice["finish_reason"])
    if not done:
        raise RuntimeError("the stream ended before [DONE]")
    if sorted(finished) != list(range(samples)):
        raise RuntimeError(f"asked for {samples} samples, {len(finished)} finished")
    # Usage counts all samples together, so only a single sample gets its own count.
    tokens = completion_tokens if samples == 1 else None
    for index, (received_ns, reason) in sorted(finished.items()):
        yield Event(received_ns, index, "finish", finish_reason=reason, completion_tokens=tokens,
                    prompt_tokens=prompt_tokens)


def _local_events(port: int, data: bytes) -> Iterator[Event]:
    """Send one sample over loopback without following proxies or HTTP redirects."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=REQUEST_TIMEOUT_SECONDS)
    try:
        conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local server returned HTTP {response.status}. "
                               "Check --port, --model and the server context length.")
        yield from events(response, samples=1)
    except ConnectionRefusedError as exc:
        raise RuntimeError(f"No server on 127.0.0.1:{port}. Start a local OpenAI-compatible "
                           "server or specify --port.") from exc
    finally:
        conn.close()


def local_completion(
    port: int, body: dict, on_answer: Callable[[str], None] | None = None,
) -> tuple[str, dict]:
    """Collect a single reply and timing. A client may also display each visible chunk."""
    data = json.dumps(body).encode()
    start = time.monotonic_ns()
    first_token = first_answer = finish = None
    answer = []
    for event in _local_events(port, data):
        elapsed = (event.received_ns - start) / 1e9
        if event.kind != "finish" and first_token is None:
            first_token = elapsed
        if event.kind == "answer":
            if first_answer is None:
                first_answer = elapsed
            answer.append(event.text)
            if on_answer is not None:
                on_answer(event.text)
        elif event.kind == "finish":
            finish = event
    if finish is None:
        raise RuntimeError("Local server returned no completion")
    return "".join(answer), dict(
        finish_reason=finish.finish_reason, prompt_tokens=finish.prompt_tokens,
        completion_tokens=finish.completion_tokens, seconds=(finish.received_ns - start) / 1e9,
        first_token_seconds=first_token, first_answer_seconds=first_answer)


def stream(base_url: str, body: Mapping[str, object]) -> Iterator[Event]:
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            yield from events(response, int(body["n"]))
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise RuntimeError(f"the server refused a request: {error.code} {detail}") from error
