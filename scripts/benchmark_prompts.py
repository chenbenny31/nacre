"""Build fixed inputs from the local reference tokenizer. No weights or server needed."""

import hashlib
import json
import random
import tomllib
from dataclasses import dataclass, replace

from nacre.resources import data_file
from scripts.benchmark_protocol import Trial


@dataclass(frozen=True)
class Request:
    trial: Trial
    phase: str
    messages: list[dict[str, str]]


def tokenizer_id(reference):
    """Identify both the reference vocabulary and the rendering of chat messages."""
    encoded = json.dumps([reference.backend_tokenizer.to_str(), reference.chat_template],
                         sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _size(reference, trial, messages):
    effort = trial.workload.reasoning_effort
    text = reference.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         reasoning_effort=effort, enable_thinking=effort != "off")
    size = len(reference.backend_tokenizer.encode(text, add_special_tokens=False).ids)
    if size + trial.workload.sampling.max_tokens > trial.workload.context_tokens:
        raise ValueError(f"{trial.case} exceeds the benchmark context")
    return size


def _messages(history, question):
    return [dict(role="assistant" if i % 2 else "user", content=text)
            for i, text in enumerate([*history, question])]


def _latency(reference, trial, spec, step):
    # No dependence on iteration order, backend or earlier generated answers.
    prefix = 0 if "turns" in spec else step
    rng = random.Random(f"{trial.seed}/{trial.case}/{prefix}")

    def render(pattern):
        return (pattern.replace("{id}", str(rng.randrange(1000000)))
                .replace("{a}", str(rng.randrange(20, 90))).replace("{b}", str(rng.randrange(10, 100))))

    if "turns" in spec:
        turns = [render(t) for t in spec["turns"][:2 * step + 1]]
        return _messages(turns[:-1], turns[-1])

    task = render(spec["task"])
    # Fit an excerpt after the instruction. Token boundaries can change where
    # the excerpt meets the chat template, so check the full rendered length.
    tokenizer = reference.backend_tokenizer
    target = trial.input_tokens
    take = target - _size(reference, trial, _messages([], task))
    excerpt = "\n" + render(spec["record"])
    offsets = tokenizer.encode(excerpt, add_special_tokens=False).offsets
    per_row = len(offsets)
    if not per_row or take <= 0:
        raise ValueError(f"Unusable record or input length for {trial.case}")
    while len(offsets) < target:
        old_size = len(offsets)
        count = (target - old_size) // per_row + 1
        excerpt += "".join("\n" + render(spec["record"]) for _ in range(count))
        offsets = tokenizer.encode(excerpt, add_special_tokens=False).offsets
        if len(offsets) <= old_size:
            raise ValueError(f"Unusable record for {trial.case}")
    tried = set()
    while 0 < take <= len(offsets) and take not in tried:
        tried.add(take)
        messages = _messages([], task + excerpt[:offsets[take - 1][1]])
        difference = target - _size(reference, trial, messages)
        if not difference:
            return messages
        take += difference
    raise ValueError(f"Cannot render {trial.case} at exactly {target} tokens")


def prepare(trials, reference, path=None) -> list[list[Request]]:
    """One session per workload and seed. Build all inputs before starting any server."""
    with (path or data_file("benchmark_prompts.toml")).open("rb") as source:
        data = tomllib.load(source)
    sustained, warmup = data.get("sustained_requests"), data.get("warmup")
    if reference.backend_tokenizer.truncation is not None or reference.backend_tokenizer.padding is not None:
        raise ValueError("Disable tokenizer padding and truncation before preparing prompts")
    if (type(sustained) is not int or sustained < 1
            or not isinstance(warmup, str) or not warmup.strip()
            or not all(isinstance(data.get(key), dict) for key in ("latency", "quality"))):
        raise ValueError("Invalid benchmark prompts or sustained request count")
    sessions = []
    for trial in trials:
        mode, name = trial.case.split(".", 1)
        spec = data.get(mode, {}).get(name)
        if not isinstance(spec, dict):
            raise ValueError(f"Missing prompt for {trial.case}")
        warm = replace(trial, input_tokens=None, visible_target=None)
        requests = [Request(warm, "warmup", _messages([], warmup))]
        if trial.visible_target is None:
            questions = spec.get("questions")
            if not isinstance(questions, list) or len(questions) < trial.round:
                raise ValueError(f"Missing question for {trial.case} round {trial.round}")
            requests.append(Request(trial, "quality", _messages([], questions[trial.round - 1])))
        else:
            if trial.input_tokens is None:
                turns = spec.get("turns")
                if (not isinstance(turns, list) or len(turns) < 2 * sustained + 1
                        or not all(isinstance(t, str) and t.strip() for t in turns)):
                    raise ValueError(f"Missing conversation turns for {trial.case}")
            elif (set(spec) != {"task", "record"}
                  or not all(isinstance(t, str) and t.strip() for t in spec.values())):
                raise ValueError(f"Invalid task or record for {trial.case}")
            for step in range(sustained + 1):
                messages = _latency(reference, trial, spec, step)
                requests.append(Request(trial, "sustained" if step else "warm", messages))
        for i, request in enumerate(requests):
            if any(not isinstance(m["content"], str) or not m["content"].strip()
                   for m in request.messages):
                raise ValueError(f"Invalid message for {trial.case}")
            if request.trial.input_tokens is None:
                size = _size(reference, trial, request.messages)
                requests[i] = replace(request, trial=replace(request.trial, input_tokens=size))
        sessions.append(requests)
    return sessions
