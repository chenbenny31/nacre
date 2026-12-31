import itertools
import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from nacre import machine
from nacre.backends import (Allowance, Placement, Plan, Workload, openai_compatible, process,
                            vllm)
from nacre.gen import Sampling

GPU_PLACEMENT = (Placement("model", "gpu", "gpu"),)


def workload(samples=1, top_k=None, reasoning_effort=None):
    return Workload(4096, 2, reasoning_effort, Sampling(samples, 0.8, 0.95, 256), top_k)


def plan(**changes):
    fields = dict(manifest_digest="digest", engine="vllm", version="0.34.0", gpu_uuid="GPU-a",
                  allowance=Allowance(8 << 30, 16 << 30), workload=workload(samples=4),
                  placement=GPU_PLACEMENT, mtp=False)
    fields.update(changes)
    return Plan(**fields)


def lines(*chunks):
    return [f"data: {json.dumps(chunk)}\n".encode() for chunk in chunks] + [b"data: [DONE]\n"]


def delta(index, **fields):
    return {"choices": [{"index": index, "delta": fields, "finish_reason": None}]}


def finish(index, reason):
    return {"choices": [{"index": index, "delta": {}, "finish_reason": reason}]}


def test_reasoning_answer_and_finish_carry_the_single_sample_token_count():
    stream = lines(delta(0, reasoning="think"), delta(0, content="def f"), finish(0, "stop"),
                   {"choices": [], "usage": {"completion_tokens": 7, "prompt_tokens": 30}})
    clock = itertools.count(100)
    events = list(openai_compatible.events([b": keep-alive\n", *stream], 1, lambda: next(clock)))
    assert [(event.kind, event.text) for event in events] == [
        ("reasoning", "think"), ("answer", "def f"), ("finish", "")]
    assert events[-1].finish_reason == "stop" and events[-1].completion_tokens == 7
    assert events[-1].prompt_tokens == 30
    assert events[-1].received_ns == 103


def test_samples_are_kept_apart_and_shared_usage_is_not_split():
    stream = lines(delta(1, reasoning_content="b"), delta(0, content="a"),
                   finish(1, "length"), finish(0, "stop"),
                   {"choices": [], "usage": {"completion_tokens": 9}})
    events = list(openai_compatible.events(stream, 2))
    assert [(event.sample_index, event.kind) for event in events] == [
        (1, "reasoning"), (0, "answer"), (0, "finish"), (1, "finish")]
    assert all(event.completion_tokens is None for event in events)


def test_a_stream_cut_before_done_raises_after_what_arrived():
    stream = [f"data: {json.dumps(delta(0, content='x'))}\n".encode()]
    arrived = []
    with pytest.raises(RuntimeError, match="before"):
        arrived.extend(openai_compatible.events(stream, 1))
    assert [event.kind for event in arrived] == ["answer"]


def test_an_error_inside_a_200_stream_raises():
    stream = lines({"error": {"message": "engine failed", "type": "ServerError", "code": 500}})
    with pytest.raises(RuntimeError, match="engine failed"):
        list(openai_compatible.events(stream, 1))


def test_done_with_a_missing_sample_raises():
    with pytest.raises(RuntimeError, match="2 samples, 1 finished"):
        list(openai_compatible.events(lines(finish(0, "stop")), 2))


def test_the_body_sends_top_k_and_reasoning_effort_only_when_set():
    messages = [{"role": "user", "content": "hi"}]
    plain = openai_compatible.request_body("model", messages, 3, workload())
    assert "top_k" not in plain and "reasoning_effort" not in plain
    assert plain["stream"] and plain["stream_options"] == {"include_usage": True}
    assert (plain["n"], plain["max_tokens"], plain["seed"]) == (1, 256, 3)
    asked = workload(top_k=20, reasoning_effort="high")
    full = openai_compatible.request_body("model", [], 3, asked)
    assert (full["top_k"], full["reasoning_effort"]) == (20, "high")


def test_the_command_turns_the_workload_and_allowance_into_flags():
    built = vllm.command("vllm", "repo/model", "rev", "model", 8100, plan(), 16 << 30)
    assert built[built.index("--max-model-len") + 1] == "4096"
    assert built[built.index("--max-num-seqs") + 1] == "8"
    assert built[built.index("--gpu-memory-utilization") + 1] == "0.5000"
    assert built[built.index("--host") + 1] == "127.0.0.1"
    assert built[built.index("--generation-config") + 1] == "vllm"
    assert "--cpu-offload-gb" not in built and "--engram-config" not in built


def test_vllm_requests_expert_only_uva_and_separate_host_embedding():
    parts = (Placement("dense", "gpu", "gpu"),
             Placement("experts", "split", "gpu", cpu_offload_mib=3584),
             Placement("ngram-embedding", "host", "gpu"))
    args = vllm.command("vllm", "repo/model", "rev", "model", 8100,
                        plan(placement=parts), 16 << 30)
    assert args[args.index("--offload-backend") + 1] == "uva"
    assert args[args.index("--cpu-offload-gb") + 1] == "3.5"
    assert args[args.index("--cpu-offload-params") + 1] == "experts"
    assert json.loads(args[args.index("--engram-config") + 1]) == {"cpu_offload": True}


def test_vllm_resident_embedding_overrides_host_default():
    parts = tuple(Placement(c, "gpu", "gpu") for c in ("dense", "experts", "ngram-embedding"))
    args = vllm.placement_flags(plan(placement=parts))
    assert "--cpu-offload-gb" not in args
    assert json.loads(args[args.index("--engram-config") + 1]) == {"cpu_offload": False}


@pytest.mark.parametrize("bad", [
    Placement("experts", "split", "gpu", cpu_offload_mib=mib)
    for mib in (None, 0, -1, True, 1.5, 16 * 1024 + 1)
] + [
    Placement("experts", "split", "cpu", cpu_offload_mib=256),
    Placement("experts", "split", "gpu", host_layers=2, cpu_offload_mib=256),
    Placement("experts", "gpu", "gpu", cpu_offload_mib=256),
    Placement("dense", "gpu", "gpu"),
])
def test_vllm_rejects_ambiguous_or_unaffordable_offload(bad):
    with pytest.raises(ValueError, match="vLLM"):
        vllm.check(plan(placement=(Placement("dense", "gpu", "gpu"), bad)))


@pytest.mark.parametrize("changes", [
    {"engine": "sglang"}, {"gpu_uuid": None}, {"mtp": True},
    {"placement": (Placement("experts", "host", "cpu"),)},
    {"placement": (Placement("ngram-embedding", "file", "cpu"),)},
])
def test_start_refuses_what_the_adapter_cannot_do(changes, monkeypatch):
    monkeypatch.setattr(process, "is_healthy", lambda url: pytest.fail("checked a server"))
    backend = vllm.VLLM("repo/model", "rev", 8100, Path("serve.log"))
    with pytest.raises(ValueError):
        backend.start(plan(**changes))


def test_start_refuses_a_port_another_server_answers(monkeypatch):
    monkeypatch.setattr(process, "is_healthy", lambda url: True)
    card = machine.GPU("GPU-a", "card", 16 << 30, 12 << 30)
    monkeypatch.setattr(machine, "gpus", lambda: (card,))
    backend = vllm.VLLM("repo/model", "rev", 8100, Path("serve.log"))
    with pytest.raises(RuntimeError, match="already answers"):
        backend.start(plan())


def test_stop_kills_the_group_even_after_the_leader_exited(tmp_path, monkeypatch):
    server = process.ManagedServer("vLLM", "http://127.0.0.1:8100", tmp_path / "serve.log")
    server._process = mock.Mock(pid=12345)
    server._process.poll.return_value = 1
    signals = []
    monkeypatch.setattr(process.os, "killpg", lambda group, sent: signals.append((group, sent)))
    server.stop()
    assert signals == [(12345, process.signal.SIGKILL)]
    assert server._process is None


def test_a_failed_spawn_closes_the_log(tmp_path, monkeypatch):
    backend = vllm.VLLM("repo/model", "rev", 8100, tmp_path / "serve.log")
    monkeypatch.setattr(process, "is_healthy", lambda url: False)
    card = machine.GPU("GPU-a", "card", 16 << 30, 12 << 30)
    monkeypatch.setattr(machine, "gpus", lambda: (card,))
    opened = []
    real_open = open

    def recording_open(*arguments, **options):
        opened.append(real_open(*arguments, **options))
        return opened[-1]

    monkeypatch.setattr("builtins.open", recording_open)
    monkeypatch.setattr(subprocess, "Popen", mock.Mock(side_effect=FileNotFoundError()))
    with pytest.raises(FileNotFoundError):
        backend.start(plan())
    assert opened and all(handle.closed for handle in opened)


def test_stop_and_generate_before_start(tmp_path):
    backend = vllm.VLLM("repo/model", "rev", 8100, tmp_path / "serve.log")
    backend.stop()
    assert not backend.is_healthy()
    with pytest.raises(RuntimeError, match="not been started"):
        backend.generate([], 0)
