"""Run all three adapters through the paired harness with simulated servers and hardware."""

import io
import json
from collections import defaultdict
from dataclasses import replace

import pytest

from nacre import engines, machine, manifest
from nacre.backends import (Allowance, Placement, Plan, hf_server, llama_cpp,
                            openai_compatible, process, sglang, vllm)
from scripts import benchmark_report, benchmark_sessions
from tests.test_benchmark_sessions import Reference, Server, desktop, rows

DENSE = Placement("dense", "gpu", "gpu")
PAGED = Placement("experts", "split", "gpu", gpu_experts_per_layer=7)
TABLE = Placement("ngram-embedding", "host", "gpu")


def test_three_adapters_send_matching_requests_one_server_at_a_time(tmp_path, monkeypatch, desktop):
    pin = manifest.Manifest("model", "build", "rev", (), (),
                            manifest.EnginePin("llama.cpp", "test", "rev", ()))
    card = machine.GPU("GPU-a", "card", 16, 16)
    monkeypatch.setattr(machine, "gpus", lambda: (card,))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(engines, "llama_server", lambda *_: tmp_path / "server")
    monkeypatch.setattr(hf_server, "runtime_version", lambda *_: "test")
    active, launches, requests = [], [], defaultdict(list)

    def start(server, args, env, cache):
        assert not active and cache == "cold"
        assert "MemoryMax=40" in args and "MemorySwapMax=0" in args
        assert env["CUDA_VISIBLE_DEVICES"] == card.uuid
        if server.engine != "llama.cpp":
            assert env["HF_HUB_OFFLINE"] == "1"
            assert args[args.index("--revision") + 1] == "rev"
        server.meters = Server(server.engine, []).meters
        active.append(server.engine)
        launches.append(server.engine)

    def response(request, timeout):
        engine, = active
        body = json.loads(request.data)
        requests[engine].append(body)
        inputs = sum(len(m["content"].split()) + 1 for m in body["messages"]) + 1
        chunks = [
            {"choices": [{"index": 0, "delta": {"content": "word " * 128}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": inputs, "completion_tokens": 128}},
        ]
        data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return io.BytesIO(data.encode())

    monkeypatch.setattr(process.ManagedServer, "start", start)
    monkeypatch.setattr(process.ManagedServer, "stop", lambda server: active.remove(server.engine))
    monkeypatch.setattr(openai_compatible.urllib.request, "urlopen", response)

    def factory(adapter, placement):
        def build(workload, log):
            if adapter is llama_cpp.LlamaCpp:
                backend = adapter(pin, Server.weights, 8000, log)
                digest = manifest.digest(pin)
            else:
                backend = adapter("lab/example", "rev", 8000, log, weights=Server.weights)
                digest = "safetensors"
            caps = backend.capabilities()
            return backend, Plan(digest, caps.engine, caps.version, card.uuid,
                                 Allowance(12, 40), workload, placement, False)
        return build

    candidates = {
        "local": factory(llama_cpp.LlamaCpp, (DENSE, Placement("experts", "gpu", "gpu"),
                                              Placement("ngram-embedding", "file", "cpu"))),
        "resident": factory(vllm.VLLM, (Placement("model", "gpu", "gpu"),)),
        "paged": factory(sglang.SGLang, (DENSE, PAGED, TABLE)),
    }
    output = tmp_path / "paired"
    benchmark_sessions.run(candidates, Reference(), output, case="latency.quick")
    names = ["llama.cpp", "vllm", "sglang"]
    assert not active and launches == names + names[1:] + names[:1] + names[2:] + names[:2]
    assert requests["llama.cpp"] == requests["vllm"] == requests["sglang"]
    assert len(requests["sglang"]) == 30
    assert requests["sglang"][0]["chat_template_kwargs"]["enable_thinking"] is False
    assert len(rows(output, "measurements")) == 81
    report = benchmark_report.report(output, baseline="local")
    assert all(row["completed"] == row["requests"] for row in report["results"])


def test_sglang_command_uses_only_the_requested_placement_and_budget():
    trial = benchmark_sessions.protocol.trials()[0]
    plan = Plan("digest", "sglang", "test", "GPU-a", Allowance(10, 40), trial.workload,
                (DENSE, PAGED, TABLE), False)
    args = sglang.command("sglang", "lab/model", "rev", "local", 8888, plan, 16)
    assert args[args.index("--context-length") + 1] == str(trial.workload.context_tokens)
    assert args[args.index("--mem-fraction-static") + 1] == "0.6250"
    assert args[args.index("--max-running-requests") + 1] == "1"
    assert args[args.index("--max-total-tokens") + 1] == str(trial.workload.context_tokens)
    assert args[args.index("--paged-experts-num-resident") + 1] == "7"
    assert "--ple-offload-embedding" in args and "--enable-paged-experts" in args
    assert "--no-ple-offload-embedding" not in args
    assert sglang.placement_flags((Placement("model", "gpu", "gpu"),)) == [
        "--no-ple-offload-embedding"]
    assert "--no-ple-offload-embedding" in sglang.placement_flags(
        (DENSE, PAGED, replace(TABLE, storage="gpu")))


@pytest.mark.parametrize("placement", [
    (), (DENSE, DENSE), (DENSE, replace(PAGED, gpu_experts_per_layer=0)),
    (DENSE, replace(PAGED, compute="cpu")), (DENSE, replace(PAGED, host_layers=1)),
    (DENSE, PAGED, replace(TABLE, storage="file")),
])
def test_sglang_rejects_unsupported_placements(placement):
    with pytest.raises(ValueError, match="SGLang"):
        sglang.placement_flags(placement)


@pytest.mark.parametrize("adapter", [vllm.VLLM, sglang.SGLang])
def test_recheck_device_and_free_memory_before_start(tmp_path, monkeypatch, adapter):
    backend = adapter("lab/model", "rev", 8000, tmp_path / "log")
    trial = benchmark_sessions.protocol.trials()[0]
    plan = Plan("pin", backend.engine, "test", "GPU-a", Allowance(12, 40), trial.workload,
                (DENSE,), False)
    monkeypatch.setattr(machine, "gpus", lambda: (machine.GPU("GPU-a", "card", 16, 11),))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="not visible"):
        backend.start(plan)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="no longer fits"):
        backend.start(plan)
    assert not backend.is_healthy() and not backend.log_path.exists()


def test_check_version_in_engine_environment_without_importing_it(tmp_path, monkeypatch):
    executable = tmp_path / "bin" / "sglang"
    with pytest.raises(FileNotFoundError, match="Missing sglang"):
        hf_server.runtime_version("sglang", str(executable))
    executable.parent.mkdir()
    executable.touch(mode=0o700)

    def version(args, **kwargs):
        assert args[0] == str(executable.with_name("python"))
        assert args[-1] == "sglang" and "importlib.metadata" in args[-2]
        return "1.0\n"

    monkeypatch.setattr(hf_server.subprocess, "check_output", version)
    assert hf_server.runtime_version("sglang", str(executable)) == "1.0"
