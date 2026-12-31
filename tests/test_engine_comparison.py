"""Run all three adapters through the paired harness with simulated servers and hardware."""

import hashlib
import io
import json
from collections import defaultdict
from dataclasses import asdict, replace

import pytest

from nacre import engines, machine, manifest
from nacre.backends import (Allowance, Placement, Plan, hf_server,
                            openai_compatible, process, sglang, vllm)
from nacre.resources import data_file
from scripts import benchmark_adapters, benchmark_engines, benchmark_report, benchmark_sessions
from tests.test_benchmark_sessions import Reference, Server, desktop, rows

DENSE = Placement("dense", "gpu", "gpu")
PAGED = Placement("experts", "split", "gpu", gpu_experts_per_layer=7)
TABLE = Placement("ngram-embedding", "host", "gpu")


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    # Change names, default and order independently of the production model or hardware.
    path = tmp_path / "study.toml"
    source = (data_file("benchmark_engines.toml").read_text()
              .replace("qwen4-35b-a3b", "lab").replace("desktop", "study")
              .replace('"gguf", "resident", "paged"', '"paged", "local", "resident"')
              .replace('"gguf", "uva", "paged"', '"paged", "local", "uva"')
              .replace('min_version = "0.36.0"', 'min_version = "1.2.0"')
              .replace("cpu_offload_mib = 15360", "cpu_offload_mib = 4608")
              .replace("deployments.gguf", "deployments.local").replace('"gguf"', '"local"')
              .replace("vram_gib = 12", "vram_gib = 20"))
    path.write_text(source)
    revision = "a" * 40
    weight = manifest.File("lab/weights", revision, "test.gguf", 6, "b" * 40,
                           hashlib.sha256(b"weight").hexdigest())
    token = replace(weight, path="tokenizer-compat/tokenizer.json")
    pin = manifest.Manifest("lab", "build", revision, (weight,), (token,),
                            manifest.EnginePin("llama.cpp", "test", revision, ()))
    manifest.dump(pin, tmp_path / "lab-q4_k_m.json")
    (tmp_path / ".complete").write_text(f"test {revision}")
    attrs = {k: asdict(weight)[k] for k in ("size_bytes", "git_blob", "sha256")}
    (tmp_path / "lab-nvfp4.json").write_text(json.dumps(dict(
        model="lab", build="tensors", repo="lab/tensors", revision=revision,
        files={"model.safetensors": attrs})))
    for name in ("test.gguf", "model.safetensors"):
        (tmp_path / name).write_bytes(b"weight")
    monkeypatch.setattr(benchmark_adapters, "try_to_load_from_cache",
                        lambda repo, name, revision: str(tmp_path / name))
    monkeypatch.setattr(engines, "folder", lambda *_: tmp_path)
    monkeypatch.setattr(engines, "llama_server", lambda *_: tmp_path / "server")
    monkeypatch.setattr(hf_server, "runtime_version", lambda *_: "1.2.0+lab")
    return path


@pytest.mark.parametrize("offload", [False, True])
def test_three_adapters_send_matching_requests_one_server_at_a_time(
        tmp_path, monkeypatch, desktop, matrix, offload):
    card = machine.GPU("GPU-a", "card", 24 << 30, 24 << 30)
    host = machine.Machine("Linux", "x86_64", (card,), 64 << 30, 64 << 30, 0, {}, ())
    desktop.memory = replace(desktop.memory, available_ram_bytes=64 << 30, free_vram_bytes=24 << 30)
    monkeypatch.setattr(machine, "gpus", lambda: (card,))
    monkeypatch.setattr(machine, "detect", lambda *_: host)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(benchmark_engines.shutil, "which", lambda name: name)
    tokenizer = tmp_path / "reference tokenizer"
    tokenizer.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(benchmark_engines, "_tokenizer", lambda *_: Reference())
    active, launches, requests = [], [], defaultdict(list)

    def start(server, args, env, cache):
        assert not active and cache == "cold"
        assert f"MemoryMax={40 << 30}" in args and "MemorySwapMax=0" in args
        assert env["CUDA_VISIBLE_DEVICES"] == card.uuid
        if server.engine != "llama.cpp":
            assert env["HF_HUB_OFFLINE"] == "1"
            assert args[args.index("--revision") + 1] == "a" * 40
            assert str(tmp_path) in args
            mode, flag = {"vllm": ("--language-model-only", "--tokenizer"),
                          "sglang": ("--disable-multimodal", "--tokenizer-path")}[server.engine]
            assert mode in args and args[args.index(flag) + 1] == str(tokenizer)
            assert "--trust-remote-code" not in args
        else:
            assert str(tokenizer) not in args
        if server.engine == "vllm":
            assert json.loads(args[args.index("--engram-config") + 1]) == {"cpu_offload": offload}
            assert ("--cpu-offload-gb" in args) == offload
            if offload:
                assert args[args.index("--cpu-offload-gb") + 1] == "4.5"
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

    output = tmp_path / "paired"
    selection = ["--comparison", "uva"] if offload else []
    assert benchmark_engines.main([*selection, "--matrix", str(matrix), "--case", "latency.quick",
                                   "--gpu", card.uuid, "--tokenizer", tokenizer.name,
                                   "--run", str(output)]) == 0
    names = ["sglang", "llama.cpp", "vllm"]
    assert not active and launches == names + names[1:] + names[:1] + names[2:] + names[:2]
    assert requests["llama.cpp"] == requests["vllm"] == requests["sglang"]
    assert len(requests["sglang"]) == 30
    assert requests["sglang"][0]["chat_template_kwargs"]["enable_thinking"] is False
    recorded = rows(output, "measurements")
    assert len(recorded) == 81
    assert {row["placement"][1]["cpu_offload_mib"] for row in recorded
            if row["engine"] == "vllm"} == {4608 if offload else None}
    report = benchmark_report.report(output, baseline="local")
    assert all(row["completed"] == row["requests"] for row in report["results"])
    assert report["comparison"]["name"] == ("uva" if offload else "study")
    assert report["comparison"]["kind"] == "deployment"
    (output / "comparison.json").write_text(json.dumps(dict(report["comparison"], kind="engine")))
    with pytest.raises(ValueError, match="Engine comparison"):
        benchmark_report.report(output)


def test_bad_tokenizer_pin_stops_all_servers_before_launch(matrix, monkeypatch, capsys):
    monkeypatch.setattr(machine, "detect", lambda *_: pytest.fail("unexpected hardware probe"))
    (matrix.parent / "tokenizer.json").write_bytes(b"broken")
    output = matrix.parent / "blocked"
    with pytest.raises(SystemExit):
        benchmark_engines.main(["--matrix", str(matrix), "--gpu", "GPU-a",
                                "--tokenizer", str(matrix.parent), "--run", str(output)])
    assert "hash differs" in capsys.readouterr().err and not output.exists()


def test_preview_reports_every_blocker_and_run_never_drops_a_candidate(matrix, monkeypatch, capsys):
    monkeypatch.setattr(machine, "detect", lambda *_: pytest.fail("unexpected hardware probe"))
    monkeypatch.setattr(benchmark_sessions, "run", lambda *_a, **_kw: pytest.fail("unexpected run"))
    matrix.write_text(matrix.read_text().replace("vram_gib = 20", "vram_gib = 12"))
    (matrix.parent / "model.safetensors").write_bytes(b"partial")

    def version(engine, _):
        if engine == "sglang":
            raise FileNotFoundError("test runtime")
        return "1.1.9"

    monkeypatch.setattr(hf_server, "runtime_version", version)
    args = ["--matrix", str(matrix), "--case", "latency.chat"]
    assert benchmark_engines.main(args) == 0
    preview = capsys.readouterr().out
    assert "9 sequential sessions" in preview and "minimum 15 GiB" in preview
    assert "pinned files missing" in preview and "runtime unavailable" in preview
    assert "requires vllm >= 1.2.0" in preview
    output = matrix.parent / "blocked"
    with pytest.raises(SystemExit):
        benchmark_engines.main(args + ["--gpu", "GPU-a", "--tokenizer", ".", "--run", str(output)])
    assert "Comparison blocked" in capsys.readouterr().err and not output.exists()


@pytest.mark.parametrize("installed,reason", [("1.2.0rc1", "requires"), ("unknown", "cannot verify")])
def test_offload_version_alone_can_block_the_whole_comparison(
        matrix, monkeypatch, capsys, installed, reason):
    monkeypatch.setattr(hf_server, "runtime_version", lambda *_: installed)
    monkeypatch.setattr(machine, "detect", lambda *_: pytest.fail("unexpected hardware probe"))
    args = ["--matrix", str(matrix), "--case", "latency.quick", "--comparison", "uva"]
    output = matrix.parent / "blocked"
    with pytest.raises(SystemExit):
        benchmark_engines.main(args + ["--gpu", "GPU-a", "--tokenizer", ".", "--run", str(output)])
    preview = capsys.readouterr()
    assert f"{reason} vllm >= 1.2.0" in preview.out
    assert "Comparison blocked" in preview.err and not output.exists()


def test_engine_comparison_requires_the_same_files_and_placement(matrix):
    _, group, candidates, _, _ = benchmark_engines.load(matrix, "resident", "preview", None, None)
    assert group["kind"] == "engine" and len(candidates) == 2
    source = matrix.read_text()
    for change in ('"resident", "paged"', '"local", "resident"', '"resident", "resident"'):
        matrix.write_text(source.replace('"resident", "resident-sglang"', change))
        with pytest.raises(ValueError, match="identical|unique"):
            benchmark_engines.load(matrix, "resident", "preview", None, None)


def test_checksum_rejects_same_size_corruption_before_any_run(matrix, monkeypatch):
    host = machine.Machine("Linux", "x86_64", (machine.GPU("GPU-a", "test", 64 << 30, 64 << 30),),
                           64 << 30, 64 << 30, 0, {}, ())
    monkeypatch.setattr(machine, "detect", lambda *_: host)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(benchmark_engines.shutil, "which", lambda name: name)
    _, _, candidates, _, _ = benchmark_engines.load(matrix, "resident", "GPU-a", None, None)
    (matrix.parent / "model.safetensors").write_bytes(b"broken")
    with pytest.raises(ValueError, match="hash differs"):
        benchmark_engines._verify(candidates, "GPU-a")


@pytest.mark.parametrize("old,new", [
    ("vram_gib = 20", "vram_gib = true"), ('engine = "sglang"', 'engine = "other"'),
    ('min_version = "1.2.0"', 'min_version = "unknown"'),
    ('min_version = "1.2.0"', 'min_version = 1'),
    ("gpu_experts_per_layer = 32", "gpu_experts_per_layer = 0"),
    ("gpu_experts_per_layer = 32", "gpu_experts_per_layer = 32, cpu_offload_mib = 1"),
    ('pin = "lab-nvfp4.json"', 'pin = "../lab-nvfp4.json"'),
    ('compute = "cpu"', 'compute = "unknown"'), ('kind = "deployment"', 'kind = "typo"'),
])
def test_invalid_matrix_is_rejected(matrix, old, new):
    matrix.write_text(matrix.read_text().replace(old, new))
    with pytest.raises(ValueError):
        benchmark_engines.load(matrix, None, "preview", None, None)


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


def test_isolated_runtime_finds_its_own_compiler_without_changing_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    executable = tmp_path / "bin" / "other-engine"
    executable.parent.mkdir()
    executable.touch(mode=0o700)
    assert hf_server.runtime_environment(str(executable)) == {}
    (tmp_path / "pyvenv.cfg").touch()
    cuda = tmp_path / "lib/python3.14/site-packages/nvidia/cu14"
    (cuda / "bin").mkdir(parents=True)
    (cuda / "bin/nvcc").touch(mode=0o700)
    env = hf_server.runtime_environment(str(executable))
    assert env["VIRTUAL_ENV"] == str(tmp_path) and env["CUDA_HOME"] == str(cuda)
    assert env["PATH"] == f"{executable.parent}:{cuda}/bin:/usr/bin"
    assert hf_server.os.environ["PATH"] == "/usr/bin" and "CUDA_HOME" not in hf_server.os.environ
    monkeypatch.setenv("CUDA_PATH", "/explicit")
    assert "CUDA_HOME" not in hf_server.runtime_environment(str(executable))
    monkeypatch.delenv("CUDA_PATH")
    other = cuda.parent / "another/bin"
    other.mkdir(parents=True)
    (other / "nvcc").touch(mode=0o700)
    assert "CUDA_HOME" not in hf_server.runtime_environment(str(executable))
