import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from nacre import engines, manifest
from nacre.backends import Allowance, Placement, Plan, Workload, llama_cpp
from nacre.gen import Sampling

DENSE = Placement("dense", "gpu", "gpu")
TABLE_ON_DISK = Placement("ngram-embedding", "file", "cpu")


def tarball(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            bundle.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def plan(experts=Placement("experts", "split", "cpu", host_layers=24), samples=1, **changes):
    fields = dict(manifest_digest="digest", engine="llama.cpp", version="b1", gpu_uuid="GPU-a",
                  allowance=Allowance(12 << 30, 32 << 30),
                  workload=Workload(8192, 2, "high", Sampling(samples, 1.0, 0.95, 4096), 20),
                  placement=(DENSE, experts, TABLE_ON_DISK), mtp=False)
    fields.update(changes)
    return Plan(**fields)


def test_install_checks_each_asset_and_unpacks_once(tmp_path, monkeypatch):
    archive = tarball({"llama-b1/llama-server": b"#!/bin/sh\n", "llama-b1/libggml.so": b"x"})
    pin = manifest.EnginePin("llama.cpp", "b1", "c" * 40,
                             (manifest.Asset("bin.tar.gz", hashlib.sha256(archive).hexdigest()),))
    fetched = []

    def urlopen(url, timeout):
        fetched.append(url)
        return io.BytesIO(archive)

    monkeypatch.setattr(engines.urllib.request, "urlopen", urlopen)
    installed = engines.install(pin, tmp_path)
    assert engines.llama_server(pin, tmp_path) == installed / "release/llama-b1/llama-server"
    assert engines.install(pin, tmp_path) == installed
    assert fetched == [f"{engines.RELEASES}/b1/bin.tar.gz"]


def test_install_refuses_an_asset_whose_hash_differs(tmp_path, monkeypatch):
    pin = manifest.EnginePin("llama.cpp", "b1", "c" * 40, (manifest.Asset("bin.tar.gz", "0"),))
    monkeypatch.setattr(engines.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(tarball({"a": b"a"})))
    with pytest.raises(ValueError, match="sha256"):
        engines.install(pin, tmp_path)
    assert not engines.folder(pin, tmp_path).exists()


@pytest.mark.parametrize("experts,expected", [
    (Placement("experts", "gpu", "gpu"), []),
    (Placement("experts", "host", "cpu"), ["--cpu-moe"]),
    (Placement("experts", "split", "cpu", host_layers=24), ["--n-cpu-moe", "24"]),
])
def test_expert_placement_becomes_flags_with_fitting_off(experts, expected):
    flags = llama_cpp.placement_flags((DENSE, experts, TABLE_ON_DISK))
    assert flags[:4] == ["--fit", "off", "--n-gpu-layers", "all"]
    assert flags[4:-2] == expected
    assert flags[-2:] == ["--lazy-mode", "auto"]


@pytest.mark.parametrize("placement", [
    (DENSE, TABLE_ON_DISK),
    (DENSE, Placement("experts", "split", "cpu"), TABLE_ON_DISK),
    (DENSE, Placement("experts", "split", "gpu", gpu_experts_per_layer=32), TABLE_ON_DISK),
    (Placement("dense", "host", "cpu"), Placement("experts", "gpu", "gpu"), TABLE_ON_DISK),
    (DENSE, Placement("experts", "gpu", "gpu"), Placement("ngram-embedding", "gpu", "gpu")),
])
def test_placements_llama_cpp_cannot_honor_are_refused(placement):
    with pytest.raises(ValueError):
        llama_cpp.placement_flags(placement)


def test_the_command_caps_host_memory_and_sizes_context_per_slot():
    built = llama_cpp.command(Path("/srv/llama-server"), Path("/w/model-00001.gguf"), "model",
                              8200, plan())
    assert built[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert f"MemoryMax={32 << 30}" in built and "MemorySwapMax=0" in built
    assert built[built.index("--ctx-size") + 1] == str(8192 * 2)
    assert built[built.index("--parallel") + 1] == "2"
    assert built[built.index("--host") + 1] == "127.0.0.1"
    assert built[built.index("--reasoning-format") + 1] == "deepseek"


def test_reasoning_effort_goes_through_the_template_options():
    body = llama_cpp.request_body("model", [], 1, plan().workload)
    assert body["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert "reasoning_effort" not in body and body["top_k"] == 20
    quiet = plan().workload.__class__(8192, 1, "off", plan().workload.sampling, 20)
    assert llama_cpp.request_body("model", [], 1, quiet)["chat_template_kwargs"] == {
        "reasoning_effort": "off", "enable_thinking": False}


@pytest.mark.parametrize("changes", [{"engine": "vllm"}, {"gpu_uuid": None}, {"mtp": True}])
def test_check_refuses_other_plans(changes):
    with pytest.raises(ValueError):
        llama_cpp.check(plan(**changes))


def test_check_refuses_several_samples_per_request():
    with pytest.raises(ValueError, match="one sample"):
        llama_cpp.check(plan(samples=4))
