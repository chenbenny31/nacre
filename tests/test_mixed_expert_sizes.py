"""Exercise a nonuniform GGUF catalog without downloading weights or probing hardware."""

import json

import pytest

from nacre import catalog, desktop, machine, manifest, planning
from scripts import precompute_profiles

MIB = 1 << 20


def load_fixture(folder, layers, sizes):
    weight = manifest.File("lab/model", "a" * 40, "sample.gguf", 1, "b" * 40, "c" * 64)
    engine = manifest.EnginePin("llama.cpp", "test", "d" * 40, ())
    pin = manifest.Manifest("sample", "mixed", "e" * 40, (weight,), (), engine)
    manifest.dump(pin, folder / "sample.json")
    path = folder / "desktop.toml"
    path.write_text(f'''default = "lab"
[models.lab]
title = "Offline fixture"
engine = "llama.cpp"
default_build = "mixed"
context = 2048
temperature = 0.5
top_p = 1.0
gpu_reserve_mib = 128
host_reserve_mib = 256
dense_bytes = {512 * MIB}
expert_layers = {layers}
[models.lab.builds.mixed]
manifest = "sample.json"
expert_bytes_per_layer = {json.dumps(sizes)}
''')
    return catalog.load(path)


def test_mixed_catalog_preserves_layer_order_through_offline_selection(tmp_path, monkeypatch):
    sizes = [256, 256, 512, 1024, 512]
    models, model = load_fixture(tmp_path, len(sizes), [n * MIB for n in sizes])
    (tmp_path / "placements.json").write_text(json.dumps(precompute_profiles.export(models)))
    monkeypatch.setattr(catalog, "data_file", lambda name: tmp_path / name)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    gpu = machine.GPU("GPU-test", "test", 16 << 30, 16 << 30)
    host = machine.Machine("Linux", "x86_64", (gpu,), 64 << 30, 64 << 30, 0, {}, ())
    result = desktop.search(planning.preview(host, {}), model)
    assert [row["host_expert_bytes"] // MIB for row in result.feasible] == [
        0, 256, 512, 1024, 2048, 2560]
    # The first 1 GiB takes three layers. The next 1 GiB takes just one.
    assert [row["host_layers"] for row in result.shortlist] == [0, 3, 4]
    split = result.shortlist[1]
    assert split["gpu_estimate_bytes"] == (512 + 1536 + 128) * MIB
    assert split["host_minimum_bytes"] == (1024 + 256) * MIB
    assert desktop.plan(model, split, 64).placement[1].host_layers == 3
    shared, = precompute_profiles.precompute(model, unified=True)
    assert shared.host_minimum_bytes == (512 + 2560 + 128 + 256) * MIB


def test_fingerprint_depends_on_order_and_preserves_uniform_catalogs(tmp_path):
    def fingerprint(sizes):
        return load_fixture(tmp_path, 3, sizes)[1].fingerprint

    assert fingerprint(32) == fingerprint([32, 32, 32])
    assert fingerprint([32, 64, 32]) != fingerprint([64, 32, 32])


@pytest.mark.parametrize("layers,sizes", [
    (0, []), (0, [32]), (2, [32]), (1, [32, 64]), (2, [32, 0]), (2, [32, -1]),
    (2, [32, True]), (2, [32, 1.5]), (2, [32, "64"]), (2, True), (65537, 1),
])
def test_invalid_expert_sizes_fail_when_reading_the_catalog(tmp_path, layers, sizes):
    with pytest.raises(ValueError, match="expert"):
        load_fixture(tmp_path, layers, sizes)
