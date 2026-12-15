import dataclasses
import hashlib

import pytest

from nacre import manifest

COMMIT = "a" * 40
LISTING = [
    {"type": "file", "path": "model.gguf", "size": 4, "oid": "blob-1",
     "lfs": {"oid": "sha-1", "size": 4}},
    {"type": "file", "path": "config.json", "size": 2, "oid": "blob-2"},
]


def fake_fetch(url, body):
    assert url.endswith(f"/paths-info/{COMMIT}")
    return [entry for entry in LISTING if entry["path"] in body["paths"]]


def pinned():
    weights = manifest.resolve("org/model-GGUF", COMMIT, ["model.gguf"], fake_fetch)
    reference = manifest.resolve("org/model", COMMIT, ["config.json"], fake_fetch)
    engine = manifest.EnginePin("llama.cpp", "b1", "c" * 40, (manifest.Asset("bin.tar.gz", "d"),))
    return manifest.Manifest("model", "Q4_K_M", COMMIT, weights, reference, engine)


def test_resolve_keeps_lfs_sha256_and_git_blob_ids():
    [weights] = pinned().weights
    [config] = pinned().reference
    assert (weights.size_bytes, weights.sha256, weights.git_blob) == (4, "sha-1", "blob-1")
    assert (config.sha256, config.git_blob) == (None, "blob-2")


def test_resolve_refuses_a_branch_and_a_missing_path():
    with pytest.raises(ValueError, match="full commit"):
        manifest.resolve("org/model", "main", ["config.json"], fake_fetch)
    with pytest.raises(ValueError, match="tokenizer.json"):
        manifest.resolve("org/model", COMMIT, ["config.json", "tokenizer.json"], fake_fetch)


def test_the_digest_survives_a_round_trip_and_follows_every_pin(tmp_path):
    original = pinned()
    manifest.dump(original, tmp_path / "pin.json")
    assert manifest.load(tmp_path / "pin.json") == original
    assert manifest.digest(manifest.load(tmp_path / "pin.json")) == manifest.digest(original)
    moved = dataclasses.replace(original, engine=dataclasses.replace(original.engine, tag="b2"))
    assert manifest.digest(moved) != manifest.digest(original)
    assert manifest.weight_bytes(original) == 4


def test_verify_checks_sha256_for_lfs_and_the_git_blob_otherwise(tmp_path):
    content = b"gguf"
    local = tmp_path / "model.gguf"
    local.write_bytes(content)
    lfs = manifest.File("org/m", COMMIT, "model.gguf", 4, "unused",
                        hashlib.sha256(content).hexdigest())
    manifest.verify(lfs, local)
    blob = hashlib.sha1(b"blob 4\0" + content).hexdigest()
    manifest.verify(manifest.File("org/m", COMMIT, "model.gguf", 4, blob, None), local)
    local.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="hash"):
        manifest.verify(lfs, local)
    with pytest.raises(ValueError, match="pinned 5"):
        manifest.verify(dataclasses.replace(lfs, size_bytes=5), local)
