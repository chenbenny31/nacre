"""Pinned files of one model build and its engine. A plan records the manifest's digest."""

import dataclasses
import hashlib
import json
import re
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

HUB = "https://huggingface.co"
COMMIT = re.compile(r"[0-9a-f]{40}")
CHUNK_BYTES = 1 << 24


@dataclasses.dataclass(frozen=True)
class File:
    """LFS files carry a sha256; small files kept in git carry only their git blob id."""

    repo: str
    revision: str
    path: str
    size_bytes: int
    git_blob: str
    sha256: str | None


@dataclasses.dataclass(frozen=True)
class Asset:
    name: str
    sha256: str


@dataclasses.dataclass(frozen=True)
class EnginePin:
    """A release by tag and commit, and the prebuilt downloads it is installed from."""

    name: str
    tag: str
    commit: str
    assets: tuple[Asset, ...]


@dataclasses.dataclass(frozen=True)
class Manifest:
    """Weights are what the engine loads; reference files are the official tokenizer,
    template and configs that the build is checked against."""

    model: str
    build: str
    source_revision: str
    weights: tuple[File, ...]
    reference: tuple[File, ...]
    engine: EnginePin


def digest(manifest: Manifest) -> str:
    canonical = json.dumps(dataclasses.asdict(manifest), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def weight_bytes(manifest: Manifest) -> int:
    return sum(file.size_bytes for file in manifest.weights)


def dump(manifest: Manifest, path: Path) -> None:
    path.write_text(json.dumps(dataclasses.asdict(manifest), indent=2) + "\n")


def load(path: Path) -> Manifest:
    fields = json.loads(path.read_text())
    engine = fields["engine"]
    assets = engine["assets"]
    return Manifest(
        model=fields["model"],
        build=fields["build"],
        source_revision=fields["source_revision"],
        weights=tuple(File(**file) for file in fields["weights"]),
        reference=tuple(File(**file) for file in fields["reference"]),
        engine=EnginePin(**{**engine, "assets": tuple(Asset(**asset) for asset in assets)}),
    )


def _post_json(url: str, body: dict) -> object:
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def resolve(repo: str, revision: str, paths: Sequence[str],
            fetch: Callable[[str, dict], object] = _post_json) -> tuple[File, ...]:
    """Sizes and hashes from the Hub's metadata, without fetching the files."""
    if not COMMIT.fullmatch(revision):
        # A branch name moves; only a commit pins.
        raise ValueError(f"{revision!r} is not a full commit id")
    listed = fetch(f"{HUB}/api/models/{repo}/paths-info/{revision}", {"paths": list(paths)})
    by_path = {entry["path"]: entry for entry in listed if entry.get("type") == "file"}
    missing = [path for path in paths if path not in by_path]
    if missing:
        raise ValueError(f"not in {repo}@{revision}: {missing}")
    files = []
    for path in paths:
        entry = by_path[path]
        lfs = entry.get("lfs")
        files.append(File(repo, revision, path, entry["size"], entry["oid"],
                          lfs["oid"] if lfs else None))
    return tuple(files)


def download(file: File) -> Path:
    """Fetch one pinned file into the Hugging Face cache and check it; return its path."""
    from huggingface_hub import hf_hub_download

    local = Path(hf_hub_download(file.repo, file.path, revision=file.revision))
    verify(file, local)
    return local


def verify(file: File, local: Path) -> None:
    """Raise unless the local copy has the pinned size and hash."""
    size = local.stat().st_size
    if size != file.size_bytes:
        raise ValueError(f"{local}: {size} bytes, pinned {file.size_bytes}")
    if file.sha256 is not None:
        hasher, expected = hashlib.sha256(), file.sha256
    else:
        # Git hashes a blob as "blob <size>\0" followed by its bytes.
        hasher, expected = hashlib.sha1(f"blob {size}\0".encode()), file.git_blob
    with open(local, "rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            hasher.update(chunk)
    if hasher.hexdigest() != expected:
        raise ValueError(f"{local}: hash differs from the pin")
