"""Install pinned engine releases into nacre's data folder; nothing goes system-wide."""

import hashlib
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

from nacre import manifest

DATA = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "nacre"
RELEASES = "https://github.com/ggml-org/llama.cpp/releases/download"
CHUNK_BYTES = 1 << 24


def folder(pin: manifest.EnginePin, data: Path = DATA) -> Path:
    # A home directory may be shared between Linux and macOS.
    suffix = "-macos-arm64" if any("macos-arm64" in a.name for a in pin.assets) else ""
    return data / "engines" / pin.name / (pin.tag + suffix)


def _download_verified(url: str, target: Path, sha256: str) -> None:
    partial = target.with_suffix(target.suffix + ".partial")
    hasher = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as handle:
        while chunk := response.read(CHUNK_BYTES):
            hasher.update(chunk)
            handle.write(chunk)
    if hasher.hexdigest() != sha256:
        partial.unlink()
        raise ValueError(f"{url}: sha256 differs from the pin")
    partial.rename(target)


def install(pin: manifest.EnginePin, data: Path = DATA) -> Path:
    """Download each pinned asset, check its sha256, unpack it; return the install folder."""
    if pin.name != "llama.cpp":
        raise NotImplementedError(f"no installer for {pin.name}")
    destination = folder(pin, data)
    if (destination / ".complete").exists():
        return destination
    staging = destination.with_name(destination.name + ".staging")
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "downloads").mkdir(parents=True)
    for asset in pin.assets:
        archive = staging / "downloads" / asset.name
        _download_verified(f"{RELEASES}/{pin.tag}/{asset.name}", archive, asset.sha256)
        with tarfile.open(archive) as bundle:
            # The data filter refuses absolute paths, links out of the folder and devices.
            bundle.extractall(staging / "release", filter="data")
    (staging / ".complete").write_text(f"{pin.tag} {pin.commit}\n")
    shutil.rmtree(destination, ignore_errors=True)
    staging.rename(destination)
    return destination


def llama_server(pin: manifest.EnginePin, data: Path = DATA) -> Path:
    found = sorted(folder(pin, data).glob("release/**/llama-server"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one llama-server under {folder(pin, data)}")
    return found[0]
