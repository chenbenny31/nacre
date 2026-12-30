"""Locate the shared catalog without importing a model or inference backend."""

import sysconfig
from pathlib import Path


def data_file(name: str) -> Path:
    checkout = Path(__file__).resolve().parents[1] / "catalog"
    if (checkout / "profiles.toml").is_file():
        return checkout / name
    return Path(sysconfig.get_path("data")) / "share/nacre" / name
