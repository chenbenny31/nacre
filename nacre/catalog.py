"""Desktop model metadata. Reading the catalog never downloads model or runtime files."""

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from nacre import gguf_layout, manifest
from nacre.backends import Workload
from nacre.gen import Sampling
from nacre.resources import data_file


@dataclass(frozen=True)
class Model:
    alias: str
    title: str
    quantization: str
    pin: manifest.Manifest
    layout: gguf_layout.Layout
    gpu_reserve: int
    host_reserve: int
    context: int
    temperature: float
    top_p: float
    top_k: int | None = None
    presence_penalty: float = 0
    reasoning_effort: str | None = None
    macos_arm64: manifest.Asset | None = None
    idle_training = False  # The GGUF adapter has no training implementation.

    @property
    def engine(self):
        return self.pin.engine.name

    def for_metal(self):
        if not self.macos_arm64:
            raise ValueError(f"No pinned Apple Silicon runtime for {self.label}.")
        engine = replace(self.pin.engine, assets=(self.macos_arm64,))
        return replace(self, pin=replace(self.pin, engine=engine))

    @property
    def label(self):
        return f"{self.title} {self.quantization}"

    @property
    def fingerprint(self):
        # Measurements also depend on template options and memory estimates.
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def workload(self, max_tokens):
        if not 0 < max_tokens < self.context:
            raise ValueError(f"Choose an output limit below the {self.context} token context.")
        return Workload(self.context, 1, self.reasoning_effort,
                        Sampling(1, self.temperature, self.top_p, max_tokens), self.top_k)


@dataclass(frozen=True)
class TransformersModel:
    """A pinned, in-process model with a single set of weights."""

    alias: str
    engine: str
    title: str
    repo: str
    revision: str
    files: tuple[str, ...]
    download_gb: float
    context: int
    min_pool_gib: int
    host_with_gpu_gib: int
    idle_training: bool = False

    def __post_init__(self):
        if (not self.title.strip() or not self.repo.strip() or not manifest.COMMIT.fullmatch(self.revision)
                or not self.files or not all(f and f != ".." and Path(f).name == f for f in self.files)
                or not any(f.endswith(".safetensors") for f in self.files)):
            raise ValueError(f"Invalid model pin for {self.alias}")
        if (any(type(x) is not int or x <= 0 for x in (self.context, self.min_pool_gib, self.host_with_gpu_gib))
                or type(self.download_gb) not in (int, float) or not math.isfinite(self.download_gb)
                or self.download_gb <= 0 or type(self.idle_training) is not bool):
            raise ValueError(f"Invalid runtime settings for {self.alias}")

    @property
    def label(self):
        return self.title


@dataclass(frozen=True)
class Server:
    model: str
    port: int

    def __post_init__(self):
        if not self.model.strip() or type(self.port) is not int or not 0 < self.port <= 65535:
            raise ValueError("Invalid local server alias or port")


class Catalog(Mapping[str, Model | TransformersModel]):
    """Looking up an alias returns its default build, as in single-build catalogs."""

    def __init__(self, entries, alternative=None, server=None):
        self._entries = entries
        if alternative is not None and alternative not in entries:
            raise ValueError(f"Unknown alternative model {alternative!r}")
        self.alternative = alternative
        self.server = server

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, alias):
        return self._entries[alias][0]

    def builds(self, alias: str) -> tuple[Model, ...]:
        """Return GGUF builds in preference order. In-process models have no GGUFs."""
        if isinstance(self[alias], TransformersModel):
            return ()
        return self._entries[alias]

    def resolve(self, alias: str, build: str | None = None) -> Model | TransformersModel:
        if build is None:
            return self[alias]
        choices = self.builds(alias)
        if not choices:
            raise ValueError("--build only applies to catalog GGUF models.")
        for model in choices:
            if model.quantization.casefold() == build.casefold():
                return model
        names = ", ".join(model.quantization for model in choices)
        raise ValueError(f"Unknown build {build!r} for {alias}. Choose from {names}.")

    def suggestion(self, alias):
        if not self.alternative or self.alternative == alias:
            return ""
        return f" Try nacre --model {self.alternative}."


def _expert_sizes(alias, layers, sizes):
    """Accept a uniform byte count or one count per layer in GGUF block order."""
    if layers > 65536:
        raise ValueError(f"Too many expert_layers for {alias}")
    if type(sizes) is int:
        if layers == sizes == 0:
            return {}
        if layers and sizes > 0:
            return dict.fromkeys(range(layers), sizes)
    if (isinstance(sizes, list) and layers and len(sizes) == layers
            and all(type(n) is int and n > 0 for n in sizes)):
        return dict(enumerate(sizes))
    raise ValueError(f"Invalid expert_bytes_per_layer for {alias}. Set expert_layers and supply "
                     "one positive byte count or a list matching the layer count.")


def _entry(folder, alias, values):
    fields = dict(values)
    name = fields.pop("manifest")
    if Path(name).name != name or not name.endswith(".json"):
        raise ValueError("Use a manifest filename in the catalog directory.")
    pin = manifest.load(folder / name)
    engine = fields.pop("engine", pin.engine.name)
    if engine != pin.engine.name:
        raise ValueError(f"Engine {engine!r} does not match {name} ({pin.engine.name})")
    if pin.engine.name != "llama.cpp" or not pin.weights or not all(
            w.path.endswith(".gguf") for w in pin.weights):
        raise ValueError("Expected a pinned llama.cpp GGUF build.")
    if "macos_arm64" in fields:
        asset = manifest.Asset(**fields["macos_arm64"])
        if (asset.name != f"llama-{pin.engine.tag}-bin-macos-arm64.tar.gz"
                or not re.fullmatch("[a-f0-9]{64}", asset.sha256)):
            raise ValueError("The Apple Silicon asset must match the pinned llama.cpp release.")
        fields["macos_arm64"] = asset

    def size(key, default=None):
        n = fields.pop(key) if default is None else fields.pop(key, default)
        if type(n) is not int or n < (1 if default is None else 0):
            raise ValueError(f"Invalid {key} for {alias}")
        return n

    experts = _expert_sizes(alias, size("expert_layers", 0), fields.pop("expert_bytes_per_layer", 0))
    layout = gguf_layout.Layout(None, size("dense_bytes"), size("table_bytes", 0), experts)
    model = Model(alias=alias, pin=pin, layout=layout, gpu_reserve=size("gpu_reserve_mib") << 20,
                  host_reserve=size("host_reserve_mib") << 20, context=size("context"), **fields)
    if not all(isinstance(value, str) and value.strip() for value in (model.title, model.quantization)):
        raise ValueError(f"Invalid title or quantization for {alias}")
    sampling = (model.temperature, model.top_p, model.presence_penalty)
    if (model.context < 2 or not all(type(x) in (int, float) and math.isfinite(x) for x in sampling)
            or model.temperature < 0 or not 0 < model.top_p <= 1
            or (model.top_k is not None and (type(model.top_k) is not int or model.top_k <= 0))):
        raise ValueError(f"Invalid generation settings for {alias}")
    return model


def _transformers_entry(folder, alias, values):
    fields = dict(values)
    files = fields.pop("files")
    if not isinstance(files, list):
        raise ValueError(f"Expected a list of files for {alias}")
    return (TransformersModel(alias=alias, files=tuple(files), **fields),)


def _gguf_builds(folder, alias, values):
    common = dict(values)
    if "builds" not in common:
        return (_entry(folder, alias, common),)
    builds = common.pop("builds")
    default = common.pop("default_build")
    if default not in builds:
        raise ValueError(f"Unknown default_build {default!r} for {alias}")
    if "manifest" in common or "quantization" in common:
        raise ValueError(f"Specify each manifest under {alias}.builds")
    allowed = {"manifest", "dense_bytes", "table_bytes", "expert_layers",
               "expert_bytes_per_layer", "gpu_reserve_mib", "host_reserve_mib"}
    models = []
    names = set()
    for name, fields in builds.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.casefold() in names:
            raise ValueError(f"Invalid or duplicate build {name!r} for {alias}")
        names.add(name.casefold())
        if extra := fields.keys() - allowed:
            raise ValueError(f"Unexpected build settings for {alias}.{name}: {sorted(extra)}")
        model = _entry(folder, alias, {**common, **fields, "quantization": name})
        models.append(model)
    if len({(m.pin.model, m.pin.source_revision) for m in models}) != 1:
        raise ValueError(f"All builds of {alias} must share one source model and revision")
    if len({m.pin.weights for m in models}) != len(models):
        raise ValueError(f"Duplicate weights for {alias}")
    return tuple(sorted(models, key=lambda m: m.quantization != default))


# Registered desktop implementations. The catalog chooses the engine for each entry.
_LOADERS = {"llama.cpp": _gguf_builds, "transformers": _transformers_entry}


def _builds(folder, alias, values):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", alias):
        raise ValueError(f"Invalid model alias {alias!r}")
    engine = values.get("engine")
    if engine is None and ("manifest" in values or "builds" in values):
        # Older catalogs specify the runtime in each build's pinned manifest.
        return _gguf_builds(folder, alias, values)
    if engine not in _LOADERS:
        raise ValueError(f"Unsupported desktop engine {engine!r} for {alias}")
    return _LOADERS[engine](folder, alias, values)


def load(path: Path):
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        models = Catalog({k: _builds(path.parent, k, v) for k, v in data["models"].items()},
                         data.get("alternative"), Server(**data["server"]) if "server" in data else None)
        return models, models[data["default"]]
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"Invalid desktop catalog at {path} ({exc})") from exc


MODELS, DEFAULT = load(data_file("desktop.toml"))
