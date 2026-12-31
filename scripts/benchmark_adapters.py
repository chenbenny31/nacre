"""Bind a benchmark plan to local, pinned files without installing or starting a server."""

import hashlib
import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from packaging.version import InvalidVersion, Version

from nacre import engines, manifest
from nacre.backends import Backend, Placement, Plan, llama_cpp, sglang, vllm


def _local(files, issues):
    paths = []
    for file in files:
        if (not manifest.COMMIT.fullmatch(file.revision) or not file.path
                or Path(file.path).is_absolute() or ".." in Path(file.path).parts
                or type(file.size_bytes) is not int or file.size_bytes <= 0):
            raise ValueError(f"Invalid file pin for {file.path}")
        cached = try_to_load_from_cache(file.repo, file.path, revision=file.revision)
        path = Path(cached) if isinstance(cached, str) else None
        if path and path.is_file() and path.stat().st_size == file.size_bytes:
            paths.append(path)
    if len(paths) != len(files):
        issues.append(f"{len(files) - len(paths)}/{len(files)} pinned files missing or wrong size")
    return tuple(paths)


def _gguf(path, port, executable, issues, _text_tokenizer):
    # llama.cpp uses the tokenizer embedded in the pinned GGUF.
    if executable is not None:
        raise ValueError("GGUF runs use the runtime in the manifest")
    pin = manifest.load(path)
    if pin.engine.name != "llama.cpp" or not all(w.path.endswith(".gguf") for w in pin.weights):
        raise ValueError("Expected a llama.cpp GGUF manifest")
    files = pin.weights
    paths = _local(files, issues)
    try:
        engines.llama_server(pin.engine)
        marker = engines.folder(pin.engine) / ".complete"
        if marker.read_text().strip() != f"{pin.engine.tag} {pin.engine.commit}":
            issues.append("installed runtime differs from the pinned release")
    except OSError:
        issues.append(f"missing pinned llama.cpp {pin.engine.tag}")
    factory = partial(llama_cpp.LlamaCpp, pin, paths, port, cache_ram_mib=0)
    return pin.build, files, paths, manifest.digest(pin), factory, llama_cpp.check


def _safetensors(adapter, path, port, executable, issues, text_tokenizer):
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data.get("files"), dict):
        raise ValueError("Expected a safetensors file pin")
    files = tuple(manifest.File(data["repo"], data["revision"], name, **attrs)
                  for name, attrs in data["files"].items())
    weights = tuple(f for f in files if f.path.endswith(".safetensors"))
    if not weights or any(Path(w.path).name != w.path for w in weights):
        raise ValueError("Expected a pinned safetensors snapshot with top-level shards")
    paths = _local(files, issues)
    repo, shards = data["repo"], ()
    if len(paths) == len(files):
        shards = tuple(p for f, p in zip(files, paths) if f in weights)
        root = shards[0].parent
        if set(root.glob("*.safetensors")) != set(shards):
            issues.append("local snapshot contains a different set of weight shards")
        # The engine and file-cache controls must operate on the exact same snapshot.
        repo = str(root.absolute())
    factory = partial(adapter, repo, data["revision"], port, executable=executable,
                      weights=shards, text_tokenizer=text_tokenizer)
    return data["build"], files, paths, hashlib.sha256(raw).hexdigest(), factory, adapter.check


_BINDINGS = {"llama.cpp": _gguf, vllm.VLLM.engine: partial(_safetensors, vllm.VLLM),
             sglang.SGLang.engine: partial(_safetensors, sglang.SGLang)}


@dataclass(frozen=True)
class Candidate:
    plan: Plan
    factory: Callable[[Path], Backend]
    build: str
    files: tuple[tuple[manifest.File, Path], ...]
    issues: tuple[str, ...]

    def __call__(self, workload, log):
        if self.issues:
            raise ValueError(", ".join(self.issues))
        return self.factory(log), replace(self.plan, workload=workload)


def bind(folder, port, gpu, allowance, trials, *, engine, pin, placement, min_gpu_mib=0,
         executable=None, min_version=None, text_tokenizer=None):
    if engine not in _BINDINGS:
        raise ValueError(f"Unsupported benchmark engine {engine!r}")
    if (type(min_gpu_mib) is not int or min_gpu_mib < 0
            or executable is not None and (not isinstance(executable, str) or not executable.strip())):
        raise ValueError("Invalid minimum memory or runtime executable")
    if min_version is not None and not isinstance(min_version, str):
        raise ValueError("Expected a minimum runtime version string")
    required = Version(min_version) if min_version is not None else None
    parts = tuple(Placement(**p) for p in placement)
    if not parts or len({p.component for p in parts}) != len(parts):
        raise ValueError("Expected distinct placement components")
    for p in parts:
        counts = [n for n in (p.gpu_experts_per_layer, p.host_layers, p.cpu_offload_mib)
                  if n is not None]
        if (not isinstance(p.component, str) or not p.component.strip()
                or len(counts) != int(p.storage == "split")
                or any(type(n) is not int or n <= 0 for n in counts)):
            raise ValueError(f"Invalid placement for {p.component}")
    issues = []
    if min_gpu_mib << 20 > allowance.gpu_bytes:
        issues.append(f"minimum {min_gpu_mib / 1024:g} GiB exceeds the VRAM budget")
    build, files, paths, digest, factory, check = _BINDINGS[engine](
        folder / pin, port, executable, issues, text_tokenizer)
    weights = [f for f in files if f.path.endswith((".gguf", ".safetensors"))]
    if not weights or not all(re.fullmatch("[a-f0-9]{64}", w.sha256 or "") for w in weights):
        raise ValueError("All weight shards need SHA-256 pins")
    version = ""
    try:
        version = factory(Path("preview.log")).capabilities().version
        if required is not None and Version(version) < required:
            issues.append(f"requires {engine} >= {required}")
    except InvalidVersion:
        issues.append(f"cannot verify {engine} >= {required} from {version!r}")
    except (OSError, ImportError, subprocess.SubprocessError) as exc:
        issues.append(f"runtime unavailable ({exc})")
    plan = Plan(digest, engine, version, gpu, allowance, trials[0].workload, parts, False)
    for trial in trials:
        check(replace(plan, workload=trial.workload))
    return Candidate(plan, factory, build,
                     tuple(zip(files, paths)) if len(files) == len(paths) else (), tuple(issues))
