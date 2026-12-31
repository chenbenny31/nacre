"""Preview a maintainer comparison. Only --run DIR starts inference.

python -m scripts.benchmark_engines
python -m scripts.benchmark_engines --comparison offload --case latency.quick
python -m scripts.benchmark_engines --tokenizer DIR --gpu GPU-UUID --run NEW_DIR
"""

import argparse
import json
import shutil
import tomllib
from dataclasses import asdict
from pathlib import Path

from nacre import machine, manifest
from nacre.backends import Allowance
from nacre.resources import data_file
from scripts import benchmark_adapters, benchmark_prompts, benchmark_report, benchmark_sessions


def _pin(folder, name):
    if Path(name).name != name or not name.endswith(".json"):
        raise ValueError("Use a pin filename in the matrix directory")
    return json.loads((folder / name).read_bytes())


def load(path, comparison, gpu, config, case, *, tokenizer=None):
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    if set(data) != {"schema", "port", "default", "comparisons", "deployments", "reference",
                     "tokenizer_dir"} or type(data["schema"]) is not int or data["schema"] != 1:
        raise ValueError("Expected benchmark engine matrix schema 1")
    port, groups = data["port"], data["comparisons"]
    if type(port) is not int or not 0 < port <= 65535 or data["default"] not in groups:
        raise ValueError("Invalid benchmark port or default comparison")
    selected = data["default"] if comparison is None else comparison
    if selected not in groups:
        raise ValueError(f"Unknown comparison {selected!r}. Choose from {', '.join(groups)}")
    group = groups[selected]
    if (set(group) != {"kind", "vram_gib", "ram_gib", "candidates"}
            or group["kind"] not in ("engine", "deployment")
            or any(type(group[k]) is not int or group[k] <= 0 for k in ("vram_gib", "ram_gib"))):
        raise ValueError("Expected a comparison kind and positive memory caps")
    names = group["candidates"]
    if not isinstance(names, list) or len(names) < 2 or not all(isinstance(n, str) for n in names):
        raise ValueError("Select at least two named deployments")
    order = benchmark_sessions.schedule(names, config, case)
    trials = [trial for trial, _ in order]
    cap = Allowance(group["vram_gib"] << 30, group["ram_gib"] << 30)
    source = _pin(path.parent, data["reference"])
    reference = tuple(manifest.File(**f) for f in source["reference"]
                      if str(Path(f["path"]).parent) == data["tokenizer_dir"])
    if not reference:
        raise ValueError("No pinned reference tokenizer in that directory")
    candidates = {}
    for name in names:
        try:
            spec = data["deployments"][name]
            if _pin(path.parent, spec["pin"])["model"] != source["model"]:
                raise ValueError("deployment and reference must use the same model")
            candidates[name] = benchmark_adapters.bind(
                path.parent, port, gpu, cap, trials, text_tokenizer=tokenizer, **spec)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid deployment {name!r}: {exc}") from exc
    benchmark_report.check_comparison(group, {k: asdict(c.plan) for k, c in candidates.items()})
    return selected, group, candidates, reference, trials


def _tokenizer(path, files):
    for file in files:
        manifest.verify(file, path / Path(file.path).name)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path.resolve(strict=True)), local_files_only=True,
                                         trust_remote_code=False)


def _verify(candidates, gpu):
    if not shutil.which("systemd-run"):
        raise ValueError("Linux benchmark runs require systemd user scopes")
    host = machine.detect(Path.cwd())
    if host.system != "Linux" or gpu not in machine.visible_gpu_ids(g.uuid for g in host.gpus):
        raise ValueError("Select a visible Linux GPU by UUID")
    cap = next(iter(candidates.values())).plan.allowance
    if (next(g.total_bytes for g in host.gpus if g.uuid == gpu) < cap.gpu_bytes
            or not host.host_total_bytes or host.host_total_bytes < cap.host_bytes):
        raise ValueError("The requested budget exceeds this machine's capacity")
    # Check each shared shard just once, before the runner sets the file-cache state.
    for file, path in dict.fromkeys(pair for c in candidates.values() for pair in c.files):
        manifest.verify(file, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", type=Path, default=data_file("benchmark_engines.toml"))
    parser.add_argument("--comparison")
    parser.add_argument("--case")
    parser.add_argument("--config", type=Path, help="alternate workload protocol")
    parser.add_argument("--dataset", type=Path, help="alternate prompt set")
    parser.add_argument("--tokenizer", type=Path, help="pinned tokenizer for prompts and HF servers")
    parser.add_argument("--gpu", help="GPU UUID for a live run")
    parser.add_argument("--run", type=Path, metavar="NEW_DIR")
    args = parser.parse_args(argv)
    if args.run and (not args.tokenizer or not args.gpu):
        parser.error("--run requires --tokenizer and --gpu")
    if args.dataset and not args.tokenizer:
        parser.error("--dataset requires --tokenizer")
    try:
        tokenizer = args.tokenizer.resolve() if args.tokenizer else None
        selected, group, candidates, files, trials = load(
            args.matrix, args.comparison, args.gpu or "preview", args.config, args.case,
            tokenizer=tokenizer)
        print(f"{selected} | {group['kind']} comparison | {group['vram_gib']} GiB VRAM | "
              f"{group['ram_gib']} GiB RAM | {len(trials) * len(candidates)} sequential sessions")
        for name, candidate in candidates.items():
            status = ", ".join(candidate.issues) or "local files found"
            runtime = f"{candidate.plan.engine} {candidate.plan.version}".strip()
            print(f"{name} | {runtime} | {candidate.build} | {status}")
        if args.run and any(c.issues for c in candidates.values()):
            raise ValueError("Comparison blocked. No deployments were dropped or started.")
        if args.run and args.run.exists():
            raise FileExistsError(args.run)
        if tokenizer:
            reference = _tokenizer(tokenizer, files)
            batches = benchmark_prompts.prepare(trials, reference, args.dataset)
            print(f"Checked {sum(map(len, batches))} inputs per deployment")
        if not args.run:
            print("Preview only. No inference.")
            return 0
        _verify(candidates, args.gpu)
        benchmark_sessions.run(candidates, reference, args.run, config=args.config,
                               dataset=args.dataset, case=args.case)
        (args.run / "comparison.json").write_text(json.dumps({"name": selected, **group}, indent=2) + "\n")
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
