"""Public entry point for the local workbench."""

import argparse
import http.client
import json
import math
import subprocess
import sys
from pathlib import Path

from nacre import chat, machine, memory, planning, qwen4
from nacre.repo_bench import bench, report


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="nacre", description="Plan, use and measure local models.")
    commands = root.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="start local chat automatically (default)")
    start.add_argument("--model", choices=("qwen4", "coder-3b"), default="qwen4",
                       help="Qwen4-35B-A3B Q4_K_M (default) or the smaller LoRA trainer")
    start.add_argument("--offline", action="store_true", help="skip online docs and model downloads")
    start.add_argument("--no-training", action="store_true", help="skip project adapters")
    start.add_argument("--no-project", action="store_true", help="ignore this checkout and its docs")
    plan = commands.add_parser("plan", help="preview desktop memory budgets without loading a model")
    plan.add_argument("--profile", choices=planning.PROFILES, help="select a profile for this run")
    plan.add_argument("--target-tps", type=_positive, help="per-user decode speed goal for this run")
    plan.add_argument("--json", action="store_true", help="show exact sizes in bytes")
    for sub in (start, plan):
        sub.add_argument("--no-tune", action="store_true",
                         help="use live memory estimates only, skipping placement measurements")
    tune = commands.add_parser("tune", help="refresh Qwen4 placement measurements locally")
    tune.add_argument("--offline", action="store_true", help="use only cached model and runtime files")
    talk = commands.add_parser("chat", help="chat with a local OpenAI-compatible streaming server")
    talk.add_argument("--model", default="model", help="local server alias (default model)")
    talk.add_argument("--port", type=_positive, default=8230, help="port on 127.0.0.1 (default 8230)")
    for sub in (start, talk):
        sub.add_argument("prompt", nargs="?", help="one prompt, otherwise use stdin or interactive chat")
        sub.add_argument("--max-tokens", type=_positive, default=4096, help="output limit (default 4096)")
        sub.add_argument("--stats", action="store_true", help="show wait and estimated speed on stderr")
    for sub in (plan, talk, start):
        sub.add_argument("--no-memory", action="store_true",
                         help="skip saved preferences and Qwen4 tuning")

    prefs = commands.add_parser("memory", help="review or edit local preferences across Nacre chats")
    edits = prefs.add_subparsers(dest="action")
    edits.add_parser("list", help="show saved preferences (default)")
    save = edits.add_parser("set", help="save a preference or replace its previous value")
    save.add_argument("key", choices=memory.KEYS)
    save.add_argument("value")
    edits.add_parser("feedback", help="adapt a preference").add_argument("key", choices=memory.FEEDBACK)
    edits.add_parser("forget", help="delete a preference").add_argument("key", choices=memory.KEYS)
    edits.add_parser("clear", help="delete all saved preferences")

    cmd = commands.add_parser("bench", help="benchmark a Python checkout or read a saved run",
                              description="Compare quality and elapsed time on local repo tasks.")
    inputs = cmd.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--repo", type=Path, metavar="PATH", help="local Git checkout with pytest tests")
    inputs.add_argument("--from-run", type=Path, metavar="DIR", help="read results.csv offline")
    cmd.add_argument("--json", action="store_true", help="write machine-readable output to stdout")
    cmd.add_argument("--dedicated-gpu", action="store_true",
                     help="estimate GPU-seconds assuming one dedicated GPU during generation")
    live = cmd.add_argument_group("live benchmark")
    live.add_argument("--package", help="source directory relative to the repo, inferred if possible")
    live.add_argument("--audit-only", action="store_true", help="validate tasks without inference")
    count = live.add_mutually_exclusive_group()
    count.add_argument("--limit", type=_positive, metavar="N", help="newest eligible tasks (default 5)")
    count.add_argument("--all", action="store_true", help="use every eligible held-out task")
    live.add_argument("--model", help="local server model alias (default model)")
    live.add_argument("--port", type=_positive, help="OpenAI-compatible port on 127.0.0.1 (default 8230)")
    live.add_argument("--samples", type=_positive, help="independent replies per task (default 1)")
    live.add_argument("--max-tokens", type=_positive, help="output ceiling per reply (default 32768)")
    live.add_argument("--temperature", type=float, help="sampling temperature (default 1.0)")
    live.add_argument("--effort", choices=("low", "medium", "high", "omit"),
                      help="reasoning effort, omit for servers without it (default low)")
    live.add_argument("--compare-retrieval", action="store_true",
                      help="also test BM25 retrieval from the earlier snapshot")
    live.add_argument("--output", type=Path, metavar="DIR",
                      help="save settings and scores here or resume an identical run")
    return root


def main(argv=None) -> int:
    root = parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "start")
    args = root.parse_args(argv)
    try:
        if args.command == "start":
            from nacre import local
            session = local.Session(args)
            try:
                return chat.run(args, session)
            finally:
                session.close()
        if args.command == "memory":
            if args.action in (None, "list"):
                print(memory.describe())
            else:
                print(memory.change(args.action, getattr(args, "key", ""), getattr(args, "value", "")))
            return 0
        if args.command == "chat":
            if args.port > 65535:
                root.error("--port must be between 1 and 65535")
            return chat.run(args)
        if args.command == "tune":
            client = qwen4.Desktop()
            try:
                print(qwen4.render_candidates(client.tune(memory.read(), args.offline)))
                return 0
            finally:
                client.close()
        if args.command == "plan":
            prefs = {} if args.no_memory else memory.read()
            result = planning.preview(machine.detect(Path.cwd()), prefs, profile=args.profile,
                                      target_tps=args.target_tps)
            try:
                choices = qwen4.candidates(result, use_cache=not (args.no_memory or args.no_tune))
                result["qwen4"] = choices[0]
                result["qwen4_candidates"] = choices
                note = qwen4.render_candidates(choices)
            except ValueError as exc:
                result["qwen4"] = {"unavailable": str(exc)}
                result["qwen4_candidates"] = []
                note = f"{exc} {qwen4.ALTERNATIVE}"
            print(json.dumps(result, indent=2) if args.json else planning.render(result) + "\n" + note)
            return 0
        if args.from_run:
            if any((args.package, args.limit, args.all, args.model, args.port, args.samples,
                    args.max_tokens, args.temperature is not None, args.effort, args.output,
                    args.audit_only, args.compare_retrieval)):
                root.error("live benchmark options require --repo")
            result = report.from_run(args.from_run, args.dedicated_gpu)
        else:
            if args.audit_only and args.output:
                root.error("--output saves scored runs and cannot be used with --audit-only")
            args.limit = None if args.all else (args.limit or 5)
            args.model = args.model or "model"
            args.port = args.port or 8230
            args.samples = args.samples or 1
            args.max_tokens = args.max_tokens or 32768
            args.temperature = 1.0 if args.temperature is None else args.temperature
            args.effort = None if args.effort == "omit" else (args.effort or "low")
            if args.port > 65535:
                root.error("--port must be between 1 and 65535")
            if not math.isfinite(args.temperature) or args.temperature < 0:
                root.error("--temperature must be finite and non-negative")
            result = bench.run(args)
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.audit_only:
            print(f"{result['tasks']} eligible tasks across {result['commits']} commits. "
                  "No model requests sent.")
        else:
            print(report.render(result))
    except (OSError, ValueError, RuntimeError, http.client.HTTPException,
            subprocess.SubprocessError) as exc:
        print(f"nacre: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"Interrupted nacre {args.command}.", file=sys.stderr)
        return 130
    return 0
