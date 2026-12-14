#!/usr/bin/env bash
# Revised gate B of the 3B supervision study: base and the three pilot adapters of gate B on the
# 777 LiveCodeBench problems dated before 2024-11-07, then the revised sensitivity summary. No
# training. The first gate B stays as it ran in pilot/. harness/ keeps the files as they ran.
#   scripts/ssd_supervision_pilot_early.sh runs/<date>-ssd-supervision-3b [rehearsal]
set -euo pipefail
study=$1
revised=$study/pilot-early
rehearsal=()
prefix=sup-pilot
if [ "${2:-}" = rehearsal ]; then rehearsal=(--rehearsal); revised=$3; fi
python=.venv/bin/python
export HF_HUB_OFFLINE=1
seeds=(101 102 103)
# Wall-clock of each step, model loading included, for the budget projection.
timed() {
    local step=$1 started
    shift
    started=$(date +%s)
    "$@"
    echo "$step,$started,$(date +%s)" >> "$revised/times.csv"
}
mkdir -p "$revised/harness" "$revised/plans"
cp scripts/ssd_supervision_pilot_early.sh scripts/ssd_supervision_eval.py scripts/ssd_eval.py \
    scripts/ssd_supervision_pilot_summary.py scripts/ssd_supervision_pilot_early_summary.py \
    "$revised/harness/"

"$python" - "$revised/plans/eval.yaml" "$study/audit" "$prefix" "${seeds[@]}" <<'PYTHON'
import sys
import yaml
plan_path, audit, prefix, *seeds = sys.argv[1:]
adapters = {f"a-s{seed}": f"{prefix}-A-s{seed}" for seed in seeds}
plan = {
    "servers": {
        "coder-3b": {
            "repo": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "revision": "488639f1ff808d1d3d0ba301aef8c11461451ec5",
            "adapters": adapters,
        }
    },
    "decodings": {"single": {"temperature": 0.2, "top_p": 0.95}},
    "cells": [
        {"id": cell, "server": "coder-3b", "model": cell, "decoding": "single", "prompt": "main",
         "sets": ["lcb_early"], "own": "A"}
        for cell in ["base", *adapters]
    ],
    "lcb_early_problems": {
        "files": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl",
                  "test6.jsonl"],
        "before": "2024-11-07",
    },
    "audit": audit,
    "samples": 3,
    "max_tokens": 4096,
    "seed": 6,
    "concurrent_sequences": 64,
    # As the first gate B: the desktop holds about 6 GB of the card.
    "serving": {"port": 8000, "gpu_memory_utilization": 0.55, "max_model_len": 6144,
                "max_lora_rank": 16},
    "execution": {"timeout_seconds": 6, "workers": 12},
}
yaml.safe_dump(plan, open(plan_path, "w"), sort_keys=False)
PYTHON
mkdir -p "$revised/eval"
[ -f "$revised/eval/predictions.md" ] || echo "The predictions are ../predictions.md." \
    > "$revised/eval/predictions.md"
resume=()
if [ -f "$revised/eval/env.txt" ]; then resume=(--resume); fi
timed eval "$python" scripts/ssd_supervision_eval.py "${rehearsal[@]}" "${resume[@]}" \
    --plan "$revised/plans/eval.yaml" --session "$revised/eval"
"$python" scripts/ssd_supervision_pilot_early_summary.py "${rehearsal[@]}" \
    --pilot "$study/pilot" --revised "$revised"
