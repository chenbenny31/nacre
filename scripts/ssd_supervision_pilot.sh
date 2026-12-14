#!/usr/bin/env bash
# Gate B of the 3B supervision study: A's replies are sampled, A is trained with three seeds and
# evaluated beside base, then the sensitivity summary is built. The pilot's adapters size the
# main run and are not part of its result. harness/ keeps the files as they ran.
#   scripts/ssd_supervision_pilot.sh runs/<date>-ssd-supervision-3b [rehearsal]
set -euo pipefail
study=$1
pilot=$study/pilot
rehearsal=()
prefix=sup-pilot
if [ "${2:-}" = rehearsal ]; then rehearsal=(--rehearsal); prefix=sup-rehearsal; fi
python=.venv/bin/python
export HF_HUB_OFFLINE=1
seeds=(101 102 103)
# Wall-clock of each step, model loading included, for the budget projection.
timed() {
    local step=$1 started
    shift
    started=$(date +%s)
    "$@"
    echo "$step,$started,$(date +%s)" >> "$pilot/times.csv"
}
mkdir -p "$pilot/harness" "$pilot/plans"
cp scripts/ssd_supervision_pilot.sh scripts/ssd_supervision_sample_a.py \
    scripts/ssd_supervision_eval.py scripts/ssd_supervision_common.py scripts/ssd_eval.py \
    scripts/ssd_supervision_pilot_summary.py configs/pilot.yaml "$pilot/harness/"

if [ ! -f "$pilot/sample-a/train_A.jsonl" ]; then
    timed sample-a "$python" scripts/ssd_supervision_sample_a.py "${rehearsal[@]}" \
        --audit "$study/audit" --out "$pilot/sample-a"
fi

for seed in "${seeds[@]}"; do
    name=$prefix-A-s$seed
    if [ -f "$pilot/sample-a/train-$name/train.json" ]; then continue; fi
    "$python" - configs/pilot.yaml "$pilot/plans/train-s$seed.yaml" "$seed" <<'PYTHON'
import sys
import yaml
config = yaml.safe_load(open(sys.argv[1]))
config["training"]["seed"] = int(sys.argv[3])
yaml.safe_dump(config, open(sys.argv[2], "w"), sort_keys=False)
PYTHON
    timed "train-s$seed" "$python" -m nacre.distill.train \
        --config "$pilot/plans/train-s$seed.yaml" --session "$pilot/sample-a" \
        --data train_A.jsonl --name "$name"
done

"$python" - "$pilot/plans/eval.yaml" "$study/audit" "$prefix" "${seeds[@]}" <<'PYTHON'
import sys
import yaml
plan_path, audit, prefix, *seeds = sys.argv[1:]
sets = ["lcb", "held_out", "train"]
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
         "sets": sets, "own": "A"}
        for cell in ["base", *adapters]
    ],
    "lcb_problems": {
        "files": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl",
                  "test6.jsonl"],
        "list": "data/splits/lcb_test.json",
    },
    "audit": audit,
    "samples": 3,
    "max_tokens": 4096,
    "seed": 6,
    "concurrent_sequences": 64,
    # The desktop holds about 6 GB of the card now; 0.69 no longer fits beside it.
    "serving": {"port": 8000, "gpu_memory_utilization": 0.55, "max_model_len": 6144,
                "max_lora_rank": 16},
    "execution": {"timeout_seconds": 6, "workers": 12},
}
yaml.safe_dump(plan, open(plan_path, "w"), sort_keys=False)
PYTHON
mkdir -p "$pilot/eval"
[ -f "$pilot/eval/predictions.md" ] || echo "The predictions are ../predictions.md." \
    > "$pilot/eval/predictions.md"
resume=()
if [ -f "$pilot/eval/env.txt" ]; then resume=(--resume); fi
timed eval "$python" scripts/ssd_supervision_eval.py "${rehearsal[@]}" "${resume[@]}" \
    --plan "$pilot/plans/eval.yaml" --session "$pilot/eval"
"$python" scripts/ssd_supervision_pilot_summary.py --pilot "$pilot" --prefix "$prefix"
