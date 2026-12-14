#!/usr/bin/env bash
# Main run of the 3B supervision study: conditions A to E, seeds 1 to 10, trained and evaluated in
# five groups of two seeds (ten adapters on one server), base with the first group. Run it again
# after a stop to go on. A step that would take the GPU time past 24 hours is not started, and a
# step is cut off at the budget. harness/ keeps the files as they ran.
#   scripts/ssd_supervision_main.sh runs/<date>-ssd-supervision-3b [rehearsal <directory>]
set -euo pipefail
study=$1
main=$study/main
prefix=sup
seeds=(1 2 3 4 5 6 7 8 9 10)
seeds_per_group=2
rehearsal=()
if [ "${2:-}" = rehearsal ]; then
    rehearsal=(--rehearsal); main=$3; prefix=sup-rehearsal; seeds=(1 2); seeds_per_group=1
fi
conditions=(A B C D E)
python=.venv/bin/python
export HF_HUB_OFFLINE=1
budget_seconds=$((24 * 3600))
# Upper estimates from the gates, for the check before a step starts.
train_estimate=300
group_estimate=$((3 * 3600))

mkdir -p "$main/harness" "$main/plans" "$main/data" "$main/eval"
cp scripts/ssd_supervision_main.sh scripts/ssd_supervision_eval.py scripts/ssd_eval.py \
    scripts/ssd_best_of.py scripts/ssd_supervision_summary.py \
    scripts/ssd_supervision_pilot_summary.py configs/pilot.yaml \
    "$main/harness/"
[ -f "$main/env.txt" ] || .venv/bin/python -c 'import sys; sys.path.insert(0, ".")
from nacre import pilot; print(pilot.environment({}), end="")' > "$main/env.txt"

# A's replies are the ones gate B sampled (seed 1); B to E are gate A's.
for condition in "${conditions[@]}"; do
    target=$main/data/train_$condition.jsonl
    [ -f "$target" ] && continue
    source=$study/audit/train_$condition.jsonl
    [ "$condition" = A ] && source=$study/pilot/sample-a/train_A.jsonl
    if [ ${#rehearsal[@]} -gt 0 ]; then
        head -n 16 "$source" > "$target"
    else
        cp "$source" "$target"
    fi
done
# Written once; a later start checks the training files against it.
if [ -f "$main/data/sha256.txt" ]; then
    (cd "$main/data" && sha256sum --quiet -c sha256.txt)
else
    (cd "$main/data" && sha256sum train_?.jsonl > sha256.txt)
fi

used_seconds() {
    if [ ! -f "$main/times.csv" ]; then echo 0; return; fi
    awk -F, '{total += $3 - $2} END {print total + 0}' "$main/times.csv"
}
# Stop before a step that could take the run past the budget.
check_budget() {
    local estimate=$1 used
    used=$(used_seconds)
    if [ $((used + estimate)) -gt $budget_seconds ]; then
        echo "stop: $used GPU-seconds used, the next step may need $estimate," \
            "budget $budget_seconds"
        exit 3
    fi
}
# Wall-clock of a step, recorded whether it ends well or not.
timed() {
    local step=$1 started status=0
    shift
    started=$(date +%s)
    "$@" || status=$?
    echo "$step,$started,$(date +%s)" >> "$main/times.csv"
    return $status
}

groups=$(( ${#seeds[@]} / seeds_per_group ))
for group in $(seq 1 "$groups"); do
    group_seeds=("${seeds[@]:$(( (group - 1) * seeds_per_group )):$seeds_per_group}")
    for seed in "${group_seeds[@]}"; do
        for condition in "${conditions[@]}"; do
            name=$prefix-$condition-s$seed
            [ -f "$main/data/train-$name/train.json" ] && continue
            if [ -d "adapters/$name" ]; then
                echo "stop: adapters/$name exists without its training record"
                exit 4
            fi
            "$python" - configs/pilot.yaml "$main/plans/train-s$seed.yaml" "$seed" <<'PYTHON'
import sys
import yaml
config = yaml.safe_load(open(sys.argv[1]))
config["training"]["seed"] = int(sys.argv[3])
yaml.safe_dump(config, open(sys.argv[2], "w"), sort_keys=False)
PYTHON
            check_budget $train_estimate
            timed "train-$name" "$python" -m nacre.distill.train \
                --config "$main/plans/train-s$seed.yaml" --session "$main/data" \
                --data "train_$condition.jsonl" --name "$name"
        done
    done

    session=$main/eval/group-$group
    "$python" - "$main/plans/eval-group-$group.yaml" "$study/audit" "$prefix" "$group" \
        "${group_seeds[@]}" <<'PYTHON'
import sys
import yaml
plan_path, audit, prefix, group, *seeds = sys.argv[1:]
conditions = ["A", "B", "C", "D", "E"]
sets = ["lcb", "lcb8", "lcb_early", "held_out", "train"]
adapters = {
    f"{condition}-s{seed}": f"{prefix}-{condition}-s{seed}"
    for seed in seeds
    for condition in conditions
}
server = f"coder-3b-g{group}"
cells = [
    {"id": cell, "server": server, "model": cell, "decoding": "single", "prompt": "main",
     "sets": sets, "own": cell.split("-")[0]}
    for cell in adapters
]
if group == "1":
    cells.insert(0, {"id": "base", "server": server, "model": "base", "decoding": "single",
                     "prompt": "main", "sets": sets, "own": conditions})
files = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
plan = {
    "servers": {
        server: {
            "repo": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "revision": "488639f1ff808d1d3d0ba301aef8c11461451ec5",
            "adapters": adapters,
        }
    },
    "decodings": {"single": {"temperature": 0.2, "top_p": 0.95},
                  "multi": {"temperature": 0.6, "top_p": 0.95}},
    "set_settings": {"lcb8": {"decoding": "multi", "samples": 8}},
    "cells": cells,
    "lcb_problems": {"files": files, "list": "data/splits/lcb_test.json"},
    "lcb_early_problems": {"files": files, "before": "2024-11-07"},
    "audit": audit,
    "samples": 3,
    "max_tokens": 4096,
    "seed": 6,
    "concurrent_sequences": 64,
    # As both gate B pilots: the desktop holds about 5 GB of the card.
    "serving": {"port": 8000, "gpu_memory_utilization": 0.55, "max_model_len": 6144,
                "max_lora_rank": 16},
    "execution": {"timeout_seconds": 6, "workers": 12},
}
yaml.safe_dump(plan, open(plan_path, "w"), sort_keys=False)
PYTHON
    mkdir -p "$session"
    [ -f "$session/predictions.md" ] || echo "The predictions are ../../predictions.md." \
        > "$session/predictions.md"
    if [ -f "$session/done" ]; then continue; fi
    resume=()
    if [ -f "$session/env.txt" ]; then resume=(--resume); fi
    check_budget $group_estimate
    remaining=$((budget_seconds - $(used_seconds)))
    # SIGINT, so the evaluation stops its server on the way out.
    timed "eval-group-$group" timeout -s INT "$remaining" "$python" \
        scripts/ssd_supervision_eval.py "${rehearsal[@]}" "${resume[@]}" \
        --plan "$main/plans/eval-group-$group.yaml" --session "$session"
    # The handout's stop condition: an adapter's replies without code far above base's.
    "$python" - "$main/eval" "$group" "${#rehearsal[@]}" <<'PYTHON'
import csv
import pathlib
import sys
evaluation, group, rehearsal = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3] != "0"

def no_code(path):
    rows = list(csv.DictReader(open(path)))
    return sum(row["has_code"] == "0" for row in rows) / len(rows)

base = no_code(evaluation / "group-1" / "lcb" / "base" / "samples.csv")
for path in sorted((evaluation / f"group-{group}" / "lcb").glob("*/samples.csv")):
    share = no_code(path)
    print(f"{path.parent.name}: {share:.1%} of samples without code (base {base:.1%})")
    # A rehearsal's dozen samples of 16-example adapters only show that the check runs.
    if path.parent.name != "base" and share > base + 0.10 and not rehearsal:
        sys.exit(f"stop: {path.parent.name} has more than 10 points more replies without code")
PYTHON
    # Marked done only after the check, so running again cannot step past a stop.
    touch "$session/done"
done

"$python" scripts/ssd_supervision_summary.py "${rehearsal[@]}" --main "$main"
