#!/usr/bin/env bash
# Stage 7 of the self-distillation study: the 3B model samples earlier LiveCodeBench problems,
# reasoning first and plain, the official evaluator grades them, an adapter is trained on each
# set of passing replies, then both are evaluated on the main study's test split, alone and as
# best of 8. harness/ keeps the files as they ran.
#   scripts/ssd_verified_run.sh runs/<date>-<what> [rehearsal]
set -euo pipefail
study=$1
rehearsal=()
if [ "${2:-}" = rehearsal ]; then rehearsal=(--rehearsal); fi
python=.venv/bin/python
export HF_HUB_OFFLINE=1
mkdir -p "$study/harness" "$study/plans"
cp scripts/ssd_verified_run.sh scripts/ssd_eval.py scripts/ssd_distill.py scripts/ssd_rft_build.py \
    scripts/ssd_best_of.py scripts/ssd_verified_summary.py scripts/ssd_reason_summary.py \
    scripts/ssd_summary.py configs/ssd_verified_harvest.yaml configs/ssd_verified_3b.yaml \
    configs/ssd_verified_eval.template.yaml "$study/harness/"

# Each session the scripts write wants predictions before its run; they are the study's.
for session in harvest eval train-reason train-plain; do
    mkdir -p "$study/$session"
    [ -f "$study/$session/predictions.md" ] || echo "The predictions are ../predictions.md." \
        > "$study/$session/predictions.md"
done

resume=()
if [ -f "$study/harvest/env.txt" ]; then resume=(--resume); fi
"$python" scripts/ssd_eval.py "${rehearsal[@]}" "${resume[@]}" \
    --plan configs/ssd_verified_harvest.yaml --session "$study/harvest"

for name in reason plain; do
    if [ -f "$study/train-$name/train-coder-3b/train.json" ]; then continue; fi
    if [ ! -f "$study/train-$name/coder-3b/train.jsonl" ]; then
        "$python" scripts/ssd_rft_build.py --source "$study/harvest/$name" \
            --output "$study/train-$name/coder-3b"
    fi
    "$python" - configs/ssd_verified_3b.yaml "$study/plans/train-$name.yaml" "$name" <<'PYTHON'
import sys
import yaml
plan = yaml.safe_load(open(sys.argv[1]))
plan["training"]["adapter_prefix"] = f"verified-{sys.argv[3]}"
yaml.safe_dump(plan, open(sys.argv[2], "w"), sort_keys=False)
PYTHON
    "$python" scripts/ssd_distill.py train "${rehearsal[@]}" \
        --plan "$study/plans/train-$name.yaml" --session "$study/train-$name" --model coder-3b
done

adapter() {
    "$python" -c 'import json, sys
print(json.load(open(sys.argv[1]))["checkpoints"][-1]["adapter"])' \
        "$study/train-$1/train-coder-3b/train.json"
}
sed -e "s/VREASON/$(adapter reason)/; s/VPLAIN/$(adapter plain)/" \
    configs/ssd_verified_eval.template.yaml > "$study/plans/eval.yaml"
resume=()
if [ -f "$study/eval/env.txt" ]; then resume=(--resume); fi
"$python" scripts/ssd_eval.py "${rehearsal[@]}" "${resume[@]}" --plan "$study/plans/eval.yaml" \
    --session "$study/eval"
"$python" scripts/ssd_best_of.py --session "$study/eval" --cell base-8 --cell vreason-8 \
    --cell vplain-8
"$python" scripts/ssd_verified_summary.py --study "$study"
