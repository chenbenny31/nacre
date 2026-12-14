#!/usr/bin/env bash
# Stage 8 of the self-distillation study on Qwen3-1.7B, thinking. Two phases: "gate" asks whether
# the model passes more test problems when it thinks; "main" samples, trains one adapter and
# evaluates it alone and as best of 8. harness/ keeps the files as they ran.
#   scripts/ssd_think_run.sh runs/<date>-<what> gate|main [rehearsal]
# BEST_OF_TOKENS sets the best-of-8 cells' token limit (8192 unless the gate says otherwise).
set -euo pipefail
study=$1
phase=$2
rehearsal=()
if [ "${3:-}" = rehearsal ]; then rehearsal=(--rehearsal); fi
python=.venv/bin/python
export HF_HUB_OFFLINE=1
model=qwen3-1.7b
mkdir -p "$study/harness" "$study/plans"
cp scripts/ssd_think_run.sh scripts/ssd_eval.py scripts/ssd_distill.py scripts/ssd_best_of.py \
    scripts/ssd_budget_curve.py scripts/ssd_think_summary.py scripts/ssd_reason_summary.py \
    scripts/ssd_summary.py scripts/ssd_paper_generate.py configs/ssd_think_1p7b.yaml \
    configs/ssd_think_gate.yaml configs/ssd_think_eval.template.yaml "$study/harness/"

# Each session the scripts write wants predictions before its run; they are the study's.
for session in gate sample train eval; do
    mkdir -p "$study/$session"
    [ -f "$study/$session/predictions.md" ] || echo "The predictions are ../predictions.md." \
        > "$study/$session/predictions.md"
done

if [ "$phase" = gate ]; then
    resume=()
    if [ -f "$study/gate/env.txt" ]; then resume=(--resume); fi
    "$python" scripts/ssd_eval.py "${rehearsal[@]}" "${resume[@]}" \
        --plan configs/ssd_think_gate.yaml --session "$study/gate"
    "$python" scripts/ssd_think_summary.py --study "$study"
    exit 0
fi

if [ ! -f "$study/sample/$model/train.jsonl" ]; then
    "$python" scripts/ssd_distill.py sample "${rehearsal[@]}" --plan configs/ssd_think_1p7b.yaml \
        --session "$study/sample" --model "$model"
fi
if [ ! -f "$study/train/train-$model/train.json" ]; then
    mkdir -p "$study/train/$model"
    cp "$study/sample/$model/train.jsonl" "$study/train/$model/train.jsonl"
    "$python" scripts/ssd_distill.py train "${rehearsal[@]}" --plan configs/ssd_think_1p7b.yaml \
        --session "$study/train" --model "$model"
fi

adapter=$("$python" -c 'import json, sys
print(json.load(open(sys.argv[1]))["checkpoints"][-1]["adapter"])' \
    "$study/train/train-$model/train.json")
sed -e "s/ADAPTER/$adapter/; s/BEST_OF_TOKENS/${BEST_OF_TOKENS:-8192}/" \
    configs/ssd_think_eval.template.yaml > "$study/plans/eval.yaml"
resume=()
if [ -f "$study/eval/env.txt" ]; then
    resume=(--resume)
else
    # The gate's cells have the evaluation's settings; they are copied, not sampled again.
    for cell in base base-direct; do
        [ -d "$study/eval/$cell" ] || cp -r "$study/gate/$cell" "$study/eval/$cell"
    done
fi
"$python" scripts/ssd_eval.py "${rehearsal[@]}" "${resume[@]}" --plan "$study/plans/eval.yaml" \
    --session "$study/eval"
"$python" scripts/ssd_best_of.py --session "$study/eval" --cell base-8 --cell adapter-8
"$python" scripts/ssd_budget_curve.py --session "$study/eval" --cell base --cell adapter \
    --limit 1024 --limit 2048 --limit 4096
"$python" scripts/ssd_think_summary.py --study "$study"
