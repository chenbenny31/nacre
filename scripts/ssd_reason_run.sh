#!/usr/bin/env bash
# Stage 5 of the self-distillation study: sample the 3B model with a request to reason first,
# train adapters on those replies at four reply lengths and one longer run for the dose, then
# evaluate on the main study's test split, alone, as best of 8 and at smaller limits.
# harness/ keeps the files as they ran; the scripts run from scripts/.
#   scripts/ssd_reason_run.sh runs/<date>-<what> [rehearsal]
set -euo pipefail
study=$1
rehearsal=()
if [ "${2:-}" = rehearsal ]; then rehearsal=(--rehearsal); fi
python=.venv/bin/python
export HF_HUB_OFFLINE=1
mkdir -p "$study/harness" "$study/plans"
cp scripts/ssd_reason_run.sh scripts/ssd_eval.py scripts/ssd_distill.py scripts/ssd_best_of.py \
    scripts/ssd_budget_curve.py scripts/ssd_reason_summary.py scripts/ssd_summary.py \
    scripts/ssd_paper_generate.py configs/ssd_reason_3b.yaml \
    configs/ssd_reason_eval.template.yaml "$study/harness/"

# Each session the scripts write wants predictions before its run; they are the study's.
for session in sample eval train-full train-1024 train-512 train-256 train-dose; do
    mkdir -p "$study/$session"
    [ -f "$study/$session/predictions.md" ] || echo "The predictions are ../predictions.md." \
        > "$study/$session/predictions.md"
done

if [ ! -f "$study/sample/coder-3b/train.jsonl" ]; then
    "$python" scripts/ssd_distill.py sample "${rehearsal[@]}" --plan configs/ssd_reason_3b.yaml \
        --session "$study/sample" --model coder-3b
fi

# One plan per training run: the same replies, cut to a reply length, or trained longer.
"$python" - configs/ssd_reason_3b.yaml "$study/plans" <<'PYTHON'
import sys
import yaml
base = yaml.safe_load(open(sys.argv[1]))
runs = {"full": (None, 2), "1024": (1024, 2), "512": (512, 2), "256": (256, 2), "dose": (None, 8)}
for name, (reply_max_tokens, epochs) in runs.items():
    plan = {**base, "training": {**base["training"], "epochs": epochs,
                                 "adapter_prefix": f"reason-{name}"}}
    if reply_max_tokens:
        plan["training"]["reply_max_tokens"] = reply_max_tokens
    yaml.safe_dump(plan, open(f"{sys.argv[2]}/train-{name}.yaml", "w"), sort_keys=False)
PYTHON
for name in full 1024 512 256 dose; do
    if [ -f "$study/train-$name/train-coder-3b/train.json" ]; then continue; fi
    mkdir -p "$study/train-$name/coder-3b"
    cp "$study/sample/coder-3b/train.jsonl" "$study/train-$name/coder-3b/train.jsonl"
    "$python" scripts/ssd_distill.py train "${rehearsal[@]}" \
        --plan "$study/plans/train-$name.yaml" --session "$study/train-$name" --model coder-3b
done

# The adapters each run saved: the last one, and for the dose run the ends of epochs 1, 2, 4, 8.
adapter() {
    "$python" -c 'import json, sys
print(json.load(open(sys.argv[1]))["checkpoints"][int(sys.argv[2])]["adapter"])' \
        "$study/train-$1/train-coder-3b/train.json" "$2"
}
sed -e "s/FULL/$(adapter full -1)/; s/R1024/$(adapter 1024 -1)/; s/R512/$(adapter 512 -1)/" \
    -e "s/R256/$(adapter 256 -1)/; s/DOSE1/$(adapter dose 0)/; s/DOSE2/$(adapter dose 1)/" \
    -e "s/DOSE4/$(adapter dose 3)/; s/DOSE8/$(adapter dose 7)/" \
    configs/ssd_reason_eval.template.yaml > "$study/plans/eval.yaml"
resume=()
if [ -f "$study/eval/env.txt" ]; then resume=(--resume); fi
"$python" scripts/ssd_eval.py "${rehearsal[@]}" "${resume[@]}" --plan "$study/plans/eval.yaml" \
    --session "$study/eval"
"$python" scripts/ssd_best_of.py --session "$study/eval" --cell base-8 --cell base-reason-8 \
    --cell full-8
"$python" scripts/ssd_budget_curve.py --session "$study/eval" --cell base --cell base-reason \
    --cell full --cell dose8 --limit 256 --limit 512 --limit 1024 --limit 2048
"$python" scripts/ssd_reason_summary.py --study "$study"
