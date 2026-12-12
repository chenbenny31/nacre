#!/usr/bin/env bash
# Stage 6 of the self-distillation study: sample the 3B model on the main study's prompt at three
# temperatures, train one adapter on each set of replies, then evaluate on the main study's test
# split, alone and as best of 8. harness/ keeps the files as they ran.
#   scripts/ssd_temperature_run.sh runs/<date>-<what> [rehearsal]
set -euo pipefail
study=$1
rehearsal=()
if [ "${2:-}" = rehearsal ]; then rehearsal=(--rehearsal); fi
python=.venv/bin/python
export HF_HUB_OFFLINE=1
temperatures=(06 10 16)
mkdir -p "$study/harness" "$study/plans"
cp scripts/ssd_temperature_run.sh scripts/ssd_eval.py scripts/ssd_distill.py \
    scripts/ssd_best_of.py scripts/ssd_temperature_summary.py scripts/ssd_reason_summary.py \
    scripts/ssd_summary.py scripts/ssd_paper_generate.py configs/ssd_temperature_3b.yaml \
    configs/ssd_temperature_eval.template.yaml "$study/harness/"

# Each session the scripts write wants predictions before its run; they are the study's.
for session in eval "${temperatures[@]/#/sample-}" "${temperatures[@]/#/train-}"; do
    mkdir -p "$study/$session"
    [ -f "$study/$session/predictions.md" ] || echo "The predictions are ../predictions.md." \
        > "$study/$session/predictions.md"
done

# One plan per temperature; everything else is the config's.
"$python" - configs/ssd_temperature_3b.yaml "$study/plans" "${temperatures[@]}" <<'PYTHON'
import sys
import yaml
base = yaml.safe_load(open(sys.argv[1]))
for name in sys.argv[3:]:
    plan = {**base, "generation": {**base["generation"], "temperature": int(name) / 10},
            "training": {**base["training"], "adapter_prefix": f"temperature-{name}"}}
    yaml.safe_dump(plan, open(f"{sys.argv[2]}/{name}.yaml", "w"), sort_keys=False)
PYTHON
for name in "${temperatures[@]}"; do
    if [ ! -f "$study/sample-$name/coder-3b/train.jsonl" ]; then
        "$python" scripts/ssd_distill.py sample "${rehearsal[@]}" --plan "$study/plans/$name.yaml" \
            --session "$study/sample-$name" --model coder-3b
    fi
done
for name in "${temperatures[@]}"; do
    if [ -f "$study/train-$name/train-coder-3b/train.json" ]; then continue; fi
    mkdir -p "$study/train-$name/coder-3b"
    cp "$study/sample-$name/coder-3b/train.jsonl" "$study/train-$name/coder-3b/train.jsonl"
    "$python" scripts/ssd_distill.py train "${rehearsal[@]}" --plan "$study/plans/$name.yaml" \
        --session "$study/train-$name" --model coder-3b
done

adapter() {
    "$python" -c 'import json, sys
print(json.load(open(sys.argv[1]))["checkpoints"][-1]["adapter"])' \
        "$study/train-$1/train-coder-3b/train.json"
}
sed -e "s/T06/$(adapter 06)/; s/T10/$(adapter 10)/; s/T16/$(adapter 16)/" \
    configs/ssd_temperature_eval.template.yaml > "$study/plans/eval.yaml"
resume=()
if [ -f "$study/eval/env.txt" ]; then resume=(--resume); fi
"$python" scripts/ssd_eval.py "${rehearsal[@]}" "${resume[@]}" --plan "$study/plans/eval.yaml" \
    --session "$study/eval"
"$python" scripts/ssd_best_of.py --session "$study/eval" --cell base-8 --cell t06-8 \
    --cell t10-8 --cell t16-8
"$python" scripts/ssd_temperature_summary.py --study "$study"
