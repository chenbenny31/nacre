#!/usr/bin/env bash
# Stage 4 of the self-distillation study: two rounds of test-filtered self-distillation on the
# 3B model, then the test evaluation and the summary. harness/ keeps the files as they ran;
# the scripts compute paths from their own place, so they run from scripts/.
#   scripts/ssd_rft_run.sh runs/<date>-<what> [rehearsal]
set -euo pipefail
study=$1
# A rehearsal samples a few problems and trains on a few sequences; it checks the code only.
rehearsal=()
if [ "${2:-}" = rehearsal ]; then rehearsal=(--rehearsal); fi
python=.venv/bin/python
harness=$study/harness
export HF_HUB_OFFLINE=1
mkdir -p "$harness" "$study/plans"
cp scripts/ssd_rft_run.sh scripts/ssd_eval.py scripts/ssd_distill.py scripts/ssd_rft_build.py \
    scripts/ssd_rft_summary.py scripts/ssd_summary.py scripts/ssd_paper_generate.py \
    scripts/ssd_paper_grade.py scripts/ssd_paper_grade_worker.py configs/ssd_rft_round1.yaml \
    configs/ssd_rft_train1.yaml configs/ssd_rft_train2.yaml configs/ssd_rft_eval.template.yaml \
    "$harness/"
for session in round1-sample round2-sample eval-test; do
    mkdir -p "$study/$session"
    echo "The predictions of this session are ../predictions.md." > "$study/$session/predictions.md"
done

# The adapter of the second epoch: the last checkpoint that a round's training saved.
last_adapter() {
    "$python" -c 'import json, sys
print(json.load(open(sys.argv[1]))["checkpoints"][-1]["adapter"])' \
        "$study/$1-train/train-coder-3b/train.json"
}

"$python" scripts/ssd_eval.py "${rehearsal[@]}" --plan configs/ssd_rft_round1.yaml \
    --session "$study/round1-sample"
"$python" scripts/ssd_rft_build.py --source "$study/round1-sample/base" \
    --output "$study/round1-train/coder-3b"
"$python" scripts/ssd_distill.py train "${rehearsal[@]}" --plan configs/ssd_rft_train1.yaml \
    --session "$study/round1-train" --model coder-3b
round1=$(last_adapter round1)

"$python" - configs/ssd_rft_round1.yaml "$study/plans/round2.yaml" "$round1" <<'PYTHON'
import sys
import yaml
plan = yaml.safe_load(open(sys.argv[1]))
plan["servers"]["coder-3b"]["adapters"] = {"rft1": sys.argv[3]}
plan["cells"] = [
    {"id": "rft1", "server": "coder-3b", "model": "rft1", "decoding": "harvest", "prompt": "main"}
]
yaml.safe_dump(plan, open(sys.argv[2], "w"), sort_keys=False)
PYTHON
"$python" scripts/ssd_eval.py "${rehearsal[@]}" --plan "$study/plans/round2.yaml" \
    --session "$study/round2-sample"
"$python" scripts/ssd_rft_build.py --source "$study/round2-sample/rft1" \
    --source "$study/round1-sample/base" --output "$study/round2-train/coder-3b"
"$python" scripts/ssd_distill.py train "${rehearsal[@]}" --plan configs/ssd_rft_train2.yaml \
    --session "$study/round2-train" --model coder-3b
round2=$(last_adapter round2)

sed -e "s/RFT1/$round1/; s/RFT2/$round2/" configs/ssd_rft_eval.template.yaml \
    > "$study/plans/eval-test.yaml"
"$python" scripts/ssd_eval.py "${rehearsal[@]}" --plan "$study/plans/eval-test.yaml" \
    --session "$study/eval-test"
"$python" scripts/ssd_rft_summary.py --study "$study"
