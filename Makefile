# Setup targets. The experiment targets of design §3 are added as their code lands.

PYTHON := .venv/bin/python

# Nothing about this machine goes to an outside service.
export HF_HUB_DISABLE_TELEMETRY := 1
export DO_NOT_TRACK := 1
export VLLM_NO_USAGE_STATS := 1

.PHONY: env fetch smoke splits test rehearse-align rehearse-job pilot rehearse-pilot timing
.PHONY: apps-trial sample-train filter rehearse-distill train rehearse-train eval-dev rehearse-eval-dev

$(PYTHON):
	uv venv --python 3.12 .venv

# Without the precompiled kernels vLLM falls back to a slower top-p sampler.
env: $(PYTHON)
	uv pip install --python $(PYTHON) -r requirements.txt
	.venv/bin/vllm download-kernels

fetch:
	$(PYTHON) scripts/fetch.py --config configs/pilot.yaml

smoke:
	$(PYTHON) scripts/smoke_qlora.py --config configs/pilot.yaml --output adapters/smoke
	$(PYTHON) scripts/smoke_serve.py --config configs/pilot.yaml --adapter adapters/smoke

splits:
	$(PYTHON) -m nacre.data.splits --config configs/pilot.yaml

test:
	$(PYTHON) -m pytest -q tests

rehearse-align:
	$(PYTHON) scripts/rehearse_align.py --config configs/pilot.yaml

rehearse-job:
	$(PYTHON) scripts/rehearse_job.py --config configs/pilot.yaml

# SESSION is the session's directory, runs/<date>-pilot; its predictions.md must exist first.
pilot:
	$(PYTHON) -m nacre.pilot --config configs/pilot.yaml --session $(SESSION)
	$(PYTHON) -m nacre.pilot_summary --session $(SESSION)

# The pilot's timing rounds alone, to repeat them under a new serving condition.
timing:
	$(PYTHON) -m nacre.pilot --config configs/pilot.yaml --session $(SESSION) --timing-only
	$(PYTHON) -m nacre.pilot_summary --session $(SESSION)

rehearse-pilot:
	rm -rf runs/pilot-rehearsal
	$(PYTHON) -m nacre.pilot --config configs/pilot.yaml --session runs/pilot-rehearsal --rehearsal
	$(PYTHON) -m nacre.pilot_summary --session runs/pilot-rehearsal

# Design §12 item 7: 100 random eligible APPS problems through sampling and the filter.
apps-trial:
	$(PYTHON) -m nacre.distill.sample --config configs/pilot.yaml --session $(SESSION) --trial
	$(PYTHON) -m nacre.distill.filter --config configs/pilot.yaml --session $(SESSION)

sample-train:
	$(PYTHON) -m nacre.distill.sample --config configs/pilot.yaml --session $(SESSION)

filter:
	$(PYTHON) -m nacre.distill.filter --config configs/pilot.yaml --session $(SESSION)

rehearse-distill:
	rm -rf runs/distill-rehearsal
	$(PYTHON) -m nacre.distill.sample --config configs/pilot.yaml --session runs/distill-rehearsal --rehearsal
	$(PYTHON) -m nacre.distill.filter --config configs/pilot.yaml --session runs/distill-rehearsal

# The filtered set gives the distilled model, the matched control gives A1.
train:
	$(PYTHON) -m nacre.distill.train --config configs/pilot.yaml --session $(SESSION) --data train.jsonl --name distilled
	$(PYTHON) -m nacre.distill.train --config configs/pilot.yaml --session $(SESSION) --data train_ctrl.jsonl --name ctrl

rehearse-train:
	rm -rf adapters/rehearsal runs/distill-rehearsal/train-rehearsal
	$(PYTHON) -m nacre.distill.train --config configs/pilot.yaml --session runs/distill-rehearsal --data train.jsonl --name rehearsal

# PILOT is the pilot session that holds the base model's seed-1 dev jobs.
eval-dev:
	$(PYTHON) -m nacre.eval_dev --config configs/pilot.yaml --session $(SESSION)
	$(PYTHON) -m nacre.eval_dev_summary --session $(SESSION) --pilot-session $(PILOT)

rehearse-eval-dev:
	rm -rf runs/eval-dev-rehearsal
	$(PYTHON) -m nacre.eval_dev --config configs/pilot.yaml --session runs/eval-dev-rehearsal --rehearsal
	$(PYTHON) -m nacre.eval_dev_summary --session runs/eval-dev-rehearsal --pilot-session runs/pilot-rehearsal
