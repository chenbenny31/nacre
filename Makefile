# Setup targets. The experiment targets of design §3 are added as their code lands.

PYTHON := .venv/bin/python

# Nothing about this machine goes to an outside service.
export HF_HUB_DISABLE_TELEMETRY := 1
export DO_NOT_TRACK := 1
export VLLM_NO_USAGE_STATS := 1

.PHONY: env fetch smoke splits test rehearse-align rehearse-job pilot rehearse-pilot timing
.PHONY: apps-trial sample-train filter rehearse-distill train rehearse-train eval-dev rehearse-eval-dev
.PHONY: freeze eval-test rehearse-eval-test analyze latency latency-summary rehearse-latency
.PHONY: weights-check rehearse-weights-check evalplus-env evalplus rehearse-evalplus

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

# The sessions whose results fix the test split's values; TRAINED is another session that
# trained an adapter of the test split. Commit configs/frozen.yaml and tag the commit `frozen`.
freeze:
	$(PYTHON) -m nacre.freeze --config configs/pilot.yaml --pilot-session $(PILOT) \
		--eval-dev-session $(EVAL_DEV) --timing-session $(TIMING) \
		--distill-session $(DISTILL) --training-session $(TRAINED)

# Runs only what runs/test_registry.json does not show as done; a finished cell is never rerun.
eval-test:
	$(PYTHON) -m nacre.eval_test --session $(SESSION)

rehearse-eval-test:
	rm -rf runs/eval-test-rehearsal
	$(PYTHON) -m nacre.eval_test --session runs/eval-test-rehearsal --rehearsal
	$(PYTHON) -m nacre.analyze --session runs/eval-test-rehearsal

# Builds the test session's summary.md: pass rates, the registered tests, break-even.
analyze:
	$(PYTHON) -m nacre.analyze --session $(SESSION)

# One query at a time on the latency subset. Refuses while the test split is being scored.
latency:
	$(PYTHON) -m nacre.latency --session $(SESSION)

latency-summary:
	$(PYTHON) -m nacre.latency_summary --session $(SESSION) --test-session $(TEST)

# Pass rates come from runs/eval-test-rehearsal, so make rehearse-eval-test goes first.
rehearse-latency:
	rm -rf runs/latency-rehearsal
	$(PYTHON) -m nacre.latency --session runs/latency-rehearsal --rehearsal
	$(PYTHON) -m nacre.latency_summary --session runs/latency-rehearsal \
		--test-session runs/eval-test-rehearsal

# The adapter on 4-bit base weights, as trained, against bf16 ones, on 30 dev problems.
# EVAL_DEV is the dev session that holds the served single-sample jobs of the adapter.
weights-check:
	$(PYTHON) -m nacre.weights_check --session $(SESSION) --reference-session $(EVAL_DEV)
	$(PYTHON) -m nacre.weights_check_summary --session $(SESSION) --reference-session $(EVAL_DEV)

# The served jobs come from runs/eval-test-rehearsal, so make rehearse-eval-test goes first.
rehearse-weights-check:
	rm -rf runs/weights-check-rehearsal
	$(PYTHON) -m nacre.weights_check --session runs/weights-check-rehearsal --rehearsal \
		--reference-session runs/eval-test-rehearsal
	$(PYTHON) -m nacre.weights_check_summary --session runs/weights-check-rehearsal \
		--reference-session runs/eval-test-rehearsal

# EvalPlus needs other versions of the libraries, so it gets an environment of its own.
evalplus-env:
	uv venv --python 3.12 .venv-evalplus
	uv pip install --python .venv-evalplus/bin/python -r requirements-evalplus.txt

# Greedy pass@1 of the base and the distilled model on HumanEval+ and MBPP+.
evalplus:
	$(PYTHON) scripts/evalplus_check.py --session $(SESSION)
	$(PYTHON) scripts/evalplus_summary.py --session $(SESSION)

rehearse-evalplus:
	rm -rf runs/evalplus-rehearsal
	$(PYTHON) scripts/evalplus_check.py --session runs/evalplus-rehearsal --rehearsal
	$(PYTHON) scripts/evalplus_summary.py --session runs/evalplus-rehearsal
