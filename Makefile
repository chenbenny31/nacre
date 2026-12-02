# Setup targets. The experiment targets of design §3 are added as their code lands.

PYTHON := .venv/bin/python

# Nothing about this machine goes to an outside service.
export HF_HUB_DISABLE_TELEMETRY := 1
export DO_NOT_TRACK := 1
export VLLM_NO_USAGE_STATS := 1

.PHONY: env fetch smoke

$(PYTHON):
	uv venv --python 3.12 .venv

# Without the precompiled kernels vLLM falls back to a slower top-p sampler.
env: $(PYTHON)
	uv pip install --python $(PYTHON) -r requirements.txt
	.venv/bin/vllm download-kernels

fetch:
	$(PYTHON) scripts/fetch.py --config configs/pilot.yaml

# The config's batch of 4 x 2048 tokens runs out of memory here; 1 x 2048 with checkpointing fits.
smoke:
	$(PYTHON) scripts/smoke_qlora.py --config configs/pilot.yaml --output adapters/smoke \
		--batch-size 1 --gradient-checkpointing
	$(PYTHON) scripts/smoke_serve.py --config configs/pilot.yaml --adapter adapters/smoke
