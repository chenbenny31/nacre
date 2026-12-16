# Predictions: phase 1 editor check with aider

Written 2026-12-15 before the run. Not edited afterwards.

**Run.** `scripts/qwen4_editor_check.py`:
- Setup: clone this repo, serve Qwen4 Q4_K_M on llama.cpp on the standard placement, and run aider 0.86.2 once in diff mode.
- Task: add `Layout.gpu_expert_bytes` to `nacre/gguf_layout.py`, with a test.
- Pass rule: the new test exists and passes, and the file's existing tests still pass.

This is one acceptance check, not a measurement of how often aider succeeds.

| Quantity | Prediction |
| --- | --- |
| aider exits cleanly | yes |
| Edit applied in diff format | yes, perhaps after one retry by aider |
| New test passes | yes |
| Wall time | 1–5 minutes |
