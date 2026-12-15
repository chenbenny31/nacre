"""Pin Qwen4-35B-A3B Q4_K_M on llama.cpp (E0a): weights, official tokenizer and template, engine.
Reads public Hugging Face and GitHub metadata only; no weights are fetched."""

import json
import sys
import urllib.request
from pathlib import Path

from nacre import manifest

OFFICIAL = "Qwen/Qwen4-35B-A3B"
GGUF = "ggml-org/Qwen4-35B-A3B-GGUF"
# The GGUF repo's .src_sha names this official commit as its source.
SOURCE_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
GGUF_REVISION = "3491e7cd686ae33d406931faf76db98fc6cb9c06"
WEIGHTS = [f"Qwen4-35B-A3B-Q4_K_M-0000{index}-of-00003.gguf" for index in (1, 2, 3)]
REFERENCE = [
    "config.json", "generation_config.json", "tokenizer_config.json", "tiktoken.model",
    "tokenization_qwen4.py", "encoding_qwen4.py", "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
]
# 300 commits after the qwen4_moe pull request (#33626) was merged; built for CUDA 13.5.
ENGINE_TAG = "b13269"
ENGINE_ASSETS = ["llama-b13269-bin-ubuntu-cuda-13.5-x64.tar.gz",
                 "cudart-llama-b13269-bin-ubuntu-cuda-13.5-x64.tar.gz"]
RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags"


def engine_pin() -> manifest.EnginePin:
    with urllib.request.urlopen(f"{RELEASES}/{ENGINE_TAG}", timeout=30) as response:
        release = json.load(response)
    digests = {asset["name"]: asset["digest"] for asset in release["assets"]}
    assets = tuple(manifest.Asset(name, digests[name].removeprefix("sha256:"))
                   for name in ENGINE_ASSETS)
    return manifest.EnginePin("llama.cpp", ENGINE_TAG, release["target_commitish"], assets)


def main(output: Path) -> None:
    pinned = manifest.Manifest(
        model="qwen4-35b-a3b",
        build="ggml-org Q4_K_M",
        source_revision=SOURCE_REVISION,
        weights=manifest.resolve(GGUF, GGUF_REVISION, WEIGHTS),
        reference=manifest.resolve(OFFICIAL, SOURCE_REVISION, REFERENCE),
        engine=engine_pin(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.dump(pinned, output)
    print(f"{output}: {manifest.weight_bytes(pinned) / 1e9:.2f} GB of weights, "
          f"digest {manifest.digest(pinned)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("catalog/qwen4-35b-a3b-q4_k_m.json"))
