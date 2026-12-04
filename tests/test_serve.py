import pathlib

import yaml

from nacre import serve
from nacre.execute import REPO_ROOT


def command(**serving) -> list[str]:
    config = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())
    config["serving"].update(serving)
    adapters = {"distilled": REPO_ROOT / "adapters" / "distilled"}
    return serve.Server(config, adapters, pathlib.Path("serve.log")).command


def test_a_fixed_cache_is_passed_beside_the_memory_share_vllm_checks_at_start():
    fixed = command(kv_cache_memory_bytes=2952790016)
    assert fixed[fixed.index("--kv-cache-memory-bytes") + 1] == "2952790016"
    assert fixed[fixed.index("--gpu-memory-utilization") + 1] == "0.7"
    shared = command(kv_cache_memory_bytes=None)
    assert shared[shared.index("--gpu-memory-utilization") + 1] == "0.7"
    assert "--kv-cache-memory-bytes" not in shared


def test_the_command_serves_the_base_model_and_each_adapter_without_model_defaults():
    built = command()
    assert built[built.index("--served-model-name") + 1] == "base"
    assert built[built.index("--generation-config") + 1] == "vllm"
    assert built[built.index("--lora-modules") + 1].startswith("distilled=")


def test_the_recorded_command_holds_no_absolute_path_of_this_machine():
    config = yaml.safe_load((REPO_ROOT / "configs" / "pilot.yaml").read_text())
    adapters = {"distilled": REPO_ROOT / "adapters" / "distilled"}
    recorded = serve.Server(config, adapters, pathlib.Path("serve.log")).recorded_command()
    assert not any(str(pathlib.Path.home()) in part for part in recorded)
    [modules] = [part for part in recorded if part.startswith("distilled=")]
    assert modules.endswith("adapters/distilled")
