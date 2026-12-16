"""Tensor sizes and metadata from GGUF headers, without loading weights. Sizes include the
padding up to the next tensor, which is at most the file's alignment."""

import dataclasses
import re
import struct
from collections.abc import Sequence
from pathlib import Path

MAGIC = b"GGUF"
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.")
TABLE = "per_layer_token_embd."
# Metadata that tells placement and the template apart; vocabularies are skipped.
KEPT = ("general.alignment", "tokenizer.chat_template", "general.architecture")


class _Reader:
    def __init__(self, handle):
        self.handle = handle

    def take(self, layout: str):
        size = struct.calcsize(layout)
        return struct.unpack(layout, self.handle.read(size))[0]

    def string(self) -> str:
        return self.handle.read(self.take("<Q")).decode("utf-8", errors="replace")

    def value(self, kind: int):
        if kind in SCALARS:
            return self.take(SCALARS[kind])
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            item_kind, count = self.take("<I"), self.take("<Q")
            if item_kind in SCALARS:
                # Skipped in one seek: placement needs no long numeric arrays.
                self.handle.seek(count * struct.calcsize(SCALARS[item_kind]), 1)
                return None
            return [self.value(item_kind) for _ in range(count)]
        raise ValueError(f"unknown GGUF value type {kind}")


def read_header(path: Path) -> tuple[dict, dict[str, int]]:
    """The kept metadata and each tensor's size in bytes."""
    with open(path, "rb") as handle:
        reader = _Reader(handle)
        if handle.read(4) != MAGIC:
            raise ValueError(f"{path} is not GGUF")
        version, tensor_count, entry_count = reader.take("<I"), reader.take("<Q"), reader.take("<Q")
        if version != 3:
            raise ValueError(f"{path}: GGUF version {version}, expected 3")
        metadata = {}
        for _ in range(entry_count):
            key, kind = reader.string(), reader.take("<I")
            value = reader.value(kind)
            if key in KEPT:
                metadata[key] = value
        offsets = []
        for _ in range(tensor_count):
            name = reader.string()
            dimensions = reader.take("<I")
            handle.seek(8 * dimensions + 4, 1)
            offsets.append((reader.take("<Q"), name))
        alignment = metadata.get("general.alignment", 32)
        data_start = -(-handle.tell() // alignment) * alignment
    end = path.stat().st_size - data_start
    offsets.sort()
    sizes = {}
    for index, (offset, name) in enumerate(offsets):
        following = offsets[index + 1][0] if index + 1 < len(offsets) else end
        sizes[name] = following - offset
    return metadata, sizes


@dataclasses.dataclass(frozen=True)
class Layout:
    chat_template: str | None
    dense_bytes: int
    table_bytes: int
    expert_bytes_by_layer: dict[int, int]

    @property
    def layers(self) -> int:
        return len(self.expert_bytes_by_layer)

    def host_expert_bytes(self, host_layers: int) -> int:
        """llama.cpp's --n-cpu-moe keeps the experts of the first layers on the host."""
        return sum(self.expert_bytes_by_layer[layer] for layer in range(host_layers))


def layout(shards: Sequence[Path]) -> Layout:
    metadata, sizes = {}, {}
    for shard in shards:
        shard_metadata, shard_sizes = read_header(shard)
        metadata.update(shard_metadata)
        sizes.update(shard_sizes)
    dense = table = 0
    experts = {}
    for name, size in sizes.items():
        match = EXPERT.match(name)
        if match:
            layer = int(match.group(1))
            experts[layer] = experts.get(layer, 0) + size
        elif name.startswith(TABLE):
            table += size
        else:
            dense += size
    return Layout(metadata.get("tokenizer.chat_template"), dense, table, experts)
