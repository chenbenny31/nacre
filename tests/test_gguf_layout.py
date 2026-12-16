import struct

import pytest

from nacre import gguf_layout


def text(value):
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def write_gguf(path, metadata, tensors, data_bytes):
    """tensors: (name, offset) pairs; metadata: (key, type, packed value) triples."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, kind, packed in metadata:
        header += text(key) + struct.pack("<I", kind) + packed
    for name, offset in tensors:
        header += text(name) + struct.pack("<I", 2) + struct.pack("<QQ", 4, 4)
        header += struct.pack("<I", 12) + struct.pack("<Q", offset)
    padding = -len(header) % 32
    path.write_bytes(header + b"\0" * padding + b"\0" * data_bytes)


def test_sizes_come_from_offsets_and_vocabularies_are_skipped(tmp_path):
    vocabulary = struct.pack("<IQ", 8, 2) + text("a") + text("b")
    scores = struct.pack("<IQ", 6, 3) + struct.pack("<fff", 1, 2, 3)
    metadata = [("general.architecture", 8, text("qwen4exp")),
                ("tokenizer.ggml.tokens", 9, vocabulary),
                ("tokenizer.ggml.scores", 9, scores),
                ("tokenizer.chat_template", 8, text("{{ messages }}"))]
    tensors = [("blk.1.ffn_up_exps.weight", 96), ("blk.0.ffn_gate_exps.weight", 0),
               ("blk.0.attn_q.weight", 64), ("per_layer_token_embd.weight", 128)]
    shard = tmp_path / "model-00001.gguf"
    write_gguf(shard, metadata, tensors, 160)
    found, sizes = gguf_layout.read_header(shard)
    assert found == {"general.architecture": "qwen4exp",
                     "tokenizer.chat_template": "{{ messages }}"}
    assert sizes == {"blk.0.ffn_gate_exps.weight": 64, "blk.0.attn_q.weight": 32,
                     "blk.1.ffn_up_exps.weight": 32, "per_layer_token_embd.weight": 32}
    placed = gguf_layout.layout([shard])
    assert (placed.dense_bytes, placed.table_bytes, placed.layers) == (32, 32, 2)
    assert placed.host_expert_bytes(1) == 64 and placed.host_expert_bytes(2) == 96


def test_shards_combine_and_other_files_are_refused(tmp_path):
    write_gguf(tmp_path / "a.gguf", [("tokenizer.chat_template", 8, text("t"))], [], 0)
    write_gguf(tmp_path / "b.gguf", [], [("blk.0.ffn_down_exps.weight", 0)], 40)
    placed = gguf_layout.layout([tmp_path / "a.gguf", tmp_path / "b.gguf"])
    assert placed.chat_template == "t" and placed.expert_bytes_by_layer == {0: 40}
    (tmp_path / "c.bin").write_bytes(b"NOPE")
    with pytest.raises(ValueError, match="not GGUF"):
        gguf_layout.read_header(tmp_path / "c.bin")
