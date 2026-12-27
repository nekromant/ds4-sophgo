"""Synthetic GGUF v3 fixture with metadata, tokenizer arrays, and payloads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bmodel_tools.gguf_writer import (
    GGML_F32,
    GGUFKeyValue,
    GGUFTensorInfo,
    float32,
    float32_array,
    int32_array,
    string,
    string_array,
    uint32,
    write_gguf,
)


def build_synthetic_gguf(path: Path, *, payload: bool = True) -> dict[str, Any]:
    token_count = 512
    token_width = 4096
    tokens = [f"<token-{index:04d}>" + ("x" * token_width) for index in range(token_count)]
    records: list[GGUFKeyValue] = [
        string("general.architecture", "qwen2"),
        string("general.name", "synthetic-qwen"),
        uint32("general.file_type", 1),
        uint32("qwen2.block_count", 4),
        uint32("qwen2.context_length", 32768),
        uint32("qwen2.embedding_length", 512),
        uint32("qwen2.attention.head_count", 8),
        uint32("qwen2.attention.head_count_kv", 2),
        uint32("qwen2.attention.key_length", 64),
        uint32("qwen2.feed_forward_length", 1024),
        float32("qwen2.rope.freq_base", 1_000_000.0),
        string("tokenizer.ggml.model", "gpt2"),
        string_array("tokenizer.ggml.tokens", tokens),
        float32_array("tokenizer.ggml.scores", [0.0] * token_count),
        int32_array("tokenizer.ggml.token_type", [1] * token_count),
        string_array("tokenizer.ggml.merges", ["a b", "c d", "e f", "g h"]),
        string("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}"),
    ]

    tensor_specs = [
        GGUFTensorInfo("token_embd.weight", (512, 512), GGML_F32, 0),
        GGUFTensorInfo("blk.0.attn_q.weight", (512, 512), GGML_F32, 0),
        GGUFTensorInfo("blk.0.ffn_down.weight", (1024, 512), GGML_F32, 0),
        GGUFTensorInfo("output_norm.weight", (512,), GGML_F32, 0),
    ]
    payloads: dict[str, bytes] = {}
    if payload:
        for tensor in tensor_specs:
            payloads[tensor.name] = bytes(tensor.derived_bytes)

    write_gguf(path, records, tensor_specs, payloads)
    return {
        "path": path,
        "records": records,
        "metadata": {record.key: record.native() for record in records},
        "tensor_specs": tensor_specs,
        "payloads": payloads,
        "total_payload": sum(len(value) for value in payloads.values()),
        "source_size": path.stat().st_size,
    }
