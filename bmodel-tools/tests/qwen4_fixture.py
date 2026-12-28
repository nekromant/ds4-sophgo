"""Network-free Qwen4-35B-A3B metadata and mini fixtures.

The 35B config is metadata only.  No 113 GB source, 61.7 GiB GGUF, or 41 GB PLE
table payload is created or downloaded.  The public GGUF fixture has
``n_tensors=0`` and carries only the metadata/tokenizer records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from conftest import write_hf_tokenizer

QWEN4_LAYER_TYPES = [
    "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
]
QWEN4_FULL_LAYERS = tuple(
    index for index, value in enumerate(QWEN4_LAYER_TYPES) if value == "full_attention"
)

PINNED_TEXT_CONFIG: dict[str, Any] = {
    "model_type": "qwen4_moe_text",
    "num_hidden_layers": 40,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "layer_types": QWEN4_LAYER_TYPES,
    "mtp_num_hidden_layers": 1,
    "vocab_size": 248320,
    "max_position_embeddings": 1_048_576,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
        "rope_theta": 10_000_000,
        "rope_type": "default",
        "mrope_section": [11, 11, 10],
        "mrope_interleaved": True,
        "partial_rotary_factor": 0.25,
    },
    "attention_bias": False,
    "attn_output_gate": True,
    "hc_count": 4,
    "hc_lowrank": 256,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10_000_000,
    "heads_per_ngram": 8,
    "ple_layer_ids": [2],
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 128,
    "ple_num_heads": 16,
    "ngram_heads_offsets": [0] * 16,
    "ngram_heads_vocab_sizes": [10_000_000] * 16,
    "ngram_layer_multipliers": [1, 1_000_003, 1_000_033],
}

PINNED_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": PINNED_TEXT_CONFIG,
    "tie_word_embeddings": False,
}

MINI_LAYER_TYPES = ["full_attention" if index == 3 else "linear_attention" for index in range(4)]
MINI_TEXT_CONFIG: dict[str, Any] = {
    "model_type": "qwen4_moe_text",
    "num_hidden_layers": 4,
    "hidden_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "layer_types": MINI_LAYER_TYPES,
    "mtp_num_hidden_layers": 1,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "partial_rotary_factor": 0.5,
    "rope_parameters": {
        "rope_theta": 10_000_000,
        "mrope_section": [4, 1, 1],
        "partial_rotary_factor": 0.5,
    },
    "attention_bias": False,
    "attn_output_gate": True,
    "hc_count": 4,
    "hc_lowrank": 8,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ple_layer_ids": [2],
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 8,
    "ple_num_heads": 16,
    "ngram_heads_offsets": [0] * 16,
    "ngram_heads_vocab_sizes": [1024] * 16,
    "ngram_layer_multipliers": [1, 1009, 1000003],
}


def write_qwen4_config(
    directory: Path,
    *,
    text_config: dict[str, Any] | None = None,
    model_type: str = "qwen4_moe",
    architectures: tuple[str, ...] = ("Qwen4MoeForConditionalGeneration",),
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(PINNED_CONFIG))
    config["model_type"] = model_type
    config["architectures"] = list(architectures)
    if text_config is not None:
        config["text_config"] = json.loads(json.dumps(text_config))
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def write_mini_qwen4_config(directory: Path) -> Path:
    return write_qwen4_config(directory, text_config=MINI_TEXT_CONFIG)


def write_qwen4_index(directory: Path, *, table_shards: int = 128, mtp: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {
        "model.language_model.embed_tokens.weight": "model-00001-of-00033.safetensors",
        "lm_head.weight": "model-00033-of-00033.safetensors",
    }
    for index in range(table_shards):
        weight_map[
            f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
        ] = f"model-{index + 1:05d}-of-00033.safetensors"
    if mtp:
        weight_map["mtp.layers.0.self_attn.q_proj.weight"] = "model-00033-of-00033.safetensors"
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    return directory


def write_mini_qwen4_hf(directory: Path) -> Path:
    """Write the mini config, tokenizer, index, and tiny safetensors weights."""

    directory = write_mini_qwen4_config(directory)
    write_hf_tokenizer(directory, vocab_size=int(MINI_TEXT_CONFIG["vocab_size"]))
    (directory / "tokenizer-compat").mkdir(exist_ok=True)
    (directory / "tokenizer-compat" / "tokenizer.json").write_text(
        (directory / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    write_qwen4_index(directory, table_shards=2, mtp=True)
    try:
        from safetensors.numpy import save_file
    except Exception:  # pragma: no cover - optional host dependency
        return directory
    import numpy as np

    rng = np.random.default_rng(1234)

    def rand(*shape: int) -> Any:
        return (rng.standard_normal(shape, dtype=np.float32) * 0.02).astype(np.float32)

    hidden = int(MINI_TEXT_CONFIG["hidden_size"])
    vocab = int(MINI_TEXT_CONFIG["vocab_size"])
    hc = int(MINI_TEXT_CONFIG["hc_count"])
    hc_dim = hidden * hc
    rank = int(MINI_TEXT_CONFIG["hc_lowrank"])
    experts = int(MINI_TEXT_CONFIG["num_experts"])
    ff = int(MINI_TEXT_CONFIG["moe_intermediate_size"])
    shared = int(MINI_TEXT_CONFIG["shared_expert_intermediate_size"])
    heads = int(MINI_TEXT_CONFIG["num_attention_heads"])
    kv_heads = int(MINI_TEXT_CONFIG["num_key_value_heads"])
    head_dim = int(MINI_TEXT_CONFIG["head_dim"])
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    hk = int(MINI_TEXT_CONFIG["linear_num_key_heads"])
    hv = int(MINI_TEXT_CONFIG["linear_num_value_heads"])
    dk = int(MINI_TEXT_CONFIG["linear_key_head_dim"])
    dv = int(MINI_TEXT_CONFIG["linear_value_head_dim"])
    conv_kernel = int(MINI_TEXT_CONFIG["linear_conv_kernel_dim"])
    key_dim = hk * dk
    value_dim = hv * dv
    conv_dim = 2 * key_dim + value_dim
    ple_heads = int(MINI_TEXT_CONFIG["ple_num_heads"])
    ple_dim = ple_heads * int(MINI_TEXT_CONFIG["ple_embed_dim"])

    tensors: dict[str, Any] = {
        "model.language_model.embed_tokens.weight": rand(vocab, hidden),
        "lm_head.weight": rand(vocab, hidden),
        "model.language_model.norm.weight": np.ones((hidden,), dtype=np.float32),
        "hyper_connection_mixer.hc_norm.weight": np.ones((hc_dim,), dtype=np.float32),
        "hyper_connection_mixer.input_mix_weight_down.weight": rand(rank, hc_dim),
        "hyper_connection_mixer.input_mix_weight_up.weight": rand(hc_dim, rank),
    }

    def hc_weights(prefix: str, mixer: str) -> None:
        base = prefix + f"{mixer}_hyper_connection."
        tensors[base + "hc_norm.weight"] = np.ones((hc_dim,), dtype=np.float32)
        tensors[base + "input_mix_weight_down.weight"] = rand(rank, hc_dim)
        tensors[base + "input_mix_weight_up.weight"] = rand(hc_dim, rank)
        tensors[base + "block_inject_weight.weight"] = rand(hc, hc_dim)

    for layer, kind in enumerate(MINI_LAYER_TYPES):
        prefix = f"model.language_model.layers.{layer}."
        hc_weights(prefix, "attn")
        hc_weights(prefix, "mlp")
        tensors[prefix + "mlp.gate.weight"] = rand(experts, hidden)
        tensors[prefix + "mlp.experts.gate_up_proj.weight"] = rand(experts, 2 * ff, hidden)
        tensors[prefix + "mlp.experts.down_proj.weight"] = rand(experts, hidden, ff)
        tensors[prefix + "mlp.shared_expert.gate_proj.weight"] = rand(shared, hidden)
        tensors[prefix + "mlp.shared_expert.up_proj.weight"] = rand(shared, hidden)
        tensors[prefix + "mlp.shared_expert.down_proj.weight"] = rand(hidden, shared)
        tensors[prefix + "mlp.shared_expert_gate.weight"] = rand(1, hidden)
        if kind == "full_attention":
            tensors[prefix + "self_attn.q_proj.weight"] = rand(2 * q_dim, hidden)
            tensors[prefix + "self_attn.k_proj.weight"] = rand(kv_dim, hidden)
            tensors[prefix + "self_attn.v_proj.weight"] = rand(kv_dim, hidden)
            tensors[prefix + "self_attn.o_proj.weight"] = rand(hidden, q_dim)
            tensors[prefix + "self_attn.q_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
            tensors[prefix + "self_attn.k_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
        else:
            tensors[prefix + "linear_attn.in_proj_qkv.weight"] = rand(conv_dim, hidden)
            tensors[prefix + "linear_attn.in_proj_z.weight"] = rand(value_dim, hidden)
            tensors[prefix + "linear_attn.in_proj_a.weight"] = rand(hv, hidden)
            tensors[prefix + "linear_attn.in_proj_b.weight"] = rand(hv, hidden)
            tensors[prefix + "linear_attn.out_proj.weight"] = rand(hidden, value_dim)
            tensors[prefix + "linear_attn.conv1d.weight"] = rand(conv_dim, 1, 1, conv_kernel)
            tensors[prefix + "linear_attn.A_log"] = rand(hv)
            tensors[prefix + "linear_attn.dt_bias"] = rand(hv)
            tensors[prefix + "linear_attn.norm.weight"] = np.ones((dv,), dtype=np.float32)
    ple = "model.language_model.layers.1.ple."
    tensors[ple + "key_proj.weight"] = rand(hc_dim, ple_dim)
    tensors[ple + "value_proj.weight"] = rand(hidden, ple_dim)
    for name in ("norm_key", "norm_query", "norm_conv"):
        tensors[ple + f"{name}.weight"] = np.ones((hc_dim,), dtype=np.float32)
    tensors[ple + "conv.weight"] = rand(hc_dim, conv_kernel)
    save_file(tensors, str(directory / "model-00001-of-00033.safetensors"))
    return directory


def _gguf_records(path: Path, *, text: dict[str, Any], vocab_size: int) -> Path:
    from bmodel_tools.gguf_writer import (
        bool_value,
        float32,
        int32,
        int32_array,
        string,
        string_array,
        uint32,
        uint64,
        write_gguf,
    )

    prefix = "qwen4exp."
    tokens = [f"<|q4_{index}|>" for index in range(vocab_size)]
    token_types = [1] * vocab_size
    records = [
        string("general.architecture", "qwen4exp"),
        string("general.name", "qwen4-mini-fixture"),
        uint32(prefix + "block_count", int(text["num_hidden_layers"]) + 1),
        uint32(prefix + "embedding_length", int(text["hidden_size"])),
        uint32(prefix + "attention.head_count", int(text["num_attention_heads"])),
        uint32(prefix + "attention.head_count_kv", int(text["num_key_value_heads"])),
        uint32(prefix + "attention.key_length", int(text["head_dim"])),
        uint32(prefix + "attention.value_length", int(text["head_dim"])),
        uint32(prefix + "feed_forward_length", int(text["shared_expert_intermediate_size"])),
        uint32(prefix + "context_length", int(text["max_position_embeddings"])),
        uint32(prefix + "expert_count", int(text["num_experts"])),
        uint32(prefix + "expert_used_count", int(text["num_experts_per_tok"])),
        uint32(prefix + "expert_feed_forward_length", int(text["moe_intermediate_size"])),
        uint32(
            prefix + "expert_shared_feed_forward_length",
            int(text["shared_expert_intermediate_size"]),
        ),
        float32(prefix + "rope.freq_base", float(text["rope_parameters"]["rope_theta"])),
        float32(prefix + "rms_norm_eps", float(text["rms_norm_eps"])),
        float32(prefix + "attention.layer_norm_rms_epsilon", float(text["rms_norm_eps"])),
        float32(prefix + "partial_rotary_factor", float(text["partial_rotary_factor"])),
        uint32(prefix + "nextn_predict_layers", int(text["mtp_num_hidden_layers"])),
        int32_array(
            prefix + "attention.recurrent_layers",
            [1 if value == "linear_attention" else 0 for value in text["layer_types"]],
        ),
        int32_array(prefix + "attention.compress_ratios", [4] * len(text["layer_types"])),
        uint32(prefix + "ssm.group_count", int(text["linear_num_key_heads"])),
        uint32(prefix + "ssm.time_step_rank", int(text["linear_num_value_heads"])),
        uint32(prefix + "ssm.state_size", int(text["linear_key_head_dim"])),
        uint32(prefix + "ssm.conv_kernel", int(text["linear_conv_kernel_dim"])),
        uint32(prefix + "hyper_connection.count", int(text["hc_count"])),
        uint32(prefix + "hyper_connection.low_rank", int(text["hc_lowrank"])),
        uint32(prefix + "hyper_connection.dim", int(text["hidden_size"]) * int(text["hc_count"])),
        string(prefix + "hyper_connection.mixer", "grouped_rms_lowrank_sigmoid"),
        int32_array(prefix + "ple.layer_ids", list(text["ple_layer_ids"])),
        uint32(prefix + "ple.trunk_index", int(text["ple_layer_ids"][0]) - 1),
        uint32(prefix + "ple.ngram_size", int(text["ngram_size"])),
        uint32(prefix + "ple.heads_per_ngram", int(text["heads_per_ngram"])),
        uint32(prefix + "ple.num_heads", int(text["ple_num_heads"])),
        uint32(prefix + "ple.head_dim", int(text["ple_embed_dim"])),
        uint32(prefix + "ple.conv_kernel", int(text["ple_conv_kernel_size"])),
        int32(prefix + "ple.eos_token_id", 248044 if vocab_size > 248044 else 120),
        int32_array(prefix + "ple.head_offsets", list(text["ngram_heads_offsets"])),
        int32_array(prefix + "ple.head_vocab_sizes", list(text["ngram_heads_vocab_sizes"])),
        int32_array(prefix + "ple.layer_multipliers", list(text["ngram_layer_multipliers"])),
        uint64(prefix + "ple.table_rows", 160_003_584),
        uint32(prefix + "ple.table_head_dim", 128),
        uint64(prefix + "ple.table_bytes", 40_960_917_504),
        uint32(prefix + "ple.shard_count", 128),
        string(
            prefix + "ple.tensor_pattern",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{index}.weight",
        ),
        bool_value(prefix + "ple.table_present", False),
        uint32(prefix + "attention.indexer.head_count", int(text["indexer_n_heads"])),
        uint32(prefix + "attention.indexer.head_count_kv", int(text["indexer_kv_heads"])),
        uint32(prefix + "attention.indexer.key_length", int(text["indexer_head_dim"])),
        uint32(prefix + "attention.indexer.budget", int(text["indexer_budget"])),
        uint32(prefix + "attention.indexer.compress_ratio", int(text["indexer_compress_ratio"])),
        uint32(
            prefix + "rope.dimension_count",
            int(round(int(text["head_dim"]) * float(text["partial_rotary_factor"]))),
        ),
        int32_array(
            prefix + "rope.dimension_sections", list(text["rope_parameters"]["mrope_section"]) + [0]
        ),
        string("tokenizer.ggml.model", "gpt2"),
        string("tokenizer.ggml.pre", "qwen4"),
        string_array("tokenizer.ggml.tokens", tokens),
        int32_array("tokenizer.ggml.token_type", token_types),
        string_array("tokenizer.ggml.merges", []),
        int32("tokenizer.ggml.bos_token_id", 1),
        int32("tokenizer.ggml.eos_token_id", 2),
        int32("tokenizer.ggml.unknown_token_id", 0),
        int32("tokenizer.ggml.padding_token_id", 0),
        bool_value("tokenizer.ggml.add_bos_token", False),
        bool_value("tokenizer.ggml.add_space_prefix", False),
        string("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}"),
    ]
    write_gguf(path, records, tensors=())
    return path


def build_qwen4exp_gguf(path: Path, *, mini: bool = True) -> Path:
    text = MINI_TEXT_CONFIG if mini else PINNED_TEXT_CONFIG
    vocab = int(text["vocab_size"])
    return _gguf_records(path, text=text, vocab_size=vocab)


def build_real_qwen4exp_gguf(path: Path) -> Path:
    return build_qwen4exp_gguf(path, mini=False)


__all__ = [
    "MINI_LAYER_TYPES",
    "MINI_TEXT_CONFIG",
    "PINNED_CONFIG",
    "PINNED_TEXT_CONFIG",
    "QWEN4_FULL_LAYERS",
    "QWEN4_LAYER_TYPES",
    "build_qwen4exp_gguf",
    "build_real_qwen4exp_gguf",
    "write_mini_qwen4_config",
    "write_mini_qwen4_hf",
    "write_qwen4_config",
    "write_qwen4_index",
]
