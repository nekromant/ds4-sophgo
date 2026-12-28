"""Synthetic pinned Qwen3.6-35B-A3B hybrid MoE config fixture.

The dimensions are the real pinned target dimensions from
``hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled``.  No weights are
created; every test using this fixture is metadata/planning only.
"""

from __future__ import annotations

import json
from pathlib import Path

LAYER_TYPES = [
    "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
]

PINNED_TEXT_CONFIG: dict[str, object] = {
    "model_type": "qwen3_5_moe_text",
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
    "full_attention_interval": 4,
    "layer_types": LAYER_TYPES,
    "mtp_num_hidden_layers": 1,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
        "rope_theta": 10000000,
        "rope_type": "default",
        "mrope_section": [11, 11, 10],
        "mrope_interleaved": True,
        "partial_rotary_factor": 0.25,
    },
    "attention_bias": False,
    "attn_output_gate": True,
}

PINNED_CONFIG: dict[str, object] = {
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "text_config": PINNED_TEXT_CONFIG,
    "tie_word_embeddings": False,
    "quantization_config": {
        "quant_method": "gptq",
        "method": "gptq",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "checkpoint_format": "gptq",
        "pack_dtype": "int32",
        "dynamic": {
            "-:.*attn.*": {},
            "-:.*mlp\\.gate$": {},
            "-:.*mtp.*": {},
            "-:.*shared_expert.*": {},
            "lm_head": {},
            "model.language_model.embed_tokens": {},
        },
    },
}


def write_qwen36_config(directory: Path, **overrides: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(PINNED_CONFIG))
    if overrides:
        config.update(overrides)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def write_qwen36_index(directory: Path, *, mtp: bool = True) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {
        "model.language_model.embed_tokens.weight": "model-00001-of-00006.safetensors",
        "lm_head.weight": "model-00006-of-00006.safetensors",
    }
    if mtp:
        weight_map["mtp.layers.0.self_attn.q_proj.weight"] = "model-00006-of-00006.safetensors"
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return directory
