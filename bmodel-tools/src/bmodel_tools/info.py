"""Model metadata, net planning, and human-readable ``--info`` rendering.

HF configs are parsed through ``transformers`` when it is installed and through
the JSON directly otherwise.  GGUF metadata is read from key/value records only;
tensor payloads are never touched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import InfoError

BF16 = "bf16"
INT32 = "int32"

HYBRID_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen35", "qwen35moe")
QWEN4_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text", "qwen4exp")
QWEN4_GGUF_ARCHITECTURE = "qwen4exp"
LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"

QWEN4_HYPER_CONNECTION_DEFAULTS: dict[str, Any] = {
    "count": 4,
    "low_rank": 256,
    "dim": 8192,
    "mixer": "grouped_rms_lowrank_sigmoid",
}
QWEN4_PLE_TABLE_BYTES = 40_960_917_504
QWEN4_PLE_TABLE_ROWS = 160_003_584
QWEN4_PLE_TABLE_HEAD_DIM = 128
QWEN4_PLE_TABLE_SHARDS = 128
QWEN4_PLE_TABLE_DTYPE = "bf16"
QWEN4_PLE_TENSOR_PATTERN = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
)
QWEN4_PLE_GGUF_TENSOR = "per_layer_token_embd.weight"

# ``MASK_SIZE = npu_num * 8`` for the upstream small static causal mask.
CHIP_NPU_NUM: dict[str, int] = {"cv84x6": 16, "bm1684x": 64}


def mask_size_for_chip(chip: str) -> int:
    npu_num = CHIP_NPU_NUM.get(str(chip).strip().lower())
    if npu_num is None:
        raise InfoError(
            f"unknown chip {chip!r} for the small attention mask; supported: "
            + ", ".join(sorted(CHIP_NPU_NUM))
        )
    return npu_num * 8


@dataclass(frozen=True)
class ModelInfo:
    architecture: str
    model_type: str
    n_layers: int
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    rope_scaling: dict[str, Any] | None = None
    name: str | None = None
    source_format: str = "hf"
    rms_norm_eps: float = 1e-6
    # Hybrid MoE / linear-attention additions.  Dense Qwen2 leaves these at
    # their defaults, so ``to_manifest_dict()`` stays byte-identical for M1.
    num_experts: int = 1
    num_experts_per_tok: int = 1
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    layer_types: tuple[str, ...] = ()
    linear_attention: dict[str, Any] | None = None
    mtp_num_hidden_layers: int = 0
    partial_rotary_factor: float = 1.0
    mrope_section: tuple[int, ...] = ()
    attention_bias: bool = False
    attn_output_gate: bool = False
    # Qwen4 hyper-connections / PLE / QSA.  Dense and Qwen3.6 configs leave
    # these at ``None`` so their manifest output is unchanged.
    hyper_connection: dict[str, Any] | None = None
    ple: dict[str, Any] | None = None
    qsa: dict[str, Any] | None = None
    mtp_weights_present: bool | None = None
    mtp_deferred: bool = False
    mtp_reason: str | None = None

    @property
    def is_qwen4(self) -> bool:
        return (
            str(self.model_type).lower() in QWEN4_MODEL_TYPES
            or str(self.architecture).lower().startswith("qwen4")
            or self.hyper_connection is not None
            or self.ple is not None
        )

    @property
    def is_hybrid(self) -> bool:
        return bool(self.layer_types) or str(self.model_type).lower() in HYBRID_MODEL_TYPES

    @property
    def is_moe(self) -> bool:
        return int(self.num_experts) > 1

    def layer_type(self, index: int) -> str:
        if not self.layer_types:
            return FULL_ATTENTION
        try:
            return self.layer_types[index]
        except IndexError as exc:
            raise InfoError(
                f"layer_types has {len(self.layer_types)} entries; layer {index} is missing"
            ) from exc

    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(
            index for index in range(self.n_layers) if self.layer_type(index) == FULL_ATTENTION
        )

    def linear_attention_layers(self) -> tuple[int, ...]:
        return tuple(
            index for index in range(self.n_layers) if self.layer_type(index) == LINEAR_ATTENTION
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        section: dict[str, Any] = {
            "architecture": self.architecture,
            "model_type": self.model_type,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_theta": self.rope_theta,
            "rope_scaling": self.rope_scaling,
            "tie_word_embeddings": self.tie_word_embeddings,
        }
        if self.is_moe:
            section["moe"] = {
                "num_experts": self.num_experts,
                "num_experts_per_tok": self.num_experts_per_tok,
                "moe_intermediate_size": self.moe_intermediate_size,
                "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            }
        if self.layer_types:
            section["layer_types"] = list(self.layer_types)
        if self.is_hybrid and self.linear_attention:
            section["linear_attention"] = dict(self.linear_attention)
        if self.is_hybrid and int(self.mtp_num_hidden_layers) >= 1:
            section["mtp"] = {
                "declared": True,
                "num_hidden_layers": int(self.mtp_num_hidden_layers),
            }
        if self.is_qwen4:
            if self.hyper_connection is not None:
                section["hyper_connection"] = dict(self.hyper_connection)
            if self.ple is not None:
                section["ple"] = dict(self.ple)
            if self.qsa is not None:
                section["qsa"] = dict(self.qsa)
            section["mtp"] = {
                "declared": int(self.mtp_num_hidden_layers) >= 1,
                "num_hidden_layers": int(self.mtp_num_hidden_layers),
                "weights_present": self.mtp_weights_present,
                "deferred": bool(self.mtp_deferred),
                "reason": self.mtp_reason,
            }
        return section


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}


@dataclass(frozen=True)
class NetSpec:
    name: str
    role: str
    stage: str
    seq_len: int
    inputs: tuple[TensorSpec, ...] = field(default_factory=tuple)
    outputs: tuple[TensorSpec, ...] = field(default_factory=tuple)
    # Compiler-side weight operands (for example ``attention_mask.weight`` for
    # the upstream small static causal mask).  They are referenced by the MLIR
    # module and are not runtime inputs.
    weights: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "role": self.role,
            "stage": self.stage,
            "seq_len": self.seq_len,
            "inputs": [tensor.to_dict() for tensor in self.inputs],
            "outputs": [tensor.to_dict() for tensor in self.outputs],
        }
        if self.weights:
            payload["weights"] = list(self.weights)
        return payload


@dataclass(frozen=True)
class NetPlan:
    nets: tuple[NetSpec, ...]
    mask_size: int | None = None

    def __post_init__(self) -> None:
        if not self.nets:
            raise InfoError("net plan is empty")
        names = [net.name for net in self.nets]
        if len(names) != len(set(names)):
            raise InfoError("net plan contains duplicate net names")

    def to_manifest_nets(self) -> list[dict[str, Any]]:
        return [net.to_dict() for net in self.nets]

    def by_role(self, role: str) -> tuple[NetSpec, ...]:
        return tuple(net for net in self.nets if net.role == role)


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise InfoError(f"{field_name} must be an integer, got {value!r}")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise InfoError(f"{field_name} must be an integer, got {value!r}") from exc
    if result <= 0:
        raise InfoError(f"{field_name} must be positive, got {result}")
    return result


def _required(data: dict[str, Any], names: tuple[str, ...], label: str) -> Any:
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    raise InfoError(f"missing required model dimension: {label}")


def _positive_from(data: dict[str, Any], names: tuple[str, ...], label: str) -> int:
    return _positive_int(_required(data, names, label), label)


def _normalized_config_mapping(raw: dict[str, Any]) -> dict[str, Any]:
    """Merge a nested ``text_config``/``llm_config`` into the top level.

    The top-level ``model_type`` and ``architectures`` are preserved: a
    ``qwen3_5_moe`` conditional-generation config nests a
    ``qwen3_5_moe_text`` text config, but the target family is the top-level
    one.
    """

    data = dict(raw)
    top_model_type = data.get("model_type")
    top_architectures = data.get("architectures")
    for nested_key in ("text_config", "llm_config"):
        nested = data.get(nested_key)
        if isinstance(nested, dict):
            merged = dict(data)
            merged.pop(nested_key, None)
            merged.update(nested)
            if top_model_type is not None:
                merged["model_type"] = top_model_type
            if top_architectures is not None:
                merged["architectures"] = top_architectures
            data = merged
            break
    return data


def _optional_nonnegative_int(value: Any, name: str) -> int:
    if value is None:
        return 0
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise InfoError(f"{name} must be an integer, got {value!r}") from exc
    if result < 0:
        raise InfoError(f"{name} must be non-negative, got {result}")
    return result


def _derived_layer_types(
    data: dict[str, Any], n_layers: int
) -> tuple[str, ...]:
    raw = data.get("layer_types")
    if isinstance(raw, (list, tuple)) and raw:
        types = tuple(str(item) for item in raw)
        if len(types) != n_layers:
            raise InfoError(
                f"layer_types has {len(types)} entries but the model has {n_layers} layers"
            )
        for item in types:
            if item not in (LINEAR_ATTENTION, FULL_ATTENTION):
                raise InfoError(
                    f"unsupported layer type {item!r}; expected {LINEAR_ATTENTION} "
                    f"or {FULL_ATTENTION}"
                )
        return types
    interval = data.get("full_attention_interval")
    if interval is None:
        if str(data.get("model_type") or "").lower() in QWEN4_MODEL_TYPES:
            interval = 4
        else:
            return ()
    interval = _positive_int(interval, "full_attention_interval")
    return tuple(
        FULL_ATTENTION if index % interval == interval - 1 else LINEAR_ATTENTION
        for index in range(n_layers)
    )


def _linear_attention_section(data: dict[str, Any]) -> dict[str, Any] | None:
    num_key_heads = data.get("linear_num_key_heads")
    num_value_heads = data.get("linear_num_value_heads")
    key_head_dim = data.get("linear_key_head_dim")
    value_head_dim = data.get("linear_value_head_dim")
    conv_kernel = data.get("linear_conv_kernel_dim")
    if None in (num_key_heads, num_value_heads, key_head_dim, value_head_dim, conv_kernel):
        return None
    return {
        "num_key_heads": _positive_int(num_key_heads, "linear_num_key_heads"),
        "num_value_heads": _positive_int(num_value_heads, "linear_num_value_heads"),
        "key_head_dim": _positive_int(key_head_dim, "linear_key_head_dim"),
        "value_head_dim": _positive_int(value_head_dim, "linear_value_head_dim"),
        "conv_kernel_dim": _positive_int(conv_kernel, "linear_conv_kernel_dim"),
    }


def _mrope_section(data: dict[str, Any], rope_parameters: dict[str, Any]) -> tuple[int, ...]:
    raw = data.get("mrope_section", rope_parameters.get("mrope_section"))
    if not isinstance(raw, (list, tuple)) or not raw:
        return ()
    return tuple(_positive_int(item, "mrope_section") for item in raw)


def _optional_sequence(value: Any, name: str) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise InfoError(f"{name} must be an array, got {value!r}")
    result: list[int] = []
    for item in value:
        result.append(_optional_nonnegative_int(item, name))
    return result


def _ple_table_section(
    *,
    rows: int = QWEN4_PLE_TABLE_ROWS,
    head_dim: int = QWEN4_PLE_TABLE_HEAD_DIM,
    tensor_pattern: str = QWEN4_PLE_TENSOR_PATTERN,
    shard_count: int = QWEN4_PLE_TABLE_SHARDS,
    present: bool | None = None,
    included: bool = False,
) -> dict[str, Any]:
    row_bytes = int(head_dim) * 2
    return {
        "tensor_pattern": str(tensor_pattern),
        "gguf_tensor": QWEN4_PLE_GGUF_TENSOR,
        "shard_count": int(shard_count),
        "rows": int(rows),
        "head_dim": int(head_dim),
        "row_bytes": row_bytes,
        "dtype": QWEN4_PLE_TABLE_DTYPE,
        "bytes": int(rows) * row_bytes,
        "present": present,
        "included": bool(included),
    }


def _qwen4_sections_from_hf(
    data: dict[str, Any],
    *,
    hidden: int,
    mtp_layers: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    hc_count = _optional_nonnegative_int(data.get("hc_count"), "hc_count") or 4
    hc_lowrank = _optional_nonnegative_int(data.get("hc_lowrank"), "hc_lowrank") or 256
    hyper_connection = {
        "count": hc_count,
        "low_rank": hc_lowrank,
        "dim": int(hidden) * hc_count,
        "mixer": "grouped_rms_lowrank_sigmoid",
    }

    hf_layer_ids = _optional_sequence(data.get("ple_layer_ids"), "ple_layer_ids") or [2]
    trunk_index = max(0, int(hf_layer_ids[0]) - 1)
    ngram_size = _optional_nonnegative_int(data.get("ngram_size"), "ngram_size") or 3
    heads_per_ngram = (
        _optional_nonnegative_int(data.get("heads_per_ngram"), "heads_per_ngram") or 8
    )
    num_heads = _optional_nonnegative_int(data.get("ple_num_heads"), "ple_num_heads")
    if num_heads <= 0:
        num_heads = 2 * heads_per_ngram
    ple_embed_dim = (
        _optional_nonnegative_int(data.get("ple_embed_dim"), "ple_embed_dim") or 128
    )
    conv_kernel = (
        _optional_nonnegative_int(data.get("ple_conv_kernel_size"), "ple_conv_kernel_size")
        or 4
    )
    head_offsets = _optional_sequence(
        data.get("ngram_heads_offsets", data.get("ple_head_offsets")), "ngram_heads_offsets"
    )
    head_vocab_sizes = _optional_sequence(
        data.get("ngram_heads_vocab_sizes", data.get("ple_head_vocab_sizes")),
        "ngram_heads_vocab_sizes",
    )
    layer_multipliers = _optional_sequence(
        data.get("ngram_layer_multipliers", data.get("layer_multipliers")),
        "ngram_layer_multipliers",
    )
    if len(head_offsets) < num_heads:
        head_offsets = head_offsets + [0] * (num_heads - len(head_offsets))
    if len(head_vocab_sizes) < num_heads:
        head_vocab_sizes = head_vocab_sizes + [0] * (num_heads - len(head_vocab_sizes))
    if len(layer_multipliers) < ngram_size:
        layer_multipliers = layer_multipliers + [0] * (ngram_size - len(layer_multipliers))
    table = _ple_table_section(present=data.get("ple_table_present"))
    ple = {
        "hf_layer_ids": list(hf_layer_ids),
        "trunk_index": trunk_index,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "num_heads": num_heads,
        "head_dim": ple_embed_dim,
        "conv_kernel": conv_kernel,
        "eos_token_id": _optional_nonnegative_int(
            data.get("ple_eos_token_id", data.get("eos_token_id")), "eos_token_id"
        )
        or 248044,
        "head_offsets": head_offsets,
        "head_vocab_sizes": head_vocab_sizes,
        "layer_multipliers": layer_multipliers,
        "runtime_gather_required": True,
        "table": table,
    }
    qsa = {
        "mode": "dense_fallback",
        "exact": False,
        "budget": _optional_nonnegative_int(data.get("indexer_budget"), "indexer_budget")
        or 2048,
        "compress_ratio": _optional_nonnegative_int(
            data.get("indexer_compress_ratio"), "indexer_compress_ratio"
        )
        or 4,
        "query_heads": _optional_nonnegative_int(
            data.get("indexer_n_heads"), "indexer_n_heads"
        )
        or 4,
        "kv_heads": _optional_nonnegative_int(data.get("indexer_kv_heads"), "indexer_kv_heads")
        or 1,
        "head_dim": _optional_nonnegative_int(
            data.get("indexer_head_dim"), "indexer_head_dim"
        )
        or 128,
        "indexer_weights_included": False,
        "reason": (
            "no existing top op for per-query block-sparse gather attention; "
            "dense attention is exact only up to the 2048-token QSA budget"
        ),
    }
    del mtp_layers
    return hyper_connection, ple, qsa


def _qwen4_sections_from_gguf(
    metadata: dict[str, Any],
    *,
    prefix: str,
    hidden: int,
    mtp_layers: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], tuple[int, ...]]:
    def _get(key: str) -> Any:
        return metadata.get(prefix + key)

    hc_count = _optional_nonnegative_int(
        _get("hyper_connection.count"), "hyper_connection.count"
    ) or 4
    hc_lowrank = _optional_nonnegative_int(
        _get("hyper_connection.low_rank"), "hyper_connection.low_rank"
    ) or 256
    hyper_connection = {
        "count": hc_count,
        "low_rank": hc_lowrank,
        "dim": int(hidden) * hc_count,
        "mixer": "grouped_rms_lowrank_sigmoid",
    }

    hf_layer_ids = _optional_sequence(_get("ple.layer_ids"), "ple.layer_ids") or [2]
    trunk_index = max(0, int(hf_layer_ids[0]) - 1)
    ngram_size = _optional_nonnegative_int(_get("ple.ngram_size"), "ple.ngram_size") or 3
    heads_per_ngram = (
        _optional_nonnegative_int(_get("ple.heads_per_ngram"), "ple.heads_per_ngram") or 8
    )
    num_heads = _optional_nonnegative_int(_get("ple.num_heads"), "ple.num_heads")
    if num_heads <= 0:
        num_heads = 2 * heads_per_ngram
    head_dim = _optional_nonnegative_int(_get("ple.head_dim"), "ple.head_dim") or 128
    conv_kernel = _optional_nonnegative_int(_get("ple.conv_kernel"), "ple.conv_kernel") or 4
    head_offsets = _optional_sequence(_get("ple.head_offsets"), "ple.head_offsets")
    head_vocab_sizes = _optional_sequence(_get("ple.head_vocab_sizes"), "ple.head_vocab_sizes")
    layer_multipliers = _optional_sequence(
        _get("ple.layer_multipliers"), "ple.layer_multipliers"
    )
    if len(head_offsets) < num_heads:
        head_offsets = head_offsets + [0] * (num_heads - len(head_offsets))
    if len(head_vocab_sizes) < num_heads:
        head_vocab_sizes = head_vocab_sizes + [0] * (num_heads - len(head_vocab_sizes))
    if len(layer_multipliers) < ngram_size:
        layer_multipliers = layer_multipliers + [0] * (ngram_size - len(layer_multipliers))
    table_rows = _optional_nonnegative_int(_get("ple.table_rows"), "ple.table_rows")
    table_dim = _optional_nonnegative_int(_get("ple.table_head_dim"), "ple.table_head_dim")
    table = _ple_table_section(
        rows=table_rows or QWEN4_PLE_TABLE_ROWS,
        head_dim=table_dim or head_dim,
        tensor_pattern=str(_get("ple.tensor_pattern") or QWEN4_PLE_TENSOR_PATTERN),
        shard_count=_optional_nonnegative_int(
            _get("ple.shard_count"), "ple.shard_count"
        )
        or QWEN4_PLE_TABLE_SHARDS,
        present=bool(_get("ple.table_present")) if _get("ple.table_present") is not None else None,
    )
    ple = {
        "hf_layer_ids": [int(value) for value in hf_layer_ids],
        "trunk_index": trunk_index,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "conv_kernel": conv_kernel,
        "eos_token_id": _optional_nonnegative_int(
            _get("ple.eos_token_id"), "ple.eos_token_id"
        )
        or 248044,
        "head_offsets": head_offsets,
        "head_vocab_sizes": head_vocab_sizes,
        "layer_multipliers": layer_multipliers,
        "runtime_gather_required": True,
        "table": table,
    }
    indexer = {
        "budget": _optional_nonnegative_int(
            _get("attention.indexer.budget"), "attention.indexer.budget"
        )
        or 2048,
        "compress_ratio": _optional_nonnegative_int(
            _get("attention.indexer.compress_ratio"), "attention.indexer.compress_ratio"
        )
        or 4,
        "query_heads": _optional_nonnegative_int(
            _get("attention.indexer.head_count"), "attention.indexer.head_count"
        )
        or 4,
        "kv_heads": _optional_nonnegative_int(
            _get("attention.indexer.head_count_kv"), "attention.indexer.head_count_kv"
        )
        or 1,
        "head_dim": _optional_nonnegative_int(
            _get("attention.indexer.key_length"), "attention.indexer.key_length"
        )
        or 128,
    }
    qsa = {
        "mode": "dense_fallback",
        "exact": False,
        **indexer,
        "indexer_weights_included": False,
        "reason": (
            "no existing top op for per-query block-sparse gather attention; "
            "dense attention is exact only up to the 2048-token QSA budget"
        ),
    }
    rope_dimensions = _optional_sequence(
        _get("rope.dimension_sections"), "rope.dimension_sections"
    )
    while rope_dimensions and rope_dimensions[-1] == 0:
        rope_dimensions.pop()
    del mtp_layers
    return hyper_connection, ple, qsa, tuple(rope_dimensions)


def _model_info_from_mapping(
    raw: dict[str, Any],
    *,
    name: str | None = None,
    source_format: str = "hf",
) -> ModelInfo:
    data = _normalized_config_mapping(raw)

    n_layers = _positive_from(
        data, ("num_hidden_layers", "n_layer", "num_layers"), "num_hidden_layers"
    )
    hidden = _positive_from(data, ("hidden_size", "n_embd", "d_model"), "hidden_size")
    n_heads = _positive_from(data, ("num_attention_heads", "n_head"), "num_attention_heads")
    n_kv_heads = _positive_int(
        data.get("num_key_value_heads", data.get("n_head_kv", n_heads)),
        "num_key_value_heads",
    )
    head_dim = _positive_int(
        data.get("head_dim", hidden // n_heads),
        "head_dim",
    )
    shared_expert = _optional_nonnegative_int(
        data.get("shared_expert_intermediate_size"), "shared_expert_intermediate_size"
    )
    if any(
        key in data and data[key] is not None
        for key in ("intermediate_size", "n_inner", "ffn_hidden_size")
    ):
        intermediate = _positive_from(
            data,
            ("intermediate_size", "n_inner", "ffn_hidden_size"),
            "intermediate_size",
        )
    elif shared_expert > 0:
        # Upstream ``LlmConverter.init_config`` falls back to the shared-expert
        # width when a hybrid MoE config omits the dense FFN size.
        intermediate = shared_expert
    else:
        raise InfoError("missing required model dimension: intermediate_size")
    vocab = _positive_from(data, ("vocab_size",), "vocab_size")
    max_position = _positive_from(
        data,
        ("max_position_embeddings", "n_positions", "max_seq_len"),
        "max_position_embeddings",
    )

    architectures = data.get("architectures")
    if isinstance(architectures, list) and architectures:
        architecture = str(architectures[0])
    elif isinstance(architectures, str) and architectures:
        architecture = architectures
    else:
        architecture = str(data.get("model_type") or "unknown")
    model_type = str(data.get("model_type") or architecture)

    rope_parameters = data.get("rope_parameters")
    if not isinstance(rope_parameters, dict):
        rope_parameters = {}
    rope_theta = data.get("rope_theta", rope_parameters.get("rope_theta", 10000.0))
    try:
        rope_theta_value = float(rope_theta)
    except (TypeError, ValueError) as exc:
        raise InfoError(f"rope_theta must be numeric, got {rope_theta!r}") from exc

    rope_scaling = data.get("rope_scaling")
    if rope_scaling is None:
        rope_scaling = rope_parameters.get("rope_scaling")
    if rope_scaling is not None and not isinstance(rope_scaling, dict):
        raise InfoError("rope_scaling must be an object when present")

    partial_rotary = data.get(
        "partial_rotary_factor", rope_parameters.get("partial_rotary_factor", 1.0)
    )
    try:
        partial_rotary_value = float(partial_rotary)
    except (TypeError, ValueError) as exc:
        raise InfoError(
            f"partial_rotary_factor must be numeric, got {partial_rotary!r}"
        ) from exc

    layer_types = _derived_layer_types(data, n_layers)
    mtp_declared = data.get("mtp")
    mtp_layers = _optional_nonnegative_int(
        data.get("mtp_num_hidden_layers", data.get("nextn_predict_layers")),
        "mtp_num_hidden_layers",
    )
    if not mtp_layers and isinstance(mtp_declared, (bool, int)):
        mtp_layers = 1 if bool(mtp_declared) else 0
    is_qwen4 = str(model_type).lower() in QWEN4_MODEL_TYPES or str(architecture).lower().startswith(
        "qwen4"
    )
    hyper_connection = ple = qsa = None
    if is_qwen4:
        hyper_connection, ple, qsa = _qwen4_sections_from_hf(
            data, hidden=hidden, mtp_layers=mtp_layers
        )
    resolved_name = name or data.get("_name_or_path") or None
    return ModelInfo(
        architecture=architecture,
        model_type=model_type,
        n_layers=n_layers,
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate,
        vocab_size=vocab,
        max_position_embeddings=max_position,
        rope_theta=rope_theta_value,
        tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
        rope_scaling=dict(rope_scaling) if rope_scaling is not None else None,
        name=str(resolved_name) if resolved_name else None,
        source_format=source_format,
        rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
        num_experts=_optional_nonnegative_int(data.get("num_experts"), "num_experts") or 1,
        num_experts_per_tok=(
            _optional_nonnegative_int(
                data.get("num_experts_per_tok"), "num_experts_per_tok"
            )
            or 1
        ),
        moe_intermediate_size=_optional_nonnegative_int(
            data.get("moe_intermediate_size"), "moe_intermediate_size"
        ),
        shared_expert_intermediate_size=shared_expert,
        layer_types=layer_types,
        linear_attention=_linear_attention_section(data),
        mtp_num_hidden_layers=mtp_layers,
        partial_rotary_factor=partial_rotary_value,
        mrope_section=_mrope_section(data, rope_parameters),
        attention_bias=bool(data.get("attention_bias", False)),
        attn_output_gate=bool(data.get("attn_output_gate", False)),
        hyper_connection=hyper_connection,
        ple=ple,
        qsa=qsa,
        mtp_weights_present=None,
        mtp_deferred=bool(is_qwen4 and mtp_layers),
        mtp_reason=(
            "M3 Qwen4 graph does not implement MTP; upstream v1 also rejects MTP "
            "with history KV"
            if is_qwen4 and mtp_layers
            else None
        ),
    )


def _read_json_config(directory: Path) -> dict[str, Any]:
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise InfoError(f"missing config.json in {directory}")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InfoError(f"cannot parse {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InfoError(f"{config_path} must contain a JSON object")
    return data


def _try_transformers_config(directory: Path) -> dict[str, Any] | None:
    try:
        from transformers import AutoConfig  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        config = AutoConfig.from_pretrained(
            str(directory),
            local_files_only=True,
            trust_remote_code=False,
        )
        candidate = config.to_dict() if hasattr(config, "to_dict") else None
    except Exception:
        # A present but unusable transformers install should still allow the
        # straightforward JSON path for configs we understand.
        return None
    return candidate if isinstance(candidate, dict) else None


def model_info_from_hf_dir(directory: Path, *, name: str | None = None) -> ModelInfo:
    """Parse an HF config directory, using transformers when available.

    The on-disk JSON is validated first so defaults injected by transformers
    cannot mask a missing required dimension.  When transformers succeeds, its
    normalized config is used as a base and the explicit on-disk values win.
    """

    directory = Path(directory)
    raw = _read_json_config(directory)
    baseline = _model_info_from_mapping(raw, name=name, source_format="hf")

    candidate = _try_transformers_config(directory)
    if candidate is None:
        return baseline

    raw_mapping = _normalized_config_mapping(raw)
    merged = dict(candidate)
    merged.update(raw_mapping)
    # transformers may inject large defaults for optional fields.  Keep our
    # deterministic fallbacks when the config did not state them.  In
    # particular, recent transformers versions inject a default `layer_types`
    # (one entry per default layer count) even for a dense Qwen2 config.
    optional_keys = (
        "layer_types",
        "full_attention_interval",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "mtp_num_hidden_layers",
        "mrope_section",
        "partial_rotary_factor",
        "attention_bias",
        "attn_output_gate",
        "hc_count",
        "hc_lowrank",
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_budget",
        "indexer_compress_ratio",
        "ngram_size",
        "ngram_vocab_size_base",
        "heads_per_ngram",
        "ple_layer_ids",
        "ple_conv_kernel_size",
        "ple_embed_dim",
        "mtp",
        "nextn_predict_layers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
        "ngram_layer_multipliers",
    )
    for key in optional_keys:
        if key not in raw_mapping:
            merged.pop(key, None)
    if isinstance(candidate.get("rope_parameters"), dict) and "rope_parameters" not in raw_mapping:
        merged.pop("rope_parameters", None)
    if "num_key_value_heads" not in raw_mapping and "n_head_kv" not in raw_mapping:
        merged["num_key_value_heads"] = baseline.n_heads
    if "head_dim" not in raw_mapping:
        merged["head_dim"] = baseline.head_dim
    return _model_info_from_mapping(merged, name=name, source_format="hf")


def _gguf_int(
    metadata: dict[str, Any], key: str, label: str, *, required: bool = True
) -> int | None:
    if key not in metadata or metadata[key] is None:
        if required:
            raise InfoError(f"missing required GGUF metadata key: {key} ({label})")
        return None
    return _positive_int(metadata[key], key)


def model_info_from_gguf_metadata(
    metadata: dict[str, Any],
    *,
    name: str | None = None,
) -> ModelInfo:
    """Build ModelInfo from GGUF key/value metadata only."""

    architecture = metadata.get("general.architecture")
    if not architecture:
        raise InfoError("missing required GGUF metadata key: general.architecture")
    architecture = str(architecture)
    prefix = architecture + "."

    n_layers = _gguf_int(metadata, prefix + "block_count", "n_layers")
    hidden = _gguf_int(metadata, prefix + "embedding_length", "hidden_size")
    n_heads = _gguf_int(metadata, prefix + "attention.head_count", "n_heads")
    n_kv_heads = _gguf_int(
        metadata,
        prefix + "attention.head_count_kv",
        "n_kv_heads",
        required=False,
    )
    if n_kv_heads is None:
        n_kv_heads = n_heads
    head_dim = _gguf_int(
        metadata,
        prefix + "attention.key_length",
        "head_dim",
        required=False,
    )
    if head_dim is None:
        assert hidden is not None and n_heads is not None
        head_dim = _positive_int(hidden // n_heads, "head_dim")
    intermediate = _gguf_int(metadata, prefix + "feed_forward_length", "intermediate_size")
    max_position = _gguf_int(metadata, prefix + "context_length", "max_position_embeddings")

    tokens = metadata.get("tokenizer.ggml.tokens")
    if isinstance(tokens, (list, tuple)) and tokens:
        vocab = len(tokens)
    else:
        vocab_value = _gguf_int(metadata, prefix + "vocab_size", "vocab_size")
        assert vocab_value is not None
        vocab = vocab_value

    rope_theta = metadata.get(prefix + "rope.freq_base", 10000.0)
    try:
        rope_theta_value = float(rope_theta)
    except (TypeError, ValueError) as exc:
        raise InfoError(f"{prefix}rope.freq_base must be numeric") from exc

    lower_architecture = architecture.lower()
    is_qwen4 = lower_architecture == QWEN4_GGUF_ARCHITECTURE
    hybrid = lower_architecture in ("qwen35", "qwen35moe") or is_qwen4
    model_type = architecture
    if lower_architecture == "qwen35moe":
        model_type = "qwen3_5_moe"
    elif lower_architecture == "qwen35":
        model_type = "qwen3_5"
    elif is_qwen4:
        model_type = "qwen4exp"

    mtp_layers = _gguf_int(
        metadata,
        prefix + "nextn_predict_layers",
        "mtp_num_hidden_layers",
        required=False,
    )
    mtp_layers = int(mtp_layers or 0)
    if mtp_layers and n_layers is not None:
        # GGUF block_count includes the NextN/MTP draft layers.
        n_layers = max(1, n_layers - mtp_layers)

    layer_types: tuple[str, ...] = ()
    if is_qwen4 and n_layers is not None:
        recurrent = metadata.get(prefix + "attention.recurrent_layers")
        if isinstance(recurrent, (list, tuple)) and recurrent:
            if len(recurrent) != n_layers:
                raise InfoError(
                    f"{prefix}attention.recurrent_layers has {len(recurrent)} entries; "
                    f"expected {n_layers}"
                )
            layer_types = tuple(
                LINEAR_ATTENTION if bool(value) else FULL_ATTENTION for value in recurrent
            )
        else:
            raw_types = metadata.get(prefix + "layer_types")
            if isinstance(raw_types, (list, tuple)) and raw_types:
                layer_types = tuple(str(value) for value in raw_types)
            else:
                layer_types = tuple(
                    FULL_ATTENTION if index % 4 == 3 else LINEAR_ATTENTION
                    for index in range(n_layers)
                )
    elif hybrid and n_layers is not None:
        interval = _gguf_int(
            metadata,
            prefix + "full_attention_interval",
            "full_attention_interval",
            required=False,
        )
        interval = int(interval or 4)
        layer_types = tuple(
            FULL_ATTENTION if index % interval == interval - 1 else LINEAR_ATTENTION
            for index in range(n_layers)
        )

    num_experts = _gguf_int(
        metadata, prefix + "expert_count", "num_experts", required=False
    )
    num_experts_per_tok = _gguf_int(
        metadata, prefix + "expert_used_count", "num_experts_per_tok", required=False
    )
    moe_intermediate = _gguf_int(
        metadata, prefix + "expert_feed_forward_length", "moe_intermediate_size", required=False
    )
    shared_expert = _gguf_int(
        metadata,
        prefix + "expert_shared_feed_forward_length",
        "shared_expert_intermediate_size",
        required=False,
    )

    linear_attention: dict[str, Any] | None = None
    if hybrid:
        ssm_conv = _gguf_int(
            metadata, prefix + "ssm.conv_kernel", "linear_conv_kernel_dim", required=False
        )
        ssm_state = _gguf_int(
            metadata, prefix + "ssm.state_size", "linear_key_head_dim", required=False
        )
        ssm_group = _gguf_int(
            metadata, prefix + "ssm.group_count", "linear_num_key_heads", required=False
        )
        ssm_v_heads = _gguf_int(
            metadata, prefix + "ssm.time_step_rank", "linear_num_value_heads", required=False
        )
        if ssm_v_heads is None:
            inner = _gguf_int(
                metadata, prefix + "ssm.inner_size", "ssm.inner_size", required=False
            )
            if inner and ssm_state:
                ssm_v_heads = inner // ssm_state
        if all(value for value in (ssm_conv, ssm_state, ssm_group, ssm_v_heads)):
            linear_attention = {
                "num_key_heads": int(ssm_group or 0),
                "num_value_heads": int(ssm_v_heads or 0),
                "key_head_dim": int(ssm_state or 0),
                "value_head_dim": int(ssm_state or 0),
                "conv_kernel_dim": int(ssm_conv or 0),
            }

    eps = metadata.get(prefix + "attention.layer_norm_epsilon")
    if eps is None:
        eps = metadata.get(prefix + "attention.layer_norm_rms_epsilon", 1e-6)

    assert n_layers is not None
    assert hidden is not None
    assert n_heads is not None
    assert intermediate is not None
    assert max_position is not None

    hyper_connection = ple = qsa = None
    mrope_section: tuple[int, ...] = ()
    partial_rotary = float(metadata.get(prefix + "partial_rotary_factor", 1.0))
    if is_qwen4:
        hyper_connection, ple, qsa, mrope_section = _qwen4_sections_from_gguf(
            metadata, prefix=prefix, hidden=hidden, mtp_layers=mtp_layers
        )
        if not partial_rotary:
            partial_rotary = 0.25

    resolved_name = name or metadata.get("general.name") or None
    return ModelInfo(
        architecture=architecture,
        model_type=model_type,
        n_layers=n_layers,
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate,
        vocab_size=vocab,
        max_position_embeddings=max_position,
        rope_theta=rope_theta_value,
        tie_word_embeddings=bool(
            metadata.get(prefix + "tie_word_embeddings", False)
            or metadata.get("tie_word_embeddings", False)
        ),
        rope_scaling=None,
        name=str(resolved_name) if resolved_name else None,
        source_format="gguf",
        rms_norm_eps=float(eps),
        num_experts=int(num_experts or 1),
        num_experts_per_tok=int(num_experts_per_tok or 1),
        moe_intermediate_size=int(moe_intermediate or 0),
        shared_expert_intermediate_size=int(shared_expert or 0),
        layer_types=layer_types,
        linear_attention=linear_attention,
        mtp_num_hidden_layers=mtp_layers,
        partial_rotary_factor=partial_rotary,
        mrope_section=mrope_section,
        hyper_connection=hyper_connection,
        ple=ple,
        qsa=qsa,
        mtp_weights_present=(bool(mtp_layers) if is_qwen4 and mtp_layers else None),
        mtp_deferred=bool(mtp_layers) if is_qwen4 else False,
        mtp_reason=(
            "M3 Qwen4 graph does not implement MTP; upstream v1 also rejects MTP "
            "with history KV"
            if is_qwen4 and mtp_layers
            else None
        ),
    )


def model_info_from_gguf_file(path: Path, *, name: str | None = None) -> ModelInfo:
    from .gguf_writer import read_gguf

    document = read_gguf(path, read_tensors=False)
    return model_info_from_gguf_metadata(document.metadata, name=name)


def load_model_info(source: Any) -> ModelInfo:
    """Load metadata from a ResolvedSource-like object."""

    gguf_path = getattr(source, "gguf_path", None)
    config_path = getattr(source, "config_path", None)
    if gguf_path is not None:
        return model_info_from_gguf_file(Path(gguf_path))
    if config_path is not None:
        return model_info_from_hf_dir(Path(config_path).parent)
    raise InfoError("resolved source has neither config.json nor a GGUF file")


def _kv_shape(model: ModelInfo, capacity: int) -> tuple[int, int, int, int]:
    return (1, capacity, model.n_kv_heads, model.head_dim)


def _hybrid_net_plan(
    model: ModelInfo,
    *,
    ctx: int,
    chunk: int,
    history_kv: bool,
    include_sample_head: bool,
    mask_size: int,
) -> NetPlan:
    """Compiler-accurate Qwen3.5/3.6 hybrid net set.

    Full-attention layers use MRoPE ``position_ids [3, seq]`` and the upstream
    small static mask weight; linear-attention layers use conv/recurrent state
    and have no ``block_kv`` net.
    """

    hidden = model.hidden_size
    kv_heads = model.n_kv_heads
    head_dim = model.head_dim
    linear = model.linear_attention or {}
    num_value_heads = int(linear.get("num_value_heads", 0))
    key_head_dim = int(linear.get("key_head_dim", 0))
    value_head_dim = int(linear.get("value_head_dim", 0))
    conv_kernel = int(linear.get("conv_kernel_dim", 0))
    num_key_heads = int(linear.get("num_key_heads", 0))
    conv_dim = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
    recurrent_shape = (1, num_value_heads, value_head_dim, value_head_dim)
    conv_shape = (1, conv_dim, conv_kernel)

    nets: list[NetSpec] = []
    nets.append(
        NetSpec(
            name="embedding",
            role="prefill_embedding",
            stage="prefill",
            seq_len=chunk,
            inputs=(TensorSpec("input_ids", (1, chunk), INT32),),
            outputs=(TensorSpec("embedding", (1, chunk, hidden), BF16),),
        )
    )
    nets.append(
        NetSpec(
            name="embedding_cache",
            role="decode_embedding",
            stage="decode",
            seq_len=1,
            inputs=(TensorSpec("input_ids", (1, 1), INT32),),
            outputs=(TensorSpec("embedding_cache", (1, 1, hidden), BF16),),
        )
    )

    history_k_shape = (1, ctx, kv_heads, head_dim)
    new_kv_shape = (1, chunk, kv_heads, head_dim)
    for layer in range(model.n_layers):
        if model.layer_type(layer) == FULL_ATTENTION:
            nets.append(
                NetSpec(
                    name=f"block_{layer}",
                    role="prefill_block",
                    stage="prefill",
                    seq_len=chunk,
                    inputs=(
                        TensorSpec("input_states", (1, chunk, hidden), BF16),
                        TensorSpec("position_ids", (3, chunk), INT32),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, chunk, hidden), BF16),
                        TensorSpec("k_cache", new_kv_shape, BF16),
                        TensorSpec("v_cache", new_kv_shape, BF16),
                    ),
                    weights=("attention_mask.weight",),
                )
            )
            if history_kv:
                nets.append(
                    NetSpec(
                        name=f"block_kv_{layer}",
                        role="prefill_history_block",
                        stage="prefill",
                        seq_len=chunk,
                        inputs=(
                            TensorSpec("input_states", (1, chunk, hidden), BF16),
                            TensorSpec("position_ids", (3, chunk), INT32),
                            TensorSpec("history_k", history_k_shape, BF16),
                            TensorSpec("history_v", history_k_shape, BF16),
                        ),
                        outputs=(
                            TensorSpec("output_states", (1, chunk, hidden), BF16),
                            TensorSpec("k_cache", new_kv_shape, BF16),
                            TensorSpec("v_cache", new_kv_shape, BF16),
                        ),
                        weights=("attention_mask.weight",),
                    )
                )
            nets.append(
                NetSpec(
                    name=f"block_cache_{layer}",
                    role="decode_block",
                    stage="decode",
                    seq_len=1,
                    inputs=(
                        TensorSpec("input_states", (1, 1, hidden), BF16),
                        TensorSpec("position_ids", (3, 1), INT32),
                        TensorSpec("attention_mask", (1, 1, 1, ctx + 1), BF16),
                        TensorSpec("history_k", history_k_shape, BF16),
                        TensorSpec("history_v", history_k_shape, BF16),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, 1, hidden), BF16),
                        TensorSpec("k_cache", (1, 1, kv_heads, head_dim), BF16),
                        TensorSpec("v_cache", (1, 1, kv_heads, head_dim), BF16),
                    ),
                )
            )
            continue

        # Linear attention: conv/recurrent state, no KV cache and no mask.
        prefill_inputs = [
            TensorSpec("input_states", (1, chunk, hidden), BF16),
            TensorSpec("recurrent_states", recurrent_shape, BF16),
        ]
        if history_kv:
            prefill_inputs.append(TensorSpec("conv_states", conv_shape, BF16))
        nets.append(
            NetSpec(
                name=f"block_{layer}",
                role="prefill_block",
                stage="prefill",
                seq_len=chunk,
                inputs=tuple(prefill_inputs),
                outputs=(
                    TensorSpec("output_states", (1, chunk, hidden), BF16),
                    TensorSpec("conv_state", conv_shape, BF16),
                ),
            )
        )
        nets.append(
            NetSpec(
                name=f"block_cache_{layer}",
                role="decode_block",
                stage="decode",
                seq_len=1,
                inputs=(
                    TensorSpec("input_states", (1, 1, hidden), BF16),
                    TensorSpec("conv_state", conv_shape, BF16),
                    TensorSpec("recurrent_state", recurrent_shape, BF16),
                ),
                outputs=(
                    TensorSpec("output_states", (1, 1, hidden), BF16),
                    TensorSpec("conv_state", conv_shape, BF16),
                ),
            )
        )

    nets.append(
        NetSpec(
            name="lm_head",
            role="lm_head",
            stage="output",
            seq_len=1,
            inputs=(TensorSpec("hidden_states", (1, hidden), BF16),),
            outputs=(
                (TensorSpec("token_id", (1, 1), INT32),)
                if not include_sample_head
                else (TensorSpec("logits", (1, model.vocab_size), BF16),)
            ),
        )
    )
    if include_sample_head:
        nets.append(
            NetSpec(
                name="greedy_head",
                role="sample_head",
                stage="output",
                seq_len=1,
                inputs=(TensorSpec("m_logits", (1, model.vocab_size), BF16),),
                outputs=(TensorSpec("token_id", (1, 1), INT32),),
            )
        )
    return NetPlan(tuple(nets), mask_size=mask_size)


def _qwen4_net_plan(
    model: ModelInfo,
    *,
    ctx: int,
    chunk: int,
    history_kv: bool,
    include_sample_head: bool,
    mask_size: int,
) -> NetPlan:
    """Qwen4 95-net plan with the 4-stream ``[1,T,8192]`` residual contract."""

    hc = model.hyper_connection or QWEN4_HYPER_CONNECTION_DEFAULTS
    hc_dim = int(hc.get("dim") or model.hidden_size * int(hc.get("count") or 4))
    kv_heads = int(model.n_kv_heads)
    head_dim = int(model.head_dim)
    linear = model.linear_attention or {}
    num_value_heads = int(linear.get("num_value_heads", 0))
    key_head_dim = int(linear.get("key_head_dim", 0))
    value_head_dim = int(linear.get("value_head_dim", 0))
    conv_kernel = int(linear.get("conv_kernel_dim", 0))
    num_key_heads = int(linear.get("num_key_heads", 0))
    conv_dim = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
    recurrent_shape = (1, num_value_heads, value_head_dim, value_head_dim)
    conv_shape = (1, conv_dim, conv_kernel)
    ple = model.ple or {}
    ple_trunk = int(ple.get("trunk_index", 1))
    ple_heads = int(ple.get("num_heads", 16))
    ple_head_dim = int(ple.get("head_dim", 128))
    ple_emb_dim = ple_heads * ple_head_dim
    ple_history_shape = (1, 9, hc_dim)

    nets: list[NetSpec] = []
    nets.append(
        NetSpec(
            name="embedding",
            role="prefill_embedding",
            stage="prefill",
            seq_len=chunk,
            inputs=(TensorSpec("input_ids", (1, chunk), INT32),),
            outputs=(TensorSpec("embedding", (1, chunk, hc_dim), BF16),),
        )
    )
    nets.append(
        NetSpec(
            name="embedding_cache",
            role="decode_embedding",
            stage="decode",
            seq_len=1,
            inputs=(TensorSpec("input_ids", (1, 1), INT32),),
            outputs=(TensorSpec("embedding_cache", (1, 1, hc_dim), BF16),),
        )
    )

    history_k_shape = (1, ctx, kv_heads, head_dim)
    new_kv_shape = (1, chunk, kv_heads, head_dim)
    for layer in range(model.n_layers):
        if layer == ple_trunk:
            nets.append(
                NetSpec(
                    name=f"ple_{layer}",
                    role="prefill_ple",
                    stage="prefill",
                    seq_len=chunk,
                    inputs=(
                        TensorSpec("input_states", (1, chunk, hc_dim), BF16),
                        TensorSpec("ple_emb", (1, chunk, ple_emb_dim), BF16),
                        TensorSpec("ple_history", ple_history_shape, BF16),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, chunk, hc_dim), BF16),
                        TensorSpec("ple_history", ple_history_shape, BF16),
                    ),
                )
            )
            nets.append(
                NetSpec(
                    name=f"ple_cache_{layer}",
                    role="decode_ple",
                    stage="decode",
                    seq_len=1,
                    inputs=(
                        TensorSpec("input_states", (1, 1, hc_dim), BF16),
                        TensorSpec("ple_emb", (1, 1, ple_emb_dim), BF16),
                        TensorSpec("ple_history", ple_history_shape, BF16),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, 1, hc_dim), BF16),
                        TensorSpec("ple_history", ple_history_shape, BF16),
                    ),
                )
            )

        if model.layer_type(layer) == FULL_ATTENTION:
            nets.append(
                NetSpec(
                    name=f"block_{layer}",
                    role="prefill_block",
                    stage="prefill",
                    seq_len=chunk,
                    inputs=(
                        TensorSpec("input_states", (1, chunk, hc_dim), BF16),
                        TensorSpec("position_ids", (4, chunk), INT32),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, chunk, hc_dim), BF16),
                        TensorSpec("k_cache", new_kv_shape, BF16),
                        TensorSpec("v_cache", new_kv_shape, BF16),
                    ),
                    weights=("attention_mask.weight",),
                )
            )
            if history_kv:
                nets.append(
                    NetSpec(
                        name=f"block_kv_{layer}",
                        role="prefill_history_block",
                        stage="prefill",
                        seq_len=chunk,
                        inputs=(
                            TensorSpec("input_states", (1, chunk, hc_dim), BF16),
                            TensorSpec("position_ids", (4, chunk), INT32),
                            TensorSpec("history_k", history_k_shape, BF16),
                            TensorSpec("history_v", history_k_shape, BF16),
                        ),
                        outputs=(
                            TensorSpec("output_states", (1, chunk, hc_dim), BF16),
                            TensorSpec("k_cache", new_kv_shape, BF16),
                            TensorSpec("v_cache", new_kv_shape, BF16),
                        ),
                        weights=("attention_mask.weight",),
                    )
                )
            nets.append(
                NetSpec(
                    name=f"block_cache_{layer}",
                    role="decode_block",
                    stage="decode",
                    seq_len=1,
                    inputs=(
                        TensorSpec("input_states", (1, 1, hc_dim), BF16),
                        TensorSpec("position_ids", (4, 1), INT32),
                        TensorSpec("attention_mask", (1, 1, 1, ctx + 1), BF16),
                        TensorSpec("history_k", history_k_shape, BF16),
                        TensorSpec("history_v", history_k_shape, BF16),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, 1, hc_dim), BF16),
                        TensorSpec("k_cache", (1, 1, kv_heads, head_dim), BF16),
                        TensorSpec("v_cache", (1, 1, kv_heads, head_dim), BF16),
                    ),
                )
            )
            continue

        prefill_inputs = [
            TensorSpec("input_states", (1, chunk, hc_dim), BF16),
            TensorSpec("recurrent_states", recurrent_shape, BF16),
        ]
        if history_kv:
            prefill_inputs.append(TensorSpec("conv_states", conv_shape, BF16))
        nets.append(
            NetSpec(
                name=f"block_{layer}",
                role="prefill_block",
                stage="prefill",
                seq_len=chunk,
                inputs=tuple(prefill_inputs),
                outputs=(
                    TensorSpec("output_states", (1, chunk, hc_dim), BF16),
                    TensorSpec("conv_state", conv_shape, BF16),
                ),
            )
        )
        nets.append(
            NetSpec(
                name=f"block_cache_{layer}",
                role="decode_block",
                stage="decode",
                seq_len=1,
                inputs=(
                    TensorSpec("input_states", (1, 1, hc_dim), BF16),
                    TensorSpec("conv_state", conv_shape, BF16),
                    TensorSpec("recurrent_state", recurrent_shape, BF16),
                ),
                outputs=(
                    TensorSpec("output_states", (1, 1, hc_dim), BF16),
                    TensorSpec("conv_state", conv_shape, BF16),
                ),
            )
        )

    nets.append(
        NetSpec(
            name="lm_head",
            role="lm_head",
            stage="output",
            seq_len=1,
            inputs=(TensorSpec("input_states", (1, 1, hc_dim), BF16),),
            outputs=(
                (TensorSpec("token_id", (1, 1), INT32),)
                if not include_sample_head
                else (TensorSpec("logits", (1, model.vocab_size), BF16),)
            ),
        )
    )
    if include_sample_head:
        nets.append(
            NetSpec(
                name="greedy_head",
                role="sample_head",
                stage="output",
                seq_len=1,
                inputs=(TensorSpec("m_logits", (1, model.vocab_size), BF16),),
                outputs=(TensorSpec("token_id", (1, 1), INT32),),
            )
        )
    return NetPlan(tuple(nets), mask_size=mask_size)


def build_net_plan(
    model: ModelInfo,
    *,
    ctx: int,
    chunk: int,
    history_kv: bool,
    include_sample_head: bool = False,
    chip: str | None = None,
) -> NetPlan:
    """Build the compiler-accurate net set for the resolved model family.

    Dense Qwen2 uses the M1 signatures.  Qwen3.5/3.6 uses the upstream hybrid
    signatures: MRoPE ``position_ids [3, seq]``, the small static prefill mask,
    history KV only on full-attention layers, and conv/recurrent state for
    linear-attention layers.
    """

    if model.is_qwen4 and model.layer_types:
        resolved_chip = chip or "cv84x6"
        return _qwen4_net_plan(
            model,
            ctx=ctx,
            chunk=chunk,
            history_kv=history_kv,
            include_sample_head=include_sample_head,
            mask_size=mask_size_for_chip(resolved_chip),
        )
    if model.is_hybrid and model.layer_types:
        resolved_chip = chip or "cv84x6"
        return _hybrid_net_plan(
            model,
            ctx=ctx,
            chunk=chunk,
            history_kv=history_kv,
            include_sample_head=include_sample_head,
            mask_size=mask_size_for_chip(resolved_chip),
        )

    hidden = model.hidden_size
    kv_heads = model.n_kv_heads
    head_dim = model.head_dim
    nets: list[NetSpec] = []

    nets.append(
        NetSpec(
            name="embedding",
            role="prefill_embedding",
            stage="prefill",
            seq_len=chunk,
            inputs=(TensorSpec("input_ids", (1, chunk), INT32),),
            outputs=(TensorSpec("embedding", (1, chunk, hidden), BF16),),
        )
    )
    nets.append(
        NetSpec(
            name="embedding_cache",
            role="decode_embedding",
            stage="decode",
            seq_len=1,
            inputs=(TensorSpec("input_ids", (1, 1), INT32),),
            outputs=(TensorSpec("embedding_cache", (1, 1, hidden), BF16),),
        )
    )

    history = TensorSpec("history_k", _kv_shape(model, ctx), BF16)
    history_v = TensorSpec("history_v", _kv_shape(model, ctx), BF16)
    for layer in range(model.n_layers):
        nets.append(
            NetSpec(
                name=f"block_{layer}",
                role="prefill_block",
                stage="prefill",
                seq_len=chunk,
                inputs=(
                    TensorSpec("input_states", (1, chunk, hidden), BF16),
                    TensorSpec("position_ids", (1, chunk), INT32),
                    TensorSpec("attention_mask", (1, 1, chunk, chunk), BF16),
                ),
                outputs=(
                    TensorSpec("output_states", (1, chunk, hidden), BF16),
                    TensorSpec("k_cache", (1, chunk, kv_heads, head_dim), BF16),
                    TensorSpec("v_cache", (1, chunk, kv_heads, head_dim), BF16),
                ),
            )
        )
        if history_kv:
            history_capacity = ctx + chunk
            nets.append(
                NetSpec(
                    name=f"block_kv_{layer}",
                    role="prefill_history_block",
                    stage="prefill",
                    seq_len=chunk,
                    inputs=(
                        TensorSpec("input_states", (1, chunk, hidden), BF16),
                        TensorSpec("position_ids", (1, chunk), INT32),
                        TensorSpec("attention_mask", (1, 1, chunk, history_capacity), BF16),
                        TensorSpec("history_k", history.shape, history.dtype),
                        TensorSpec("history_v", history_v.shape, history_v.dtype),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, chunk, hidden), BF16),
                        TensorSpec(
                            "k_cache",
                            (1, history_capacity, kv_heads, head_dim),
                            BF16,
                        ),
                        TensorSpec(
                            "v_cache",
                            (1, history_capacity, kv_heads, head_dim),
                            BF16,
                        ),
                    ),
                )
            )
        nets.append(
            NetSpec(
                name=f"block_cache_{layer}",
                role="decode_block",
                stage="decode",
                seq_len=1,
                inputs=(
                    TensorSpec("input_states", (1, 1, hidden), BF16),
                    TensorSpec("position_ids", (1, 1), INT32),
                    TensorSpec("attention_mask", (1, 1, 1, ctx + 1), BF16),
                    TensorSpec("history_k", history.shape, history.dtype),
                    TensorSpec("history_v", history_v.shape, history_v.dtype),
                ),
                outputs=(
                    TensorSpec("output_states", (1, 1, hidden), BF16),
                    TensorSpec("k_cache", (1, 1, kv_heads, head_dim), BF16),
                    TensorSpec("v_cache", (1, 1, kv_heads, head_dim), BF16),
                ),
            )
        )

    nets.append(
        NetSpec(
            name="lm_head",
            role="lm_head",
            stage="output",
            seq_len=1,
            inputs=(TensorSpec("hidden_states", (1, hidden), BF16),),
            outputs=(
                (TensorSpec("token_id", (1, 1), INT32),)
                if not include_sample_head
                else (TensorSpec("logits", (1, model.vocab_size), BF16),)
            ),
        )
    )
    if include_sample_head:
        nets.append(
            NetSpec(
                name="greedy_head",
                role="sample_head",
                stage="output",
                seq_len=1,
                inputs=(TensorSpec("m_logits", (1, model.vocab_size), BF16),),
                outputs=(TensorSpec("token_id", (1, 1), INT32),),
            )
        )

    return NetPlan(tuple(nets))


def format_model_summary(
    model: ModelInfo,
    policy: Any,
    plan: NetPlan,
    estimate: Any,
) -> str:
    from .memory import format_bytes

    lines: list[str] = []
    display_name = model.name or model.architecture
    lines.append(f"Model: {display_name}")
    lines.append(f"  source_format: {model.source_format}")
    lines.append("")
    lines.append("Dimensions:")
    lines.append(f"  architecture: {model.architecture}")
    lines.append(f"  model_type: {model.model_type}")
    lines.append(f"  n_layers: {model.n_layers}")
    lines.append(f"  hidden_size: {model.hidden_size}")
    lines.append(f"  n_heads: {model.n_heads}")
    lines.append(f"  n_kv_heads: {model.n_kv_heads}")
    lines.append(f"  head_dim: {model.head_dim}")
    lines.append(f"  intermediate_size: {model.intermediate_size}")
    lines.append(f"  vocab_size: {model.vocab_size}")
    lines.append(f"  max_position_embeddings: {model.max_position_embeddings}")
    lines.append(f"  rope_theta: {model.rope_theta}")
    lines.append(f"  rope_scaling: {model.rope_scaling}")
    lines.append(f"  tie_word_embeddings: {model.tie_word_embeddings}")
    if model.is_moe:
        lines.append(
            f"  moe: experts={model.num_experts} top_k={model.num_experts_per_tok} "
            f"moe_intermediate={model.moe_intermediate_size} "
            f"shared_expert_intermediate={model.shared_expert_intermediate_size}"
        )
    if model.layer_types:
        lines.append(
            f"  layer_types: {len(model.full_attention_layers())} full_attention, "
            f"{len(model.linear_attention_layers())} linear_attention "
            f"(full={list(model.full_attention_layers())})"
        )
    if model.linear_attention:
        linear = model.linear_attention
        lines.append(
            "  linear_attention: "
            f"key_heads={linear.get('num_key_heads')} "
            f"value_heads={linear.get('num_value_heads')} "
            f"key_head_dim={linear.get('key_head_dim')} "
            f"value_head_dim={linear.get('value_head_dim')} "
            f"conv_kernel={linear.get('conv_kernel_dim')}"
        )
    if model.is_hybrid:
        lines.append(
            f"  mtp: declared={model.mtp_num_hidden_layers >= 1} "
            f"num_hidden_layers={model.mtp_num_hidden_layers} "
            f"deferred={policy.history_kv}"
            + (
                " (upstream v1 rejects --mtp together with --use_history_kv)"
                if policy.history_kv
                else ""
            )
        )
        lines.append(
            f"  partial_rotary_factor: {model.partial_rotary_factor} "
            f"mrope_section: {list(model.mrope_section)}"
        )
    if model.is_qwen4:
        hc = model.hyper_connection or QWEN4_HYPER_CONNECTION_DEFAULTS
        lines.append(
            f"  hyper_connection: streams={hc.get('count')} low_rank={hc.get('low_rank')} "
            f"dim={hc.get('dim')} mixer={hc.get('mixer')}"
        )
        ple = model.ple or {}
        table = ple.get("table") or {}
        lines.append(
            f"  ple: hf_layer_ids={list(ple.get('hf_layer_ids') or [])} "
            f"trunk_index={ple.get('trunk_index')} ngram_size={ple.get('ngram_size')} "
            f"heads={ple.get('num_heads')}x{ple.get('head_dim')} "
            f"conv_kernel={ple.get('conv_kernel')} eos={ple.get('eos_token_id')}"
        )
        lines.append(
            f"  ple table: rows={table.get('rows')} head_dim={table.get('head_dim')} "
            f"bytes={format_bytes(int(table.get('bytes') or 0))} "
            f"included={table.get('included')} "
            "(external host/SSD table; never part of the bmodel)"
        )
        qsa = model.qsa or {}
        lines.append(
            f"  qsa: mode={qsa.get('mode')} exact={qsa.get('exact')} "
            f"budget={qsa.get('budget')} compress_ratio={qsa.get('compress_ratio')} "
            f"heads={qsa.get('query_heads')}/{qsa.get('kv_heads')}x{qsa.get('head_dim')} "
            f"indexer_weights_included={qsa.get('indexer_weights_included')}"
        )
        lines.append(
            "  qsa limitation: dense fallback is exact only up to the 2048-token "
            "QSA budget; no exact-QSA or Qwen4 parity claim is made"
        )
        lines.append(
            f"  qwen4 nets: {len(plan.nets)} total; "
            f"{len(plan.by_role('prefill_ple'))} prefill_ple, "
            f"{len(plan.by_role('prefill_block'))} block, "
            f"{len(plan.by_role('prefill_history_block'))} block_kv, "
            f"{len(plan.by_role('decode_block'))} block_cache, "
            f"{len(plan.by_role('lm_head'))} lm_head"
        )
        lines.append(
            f"  qwen4 layer split: "
            f"{len(model.full_attention_layers())} full_attention, "
            f"{len(model.linear_attention_layers())} linear_attention"
        )
        lines.append(
            f"  qwen4 mtp: declared={model.mtp_num_hidden_layers >= 1} "
            f"weights_present={model.mtp_weights_present} "
            f"deferred={model.mtp_deferred} reason={model.mtp_reason}"
        )
    lines.append("")
    lines.append("Resolved policy:")
    lines.append(f"  chip: {policy.chip}")
    lines.append(f"  quant: {policy.quant}")
    lines.append(f"  ctx: {policy.ctx}")
    lines.append(f"  prefill_chunk: {policy.prefill_chunk}")
    lines.append(f"  history_kv: {policy.history_kv}")
    lines.append(f"  workers: {policy.workers}")
    lines.append(f"  validation: {policy.validation}")
    lines.append(f"  resume: {policy.resume}")
    lines.append(f"  output_dir: {policy.output_dir}")
    lines.append("")
    lines.append(f"Planned nets ({len(plan.nets)}):")
    for net in plan.nets:
        lines.append(f"  {net.name}: role={net.role} stage={net.stage} seq_len={net.seq_len}")
    if plan.mask_size is not None:
        lines.append("")
        lines.append(
            f"Small prefill mask: attention_mask.weight "
            f"{plan.mask_size}x{plan.mask_size} (MASK_SIZE = npu_num * 8)"
        )
    lines.append("")
    lm_heads = plan.by_role("lm_head")
    if lm_heads:
        output = lm_heads[0].outputs[0] if lm_heads[0].outputs else None
        if output is not None and output.dtype == INT32:
            lines.append(
                "lm_head output mode: modern top-k token id "
                f"({output.name} {list(output.shape)} {output.dtype})"
            )
        elif output is not None:
            lines.append(
                "lm_head output mode: full logits plus greedy/sample head "
                f"({output.name} {list(output.shape)} {output.dtype})"
            )
        else:
            lines.append("lm_head output mode: unknown (no output declared)")
        lines.append("")
    lines.append("Net signatures (compiler-accurate):")
    for net in plan.nets:
        lines.append(f"  {net.name} ({net.role}, {net.stage}, seq_len={net.seq_len}):")
        for tensor in net.inputs:
            lines.append(
                f"    input  {tensor.name}: shape={list(tensor.shape)} dtype={tensor.dtype}"
            )
        for tensor in net.outputs:
            lines.append(
                f"    output {tensor.name}: shape={list(tensor.shape)} dtype={tensor.dtype}"
            )
    lines.append("")
    lines.append("Memory estimate (planning guidance):")
    lines.append(f"  weights: {format_bytes(estimate.weights_bytes)}")
    if estimate.full_attention_layers:
        lines.append(
            f"  routed experts (int4): {format_bytes(estimate.routed_expert_bytes)}; "
            f"non-expert weights: {format_bytes(estimate.non_expert_bytes)}"
        )
        lines.append(
            f"  full-attention KV at ctx={policy.ctx}: "
            f"{format_bytes(estimate.full_attention_kv_bytes)} "
            f"({estimate.full_attention_layers} layers)"
        )
        lines.append(
            f"  linear-attention state: {format_bytes(estimate.linear_state_bytes)} "
            f"({estimate.linear_attention_layers} layers)"
        )
    lines.append(f"  KV cache at ctx={policy.ctx}: {format_bytes(estimate.kv_cache_bytes)}")
    lines.append(
        f"  prefill activation at chunk={policy.prefill_chunk}: "
        f"{format_bytes(estimate.prefill_activation_bytes)}"
    )
    lines.append(f"  decode workspace: {format_bytes(estimate.decode_workspace_bytes)}")
    lines.append(f"  total: {format_bytes(estimate.total_bytes)}")
    if getattr(estimate, "external_ple_table_bytes", 0):
        lines.append(
            f"  external PLE table (host/SSD, excluded): "
            f"{format_bytes(estimate.external_ple_table_bytes)}"
        )
        lines.append(
            f"  PLE history state: {format_bytes(estimate.ple_state_bytes)} "
            f"shape={list(estimate.ple_history_shape or [])}"
        )
    lines.append(
        f"  headroom note: add about {format_bytes(estimate.headroom_bytes)} "
        "(25%) for allocator and runtime overhead"
    )
    lines.append(
        "  uncertainty: the attention score matrix is tiled by the compiler and is "
        "not modeled as resident memory; treat this as guidance, not a guarantee."
    )
    return "\n".join(lines)
