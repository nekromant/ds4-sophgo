"""Planning-time memory estimates for weights, KV cache, and activations.

These numbers are deliberately conservative guidance, not compiler guarantees.
The dominant uncertainty is the attention score matrix, which the compiler is
expected to tile rather than keep resident; it is therefore not included as a
``chunk²`` term.

Hybrid Qwen3.5/3.6 has two different recurrent-state costs: full-attention
layers keep ``K/V`` history (``2 * kv_heads * head_dim * 2`` bytes per token per
layer) while linear-attention layers keep a fixed conv/recurrent state that does
not grow with ``ctx``.  The estimates separate the two so the staged 8K/32K/256K
matrix can be budget-checked honestly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .info import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    QWEN4_HYPER_CONNECTION_DEFAULTS,
    QWEN4_MODEL_TYPES,
    QWEN4_PLE_TABLE_BYTES,
)

DEFAULT_GROUP_SIZE = 64
QWEN4_PLE_HISTORY_ROWS = 9
SOURCE_GROUP_SIZE = 128
BYTES_PER_BF16 = 2
F32_BYTES = 4
LOGITS_BYTES_PER_ELEMENT = 4
DECODE_WORKSPACE_PER_LAYER = 64 * 1024
PREFILL_CONSERVATIVE_MULTIPLIER = 2
HEADROOM_FRACTION = 0.25

GIB = 1024**3
# Board memory budgets used only to reject an impossible request before compile.
CHIP_DEVICE_MEMORY_BYTES: dict[str, int] = {
    "bm1684x": 16 * GIB,
    "cv84x6": 32 * GIB,
}


@dataclass(frozen=True)
class MemoryEstimate:
    weights_bytes: int
    kv_cache_bytes: int
    prefill_activation_bytes: int
    decode_workspace_bytes: int
    total_bytes: int
    headroom_bytes: int
    bytes_per_token_per_layer: int
    routed_expert_bytes: int = 0
    non_expert_bytes: int = 0
    full_attention_kv_bytes: int = 0
    linear_state_bytes: int = 0
    full_attention_layers: int = 0
    linear_attention_layers: int = 0
    per_worker_peak_bytes: int = 0
    ple_state_bytes: int = 0
    external_ple_table_bytes: int = 0
    ple_history_shape: tuple[int, int, int] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "weights_bytes": self.weights_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "prefill_activation_bytes": self.prefill_activation_bytes,
            "decode_workspace_bytes": self.decode_workspace_bytes,
            "total_bytes": self.total_bytes,
            "headroom_bytes": self.headroom_bytes,
            "bytes_per_token_per_layer": self.bytes_per_token_per_layer,
            "routed_expert_bytes": self.routed_expert_bytes,
            "non_expert_bytes": self.non_expert_bytes,
            "full_attention_kv_bytes": self.full_attention_kv_bytes,
            "linear_state_bytes": self.linear_state_bytes,
            "full_attention_layers": self.full_attention_layers,
            "linear_attention_layers": self.linear_attention_layers,
            "per_worker_peak_bytes": self.per_worker_peak_bytes,
            "ple_state_bytes": self.ple_state_bytes,
            "external_ple_table_bytes": self.external_ple_table_bytes,
            "ple_history_shape": (
                list(self.ple_history_shape) if self.ple_history_shape else None
            ),
        }


def format_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{value} B"


def _is_hybrid(model_info: Any) -> bool:
    return bool(getattr(model_info, "layer_types", ())) or str(
        getattr(model_info, "model_type", "")
    ).lower() in ("qwen3_5", "qwen3_5_moe", "qwen35", "qwen35moe") or _is_qwen4(model_info)


def _is_qwen4(model_info: Any) -> bool:
    return bool(getattr(model_info, "is_qwen4", False)) or str(
        getattr(model_info, "model_type", "")
    ).lower() in QWEN4_MODEL_TYPES


def _qwen4_hc_dim(model_info: Any) -> int:
    hc = getattr(model_info, "hyper_connection", None) or QWEN4_HYPER_CONNECTION_DEFAULTS
    dim = int(hc.get("dim") or 0)
    if dim > 0:
        return dim
    return int(model_info.hidden_size) * int(hc.get("count") or 4)


def _qwen4_hc_parameters(model_info: Any) -> int:
    hc = getattr(model_info, "hyper_connection", None) or QWEN4_HYPER_CONNECTION_DEFAULTS
    hc_dim = _qwen4_hc_dim(model_info)
    rank = int(hc.get("low_rank") or 256)
    streams = int(hc.get("count") or 4)
    per_mixer = hc_dim * rank + rank * hc_dim + hc_dim * streams
    return 2 * int(model_info.n_layers) * per_mixer


def _qwen4_ple_parameters(model_info: Any) -> int:
    ple = getattr(model_info, "ple", None) or {}
    hidden = int(model_info.hidden_size)
    hc_dim = _qwen4_hc_dim(model_info)
    conv_kernel = int(ple.get("conv_kernel") or 4)
    return hidden * hc_dim + hidden * hidden + hc_dim * conv_kernel + 3 * hc_dim


def ple_state_bytes(model_info: Any) -> int:
    if not _is_qwen4(model_info):
        return 0
    return QWEN4_PLE_HISTORY_ROWS * _qwen4_hc_dim(model_info) * F32_BYTES


def _hybrid_layer_indexes(model_info: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    layer_types = tuple(getattr(model_info, "layer_types", ()) or ())
    full = tuple(index for index, value in enumerate(layer_types) if value == FULL_ATTENTION)
    linear = tuple(index for index, value in enumerate(layer_types) if value == LINEAR_ATTENTION)
    return full, linear


def _linear_state_elements(model_info: Any) -> tuple[int, int]:
    """Return (recurrent elements, conv elements) for one linear layer."""

    linear = getattr(model_info, "linear_attention", None) or {}
    num_value_heads = int(linear.get("num_value_heads", 0))
    key_head_dim = int(linear.get("key_head_dim", 0))
    value_head_dim = int(linear.get("value_head_dim", 0))
    num_key_heads = int(linear.get("num_key_heads", 0))
    conv_kernel = int(linear.get("conv_kernel_dim", 0))
    conv_dim = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
    recurrent = num_value_heads * value_head_dim * value_head_dim
    conv = conv_dim * conv_kernel
    return recurrent, conv


def _matrix_parameters(model_info: Any) -> tuple[int, int, int]:
    """Return (quantized params, bf16 params, routed-expert params)."""

    hidden = int(model_info.hidden_size)
    layers = int(model_info.n_layers)
    heads = int(model_info.n_heads)
    kv_heads = int(getattr(model_info, "n_kv_heads", None) or heads)
    head_dim = int(getattr(model_info, "head_dim", None) or hidden // heads)
    intermediate = int(model_info.intermediate_size)
    vocab = int(model_info.vocab_size)

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    routed_expert = 0

    if _is_hybrid(model_info):
        num_experts = max(1, int(getattr(model_info, "num_experts", 1) or 1))
        moe_intermediate = int(getattr(model_info, "moe_intermediate_size", 0) or 0)
        shared = int(getattr(model_info, "shared_expert_intermediate_size", 0) or 0)
        full_layers, linear_layers = _hybrid_layer_indexes(model_info)
        # Gated full attention: q (doubled output), k, v, output projection.
        full_attention = 2 * hidden * q_dim + hidden * kv_dim + hidden * kv_dim + q_dim * hidden
        linear = getattr(model_info, "linear_attention", None) or {}
        num_value_heads = int(linear.get("num_value_heads", 0))
        key_head_dim = int(linear.get("key_head_dim", 0))
        value_head_dim = int(linear.get("value_head_dim", 0))
        num_key_heads = int(linear.get("num_key_heads", 0))
        conv_kernel = int(linear.get("conv_kernel_dim", 0))
        conv_dim = 2 * num_key_heads * key_head_dim + num_value_heads * value_head_dim
        value_dim = num_value_heads * value_head_dim
        linear_params = (
            hidden * conv_dim
            + hidden * value_dim
            + hidden * num_value_heads
            + hidden * num_value_heads
            + value_dim * hidden
            + conv_dim * conv_kernel
        )
        expert_ffn = 3 * hidden * moe_intermediate * num_experts
        shared_ffn = 3 * hidden * shared
        router = hidden * num_experts
        mlp = expert_ffn + shared_ffn + router
        per_layer = sum(
            (full_attention if index in full_layers else linear_params) + mlp
            for index in range(layers)
        )
        quantized = per_layer
        routed_expert = layers * expert_ffn
    else:
        per_layer = (
            hidden * q_dim
            + hidden * kv_dim
            + hidden * kv_dim
            + q_dim * hidden
            + 3 * hidden * intermediate
        )
        quantized = per_layer * layers

    bf16 = vocab * hidden  # token embedding
    if not bool(getattr(model_info, "tie_word_embeddings", False)):
        bf16 += vocab * hidden  # lm_head
    bf16 += hidden  # final norm
    bf16 += 2 * layers * hidden  # two norms per layer
    if _is_qwen4(model_info):
        # HC mixers and the PLE branch stay BF16.  The 40.96 GB table is an
        # external host/SSD artifact and is never part of weights_bytes.
        bf16 += _qwen4_hc_parameters(model_info)
        bf16 += _qwen4_ple_parameters(model_info)
    return quantized, bf16, routed_expert


def weights_bytes(
    model_info: Any, *, quant: str = "w4bf16", group_size: int | None = None
) -> int:
    del quant  # the M2 recipes all compile w4bf16 block linears
    if group_size is None:
        group_size = SOURCE_GROUP_SIZE if _is_hybrid(model_info) else DEFAULT_GROUP_SIZE
    if group_size <= 0:
        group_size = DEFAULT_GROUP_SIZE
    quantized_params, bf16_params, _ = _matrix_parameters(model_info)
    # 4-bit weights: two parameters per byte, plus a bf16 group scale.
    packed = (quantized_params + 1) // 2
    scales = math.ceil(quantized_params / group_size) * BYTES_PER_BF16
    return packed + scales + bf16_params * BYTES_PER_BF16


def kv_bytes_per_token_per_layer(model_info: Any) -> int:
    kv_heads = int(getattr(model_info, "n_kv_heads", None) or model_info.n_heads)
    head_dim = int(
        getattr(model_info, "head_dim", None) or model_info.hidden_size // model_info.n_heads
    )
    return 2 * kv_heads * head_dim * BYTES_PER_BF16


def full_attention_layer_count(model_info: Any) -> int:
    if not _is_hybrid(model_info):
        return int(model_info.n_layers)
    full, _ = _hybrid_layer_indexes(model_info)
    return len(full) or int(model_info.n_layers)


def linear_attention_layer_count(model_info: Any) -> int:
    if not _is_hybrid(model_info):
        return 0
    _, linear = _hybrid_layer_indexes(model_info)
    return len(linear)


def kv_cache_bytes(model_info: Any, *, ctx: int) -> int:
    return (
        full_attention_layer_count(model_info)
        * int(ctx)
        * kv_bytes_per_token_per_layer(model_info)
    )


def linear_state_bytes(model_info: Any) -> int:
    count = linear_attention_layer_count(model_info)
    if count == 0:
        return 0
    recurrent, conv = _linear_state_elements(model_info)
    # The MLIR state tensors are F32 inputs.
    return count * (recurrent + conv) * F32_BYTES


def prefill_activation_bytes(model_info: Any, *, chunk: int) -> int:
    hidden = int(model_info.hidden_size)
    heads = int(model_info.n_heads)
    kv_heads = int(getattr(model_info, "n_kv_heads", None) or heads)
    head_dim = int(getattr(model_info, "head_dim", None) or hidden // heads)
    intermediate = int(model_info.intermediate_size)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    if _is_qwen4(model_info):
        top_k = max(1, int(getattr(model_info, "num_experts_per_tok", 1) or 1))
        moe_intermediate = int(getattr(model_info, "moe_intermediate_size", 0) or 0)
        shared = int(getattr(model_info, "shared_expert_intermediate_size", 0) or 0)
        hc_dim = _qwen4_hc_dim(model_info)
        # 4-stream residual + mixed stream + attention/MoE workspace + the PLE
        # key/value/gated branch.  Guidance only: the compiler tiles the score
        # matrix and may reuse buffers.
        elements_per_token = (
            2 * hc_dim
            + 2 * hidden
            + 2 * q_dim
            + 2 * kv_dim
            + 3 * top_k * moe_intermediate
            + 3 * shared
        )
    elif _is_hybrid(model_info):
        top_k = max(1, int(getattr(model_info, "num_experts_per_tok", 1) or 1))
        moe_intermediate = int(getattr(model_info, "moe_intermediate_size", 0) or 0)
        shared = int(getattr(model_info, "shared_expert_intermediate_size", 0) or 0)
        elements_per_token = (
            2 * hidden
            + 2 * q_dim
            + 2 * kv_dim
            + 3 * top_k * moe_intermediate
            + 3 * shared
        )
    else:
        elements_per_token = 2 * hidden + intermediate + q_dim + 2 * kv_dim
    return int(PREFILL_CONSERVATIVE_MULTIPLIER * chunk * elements_per_token * BYTES_PER_BF16)


def decode_workspace_bytes(model_info: Any) -> int:
    return (
        int(model_info.n_layers) * DECODE_WORKSPACE_PER_LAYER
        + int(model_info.vocab_size) * LOGITS_BYTES_PER_ELEMENT
    )


def estimate_memory(
    model_info: Any,
    *,
    ctx: int,
    chunk: int,
    quant: str = "w4bf16",
    group_size: int | None = None,
) -> MemoryEstimate:
    weights = weights_bytes(model_info, quant=quant, group_size=group_size)
    kv = kv_cache_bytes(model_info, ctx=ctx)
    linear_state = linear_state_bytes(model_info)
    ple_state = ple_state_bytes(model_info)
    prefill = prefill_activation_bytes(model_info, chunk=chunk)
    decode = decode_workspace_bytes(model_info)
    total = weights + kv + linear_state + ple_state + prefill + decode
    _, _, routed = _matrix_parameters(model_info)
    per_layer_weights = weights // max(1, int(model_info.n_layers))
    per_worker = max(prefill, decode) + per_layer_weights
    external_table = QWEN4_PLE_TABLE_BYTES if _is_qwen4(model_info) else 0
    history_shape = (
        (1, QWEN4_PLE_HISTORY_ROWS, _qwen4_hc_dim(model_info))
        if _is_qwen4(model_info)
        else None
    )
    return MemoryEstimate(
        weights_bytes=weights,
        kv_cache_bytes=kv,
        prefill_activation_bytes=prefill,
        decode_workspace_bytes=decode,
        total_bytes=total,
        headroom_bytes=int(total * HEADROOM_FRACTION),
        bytes_per_token_per_layer=kv_bytes_per_token_per_layer(model_info),
        routed_expert_bytes=(routed + 1) // 2,
        non_expert_bytes=max(0, weights - (routed + 1) // 2),
        full_attention_kv_bytes=kv,
        linear_state_bytes=linear_state,
        full_attention_layers=full_attention_layer_count(model_info),
        linear_attention_layers=linear_attention_layer_count(model_info),
        per_worker_peak_bytes=per_worker,
        ple_state_bytes=ple_state,
        external_ple_table_bytes=external_table,
        ple_history_shape=history_shape,
    )


def per_worker_peak_bytes(estimate: MemoryEstimate, model_info: Any) -> int:
    """Conservative per-worker footprint used by the bounded scheduler."""

    layers = max(1, int(model_info.n_layers))
    per_layer_weights = estimate.weights_bytes // layers
    return (
        max(estimate.prefill_activation_bytes, estimate.decode_workspace_bytes) + per_layer_weights
    )


def device_memory_budget(chip: str) -> int | None:
    return CHIP_DEVICE_MEMORY_BYTES.get(str(chip).strip().lower())


def preflight_device_budget(
    model_info: Any,
    estimate: MemoryEstimate,
    *,
    chip: str,
    ctx: int,
) -> dict[str, Any]:
    """Check weights + state against the board budget; actionable when rejected."""

    budget = device_memory_budget(chip)
    required = (
        estimate.weights_bytes
        + estimate.kv_cache_bytes
        + estimate.linear_state_bytes
        + estimate.ple_state_bytes
    )
    result: dict[str, Any] = {
        "chip": chip,
        "ctx": ctx,
        "device_budget_bytes": budget,
        "required_bytes": required,
        "external_ple_table_bytes": estimate.external_ple_table_bytes,
        "table_included_in_required": False,
        "ok": True,
        "reason": None,
    }
    if budget is None:
        return result
    if required > budget:
        result["ok"] = False
        result["reason"] = (
            f"the estimated {format_bytes(required)} of int4 weights plus recurrent state "
            f"at ctx={ctx} exceeds the {format_bytes(budget)} {chip} device budget; "
            "use --chip cv84x6 (4-core) or lower the context"
        )
    return result


__all__ = [
    "CHIP_DEVICE_MEMORY_BYTES",
    "DEFAULT_GROUP_SIZE",
    "MemoryEstimate",
    "SOURCE_GROUP_SIZE",
    "decode_workspace_bytes",
    "device_memory_budget",
    "estimate_memory",
    "format_bytes",
    "full_attention_layer_count",
    "kv_bytes_per_token_per_layer",
    "kv_cache_bytes",
    "linear_attention_layer_count",
    "linear_state_bytes",
    "per_worker_peak_bytes",
    "ple_state_bytes",
    "prefill_activation_bytes",
    "preflight_device_budget",
    "weights_bytes",
]
