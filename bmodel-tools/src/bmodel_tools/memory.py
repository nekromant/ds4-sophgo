"""Planning-time memory estimates for weights, KV cache, and activations.

These numbers are deliberately conservative guidance, not compiler guarantees.
The dominant uncertainty is the attention score matrix, which the compiler is
expected to tile rather than keep resident; it is therefore not included as a
``chunk²`` term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

DEFAULT_GROUP_SIZE = 64
BYTES_PER_BF16 = 2
LOGITS_BYTES_PER_ELEMENT = 4
DECODE_WORKSPACE_PER_LAYER = 64 * 1024
PREFILL_CONSERVATIVE_MULTIPLIER = 2
HEADROOM_FRACTION = 0.25


@dataclass(frozen=True)
class MemoryEstimate:
    weights_bytes: int
    kv_cache_bytes: int
    prefill_activation_bytes: int
    decode_workspace_bytes: int
    total_bytes: int
    headroom_bytes: int
    bytes_per_token_per_layer: int

    def as_dict(self) -> dict[str, int]:
        return {
            "weights_bytes": self.weights_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "prefill_activation_bytes": self.prefill_activation_bytes,
            "decode_workspace_bytes": self.decode_workspace_bytes,
            "total_bytes": self.total_bytes,
            "headroom_bytes": self.headroom_bytes,
            "bytes_per_token_per_layer": self.bytes_per_token_per_layer,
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


def _matrix_parameters(model_info: Any) -> tuple[int, int]:
    """Return (quantized matrix params, bf16 embedding/head/norm params)."""

    hidden = int(model_info.hidden_size)
    layers = int(model_info.n_layers)
    heads = int(model_info.n_heads)
    kv_heads = int(getattr(model_info, "n_kv_heads", None) or heads)
    head_dim = int(getattr(model_info, "head_dim", None) or hidden // heads)
    intermediate = int(model_info.intermediate_size)
    vocab = int(model_info.vocab_size)

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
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
    return quantized, bf16


def weights_bytes(
    model_info: Any, *, quant: str = "w4bf16", group_size: int = DEFAULT_GROUP_SIZE
) -> int:
    del quant  # M0 only supports the w4bf16 recipe; keep the parameter for M1.
    quantized_params, bf16_params = _matrix_parameters(model_info)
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


def kv_cache_bytes(model_info: Any, *, ctx: int) -> int:
    return int(model_info.n_layers) * int(ctx) * kv_bytes_per_token_per_layer(model_info)


def prefill_activation_bytes(model_info: Any, *, chunk: int) -> int:
    hidden = int(model_info.hidden_size)
    heads = int(model_info.n_heads)
    kv_heads = int(getattr(model_info, "n_kv_heads", None) or heads)
    head_dim = int(getattr(model_info, "head_dim", None) or hidden // heads)
    intermediate = int(model_info.intermediate_size)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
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
) -> MemoryEstimate:
    weights = weights_bytes(model_info, quant=quant)
    kv = kv_cache_bytes(model_info, ctx=ctx)
    prefill = prefill_activation_bytes(model_info, chunk=chunk)
    decode = decode_workspace_bytes(model_info)
    total = weights + kv + prefill + decode
    return MemoryEstimate(
        weights_bytes=weights,
        kv_cache_bytes=kv,
        prefill_activation_bytes=prefill,
        decode_workspace_bytes=decode,
        total_bytes=total,
        headroom_bytes=int(total * HEADROOM_FRACTION),
        bytes_per_token_per_layer=kv_bytes_per_token_per_layer(model_info),
    )


def per_worker_peak_bytes(estimate: MemoryEstimate, model_info: Any) -> int:
    """Conservative per-worker footprint used by the bounded scheduler."""

    layers = max(1, int(model_info.n_layers))
    per_layer_weights = estimate.weights_bytes // layers
    return (
        max(estimate.prefill_activation_bytes, estimate.decode_workspace_bytes) + per_layer_weights
    )
