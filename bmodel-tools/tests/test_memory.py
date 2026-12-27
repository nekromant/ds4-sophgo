from __future__ import annotations

from dataclasses import replace

from bmodel_tools import memory


def test_weight_estimate_arithmetic(tiny_model) -> None:
    # Per layer: q, k, v, o plus gate/up/down, as described in docs/MEMORY.md.
    per_layer = 64 * 64 + 64 * 32 + 64 * 32 + 64 * 64 + 3 * 64 * 128
    quantized = per_layer * 2
    packed = (quantized + 1) // 2
    scales = ((quantized + 63) // 64) * 2
    bf16_elements = 100 * 64 + 100 * 64 + 64 + 2 * 2 * 64
    expected = packed + scales + bf16_elements * 2

    assert memory.weights_bytes(tiny_model) == expected
    assert (
        memory.weights_bytes(replace(tiny_model, tie_word_embeddings=True))
        == expected - 100 * 64 * 2
    )


def test_kv_arithmetic(tiny_model) -> None:
    per_token = memory.kv_bytes_per_token_per_layer(tiny_model)
    assert per_token == 2 * 2 * 16 * 2
    assert memory.kv_cache_bytes(tiny_model, ctx=1024) == 2 * 1024 * per_token
    assert memory.kv_cache_bytes(tiny_model, ctx=8192) == 2 * 8192 * per_token


def test_prefill_scales_with_chunk_not_ctx(tiny_model) -> None:
    one = memory.prefill_activation_bytes(tiny_model, chunk=1024)
    two = memory.prefill_activation_bytes(tiny_model, chunk=2048)
    assert two == one * 2
    assert memory.prefill_activation_bytes(tiny_model, chunk=1024) == one


def test_decode_workspace_arithmetic(tiny_model) -> None:
    expected = 2 * memory.DECODE_WORKSPACE_PER_LAYER + 100 * memory.LOGITS_BYTES_PER_ELEMENT
    assert memory.decode_workspace_bytes(tiny_model) == expected


def test_total_and_headroom(tiny_model) -> None:
    estimate = memory.estimate_memory(tiny_model, ctx=8192, chunk=2048)
    expected_total = (
        estimate.weights_bytes
        + estimate.kv_cache_bytes
        + estimate.prefill_activation_bytes
        + estimate.decode_workspace_bytes
    )
    assert estimate.total_bytes == expected_total
    assert estimate.headroom_bytes == int(expected_total * memory.HEADROOM_FRACTION)
    assert estimate.bytes_per_token_per_layer == memory.kv_bytes_per_token_per_layer(tiny_model)


def test_estimate_dict_and_worker_peak(tiny_model) -> None:
    estimate = memory.estimate_memory(tiny_model, ctx=2048, chunk=1024)
    mapping = estimate.as_dict()
    assert mapping["total_bytes"] == estimate.total_bytes
    assert mapping["kv_cache_bytes"] == estimate.kv_cache_bytes
    assert memory.per_worker_peak_bytes(estimate, tiny_model) > 0


def test_human_readable_bytes() -> None:
    assert memory.format_bytes(0) == "0 B"
    assert memory.format_bytes(1024) == "1.00 KiB"
    assert memory.format_bytes(1024 * 1024) == "1.00 MiB"
