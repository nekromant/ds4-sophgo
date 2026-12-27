from __future__ import annotations

from dataclasses import replace

import pytest

from bmodel_tools import defaults
from bmodel_tools.errors import PolicyError


def _policy(model, **kwargs):
    kwargs.setdefault("apply_memory_reduction", False)
    return defaults.resolve_policy(model, **kwargs)


def test_context_32k_defaults(tiny_model) -> None:
    policy = _policy(tiny_model)
    assert policy.ctx == 8192
    assert policy.prefill_chunk == 2048
    assert policy.history_kv is True
    assert policy.chip == "bm1684x"
    assert policy.quant == "w4bf16"


def test_context_2k_is_not_upscaled(tiny_model) -> None:
    model = replace(tiny_model, max_position_embeddings=2048)
    policy = _policy(model)
    assert policy.ctx == 2048
    assert policy.prefill_chunk == 2048
    assert policy.history_kv is False


def test_context_1k_clamps_chunk(tiny_model) -> None:
    model = replace(tiny_model, max_position_embeddings=1024)
    policy = _policy(model)
    assert policy.ctx == 1024
    assert policy.prefill_chunk == 1024


def test_history_kv_threshold(tiny_model) -> None:
    at_threshold = _policy(replace(tiny_model, max_position_embeddings=4096))
    above_threshold = _policy(replace(tiny_model, max_position_embeddings=4097))
    assert at_threshold.history_kv is False
    assert above_threshold.history_kv is True


def test_worker_cap(tiny_model) -> None:
    assert _policy(tiny_model, cpu_count=16).workers == 2
    assert _policy(tiny_model, cpu_count=1).workers == 1
    assert _policy(tiny_model, cpu_count=0).workers == 1


def test_default_workers_are_memory_reduced(tiny_model) -> None:
    policy = defaults.resolve_policy(
        tiny_model,
        cpu_count=8,
        per_worker_bytes=900,
        available_memory_bytes=1000,
        apply_memory_reduction=True,
    )
    assert policy.workers == 1


def test_explicit_worker_override_skips_memory_reduction(tiny_model) -> None:
    policy = defaults.resolve_policy(
        tiny_model,
        workers=2,
        cpu_count=64,
        per_worker_bytes=10**12,
        available_memory_bytes=1,
        apply_memory_reduction=True,
    )
    assert policy.workers == 2


def test_reduce_workers_for_memory() -> None:
    assert defaults.reduce_workers_for_memory(4, 100, 1000, reserve_fraction=0.0) == 4
    assert defaults.reduce_workers_for_memory(4, 250, 1000, reserve_fraction=0.0) == 4
    assert defaults.reduce_workers_for_memory(4, 300, 1000, reserve_fraction=0.0) == 3
    assert defaults.reduce_workers_for_memory(4, 10, None) == 4
    assert defaults.reduce_workers_for_memory(4, 0, 1000) == 4
    with pytest.raises(PolicyError):
        defaults.reduce_workers_for_memory(4, 100, 1000, reserve_fraction=1.5)


def test_explicit_overrides_win(tiny_model) -> None:
    policy = _policy(
        tiny_model,
        chip="bm1684x",
        quant="w4bf16",
        ctx=4096,
        chunk=1024,
        workers=1,
        output_dir="./custom-out",
        validation=True,
        resume=False,
    )
    assert policy.ctx == 4096
    assert policy.prefill_chunk == 1024
    assert policy.history_kv is False
    assert policy.workers == 1
    assert policy.output_dir == "./custom-out"
    assert policy.validation is True
    assert policy.resume is False


def test_validation_and_resume_defaults(tiny_model) -> None:
    policy = _policy(tiny_model)
    assert policy.validation is False
    assert policy.resume is True


def test_explicit_history_kv_override(tiny_model) -> None:
    policy = _policy(tiny_model, ctx=2048, history_kv=True)
    assert policy.history_kv is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ctx": 0},
        {"ctx": -1},
        {"chunk": 0},
        {"chunk": 4096, "ctx": 2048},
        {"ctx": 40000},
        {"workers": 0},
        {"chip": "bm9999"},
        {"quant": "int2"},
    ],
)
def test_invalid_combinations_fail(tiny_model, kwargs) -> None:
    with pytest.raises(PolicyError):
        _policy(tiny_model, **kwargs)


def test_default_output_path(tiny_model) -> None:
    policy = _policy(tiny_model, source_slug="qwen2.5-1.5b-instruct")
    assert policy.output_dir == "./out/qwen2.5-1.5b-instruct_w4bf16_bm1684x"


def test_slug_derivation(tiny_model) -> None:
    assert defaults.slug_from_source("Qwen/Qwen2.5-1.5B-Instruct") == "qwen2.5-1.5b-instruct"
    assert defaults.slug_from_source("/models/Qwen2.5-1.5B-Instruct/") == "qwen2.5-1.5b-instruct"
    assert defaults.slugify("  A//B  ") == "a-b"
    assert defaults.slugify("...") == "model"


def test_policy_to_dict(tiny_model) -> None:
    policy = _policy(tiny_model)
    mapping = policy.to_dict()
    assert mapping["chip"] == "bm1684x"
    assert mapping["ctx"] == 8192
    assert mapping["history_kv"] is True
    assert mapping["output_dir"].startswith("./out/")
