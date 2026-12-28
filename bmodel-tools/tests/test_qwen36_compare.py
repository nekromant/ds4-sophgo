from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from qwen36_fixture import write_qwen36_config

from bmodel_tools import defaults, info
from bmodel_tools.compare.structural import compare_structural
from bmodel_tools.compiler.inspect import NetSignature, TensorSignature
from bmodel_tools.compiler.recipe import Qwen2Profile, build_reference_profile


def _profile(model: info.ModelInfo, *, ctx: int = 8192) -> Qwen2Profile:
    policy = defaults.resolve_policy(
        model,
        ctx=ctx,
        chunk=2048,
        source_quant={"group_size": 128, "symmetric": True},
    )
    return Qwen2Profile.from_model_info(
        model,
        chip=policy.chip,
        quant=policy.quant,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        num_core=policy.num_core,
        quant_group_size=policy.quant_group_size,
        quant_symmetric=policy.quant_symmetric,
    )


def _nets(model: info.ModelInfo, profile: Qwen2Profile, *, legacy: bool = False):
    plan = info.build_net_plan(
        model,
        ctx=profile.ctx,
        chunk=profile.chunk,
        history_kv=profile.history_kv,
        include_sample_head=legacy,
        chip=profile.chip,
    )
    return [
        NetSignature(
            name=spec.name,
            inputs=tuple(
                TensorSignature(t.name, t.shape, t.dtype) for t in spec.inputs
            ),
            outputs=tuple(
                TensorSignature(t.name, t.shape, t.dtype) for t in spec.outputs
            ),
        )
        for spec in plan.nets
    ]


@pytest.fixture(scope="module")
def qwen36_model(tmp_path_factory: pytest.TempPathFactory) -> info.ModelInfo:
    return info.model_info_from_hf_dir(
        write_qwen36_config(tmp_path_factory.mktemp("qwen36-compare"))
    )


def test_same_context_hybrid_inventory_passes_exactly(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    nets = _nets(qwen36_model, profile)
    result = compare_structural(nets, nets, profile, target_ctx=8192, reference_ctx=8192)
    assert result.status == "pass"
    assert result.capacity_checked is True
    assert result.reference_scope == "exact"
    assert result.roles["prefill_history_block"] == 10
    assert len(result.layer_types) == 40
    assert result.layer_types[3] == "full_attention"
    assert result.layer_types[0] == "linear_attention"


def test_cross_context_reference_is_architecture_scoped(qwen36_model) -> None:
    target_profile = _profile(qwen36_model, ctx=8192)
    reference_profile = _profile(qwen36_model, ctx=32768)
    target = _nets(qwen36_model, target_profile)
    reference = _nets(qwen36_model, reference_profile)
    result = compare_structural(
        target,
        reference,
        target_profile,
        target_ctx=8192,
        reference_ctx=32768,
        target_memory_bytes=21_000_000_000,
        reference_memory_bytes=21_500_000_000,
    )
    assert result.status == "pass"
    assert result.capacity_checked is False
    assert result.reference_scope == "architecture"
    assert result.target_ctx == 8192
    assert result.reference_ctx == 32768
    assert any("capacity_checked=false" in warning for warning in result.warnings)
    assert result.memory["capacity_checked"] is False


def test_same_context_wrong_capacity_still_fails(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    reference = _nets(qwen36_model, profile)
    target = []
    for net in reference:
        if net.name == "block_kv_3":
            net = replace(
                net,
                inputs=tuple(
                    replace(tensor, shape=(1, 4096, 2, 256))
                    if tensor.name == "history_k"
                    else tensor
                    for tensor in net.inputs
                ),
            )
        target.append(net)
    result = compare_structural(
        target, reference, profile, target_ctx=8192, reference_ctx=8192
    )
    assert result.status == "fail"
    assert any("history_k" in issue for issue in result.issues)


def test_block_kv_on_a_linear_layer_fails(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    nets = _nets(qwen36_model, profile)
    target = list(nets)
    target.append(
        NetSignature(
            "block_kv_0",
            (TensorSignature("input_states", (1, 2048, 2048), "bfloat16"),),
            (TensorSignature("output_states", (1, 2048, 2048), "bfloat16"),),
        )
    )
    result = compare_structural(target, nets, profile, target_ctx=8192)
    assert result.status == "fail"
    assert any("must not have block_kv_0" in issue for issue in result.issues)


def test_missing_full_layer_block_kv_fails(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    nets = _nets(qwen36_model, profile)
    target = [net for net in nets if net.name != "block_kv_7"]
    result = compare_structural(target, nets, profile, target_ctx=8192)
    assert result.status == "fail"
    assert any("prefill_history_block" in issue for issue in result.issues)


def test_linear_state_shape_mismatch_fails(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    reference = _nets(qwen36_model, profile)
    target = []
    for net in reference:
        if net.name == "block_0":
            net = replace(
                net,
                inputs=tuple(
                    replace(tensor, shape=(1, 16, 128, 128))
                    if tensor.name == "recurrent_states"
                    else tensor
                    for tensor in net.inputs
                ),
            )
        target.append(net)
    result = compare_structural(target, reference, profile, target_ctx=8192)
    assert result.status == "fail"
    assert any("recurrent_states" in issue for issue in result.issues)


def test_reference_only_vit_and_staged_decode_are_recorded(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    target = _nets(qwen36_model, profile)
    reference = list(target)
    reference.append(
        NetSignature(
            "vit",
            (TensorSignature("input", (1, 3, 768, 768), "bfloat16"),),
            (TensorSignature("output", (1, 256, 1024), "bfloat16"),),
        )
    )
    reference.append(
        NetSignature(
            "block_cache_3_1",
            (TensorSignature("input_states", (1, 1, 2048), "bfloat16"),),
            (TensorSignature("output_states", (1, 1, 2048), "bfloat16"),),
        )
    )
    result = compare_structural(target, reference, profile, target_ctx=8192)
    assert result.status == "pass"
    assert "vit" in result.reference_only
    assert "block_cache_3_1" in result.reference_only
    assert any("vision" in warning for warning in result.warnings)


def test_mrope_leading_batch_dimension_is_accepted(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    reference = _nets(qwen36_model, profile)
    target = []
    for net in reference:
        target.append(
            replace(
                net,
                inputs=tuple(
                    replace(tensor, shape=(1, *tensor.shape))
                    if tensor.name == "position_ids"
                    else tensor
                    for tensor in net.inputs
                ),
            )
        )
    result = compare_structural(target, reference, profile, target_ctx=8192)
    assert result.status == "pass"


def test_legacy_reference_head_is_normalized_for_hybrid(qwen36_model) -> None:
    profile = _profile(qwen36_model)
    target = _nets(qwen36_model, profile)
    reference = _nets(qwen36_model, profile, legacy=True)
    result = compare_structural(target, reference, profile, target_ctx=8192)
    assert result.status == "pass"
    assert any("lm_head mode differs" in warning for warning in result.warnings)


def test_reference_profile_records_context_layer_types_and_base_model(
    qwen36_model,
) -> None:
    from bmodel_tools.compiler.inspect import BmodelInspection

    profile = _profile(qwen36_model, ctx=32768)
    inspection = BmodelInspection(
        path=Path("/tmp/reference.bmodel"),
        nets=tuple(_nets(qwen36_model, profile)),
        device_mem_bytes=1,
        format="info",
    )
    reference = build_reference_profile(
        inspection,
        vocab_size=qwen36_model.vocab_size,
        sha256="sha256:" + "a" * 64,
        size=123,
        base_model=True,
    )
    assert reference.context == 32768
    assert len(reference.layer_types) == 40
    assert reference.layer_types[3] == "full_attention"
    assert reference.base_model is True
    assert reference.to_dict()["context"] == 32768
