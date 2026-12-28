from __future__ import annotations

import pytest
from qwen4_fixture import QWEN4_FULL_LAYERS, write_qwen4_config

from bmodel_tools import info


@pytest.fixture(scope="module")
def qwen4_model(tmp_path_factory: pytest.TempPathFactory) -> info.ModelInfo:
    return info.model_info_from_hf_dir(write_qwen4_config(tmp_path_factory.mktemp("qwen4-plan")))


def _plan(model: info.ModelInfo, *, ctx: int = 8192) -> info.NetPlan:
    return info.build_net_plan(model, ctx=ctx, chunk=2048, history_kv=True, chip="cv84x6")


def test_exactly_95_nets_with_the_qwen4_roles(qwen4_model: info.ModelInfo) -> None:
    plan = _plan(qwen4_model)
    assert len(plan.nets) == 95
    assert len(plan.by_role("prefill_embedding")) == 1
    assert len(plan.by_role("decode_embedding")) == 1
    assert len(plan.by_role("prefill_ple")) == 1
    assert len(plan.by_role("decode_ple")) == 1
    assert len(plan.by_role("prefill_block")) == 40
    assert len(plan.by_role("decode_block")) == 40
    assert len(plan.by_role("prefill_history_block")) == 10
    assert len(plan.by_role("lm_head")) == 1
    assert plan.by_role("sample_head") == ()
    names = [net.name for net in plan.nets]
    assert not any("mtp" in name or "verify" in name for name in names)


def test_block_kv_is_only_on_the_10_full_attention_layers(
    qwen4_model: info.ModelInfo,
) -> None:
    plan = _plan(qwen4_model)
    kv_layers = {int(net.name.rsplit("_", 1)[-1]) for net in plan.by_role("prefill_history_block")}
    assert kv_layers == set(QWEN4_FULL_LAYERS)
    for layer in range(40):
        if layer not in QWEN4_FULL_LAYERS:
            assert f"block_kv_{layer}" not in {net.name for net in plan.nets}


def test_ple_nets_exist_only_at_trunk_layer_one(qwen4_model: info.ModelInfo) -> None:
    plan = _plan(qwen4_model)
    names = {net.name for net in plan.nets}
    assert "ple_1" in names
    assert "ple_cache_1" in names
    assert not any(
        name.startswith("ple_") and not name.startswith("ple_cache_") and name != "ple_1"
        for name in names
    )
    assert not any(name.startswith("ple_cache_") and name != "ple_cache_1" for name in names)


def test_full_attention_block_signatures(qwen4_model: info.ModelInfo) -> None:
    by_name = {net.name: net for net in _plan(qwen4_model).nets}
    block = by_name["block_3"]
    assert [tensor.name for tensor in block.inputs] == ["input_states", "position_ids"]
    assert block.inputs[0].shape == (1, 2048, 8192)
    assert block.inputs[1].shape == (4, 2048)
    assert block.weights == ("attention_mask.weight",)
    outputs = {tensor.name: tensor for tensor in block.outputs}
    assert outputs["k_cache"].shape == (1, 2048, 2, 256)
    assert outputs["v_cache"].shape == (1, 2048, 2, 256)

    history = by_name["block_kv_3"]
    inputs = {tensor.name: tensor for tensor in history.inputs}
    assert set(inputs) == {"input_states", "position_ids", "history_k", "history_v"}
    assert inputs["history_k"].shape == (1, 8192, 2, 256)
    assert inputs["position_ids"].shape == (4, 2048)

    decode = by_name["block_cache_3"]
    decode_inputs = {tensor.name: tensor for tensor in decode.inputs}
    assert decode_inputs["input_states"].shape == (1, 1, 8192)
    assert decode_inputs["position_ids"].shape == (4, 1)
    assert decode_inputs["attention_mask"].shape == (1, 1, 1, 8193)
    assert decode_inputs["history_k"].shape == (1, 8192, 2, 256)


def test_linear_attention_signatures_keep_the_wide_state(
    qwen4_model: info.ModelInfo,
) -> None:
    by_name = {net.name: net for net in _plan(qwen4_model).nets}
    block = by_name["block_0"]
    inputs = {tensor.name: tensor for tensor in block.inputs}
    assert set(inputs) == {"input_states", "recurrent_states", "conv_states"}
    assert inputs["input_states"].shape == (1, 2048, 8192)
    assert inputs["recurrent_states"].shape == (1, 32, 128, 128)
    assert inputs["conv_states"].shape == (1, 8192, 4)
    assert {tensor.name for tensor in block.outputs} == {"output_states", "conv_state"}
    decode = by_name["block_cache_0"]
    decode_inputs = {tensor.name: tensor for tensor in decode.inputs}
    assert set(decode_inputs) == {"input_states", "conv_state", "recurrent_state"}
    assert decode_inputs["input_states"].shape == (1, 1, 8192)


def test_ple_signatures_and_lm_head_output_mixer(qwen4_model: info.ModelInfo) -> None:
    by_name = {net.name: net for net in _plan(qwen4_model).nets}
    ple = by_name["ple_1"]
    inputs = {tensor.name: tensor for tensor in ple.inputs}
    assert inputs["input_states"].shape == (1, 2048, 8192)
    assert inputs["ple_emb"].shape == (1, 2048, 2048)
    assert inputs["ple_history"].shape == (1, 9, 8192)
    outputs = {tensor.name: tensor for tensor in ple.outputs}
    assert outputs["output_states"].shape == (1, 2048, 8192)
    assert outputs["ple_history"].shape == (1, 9, 8192)
    cache = by_name["ple_cache_1"]
    cache_inputs = {tensor.name: tensor for tensor in cache.inputs}
    assert cache_inputs["input_states"].shape == (1, 1, 8192)
    assert cache_inputs["ple_emb"].shape == (1, 1, 2048)

    lm_head = by_name["lm_head"]
    assert lm_head.inputs[0].name == "input_states"
    assert lm_head.inputs[0].shape == (1, 1, 8192)
    assert lm_head.outputs[0].name == "token_id"


def test_only_capacity_dimensions_change_with_ctx(qwen4_model: info.ModelInfo) -> None:
    for ctx in (8192, 32768):
        plan = _plan(qwen4_model, ctx=ctx)
        by_name = {net.name: net for net in plan.nets}
        assert by_name["block_kv_3"].inputs[2].shape == (1, ctx, 2, 256)
        assert by_name["block_cache_3"].inputs[2].shape == (1, 1, 1, ctx + 1)
        assert by_name["block_3"].inputs[0].shape == (1, 2048, 8192)
        assert by_name["ple_1"].inputs[2].shape == (1, 9, 8192)
