from __future__ import annotations

import json
from pathlib import Path

import pytest
from qwen36_fixture import LAYER_TYPES, PINNED_TEXT_CONFIG, write_qwen36_config

from bmodel_tools import defaults, info, memory
from bmodel_tools.errors import PolicyError

FULL_LAYERS = tuple(index for index, value in enumerate(LAYER_TYPES) if value == "full_attention")


@pytest.fixture(scope="module")
def qwen36_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_qwen36_config(tmp_path_factory.mktemp("qwen36"))


@pytest.fixture(scope="module")
def qwen36_model(qwen36_dir: Path) -> info.ModelInfo:
    return info.model_info_from_hf_dir(qwen36_dir)


def test_config_parses_nested_text_config_and_top_level_type(qwen36_dir: Path) -> None:
    model = info.model_info_from_hf_dir(qwen36_dir)
    assert model.model_type == "qwen3_5_moe"
    assert model.architecture == "Qwen3_5MoeForConditionalGeneration"
    assert model.n_layers == 40
    assert model.hidden_size == 2048
    assert model.n_heads == 16
    assert model.n_kv_heads == 2
    assert model.head_dim == 256
    assert model.vocab_size == 248320
    assert model.max_position_embeddings == 262144
    assert model.rope_theta == 10_000_000.0
    assert model.tie_word_embeddings is False


def test_dense_intermediate_size_falls_back_to_shared_expert(qwen36_dir: Path) -> None:
    raw = json.loads((qwen36_dir / "config.json").read_text(encoding="utf-8"))
    assert "intermediate_size" not in raw["text_config"]
    model = info.model_info_from_hf_dir(qwen36_dir)
    assert model.intermediate_size == 512
    assert model.shared_expert_intermediate_size == 512


def test_moe_linear_mrope_and_mtp_fields(qwen36_model: info.ModelInfo) -> None:
    assert qwen36_model.num_experts == 256
    assert qwen36_model.num_experts_per_tok == 8
    assert qwen36_model.moe_intermediate_size == 512
    assert qwen36_model.layer_types == tuple(LAYER_TYPES)
    assert qwen36_model.full_attention_layers() == FULL_LAYERS
    assert len(qwen36_model.linear_attention_layers()) == 30
    assert qwen36_model.linear_attention == {
        "num_key_heads": 16,
        "num_value_heads": 32,
        "key_head_dim": 128,
        "value_head_dim": 128,
        "conv_kernel_dim": 4,
    }
    assert qwen36_model.mtp_num_hidden_layers == 1
    assert qwen36_model.partial_rotary_factor == 0.25
    assert qwen36_model.mrope_section == (11, 11, 10)
    assert qwen36_model.rms_norm_eps == 1e-6


def test_layer_types_are_derived_from_full_attention_interval(tmp_path: Path) -> None:
    config = json.loads(json.dumps(PINNED_TEXT_CONFIG))
    config.pop("layer_types")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": config,
            }
        ),
        encoding="utf-8",
    )
    model = info.model_info_from_hf_dir(tmp_path)
    assert model.layer_types == tuple(LAYER_TYPES)


def test_policy_resolves_cv84x6_four_core_and_source_quant(qwen36_model: info.ModelInfo) -> None:
    policy = defaults.resolve_policy(
        qwen36_model,
        source_quant={"method": "gptq", "group_size": 128, "symmetric": True},
    )
    assert policy.chip == "cv84x6"
    assert policy.num_core == 4
    assert policy.workers == 1
    assert policy.ctx == 8192
    assert policy.prefill_chunk == 2048
    assert policy.history_kv is True
    assert policy.quant_group_size == 128
    assert policy.quant_symmetric is True


def test_bm1684x_35b_request_is_rejected_before_compile(qwen36_model: info.ModelInfo) -> None:
    with pytest.raises(PolicyError) as exc:
        defaults.resolve_policy(qwen36_model, chip="bm1684x", ctx=8192)
    message = str(exc.value)
    assert "cv84x6" in message
    assert "device budget" in message


def test_bm1684x_kv_preflight_names_the_context_option(qwen36_model: info.ModelInfo) -> None:
    estimate = memory.estimate_memory(qwen36_model, ctx=32768, chunk=2048, group_size=128)
    result = memory.preflight_device_budget(
        qwen36_model, estimate, chip="bm1684x", ctx=32768
    )
    assert result["ok"] is False
    assert "lower the context" in str(result["reason"])


def test_hybrid_net_plan_has_93_nets_and_10_block_kv(qwen36_model: info.ModelInfo) -> None:
    plan = info.build_net_plan(
        qwen36_model, ctx=8192, chunk=2048, history_kv=True, chip="cv84x6"
    )
    names = [net.name for net in plan.nets]
    assert len(names) == 93
    assert len(plan.by_role("prefill_block")) == 40
    assert len(plan.by_role("decode_block")) == 40
    assert len(plan.by_role("prefill_history_block")) == 10
    assert plan.mask_size == 128
    kv_layers = {
        int(net.name.rsplit("_", 1)[-1]) for net in plan.by_role("prefill_history_block")
    }
    assert kv_layers == set(FULL_LAYERS)
    for layer in range(40):
        if layer not in FULL_LAYERS:
            assert f"block_kv_{layer}" not in names


def test_full_attention_prefill_and_history_signatures(qwen36_model: info.ModelInfo) -> None:
    plan = info.build_net_plan(
        qwen36_model, ctx=8192, chunk=2048, history_kv=True, chip="cv84x6"
    )
    by_name = {net.name: net for net in plan.nets}
    block = by_name["block_3"]
    assert [tensor.name for tensor in block.inputs] == ["input_states", "position_ids"]
    assert block.inputs[0].shape == (1, 2048, 2048)
    assert block.inputs[1].shape == (3, 2048)
    assert block.weights == ("attention_mask.weight",)
    assert {tensor.name for tensor in block.outputs} == {
        "output_states",
        "k_cache",
        "v_cache",
    }
    outputs = {tensor.name: tensor for tensor in block.outputs}
    assert outputs["k_cache"].shape == (1, 2048, 2, 256)

    history = by_name["block_kv_3"]
    inputs = {tensor.name: tensor for tensor in history.inputs}
    assert set(inputs) == {"input_states", "position_ids", "history_k", "history_v"}
    assert inputs["history_k"].shape == (1, 8192, 2, 256)
    assert inputs["history_v"].shape == (1, 8192, 2, 256)
    assert {tensor.name: tensor for tensor in history.outputs}["k_cache"].shape == (
        1,
        2048,
        2,
        256,
    )
    assert "attention_mask" not in inputs


def test_full_attention_decode_uses_ctx_plus_one_mask(qwen36_model: info.ModelInfo) -> None:
    plan = info.build_net_plan(
        qwen36_model, ctx=8192, chunk=2048, history_kv=True, chip="cv84x6"
    )
    decode = {net.name: net for net in plan.nets}["block_cache_3"]
    inputs = {tensor.name: tensor for tensor in decode.inputs}
    assert inputs["position_ids"].shape == (3, 1)
    assert inputs["attention_mask"].shape == (1, 1, 1, 8193)
    assert inputs["history_k"].shape == (1, 8192, 2, 256)
    outputs = {tensor.name: tensor for tensor in decode.outputs}
    assert outputs["k_cache"].shape == (1, 1, 2, 256)


def test_linear_attention_signatures_have_no_kv_or_positions(qwen36_model: info.ModelInfo) -> None:
    plan = info.build_net_plan(
        qwen36_model, ctx=8192, chunk=2048, history_kv=True, chip="cv84x6"
    )
    by_name = {net.name: net for net in plan.nets}
    block = by_name["block_0"]
    inputs = {tensor.name: tensor for tensor in block.inputs}
    assert set(inputs) == {"input_states", "recurrent_states", "conv_states"}
    assert inputs["input_states"].shape == (1, 2048, 2048)
    assert inputs["recurrent_states"].shape == (1, 32, 128, 128)
    assert inputs["conv_states"].shape == (1, 8192, 4)
    assert {tensor.name for tensor in block.outputs} == {"output_states", "conv_state"}

    decode = by_name["block_cache_0"]
    decode_inputs = {tensor.name: tensor for tensor in decode.inputs}
    assert set(decode_inputs) == {"input_states", "conv_state", "recurrent_state"}
    assert decode_inputs["input_states"].shape == (1, 1, 2048)
    assert {tensor.name for tensor in decode.outputs} == {"output_states", "conv_state"}
    forbidden = {
        "position_ids",
        "attention_mask",
        "history_k",
        "history_v",
        "k_cache",
        "v_cache",
    }
    assert not forbidden & set(decode_inputs)
    assert not forbidden & {tensor.name for tensor in decode.outputs}


def test_mask_size_is_per_chip(qwen36_model: info.ModelInfo) -> None:
    cv = info.build_net_plan(qwen36_model, ctx=2048, chunk=2048, history_kv=False, chip="cv84x6")
    bm = info.build_net_plan(qwen36_model, ctx=2048, chunk=2048, history_kv=False, chip="bm1684x")
    assert cv.mask_size == 128
    assert bm.mask_size == 512


def test_memory_table_matches_the_design(qwen36_model: info.ModelInfo) -> None:
    for ctx, kv_mib in ((8192, 160), (32768, 640), (262144, 5120)):
        estimate = memory.estimate_memory(qwen36_model, ctx=ctx, chunk=2048, group_size=128)
        assert estimate.full_attention_kv_bytes == kv_mib * 1024 * 1024
        assert estimate.full_attention_layers == 10
        assert estimate.linear_attention_layers == 30
        assert estimate.linear_state_bytes == 30 * (32 * 128 * 128 + 8192 * 4) * 4
        assert 19_000_000_000 <= estimate.weights_bytes <= 22_500_000_000
        assert estimate.routed_expert_bytes >= 16_000_000_000
    assert (
        memory.kv_cache_bytes(qwen36_model, ctx=8192)
        == 10 * 8192 * memory.kv_bytes_per_token_per_layer(qwen36_model)
    )


def test_hybrid_summary_prints_moe_layers_mtp_and_split(qwen36_model: info.ModelInfo) -> None:
    policy = defaults.resolve_policy(
        qwen36_model,
        source_quant={"group_size": 128, "symmetric": True},
    )
    plan = info.build_net_plan(
        qwen36_model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    estimate = memory.estimate_memory(
        qwen36_model, ctx=policy.ctx, chunk=policy.prefill_chunk, group_size=128
    )
    rendered = info.format_model_summary(qwen36_model, policy, plan, estimate)
    assert "moe: experts=256 top_k=8" in rendered
    assert "10 full_attention" in rendered and "30 linear_attention" in rendered
    assert "linear_attention: key_heads=16 value_heads=32" in rendered
    assert "mtp: declared=True" in rendered
    assert "deferred=True" in rendered
    assert "full-attention KV at ctx=8192" in rendered
    assert "linear-attention state:" in rendered
    assert "Small prefill mask: attention_mask.weight 128x128" in rendered


def test_manifest_model_section_is_additive_and_backward_compatible(
    qwen36_model: info.ModelInfo, tiny_model: info.ModelInfo
) -> None:
    hybrid = qwen36_model.to_manifest_dict()
    assert hybrid["model_type"] == "qwen3_5_moe"
    assert hybrid["moe"]["num_experts"] == 256
    assert len(hybrid["layer_types"]) == 40
    assert hybrid["linear_attention"]["conv_kernel_dim"] == 4
    assert hybrid["mtp"]["declared"] is True

    dense = tiny_model.to_manifest_dict()
    assert "moe" not in dense
    assert "layer_types" not in dense
    assert "linear_attention" not in dense


def test_only_capacity_dimensions_change_with_ctx(qwen36_model: info.ModelInfo) -> None:
    plans = {
        ctx: info.build_net_plan(
            qwen36_model, ctx=ctx, chunk=2048, history_kv=True, chip="cv84x6"
        )
        for ctx in (8192, 32768, 262144)
    }
    for ctx, plan in plans.items():
        by_name = {net.name: net for net in plan.nets}
        history = {
            tensor.name: tensor for tensor in by_name["block_kv_3"].inputs
        }["history_k"]
        assert history.shape == (1, ctx, 2, 256)
        decode_mask = {
            tensor.name: tensor for tensor in by_name["block_cache_3"].inputs
        }["attention_mask"]
        assert decode_mask.shape == (1, 1, 1, ctx + 1)
        linear = {
            tensor.name: tensor for tensor in by_name["block_0"].inputs
        }
        assert linear["recurrent_states"].shape == (1, 32, 128, 128)
        assert linear["conv_states"].shape == (1, 8192, 4)
        assert by_name["block_3"].inputs[0].shape == (1, 2048, 2048)
        assert by_name["block_kv_3"].outputs[1].shape == (1, 2048, 2, 256)
