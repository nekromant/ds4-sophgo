from __future__ import annotations

from pathlib import Path

import pytest
from qwen4_fixture import (
    PINNED_TEXT_CONFIG,
    QWEN4_FULL_LAYERS,
    build_real_qwen4exp_gguf,
    write_qwen4_config,
)

from bmodel_tools import defaults, info, memory
from bmodel_tools.errors import PolicyError


@pytest.fixture(scope="module")
def qwen4_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_qwen4_config(tmp_path_factory.mktemp("qwen4-info"))


@pytest.fixture(scope="module")
def qwen4_model(qwen4_dir: Path) -> info.ModelInfo:
    return info.model_info_from_hf_dir(qwen4_dir)


def test_nested_hf_config_parses_the_qwen4_target(qwen4_model: info.ModelInfo) -> None:
    assert qwen4_model.model_type == "qwen4_moe"
    assert qwen4_model.architecture == "Qwen4MoeForConditionalGeneration"
    assert qwen4_model.n_layers == 40
    assert qwen4_model.hidden_size == 2048
    assert qwen4_model.n_heads == 16
    assert qwen4_model.n_kv_heads == 2
    assert qwen4_model.head_dim == 256
    assert qwen4_model.vocab_size == 248320
    assert qwen4_model.max_position_embeddings == 1_048_576
    assert qwen4_model.rope_theta == 10_000_000.0
    assert qwen4_model.tie_word_embeddings is False
    assert qwen4_model.partial_rotary_factor == 0.25
    assert qwen4_model.mrope_section == (11, 11, 10)
    assert qwen4_model.mtp_num_hidden_layers == 1
    assert qwen4_model.is_qwen4 is True


def test_layer_split_is_30_linear_and_10_full(qwen4_model: info.ModelInfo) -> None:
    assert len(qwen4_model.layer_types) == 40
    assert qwen4_model.full_attention_layers() == QWEN4_FULL_LAYERS
    assert len(qwen4_model.linear_attention_layers()) == 30


def test_hc_ple_qsa_sections_are_parsed(qwen4_model: info.ModelInfo) -> None:
    assert qwen4_model.hyper_connection == {
        "count": 4,
        "low_rank": 256,
        "dim": 8192,
        "mixer": "grouped_rms_lowrank_sigmoid",
    }
    ple = qwen4_model.ple
    assert ple is not None
    assert ple["hf_layer_ids"] == [2]
    assert ple["trunk_index"] == 1
    assert ple["ngram_size"] == 3
    assert ple["heads_per_ngram"] == 8
    assert ple["num_heads"] == 16
    assert ple["head_dim"] == 128
    assert ple["conv_kernel"] == 4
    assert ple["eos_token_id"] == 248044
    assert len(ple["head_offsets"]) == 16
    assert len(ple["head_vocab_sizes"]) == 16
    assert len(ple["layer_multipliers"]) == 3
    assert ple["runtime_gather_required"] is True
    assert ple["table"]["rows"] == 160_003_584
    assert ple["table"]["head_dim"] == 128
    assert ple["table"]["bytes"] == 40_960_917_504
    assert ple["table"]["shard_count"] == 128
    assert ple["table"]["included"] is False
    qsa = qwen4_model.qsa
    assert qsa is not None
    assert qsa["mode"] == "dense_fallback"
    assert qsa["exact"] is False
    assert qsa["budget"] == 2048
    assert qsa["compress_ratio"] == 4
    assert qsa["query_heads"] == 4
    assert qsa["kv_heads"] == 1
    assert qsa["head_dim"] == 128
    assert qsa["indexer_weights_included"] is False


def test_gguf_metadata_trims_mtp_and_parses_qwen4_keys(tmp_path: Path) -> None:
    path = build_real_qwen4exp_gguf(tmp_path / "qwen4.gguf")
    model = info.model_info_from_gguf_file(path)
    assert model.model_type == "qwen4exp"
    assert model.source_format == "gguf"
    assert model.n_layers == 40  # block_count=41 minus nextn_predict_layers=1
    assert model.mtp_num_hidden_layers == 1
    assert len(model.layer_types) == 40
    assert model.full_attention_layers() == QWEN4_FULL_LAYERS
    assert model.hyper_connection["count"] == 4
    assert model.ple["num_heads"] == 16
    assert model.qsa["budget"] == 2048
    assert model.mrope_section == (11, 11, 10)
    assert model.partial_rotary_factor == 0.25


def test_no_transformers_config_fallback(tmp_path: Path) -> None:
    root = write_qwen4_config(tmp_path / "cfg")
    model = info.model_info_from_hf_dir(root)
    assert model.model_type == "qwen4_moe"
    assert model.hyper_connection is not None
    fallback = info._model_info_from_mapping(PINNED_TEXT_CONFIG)
    assert fallback.is_qwen4 is True
    assert fallback.hyper_connection["dim"] == 8192


def test_qwen4_summary_reports_hc_ple_qsa_mtp(qwen4_model: info.ModelInfo) -> None:
    policy = defaults.resolve_policy(qwen4_model, chip="cv84x6", ctx=8192, chunk=2048)
    plan = info.build_net_plan(
        qwen4_model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    estimate = memory.estimate_memory(
        qwen4_model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        group_size=policy.quant_group_size,
    )
    rendered = info.format_model_summary(qwen4_model, policy, plan, estimate)
    assert "hyper_connection: streams=4 low_rank=256 dim=8192" in rendered
    assert "ple: hf_layer_ids=[2] trunk_index=1 ngram_size=3 heads=16x128" in rendered
    assert "qsa: mode=dense_fallback exact=False budget=2048" in rendered
    assert "qwen4 nets: 95 total" in rendered
    assert "30 linear_attention" in rendered
    assert "external PLE table" in rendered
    assert "qwen4 mtp: declared=True" in rendered


def test_bm1684x_qwen4_request_is_rejected(qwen4_model: info.ModelInfo) -> None:
    with pytest.raises(PolicyError, match="cv84x6"):
        defaults.resolve_policy(qwen4_model, chip="bm1684x", ctx=8192)
