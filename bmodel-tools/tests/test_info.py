from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from bmodel_tools import cli, defaults, info, memory
from bmodel_tools.errors import InfoError
from bmodel_tools.gguf_writer import read_gguf


def test_hf_config_parses_text_config_and_rope(tmp_path: Path) -> None:
    data = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "text_config": {
            "num_hidden_layers": 3,
            "hidden_size": 96,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 256,
            "vocab_size": 128,
            "max_position_embeddings": 16384,
        },
        "rope_parameters": {"rope_theta": 500000.0},
        "tie_word_embeddings": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")

    model = info.model_info_from_hf_dir(tmp_path)

    assert model.architecture == "Qwen2ForCausalLM"
    assert model.model_type == "qwen2"
    assert model.n_layers == 3
    assert model.hidden_size == 96
    assert model.n_heads == 6
    assert model.n_kv_heads == 2
    assert model.head_dim == 16
    assert model.intermediate_size == 256
    assert model.vocab_size == 128
    assert model.max_position_embeddings == 16384
    assert model.rope_theta == 500000.0
    assert model.tie_word_embeddings is True
    assert model.source_format == "hf"


def test_missing_dimension_names_the_field(tmp_path: Path) -> None:
    data = {
        "model_type": "qwen2",
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 128,
        "vocab_size": 100,
        "max_position_embeddings": 2048,
    }
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InfoError, match="hidden_size"):
        info.model_info_from_hf_dir(tmp_path)


def test_gguf_metadata_parses_without_payload(synthetic_gguf) -> None:
    path = synthetic_gguf["path"]
    model = info.model_info_from_gguf_file(path)

    assert model.architecture == "qwen2"
    assert model.model_type == "qwen2"
    assert model.n_layers == 4
    assert model.hidden_size == 512
    assert model.n_heads == 8
    assert model.n_kv_heads == 2
    assert model.head_dim == 64
    assert model.intermediate_size == 1024
    assert model.vocab_size == 512
    assert model.max_position_embeddings == 32768
    assert model.rope_theta == 1_000_000.0
    assert model.source_format == "gguf"
    assert model.name == "synthetic-qwen"


def test_gguf_info_works_on_a_payloadless_copy(synthetic_gguf, tmp_path: Path) -> None:
    source = Path(synthetic_gguf["path"])
    document = read_gguf(source)
    truncated = tmp_path / "metadata-only.gguf"
    truncated.write_bytes(source.read_bytes()[: document.data_start])

    model = info.model_info_from_gguf_file(truncated)
    assert model.n_layers == 4
    assert model.vocab_size == 512


def test_net_plan_history_kv_on(tiny_model) -> None:
    plan = info.build_net_plan(tiny_model, ctx=8192, chunk=2048, history_kv=True)
    by_name = {net.name: net for net in plan.nets}

    assert by_name["embedding"].role == "prefill_embedding"
    assert by_name["embedding"].seq_len == 2048
    assert by_name["embedding_cache"].role == "decode_embedding"
    assert by_name["embedding_cache"].seq_len == 1
    assert by_name["block_0"].role == "prefill_block"
    assert by_name["block_0"].seq_len == 2048
    assert by_name["block_kv_0"].role == "prefill_history_block"
    assert by_name["block_kv_0"].seq_len == 2048
    assert by_name["block_cache_0"].role == "decode_block"
    assert by_name["block_cache_0"].seq_len == 1
    assert by_name["lm_head"].role == "lm_head"
    assert by_name["lm_head"].seq_len == 1
    assert len(plan.by_role("prefill_history_block")) == tiny_model.n_layers

    block_kv = by_name["block_kv_0"]
    inputs = {tensor.name: tensor for tensor in block_kv.inputs}
    assert set(inputs) == {
        "input_states",
        "position_ids",
        "attention_mask",
        "history_k",
        "history_v",
    }
    assert inputs["history_k"].shape == (1, 8192, 2, 16)
    assert inputs["attention_mask"].shape == (1, 1, 2048, 8192 + 2048)
    outputs = {tensor.name: tensor for tensor in block_kv.outputs}
    assert outputs["k_cache"].shape == (1, 8192 + 2048, 2, 16)


def test_net_plan_history_kv_off_has_no_block_kv(tiny_model) -> None:
    plan = info.build_net_plan(tiny_model, ctx=2048, chunk=2048, history_kv=False)
    names = {net.name for net in plan.nets}
    assert "block_0" in names
    assert "block_cache_0" in names
    assert all(not name.startswith("block_kv_") for name in names)
    assert len(plan.by_role("prefill_block")) == tiny_model.n_layers
    assert len(plan.by_role("decode_block")) == tiny_model.n_layers


def test_sample_head_is_optional(tiny_model) -> None:
    without = info.build_net_plan(tiny_model, ctx=2048, chunk=1024, history_kv=False)
    with_sample = info.build_net_plan(
        tiny_model,
        ctx=2048,
        chunk=1024,
        history_kv=False,
        include_sample_head=True,
    )
    assert "greedy_head" not in {net.name for net in without.nets}
    assert "greedy_head" in {net.name for net in with_sample.nets}
    assert without.by_role("lm_head")[0].outputs[0].shape == (1, 1)
    assert with_sample.by_role("lm_head")[0].outputs[0].shape == (1, tiny_model.vocab_size)


def test_planned_signatures_are_compiler_accurate(tiny_model) -> None:
    plan = info.build_net_plan(tiny_model, ctx=2048, chunk=1024, history_kv=False)
    by_name = {net.name: net for net in plan.nets}

    block = by_name["block_0"]
    assert {tensor.name for tensor in block.inputs} == {
        "input_states",
        "position_ids",
        "attention_mask",
    }
    assert {tensor.name for tensor in block.outputs} == {
        "output_states",
        "k_cache",
        "v_cache",
    }
    decode = by_name["block_cache_0"]
    assert {tensor.name for tensor in decode.inputs} == {
        "input_states",
        "position_ids",
        "attention_mask",
        "history_k",
        "history_v",
    }
    assert decode.inputs[2].shape == (1, 1, 1, 2049)
    assert decode.outputs[1].shape == (1, 1, 2, 16)
    lm_head = by_name["lm_head"]
    assert lm_head.inputs[0].name == "hidden_states"
    assert lm_head.inputs[0].shape == (1, tiny_model.hidden_size)
    assert lm_head.outputs[0].name == "token_id"
    assert lm_head.outputs[0].dtype == "int32"


def test_human_summary_contains_required_sections(tiny_model) -> None:
    policy = defaults.resolve_policy(tiny_model, apply_memory_reduction=False)
    plan = info.build_net_plan(
        tiny_model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
    )
    estimate = memory.estimate_memory(tiny_model, ctx=policy.ctx, chunk=policy.prefill_chunk)
    rendered = info.format_model_summary(tiny_model, policy, plan, estimate)

    assert "architecture: Qwen2ForCausalLM" in rendered
    assert "n_layers: 2" in rendered
    assert "hidden_size: 64" in rendered
    assert "ctx: 8192" in rendered
    assert "prefill_chunk: 2048" in rendered
    assert "history_kv: True" in rendered
    assert "prefill_embedding" in rendered
    assert "prefill_history_block" in rendered
    assert "decode_block" in rendered
    assert "lm_head output mode:" in rendered
    assert "Net signatures (compiler-accurate):" in rendered
    assert "attention_mask" in rendered
    assert "history_k" in rendered
    assert "weights:" in rendered
    assert "KV cache at ctx=8192" in rendered
    assert "prefill activation at chunk=2048" in rendered
    assert "decode workspace:" in rendered
    assert "total:" in rendered


def test_info_cli_creates_no_output_and_imports_no_compiler(
    tmp_path: Path,
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    monkeypatch.delitem(sys.modules, "tpu_mlir", raising=False)
    monkeypatch.chdir(tmp_path)
    code = cli.main(["--info", str(hf_dir)])
    captured = capsys.readouterr()
    assert code == 0
    assert "Dimensions:" in captured.out
    assert "Resolved policy:" in captured.out
    assert "Planned nets" in captured.out
    assert not (tmp_path / "out").exists()
    assert "tpu_mlir" not in __import__("sys").modules


def test_net_plan_kv_capacity_uses_ctx_not_chunk(tiny_model) -> None:
    plan = info.build_net_plan(tiny_model, ctx=8192, chunk=2048, history_kv=True)
    block_cache = {net.name: net for net in plan.nets}["block_cache_0"]
    history = {tensor.name: tensor for tensor in block_cache.inputs}["history_k"]
    assert history.shape[1] == 8192
    assert block_cache.seq_len == 1


def test_model_info_replace_keeps_dataclass_immutable(tiny_model) -> None:
    changed = replace(tiny_model, max_position_embeddings=1024)
    assert changed.max_position_embeddings == 1024
    assert tiny_model.max_position_embeddings == 32768
