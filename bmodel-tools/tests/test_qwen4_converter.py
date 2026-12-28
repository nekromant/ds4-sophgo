from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from qwen4_fixture import write_mini_qwen4_config

from bmodel_tools import defaults, info
from bmodel_tools.compiler.adapter import (
    QWEN4_CONVERTER_CLASS,
    QWEN4_CONVERTER_MODULE,
    ConverterAdapter,
    build_args,
)
from bmodel_tools.compiler.qwen4 import Qwen4Config, Qwen4Converter
from bmodel_tools.compiler.recipe import Qwen2Profile, choose_recipe
from bmodel_tools.compiler.runtime import CompilerRuntime
from bmodel_tools.errors import CompilerAdapterError


def _converter(tmp_path: Path) -> Qwen4Converter:
    config = Qwen4Config.from_directory(write_mini_qwen4_config(tmp_path / "cfg"))
    args = SimpleNamespace(
        out_dir=str(tmp_path / "out"),
        seq_length=256,
        max_input_length=64,
        batch=1,
        num_core=4,
        use_history_kv=True,
        dynamic=True,
    )
    return Qwen4Converter(args, config, semantic_only=True)


def _ops(converter: Qwen4Converter, net: str) -> list[str]:
    return list(converter.graphs[net].op_kinds)


def test_embedding_replicates_four_streams(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    nets = converter.gen_embedding_lmhead_mlir()
    assert nets == ["embedding", "embedding_cache", "lm_head"]
    embedding = converter.graphs["embedding"]
    assert embedding.outputs[0]["shape"] == [1, 64, 256]
    assert "embedding.replicate_hc" in _ops(converter, "embedding")
    assert "embedding_cache.replicate_hc" in _ops(converter, "embedding_cache")


def test_output_hc_mixer_is_inside_lm_head(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    converter.gen_embedding_lmhead_mlir()
    ops = _ops(converter, "lm_head")
    assert "output_hc_mix.grouped_rms" in ops
    assert "output_hc_mix.stream_mean" in ops
    assert "lm_head.matmul" in ops
    assert "lm_head.topk" in ops
    lm_head = converter.graphs["lm_head"]
    assert lm_head.inputs[0]["shape"] == [1, 1, 256]
    assert lm_head.outputs[0]["name"] == "token_id"


def test_full_block_has_hc_attention_and_ffn_mixers(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    nets = converter.gen_block_mlir(3)
    assert nets == ["block_3", "block_kv_3", "block_cache_3"]
    for net in nets:
        ops = _ops(converter, net)
        assert "hc_mix.grouped_rms" in ops or "block.attention_hc_mix" in ops
        assert "block.attention_hc_combine" in ops
        assert "block.ffn_hc_mix" in ops
        assert "block.ffn_hc_combine" in ops
        assert "attention.fattention_dense" in ops
        assert "moe.router" in ops
        assert "moe.shared_expert" in ops
        assert not any("indexer" in op for op in ops)
    assert converter.graphs["block_3"].inputs[0]["shape"] == [1, 64, 256]
    assert converter.graphs["block_3"].inputs[1]["shape"] == [4, 64]
    assert converter.graphs["block_cache_3"].inputs[0]["shape"] == [1, 1, 256]
    assert converter.graphs["block_cache_3"].inputs[2]["shape"] == [1, 1, 1, 257]


def test_linear_block_reuses_the_linear_core_and_has_no_kv(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    nets = converter.gen_block_mlir(0)
    assert nets == ["block_0", "block_cache_0"]
    for net in nets:
        ops = _ops(converter, net)
        assert "linear.gated_delta_rule" in ops
        assert "linear.conv1d" in ops
        assert "attention.fattention_dense" not in ops
        assert "block.attention_hc_mix" in ops
        assert "block.ffn_hc_mix" in ops


def test_ple_branch_has_gate_conv_history_and_no_table(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    nets = converter.gen_ple_mlir()
    assert nets == ["ple_1", "ple_cache_1"]
    for net in nets:
        ops = _ops(converter, net)
        assert "ple.key_proj" in ops
        assert "ple.value_proj" in ops
        assert "ple.grouped_rms_key" in ops
        assert "ple.gate_dot" in ops
        assert "ple.gate_sqrt_abs" in ops
        assert "ple.gate_sigmoid" in ops
        assert "ple.gate_mul" in ops
        assert ops.count("ple.conv_tap") == 4
        assert "ple.conv_silu" in ops
        assert "ple.history_shift" in ops
        assert not any("ngram_embedding" in op or "per_layer_token_embd" in op for op in ops)
    ple = converter.graphs["ple_1"]
    assert ple.inputs[1]["shape"] == [1, 64, 128]
    assert ple.inputs[2]["shape"] == [1, 9, 256]
    assert ple.outputs[1]["shape"] == [1, 9, 256]
    assert converter.graphs["ple_cache_1"].inputs[0]["shape"] == [1, 1, 256]


def test_table_read_guard_is_typed(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    with pytest.raises(CompilerAdapterError, match="never read the PLE table"):
        converter._read_guard(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        )


def test_real_path_generates_or_fails_typed_without_a_fake_trace(tmp_path: Path) -> None:
    if (
        importlib.util.find_spec("tpu_mlir") is not None
        and importlib.util.find_spec("mlir") is not None
    ):
        pytest.skip("the real MLIR path is covered by the gated mini integration test")
    config = Qwen4Config.from_directory(write_mini_qwen4_config(tmp_path / "cfg"))
    args = SimpleNamespace(
        out_dir=str(tmp_path / "out"),
        seq_length=256,
        max_input_length=64,
        batch=1,
        num_core=4,
        use_history_kv=True,
        dynamic=True,
    )
    converter = Qwen4Converter(args, config, semantic_only=False)
    try:
        nets = converter.gen_block_mlir(0)
    except CompilerAdapterError as exc:
        assert "no pinned-wheel MLIR lowering" in str(exc)
        return
    assert nets == ["block_0", "block_cache_0"]
    assert converter._real is not None


def test_converter_never_exposes_forbidden_whole_model_methods(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    for name in ("gen_all_mlir", "compile_all", "execute_tasks", "run"):
        assert not hasattr(converter, name)


def _adapter_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    handle = ModuleType("llm.ModelHandle")

    class FakeHandle:
        def __init__(self, path):
            self.path = path

    handle.SafetensorsModelHandle = FakeHandle
    monkeypatch.setitem(sys.modules, "llm.ModelHandle", handle)
    monkeypatch.setitem(sys.modules, "tpu_mlir", ModuleType("tpu_mlir"))
    root = write_mini_qwen4_config(tmp_path / "cfg")
    model = info.model_info_from_hf_dir(root)
    policy = defaults.resolve_policy(
        model, ctx=256, chunk=64, history_kv=True, output_dir=str(tmp_path / "out")
    )
    profile = Qwen2Profile.from_model_info(
        model,
        chip=policy.chip,
        quant=policy.quant,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        num_core=policy.num_core,
        quant_group_size=policy.quant_group_size,
    )
    recipe = choose_recipe(profile)
    runtime = CompilerRuntime(
        python_version=(3, 10),
        tpu_mlir_version="1.31",
        binaries={"model_deploy.py": "model_deploy.py", "model_tool": "model_tool"},
    )
    adapter = ConverterAdapter(
        runtime=runtime,
        source_dir=root,
        output_dir=tmp_path / "out",
        recipe=recipe,
        config_loader=lambda path: Qwen4Config.from_directory(path),
    )
    return adapter, recipe


def test_adapter_selects_the_local_qwen4_converter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _ = _adapter_fixture(tmp_path, monkeypatch)
    adapter.initialize()
    assert adapter.converter_name == f"{QWEN4_CONVERTER_MODULE}.{QWEN4_CONVERTER_CLASS}"
    assert isinstance(adapter.converter, Qwen4Converter)
    assert len(adapter.converter.llm_config.layer_types) == 4


def test_build_args_carries_qwen4_fields(tmp_path: Path) -> None:
    args = build_args(
        SimpleNamespace(
            profile=Qwen2Profile(
                architecture="Qwen4MoeForConditionalGeneration",
                model_type="qwen4_moe",
                n_layers=8,
                hidden_size=64,
                n_heads=4,
                n_kv_heads=2,
                head_dim=32,
                intermediate_size=32,
                vocab_size=128,
                max_position_embeddings=256,
                rope_theta=10_000_000.0,
                rms_norm_eps=1e-6,
                tie_word_embeddings=False,
                chip="cv84x6",
                quant="w4bf16",
                ctx=256,
                chunk=64,
                batch=1,
                num_device=1,
                num_core=4,
                history_kv=True,
                validation=False,
                layer_types=("linear_attention",) * 8,
                hyper_connection={"count": 4, "low_rank": 8, "dim": 256},
                ple={
                    "hf_layer_ids": [2],
                    "ngram_size": 2,
                    "heads_per_ngram": 4,
                    "num_heads": 8,
                    "head_dim": 4,
                    "conv_kernel": 4,
                },
                qsa={
                    "query_heads": 4,
                    "kv_heads": 1,
                    "head_dim": 32,
                    "budget": 8,
                    "compress_ratio": 4,
                },
                family="qwen4",
            ),
            lm_head_mode="modern_topk",
            dynamic=True,
            disable_layer_group=False,
            high_precision=True,
            skip_validation=True,
            common_addr_mode="basic",
            cache_addr_mode="io_alone",
            head_addr_mode="basic",
            uses_topk_head=True,
        ),
        source_dir=Path("/tmp"),
        output_dir=Path("/tmp/out"),
    )
    assert args.qwen4_family is True
    assert args.hc_count == 4
    assert args.hc_lowrank == 8
    assert args.ple_ngram_size == 2
    assert args.indexer_budget == 8
    assert args.mtp is False
    assert args.llm_only is True
    assert args.use_history_kv is True
    assert args.dynamic is True
    assert args.gen_test_input is False


def test_generate_layer_one_runs_ple_before_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _ = _adapter_fixture(tmp_path, monkeypatch)
    adapter.initialize()
    adapter.converter._real = None
    adapter.converter.semantic_only = True
    nets = adapter.generate_layer(1)
    assert nets[:2] == ["ple_1", "ple_cache_1"]
    assert "ple_1" in adapter.converter.graphs
    assert "block_1" in adapter.converter.graphs
