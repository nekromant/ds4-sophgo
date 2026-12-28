from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from qwen4_fixture import (
    build_qwen4exp_gguf,
    write_mini_qwen4_config,
    write_mini_qwen4_hf,
)

from bmodel_tools import convert, info
from bmodel_tools.errors import TokenizerSynthesisError
from bmodel_tools.gguf_writer import (
    copy_qwen4_tokenizer_gguf,
    read_gguf,
    synthesize_hf_tokenizer_gguf,
)


def test_hf_compat_synthesis_emits_qwen4exp_metadata_only(tmp_path: Path) -> None:
    root = write_mini_qwen4_hf(tmp_path / "model")
    model = info.model_info_from_hf_dir(root)
    destination = tmp_path / "tokenizer.gguf"
    result = synthesize_hf_tokenizer_gguf(root, destination, model_info=model, context_length=256)
    assert result.vocab_size == 128
    assert result.chat_template_present is True
    assert result.tokenizer_source == "hf_compat"
    assert result.architecture == "qwen4exp"
    document = read_gguf(destination, read_tensors=True)
    metadata = document.metadata
    assert document.n_tensors == 0
    assert metadata["general.architecture"] == "qwen4exp"
    assert metadata["qwen4exp.block_count"] == 4
    assert metadata["qwen4exp.embedding_length"] == 64
    assert metadata["qwen4exp.hyper_connection.count"] == 4
    assert metadata["qwen4exp.hyper_connection.low_rank"] == 8
    assert metadata["qwen4exp.ple.ngram_size"] == 3
    assert metadata["qwen4exp.ple.num_heads"] == 16
    assert metadata["qwen4exp.ple.head_dim"] == 8
    assert metadata["qwen4exp.attention.indexer.head_count"] == 2
    assert metadata["qwen4exp.attention.indexer.budget"] == 8
    assert metadata["qwen4exp.nextn_predict_layers"] == 1
    assert metadata["qwen4exp.rope.dimension_sections"] == [4, 1, 1, 0]
    assert metadata["tokenizer.ggml.pre"] == "qwen4"
    assert metadata["tokenizer.chat_template"]
    tokens = metadata["tokenizer.ggml.tokens"]
    assert len(tokens) == 128
    assert max(int(value) for value in metadata["tokenizer.ggml.token_type"]) <= 6
    assert not any("ple_embedding" in tensor.name for tensor in document.tensors)


def test_missing_tokenizer_fails_typed_with_the_gguf_instruction(tmp_path: Path) -> None:
    root = write_mini_qwen4_config(tmp_path / "model")
    model = info.model_info_from_hf_dir(root)
    with pytest.raises(TokenizerSynthesisError, match="--tokenizer-gguf"):
        synthesize_hf_tokenizer_gguf(root, tmp_path / "tokenizer.gguf", model_info=model)
    assert not (tmp_path / "tokenizer.gguf").exists()


def test_compact_gguf_copy_has_no_tensors_or_table(tmp_path: Path) -> None:
    source = build_qwen4exp_gguf(tmp_path / "source.gguf")
    destination = tmp_path / "tokenizer.gguf"
    document = copy_qwen4_tokenizer_gguf(source, destination)
    assert document.n_tensors == 0
    metadata = read_gguf(destination, read_tensors=False).metadata
    assert metadata["general.architecture"] == "qwen4exp"
    assert metadata["tokenizer.ggml.pre"] == "qwen4"
    assert "per_layer_token_embd.weight" not in metadata
    assert not any("per_layer_token_embd" in key for key in metadata)


def test_ds4_rejection_is_recorded_with_config_fallback(tmp_path: Path) -> None:
    tokenizer = tmp_path / "tokenizer.gguf"
    tokenizer.write_bytes(b"gguf")
    calls: list[list[str]] = []

    def rejecting_runner(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stdout="", stderr="unsupported arch qwen4exp")

    result = convert._run_ds4_inspect("ds4", tokenizer, tmp_path, run=rejecting_runner)
    assert result is not None
    assert result["accepted"] is False
    assert result["ds4_metadata_mode_required"] is True
    assert "qwen4exp" in result["limitation"]
    assert calls and calls[0][0] == "ds4"
