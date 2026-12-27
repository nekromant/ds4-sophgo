from __future__ import annotations

import json
from pathlib import Path

import pytest

from bmodel_tools import info
from bmodel_tools.errors import TokenizerSynthesisError
from bmodel_tools.gguf_writer import (
    copy_hf_config,
    read_gguf,
    synthesize_hf_tokenizer_gguf,
)


def _model(hf_dir: Path) -> info.ModelInfo:
    return info.model_info_from_hf_dir(hf_dir)


def test_hf_tokenizer_synthesis_round_trip(hf_dir: Path, tmp_path: Path) -> None:
    destination = tmp_path / "tokenizer.gguf"
    result = synthesize_hf_tokenizer_gguf(
        hf_dir,
        destination,
        model_info=_model(hf_dir),
        context_length=2048,
    )
    document = read_gguf(destination)
    metadata = document.metadata

    assert document.n_tensors == 0
    assert document.tensors == ()
    assert result.vocab_size == 100
    assert result.merges == 3
    assert result.chat_template_present is True
    assert len(metadata["tokenizer.ggml.tokens"]) == 100
    assert len(metadata["tokenizer.ggml.token_type"]) == 100
    assert metadata["tokenizer.ggml.model"] == "gpt2"
    assert metadata["tokenizer.ggml.pre"] == "qwen2"
    assert metadata["tokenizer.ggml.merges"] == ["a b", "c d", "e f"]
    assert metadata["tokenizer.ggml.tokens"][0] == "<tok_0>"
    assert metadata["tokenizer.ggml.tokens"][99] == "<|pad|>"
    assert metadata["tokenizer.ggml.token_type"][99] == 3
    assert metadata["tokenizer.ggml.bos_token_id"] == 96
    assert metadata["tokenizer.ggml.eos_token_id"] == 98
    assert metadata["tokenizer.chat_template"].startswith("{% for m in messages %}")
    assert metadata["general.architecture"] == "qwen2"
    assert metadata["qwen2.block_count"] == 2
    assert metadata["qwen2.embedding_length"] == 64
    assert metadata["qwen2.attention.head_count"] == 4
    assert metadata["qwen2.attention.head_count_kv"] == 2
    assert metadata["qwen2.attention.key_length"] == 16
    assert metadata["qwen2.feed_forward_length"] == 128
    assert metadata["qwen2.context_length"] == 2048
    assert metadata["qwen2.rope.freq_base"] == pytest.approx(1_000_000.0)
    assert destination.stat().st_size < 100_000


def test_unused_ids_are_filled_deterministically(hf_dir: Path, tmp_path: Path) -> None:
    # Remove two base tokens so their ids become gaps.
    tokenizer = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer["model"]["vocab"].pop("<tok_5>")
    tokenizer["model"]["vocab"].pop("<tok_6>")
    (hf_dir / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")

    destination = tmp_path / "tokenizer.gguf"
    synthesize_hf_tokenizer_gguf(hf_dir, destination, model_info=_model(hf_dir))
    metadata = read_gguf(destination).metadata
    assert metadata["tokenizer.ggml.tokens"][5] == "<|unused_5|>"
    assert metadata["tokenizer.ggml.tokens"][6] == "<|unused_6|>"
    assert metadata["tokenizer.ggml.token_type"][5] == 5
    assert metadata["tokenizer.ggml.token_type"][6] == 5


def test_out_of_range_token_id_is_rejected_and_no_file_written(
    hf_dir: Path, tmp_path: Path
) -> None:
    tokenizer = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer["model"]["vocab"]["<bad>"] = 100
    (hf_dir / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    destination = tmp_path / "tokenizer.gguf"

    with pytest.raises(TokenizerSynthesisError, match="vocab_size 100"):
        synthesize_hf_tokenizer_gguf(hf_dir, destination, model_info=_model(hf_dir))
    assert not destination.exists()


def test_missing_chat_template_warns_and_omits_key(hf_dir: Path, tmp_path: Path) -> None:
    tokenizer_config = json.loads(
        (hf_dir / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    tokenizer_config.pop("chat_template", None)
    (hf_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config), encoding="utf-8"
    )
    destination = tmp_path / "tokenizer.gguf"
    with pytest.warns(UserWarning, match="chat template"):
        result = synthesize_hf_tokenizer_gguf(
            hf_dir, destination, model_info=_model(hf_dir)
        )
    assert result.chat_template_present is False
    assert "tokenizer.chat_template" not in read_gguf(destination).metadata


def test_zero_tensor_mode_is_also_payload_free(hf_dir: Path, tmp_path: Path) -> None:
    destination = tmp_path / "tokenizer.gguf"
    synthesize_hf_tokenizer_gguf(
        hf_dir,
        destination,
        model_info=_model(hf_dir),
        tensor_mode="zero",
    )
    document = read_gguf(destination)
    assert document.n_tensors == 0
    assert document.file_size == document.data_start


def test_copy_hf_config_copies_tokenizer_and_config(hf_dir: Path, tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    copied = copy_hf_config(hf_dir, config_dir)
    names = {path.name for path in copied}
    assert "config.json" in names
    assert "tokenizer.json" in names
    assert "tokenizer_config.json" in names
    assert "special_tokens_map.json" in names
    assert (config_dir / "config.json").is_file()
