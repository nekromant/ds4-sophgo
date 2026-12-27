from __future__ import annotations

from pathlib import Path

import pytest

from bmodel_tools.errors import GGUFFormatError
from bmodel_tools.gguf_writer import (
    GGML_F32,
    GGUFTensorInfo,
    read_gguf,
    string,
    write_compact_gguf,
    write_gguf,
)


def test_compact_gguf_omit_tensor_directory(synthetic_gguf, tmp_path: Path) -> None:
    source = Path(synthetic_gguf["path"])
    output = tmp_path / "compact-omit.gguf"

    written = write_compact_gguf(source, output)
    parsed = read_gguf(output)

    assert written.n_tensors == 0
    assert parsed.n_tensors == 0
    assert parsed.metadata == synthetic_gguf["metadata"]
    assert (
        parsed.metadata["tokenizer.ggml.tokens"]
        == synthetic_gguf["metadata"]["tokenizer.ggml.tokens"]
    )
    assert parsed.metadata["tokenizer.ggml.merges"] == ["a b", "c d", "e f", "g h"]
    assert parsed.metadata["tokenizer.chat_template"].startswith("{% for m in messages %}")

    compact_size = output.stat().st_size
    assert compact_size < synthetic_gguf["source_size"]
    assert compact_size < synthetic_gguf["total_payload"]
    assert compact_size > 1_000_000  # tokenizer metadata is deliberately multi-megabyte


def test_compact_gguf_zero_element_entries(synthetic_gguf, tmp_path: Path) -> None:
    source = Path(synthetic_gguf["path"])
    output = tmp_path / "compact-zero.gguf"

    written = write_compact_gguf(source, output, tensor_mode="zero")
    parsed = read_gguf(output)

    assert written.n_tensors == len(synthetic_gguf["tensor_specs"])
    assert parsed.n_tensors == len(synthetic_gguf["tensor_specs"])
    assert [tensor.name for tensor in parsed.tensors] == [
        tensor.name for tensor in synthetic_gguf["tensor_specs"]
    ]
    for tensor in parsed.tensors:
        assert tensor.dims[0] == 0
        assert tensor.derived_bytes == 0
        assert tensor.offset == 0
    assert parsed.data_start == output.stat().st_size
    assert output.stat().st_size < synthetic_gguf["source_size"]


def test_compact_gguf_is_not_a_weight_source(synthetic_gguf, tmp_path: Path) -> None:
    source = Path(synthetic_gguf["path"])
    output = tmp_path / "compact.gguf"
    write_compact_gguf(source, output)

    # No tensor payload was copied: the compact file is smaller than the
    # synthetic payload alone and cannot contain the source tensor bytes.
    assert output.stat().st_size < synthetic_gguf["total_payload"]
    parsed = read_gguf(output)
    assert parsed.n_tensors == 0


def test_real_shape_entries_without_payload_are_rejected(tmp_path: Path) -> None:
    destination = tmp_path / "must-not-exist.gguf"
    tensor = GGUFTensorInfo("weight", (2, 2), GGML_F32, 0)
    with pytest.raises(GGUFFormatError, match="non-zero derived size"):
        write_gguf(destination, [string("general.architecture", "qwen2")], [tensor])
    assert not destination.exists()


def test_payload_length_mismatch_is_rejected(tmp_path: Path) -> None:
    destination = tmp_path / "must-not-exist.gguf"
    tensor = GGUFTensorInfo("weight", (2, 2), GGML_F32, 0)
    with pytest.raises(GGUFFormatError, match="payload is"):
        write_gguf(destination, [], [tensor], payloads={"weight": b"\0" * 4})
    assert not destination.exists()


def test_hf_synthesis_requires_model_info(tmp_path: Path) -> None:
    from bmodel_tools.errors import TokenizerSynthesisError
    from bmodel_tools.gguf_writer import synthesize_hf_tokenizer_gguf

    source = tmp_path / "hf"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(TokenizerSynthesisError, match="model_info"):
        synthesize_hf_tokenizer_gguf(source, tmp_path / "tokenizer.gguf")


def test_unknown_compact_mode_is_rejected(synthetic_gguf, tmp_path: Path) -> None:
    with pytest.raises(GGUFFormatError, match="unsupported compact tensor mode"):
        write_compact_gguf(
            synthetic_gguf["path"],
            tmp_path / "bad.gguf",
            tensor_mode="copy",
        )
