from __future__ import annotations

from pathlib import Path

import pytest
from qwen4_fixture import build_qwen4exp_gguf, write_qwen4_config, write_qwen4_index

from bmodel_tools import convert, source
from bmodel_tools.errors import (
    Qwen4GGUFWeightsNotImplemented,
    SourceResolutionError,
)


def test_swift_auto_resolves_to_bf16_exact_finetune() -> None:
    candidate = source.preferred_source(source.QWEN4_SWIFT_REPO, "auto")
    assert candidate is not None
    assert candidate["repo"] == source.QWEN4_SWIFT_REPO
    assert candidate["kind"] == "bf16"
    assert candidate["weight_identity"] == "exact_finetune"
    assert candidate["exact_finetune"] is True


def test_explicit_base_is_recorded_as_a_weight_identity_mismatch() -> None:
    candidate = source.preferred_source(source.QWEN4_BASE_REPO, "auto")
    assert candidate is not None
    assert candidate["repo"] == source.QWEN4_BASE_REPO
    assert candidate["weight_identity"] == "base_or_other"
    assert candidate["exact_finetune"] is False


def test_public_gguf_is_a_metadata_tokenizer_source() -> None:
    candidate = source.preferred_source(source.QWEN4_GGUF_REPO, "auto")
    assert candidate is not None
    assert candidate["repo"] == source.QWEN4_GGUF_REPO
    assert candidate["file"] == source.QWEN4_GGUF_FILE
    assert candidate["metadata_only"] is True
    assert candidate["exact_finetune"] is False


def test_no_silent_swift_to_base_substitution() -> None:
    # Explicit gptq/autoround for the Swift finetune has no pinned Qwen4 repo;
    # the resolver must not substitute the base or a Qwen3.6 source.
    assert source.preferred_source(source.QWEN4_SWIFT_REPO, "gptq") is None
    assert source.preferred_source(source.QWEN4_SWIFT_REPO, "autoround") is None
    # The Qwen3.6 table is unchanged.
    qwen36 = source.preferred_source(
        "hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled", "auto"
    )
    assert qwen36 is not None
    assert qwen36["repo"].endswith("GPTQ-Int4")


def test_table_identity_reads_only_the_index(tmp_path: Path) -> None:
    root = write_qwen4_index(write_qwen4_config(tmp_path / "model"), table_shards=128)
    identity = source.qwen4_table_identity(root)
    assert identity is not None
    assert identity["shard_count"] == 128
    assert identity["rows"] == 160_003_584
    assert identity["head_dim"] == 128
    assert identity["bytes"] == 40_960_917_504
    assert identity["included"] is False
    assert len(identity["shards"]) == 128
    shards = source.qwen4_table_shard_files(root)
    assert len(shards) == 128


def test_local_qwen4_source_records_identity_and_table(tmp_path: Path) -> None:
    root = write_qwen4_index(write_qwen4_config(tmp_path / "model"))
    resolved = source.resolve_source(str(root), mode="convert", compute_hashes=False)
    assert resolved.weight_identity == "exact_finetune"
    assert resolved.exact_finetune is True
    assert resolved.external_table is not None
    assert resolved.external_table["included"] is False
    assert resolved.mtp_weights_present is True


def test_gguf_metadata_inspection_never_hashes_the_payload(tmp_path: Path) -> None:
    gguf = build_qwen4exp_gguf(tmp_path / "qwen4.gguf")
    resolved = source.resolve_source(str(gguf), mode="info")
    assert resolved.metadata_only is True
    assert resolved.gguf_sha256 is None
    assert resolved.files == {}
    assert resolved.weight_identity == "base_or_other"


def test_explicit_swift_prequant_without_a_pinned_repo_fails_typed() -> None:
    with pytest.raises(SourceResolutionError, match="no exact-finetune Qwen4 gptq"):
        convert.create_plan(
            source.QWEN4_SWIFT_REPO,
            source_quant="gptq",
            ctx=8192,
            chunk=2048,
        )


def test_remote_public_gguf_conversion_fails_before_download() -> None:
    with pytest.raises(Qwen4GGUFWeightsNotImplemented, match="metadata/tokenizer/table only"):
        convert.create_plan(
            source.QWEN4_GGUF_REPO,
            file=source.QWEN4_GGUF_FILE,
            ctx=8192,
            chunk=2048,
        )


def test_public_gguf_download_fetches_no_gguf_or_table(tmp_path: Path) -> None:
    root = tmp_path / "snapshot"
    root.mkdir()
    captured: dict[str, object] = {}

    def fake_download(*, repo_id, revision=None, allow_patterns=None):
        captured["repo_id"] = repo_id
        captured["patterns"] = list(allow_patterns or [])
        return str(root)

    resolved = source.resolve_source(
        source.QWEN4_GGUF_REPO,
        mode="download",
        file=source.QWEN4_GGUF_FILE,
        snapshot_download=fake_download,
    )
    assert resolved.metadata_only is True
    assert resolved.weight_identity == "base_or_other"
    assert resolved.gguf_path is None
    assert captured["repo_id"] == source.QWEN4_GGUF_REPO
    assert not any(str(pattern).endswith(".gguf") for pattern in captured["patterns"])


def test_gguf_weight_conversion_fails_typed(tmp_path: Path) -> None:
    gguf = build_qwen4exp_gguf(tmp_path / "qwen4.gguf")
    with pytest.raises(Qwen4GGUFWeightsNotImplemented, match="metadata/tokenizer/table only"):
        source.reject_qwen4_gguf_weight_conversion(gguf)


def test_source_provenance_skips_table_shard_hashes(tmp_path: Path) -> None:
    root = write_qwen4_index(write_qwen4_config(tmp_path / "model"), table_shards=2)
    for name in ("model-00001-of-00033.safetensors", "model-00002-of-00033.safetensors"):
        (root / name).write_bytes(b"table-shard-payload")
    (root / "model-00003-of-00033.safetensors").write_bytes(b"ordinary-weights")
    resolved = source.resolve_source(str(root), mode="convert", compute_hashes=False)
    provenance = convert._source_provenance(resolved)
    names = {entry["name"] for entry in provenance["weight_shards"]}
    assert names == {"model-00003-of-00033.safetensors"}
