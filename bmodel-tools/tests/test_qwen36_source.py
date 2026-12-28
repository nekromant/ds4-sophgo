from __future__ import annotations

import json
from pathlib import Path

import pytest
from qwen36_fixture import PINNED_CONFIG, write_qwen36_config, write_qwen36_index

from bmodel_tools import manifest, source
from bmodel_tools.errors import SourceResolutionError

GPTQ_REPO = "Sociopacific/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-Int4"
AUTOROUND_REPO = (
    "LeaderboardModel1/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-"
    "AutoRound-W4A16-RTN"
)
GGUF_REPO = "hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GGUF"
BF16_REPO = "hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled"


def test_auto_prefers_the_exact_finetune_gptq_source() -> None:
    candidate = source.preferred_source(BF16_REPO, "auto")
    assert candidate is not None
    assert candidate["repo"] == GPTQ_REPO
    assert candidate["shards"] == 6
    assert candidate["group_size"] == 128
    assert candidate["symmetric"] is True


@pytest.mark.parametrize(
    "preference,expected",
    [
        ("gptq", GPTQ_REPO),
        ("autoround", AUTOROUND_REPO),
        ("gguf", GGUF_REPO),
        ("bf16", BF16_REPO),
    ],
)
def test_explicit_source_preferences_are_honored(preference: str, expected: str) -> None:
    candidate = source.preferred_source(BF16_REPO, preference)
    assert candidate is not None
    assert candidate["repo"] == expected


def test_gguf_fallback_names_the_q4_k_m_file() -> None:
    candidate = source.preferred_source(BF16_REPO, "gguf")
    assert candidate is not None
    assert candidate["file"].endswith("Q4_K_M.gguf")


def test_unrelated_repo_is_not_substituted() -> None:
    assert source.preferred_source("Qwen/Qwen2.5-1.5B-Instruct", "auto") is None
    assert source.preferred_source("/local/model", "auto") is None


def test_gptq_metadata_is_parsed(tmp_path: Path) -> None:
    root = write_qwen36_config(tmp_path)
    quantization = source.parse_quantization_config(root)
    assert quantization is not None
    assert quantization["method"] == "gptq"
    assert quantization["bits"] == 4
    assert quantization["group_size"] == 128
    assert quantization["symmetric"] is True
    assert "-:.*attn.*" in quantization["dynamic_patterns"]
    assert "lm_head" in quantization["dynamic_patterns"]


def test_unsupported_quantization_method_fails_typed(tmp_path: Path) -> None:
    config = json.loads(json.dumps(PINNED_CONFIG))
    config["quantization_config"]["quant_method"] = "mystery"
    config["quantization_config"]["method"] = "mystery"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    quantization = source.parse_quantization_config(tmp_path)
    assert quantization is not None and quantization["method"] == "mystery"
    with pytest.raises(SourceResolutionError, match="mystery"):
        source.validate_quantization(quantization, source_id="test/model")
    with pytest.raises(SourceResolutionError, match="cannot read"):
        source.validate_quantization({"method": "mystery"}, source_id="test/model")


def test_mtp_weights_present_reads_the_index(tmp_path: Path) -> None:
    with_mtp = write_qwen36_index(tmp_path / "with-mtp", mtp=True)
    without_mtp = write_qwen36_index(tmp_path / "without-mtp", mtp=False)
    assert source.mtp_weights_present(with_mtp) is True
    assert source.mtp_weights_present(without_mtp) is False
    assert source.mtp_weights_present(tmp_path / "missing") is None


def test_local_source_records_quantization_and_mtp(tmp_path: Path) -> None:
    root = write_qwen36_config(tmp_path / "model")
    write_qwen36_index(root, mtp=True)
    resolved = source.resolve_source(str(root), mode="convert", compute_hashes=False)
    assert resolved.kind == "local_hf"
    assert resolved.quantization is not None
    assert resolved.quantization["group_size"] == 128
    assert resolved.quantization["symmetric"] is True
    assert resolved.mtp_weights_present is True


def test_hf_snapshot_download_keeps_quant_provenance(tmp_path: Path) -> None:
    root = write_qwen36_config(tmp_path / "snapshot")
    write_qwen36_index(root, mtp=True)
    captured: dict[str, object] = {}

    def fake_download(*, repo_id, revision=None, allow_patterns=None):
        captured["repo_id"] = repo_id
        captured["patterns"] = allow_patterns
        return str(root)

    resolved = source.resolve_source(
        GPTQ_REPO,
        mode="info",
        snapshot_download=fake_download,
        compute_hashes=False,
    )
    assert captured["repo_id"] == GPTQ_REPO
    refreshed = source.ensure_conversion_files(
        resolved, snapshot_download=fake_download
    )
    assert refreshed.quantization is not None
    assert refreshed.quantization["method"] == "gptq"
    assert refreshed.mtp_weights_present is True


def test_manifest_source_section_records_quantization_and_shards(
    tmp_path: Path, qwen36_model
) -> None:
    from bmodel_tools import defaults, info

    root = write_qwen36_config(tmp_path / "model")
    write_qwen36_index(root, mtp=True)
    resolved = source.resolve_source(str(root), mode="convert", compute_hashes=False)
    policy = defaults.resolve_policy(
        qwen36_model,
        ctx=8192,
        source_quant=resolved.quantization,
    )
    plan = info.build_net_plan(
        qwen36_model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    document = manifest.build_manifest(
        qwen36_model,
        policy,
        plan,
        resolved,
        extra_source={
            "files": {"config.json": "sha256:" + "a" * 64},
            "weight_shards": [
                {
                    "name": "model-00001-of-00006.safetensors",
                    "bytes": 4_000_000_000,
                    "sha256": "sha256:" + "b" * 64,
                }
            ],
        },
        mtp_section={
            "declared": True,
            "num_hidden_layers": 1,
            "weights_present": resolved.mtp_weights_present,
            "deferred": True,
            "reason": "upstream v1 rejects --mtp with --use_history_kv",
        },
    )
    assert document["source"]["quantization"]["method"] == "gptq"
    assert document["source"]["mtp_weights_present"] is True
    assert document["source"]["weight_shards"][0]["bytes"] == 4_000_000_000
    assert document["quant"]["source_method"] == "gptq"
    assert document["quant"]["group_size"] == 128
    assert document["quant"]["symmetric"] is True
    assert document["model"]["mtp"]["weights_present"] is True
    assert document["model"]["mtp"]["deferred"] is True


@pytest.fixture(scope="module")
def qwen36_model(tmp_path_factory: pytest.TempPathFactory):
    from bmodel_tools import info

    root = write_qwen36_config(tmp_path_factory.mktemp("qwen36-source"))
    return info.model_info_from_hf_dir(root)
