from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from bmodel_tools import defaults, info, manifest, memory, source
from bmodel_tools.errors import ManifestError


def _source(tmp_path: Path, *, gguf: bool = False) -> source.ResolvedSource:
    if gguf:
        digest = "sha256:" + "d" * 64
        return source.ResolvedSource(
            kind="local_gguf",
            id=str(tmp_path / "model.gguf"),
            root=tmp_path,
            revision="local",
            resolved_revision="local",
            gguf_path=tmp_path / "model.gguf",
            files={"model.gguf": digest},
            gguf_sha256=digest,
        )
    return source.ResolvedSource(
        kind="local_hf",
        id=str(tmp_path / "tiny-hf"),
        root=tmp_path,
        revision="local",
        resolved_revision="local",
        config_path=tmp_path / "config.json",
        files={
            "config.json": "sha256:" + "a" * 64,
            "tokenizer.json": "sha256:" + "b" * 64,
            "model.safetensors.index.json": "sha256:" + "c" * 64,
        },
        gguf_sha256=None,
    )


def _manifest(tmp_path: Path, *, history_kv: bool = True) -> dict:
    policy = defaults.resolve_policy(
        # The model fixture is supplied below by the caller; this helper is
        # replaced by a fixture-aware wrapper.
        _model(),
        output_dir=str(tmp_path / "out" / "tiny"),
        apply_memory_reduction=False,
        history_kv=history_kv,
    )
    plan = info.build_net_plan(
        _model(),
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
    )
    return manifest.build_manifest(_model(), policy, plan, _source(tmp_path))


def _model() -> info.ModelInfo:
    return info.ModelInfo(
        architecture="Qwen2ForCausalLM",
        model_type="qwen2",
        n_layers=2,
        hidden_size=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=100,
        max_position_embeddings=32768,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        name="tiny-model",
    )


def test_valid_manifest_contains_contract(tmp_path: Path) -> None:
    valid = _manifest(tmp_path, history_kv=True)
    manifest.validate_manifest(valid)

    assert valid["manifest_version"] == 1
    assert valid["tool"]["name"] == "bmodel-tools"
    assert valid["source"]["kind"] == "local_hf"
    assert valid["source"]["files"]["config.json"].startswith("sha256:")
    assert valid["policy"]["ctx"] == 8192
    assert valid["policy"]["prefill_chunk"] == 2048
    assert valid["quant"]["recipe"] == "w4bf16"
    assert valid["quant"]["weight_bits"] == 4
    roles = {entry["role"] for entry in valid["nets"]}
    assert "prefill_block" in roles
    assert "prefill_history_block" in roles
    assert "decode_block" in roles
    assert "prefill_embedding" in roles
    assert "decode_embedding" in roles
    assert "lm_head" in roles
    assert valid["kv"]["total_bytes"] == memory.kv_cache_bytes(_model(), ctx=8192)


def test_kv_total_matches_estimate(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    estimate = memory.estimate_memory(
        _model(), ctx=valid["policy"]["ctx"], chunk=valid["policy"]["prefill_chunk"]
    )
    assert valid["kv"]["total_bytes"] == estimate.kv_cache_bytes
    assert valid["kv"]["bytes_per_token_per_layer"] == estimate.bytes_per_token_per_layer


def test_missing_top_level_section_is_rejected(tmp_path: Path) -> None:
    bad = copy.deepcopy(_manifest(tmp_path))
    del bad["quant"]
    with pytest.raises(ManifestError, match="quant"):
        manifest.validate_manifest(bad)


def test_missing_net_role_is_rejected(tmp_path: Path) -> None:
    bad = copy.deepcopy(_manifest(tmp_path))
    del bad["nets"][0]["role"]
    with pytest.raises(ManifestError, match="role"):
        manifest.validate_manifest(bad)


def test_duplicate_net_name_is_rejected(tmp_path: Path) -> None:
    bad = copy.deepcopy(_manifest(tmp_path))
    bad["nets"].append(copy.deepcopy(bad["nets"][1]))
    with pytest.raises(ManifestError, match="duplicate net name"):
        manifest.validate_manifest(bad)


def test_kv_total_mismatch_is_rejected(tmp_path: Path) -> None:
    bad = copy.deepcopy(_manifest(tmp_path))
    bad["kv"]["total_bytes"] += 1
    with pytest.raises(ManifestError, match="does not match"):
        manifest.validate_manifest(bad)


def test_unknown_net_role_is_rejected(tmp_path: Path) -> None:
    bad = copy.deepcopy(_manifest(tmp_path))
    bad["nets"][0]["role"] = "not_a_role"
    with pytest.raises(ManifestError, match="unknown role"):
        manifest.validate_manifest(bad)


def test_history_kv_role_presence_is_checked(tmp_path: Path) -> None:
    without_history = _manifest(tmp_path, history_kv=False)
    assert not any(entry["role"] == "prefill_history_block" for entry in without_history["nets"])
    manifest.validate_manifest(without_history)

    bad = copy.deepcopy(without_history)
    bad["nets"].append(
        {
            "name": "block_kv_0",
            "role": "prefill_history_block",
            "stage": "prefill",
            "seq_len": 2048,
            "inputs": [{"name": "input_states", "shape": [1, 2048, 64], "dtype": "bf16"}],
            "outputs": [{"name": "output_states", "shape": [1, 2048, 64], "dtype": "bf16"}],
        }
    )
    with pytest.raises(ManifestError, match="prefill_history_block"):
        manifest.validate_manifest(bad)


def test_source_hashes_and_gguf_provenance(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    for _name, digest in valid["source"]["files"].items():
        assert digest.startswith("sha256:")
        assert len(digest) == len("sha256:") + 64

    model = _model()
    policy = defaults.resolve_policy(
        model,
        ctx=2048,
        output_dir=str(tmp_path / "out" / "gguf"),
        apply_memory_reduction=False,
    )
    plan = info.build_net_plan(
        model, ctx=policy.ctx, chunk=policy.prefill_chunk, history_kv=policy.history_kv
    )
    gguf_manifest = manifest.build_manifest(model, policy, plan, _source(tmp_path, gguf=True))
    assert gguf_manifest["source"]["gguf_sha256"] == "sha256:" + "d" * 64
    manifest.validate_manifest(gguf_manifest)


def test_writer_refuses_missing_artifacts_by_default(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    destination = tmp_path / "manifest.json"
    with pytest.raises(ManifestError, match="does not exist"):
        manifest.write_manifest(valid, destination)
    assert not destination.exists()


def test_writer_can_be_overridden_for_synthetic_manifests(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    destination = tmp_path / "manifest.json"
    manifest.write_manifest(valid, destination, allow_missing_artifacts=True)
    assert destination.is_file()
    parsed = json.loads(destination.read_text(encoding="utf-8"))
    assert parsed == valid
    first = destination.read_text(encoding="utf-8")
    manifest.write_manifest(valid, destination, allow_missing_artifacts=True)
    assert destination.read_text(encoding="utf-8") == first


def test_writer_succeeds_when_artifacts_exist(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    destination = tmp_path / "out" / "manifest.json"
    for key in ("bmodel", "tokenizer_gguf"):
        path = destination.parent / valid["artifacts"][key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic")
    manifest.write_manifest(valid, destination)
    assert destination.is_file()


def test_artifact_and_policy_paths_are_portable(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    artifact_paths = [
        value for value in valid["artifacts"].values() if value is not None
    ]
    assert artifact_paths
    for value in artifact_paths:
        assert not Path(value).is_absolute(), value
        assert "/workspace" not in value
    assert not Path(valid["policy"]["output_dir"]).is_absolute()
    assert "/workspace" not in valid["policy"]["output_dir"]
    assert valid["policy"]["output_dir"] == "tiny"


def test_weight_shards_provenance_is_validated(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    valid["source"]["weight_shards"] = [
        {"name": "model-00001-of-00002.safetensors", "bytes": 10, "sha256": "sha256:" + "e" * 64}
    ]
    manifest.validate_manifest(valid)
    valid["source"]["weight_shards"][0]["bytes"] = 0
    with pytest.raises(ManifestError, match="positive"):
        manifest.validate_manifest(valid)


def test_compile_and_comparison_sections_are_validated(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    valid["compile"] = {
        "python": "3.10",
        "tpu_mlir": "1.31",
        "binaries": {
            "model_deploy.py": "/opt/model_deploy.py",
            "model_tool": "/opt/model_tool",
            "tpuc-opt": "/opt/tpuc-opt",
        },
        "workers": 1,
        "dynamic": False,
        "disable_layer_group": False,
        "addr_mode": {"common": "basic", "cache": "io_alone", "head": "basic"},
        "flags": ["--high_precision"],
        "per_net_bmodel_bytes": {"embedding": 10},
        "combined_bmodel_bytes": 20,
        "started_at": "2025-01-01T00:00:00+00:00",
        "finished_at": "2025-01-01T00:01:00+00:00",
    }
    valid["comparison"] = {
        "status": "pass",
        "structural": "pass",
        "numeric_smoke": "skipped",
        "reference": "/tmp/ref.bmodel",
        "report_path": str(tmp_path / "comparison.json"),
    }
    valid["nets"][0]["bmodel_sha256"] = "sha256:" + "f" * 64
    valid["nets"][0]["bmodel_bytes"] = 10
    manifest.validate_manifest(valid)

    bad = copy.deepcopy(valid)
    bad["comparison"]["structural"] = "maybe"
    with pytest.raises(ManifestError, match="comparison.structural"):
        manifest.validate_manifest(bad)

    bad = copy.deepcopy(valid)
    bad["compile"]["addr_mode"].pop("cache")
    with pytest.raises(ManifestError, match="addr_mode.cache"):
        manifest.validate_manifest(bad)

    bad = copy.deepcopy(valid)
    bad["nets"][0]["bmodel_sha256"] = "not-a-digest"
    with pytest.raises(ManifestError, match="bmodel_sha256"):
        manifest.validate_manifest(bad)


def test_v1_remains_valid_without_optional_sections(tmp_path: Path) -> None:
    valid = _manifest(tmp_path)
    assert "weight_shards" not in valid["source"]
    assert "compile" not in valid
    assert "comparison" not in valid
    manifest.validate_manifest(valid)
