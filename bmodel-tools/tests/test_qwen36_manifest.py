from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import write_hf_tokenizer
from qwen36_fixture import write_qwen36_config, write_qwen36_index

from bmodel_tools import defaults, info, manifest
from bmodel_tools.convert import _run_ds4_inspect
from bmodel_tools.errors import ManifestError
from bmodel_tools.gguf_writer import (
    read_gguf,
    synthesize_hf_tokenizer_gguf,
)


@pytest.fixture(scope="module")
def qwen36_model(tmp_path_factory: pytest.TempPathFactory) -> info.ModelInfo:
    return info.model_info_from_hf_dir(
        write_qwen36_config(tmp_path_factory.mktemp("qwen36-gguf"))
    )


def test_qwen35moe_tokenizer_metadata_is_emitted(
    qwen36_model: info.ModelInfo, tmp_path: Path
) -> None:
    source = write_hf_tokenizer(tmp_path / "model", vocab_size=248320)
    destination = tmp_path / "tokenizer.gguf"
    result = synthesize_hf_tokenizer_gguf(
        source,
        destination,
        model_info=qwen36_model,
        context_length=262144,
    )
    assert result.vocab_size == 248320
    assert result.chat_template_present is True
    document = read_gguf(destination, read_tensors=False)
    metadata = document.metadata
    assert metadata["general.architecture"] == "qwen35moe"
    assert metadata["qwen35moe.block_count"] == 40
    assert metadata["qwen35moe.embedding_length"] == 2048
    assert metadata["qwen35moe.attention.head_count"] == 16
    assert metadata["qwen35moe.attention.head_count_kv"] == 2
    assert metadata["qwen35moe.attention.key_length"] == 256
    assert metadata["qwen35moe.context_length"] == 262144
    assert metadata["qwen35moe.vocab_size"] == 248320
    assert metadata["qwen35moe.rope.freq_base"] == pytest.approx(10000000.0)
    assert metadata["qwen35moe.rms_norm_eps"] == pytest.approx(1e-6)
    assert metadata["qwen35moe.expert_count"] == 256
    assert metadata["qwen35moe.expert_used_count"] == 8
    assert metadata["qwen35moe.expert_feed_forward_length"] == 512
    assert metadata["qwen35moe.expert_shared_feed_forward_length"] == 512
    assert metadata["qwen35moe.ssm.group_count"] == 16
    assert metadata["qwen35moe.ssm.time_step_rank"] == 32
    assert metadata["qwen35moe.ssm.state_size"] == 128
    assert metadata["qwen35moe.ssm.conv_kernel"] == 4
    assert metadata["qwen35moe.full_attention_interval"] == 4
    assert metadata["qwen35moe.nextn_predict_layers"] == 1
    assert metadata["tokenizer.ggml.pre"] == "qwen2"
    assert metadata["tokenizer.chat_template"]
    tokens = metadata["tokenizer.ggml.tokens"]
    assert len(tokens) == 248320
    assert document.tensors == ()
    assert destination.stat().st_size > 0


def test_standalone_chat_template_jinja_is_read(tmp_path: Path) -> None:
    model = replace(
        info.model_info_from_hf_dir(write_qwen36_config(tmp_path / "cfg")),
        vocab_size=200,
    )
    source = write_hf_tokenizer(tmp_path / "model", vocab_size=200)
    # Remove the embedded template and provide a standalone one instead.
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text())
    tokenizer_config.pop("chat_template", None)
    (source / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    (source / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    )
    destination = tmp_path / "tokenizer.gguf"
    result = synthesize_hf_tokenizer_gguf(source, destination, model_info=model)
    assert result.chat_template_present is True
    metadata = read_gguf(destination, read_tensors=False).metadata
    assert "messages" in metadata["tokenizer.chat_template"]


def test_ds4_rejection_is_recorded_with_the_fallback(tmp_path: Path) -> None:
    tokenizer = tmp_path / "tokenizer.gguf"
    tokenizer.write_bytes(b"gguf")
    calls: list[list[str]] = []

    def rejecting_runner(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stdout="", stderr="unsupported arch qwen35moe")

    result = _run_ds4_inspect(
        "ds4",
        tokenizer,
        tmp_path,
        run=rejecting_runner,
    )
    assert result is not None
    assert result["accepted"] is False
    assert result["ds4_metadata_mode_required"] is True
    assert calls and calls[0][:3] == ["ds4", "--inspect", "--tpu"]
    assert (tmp_path / "logs" / "ds4_inspect.txt").is_file()


def test_ds4_acceptance_is_recorded(tmp_path: Path) -> None:
    tokenizer = tmp_path / "tokenizer.gguf"
    tokenizer.write_bytes(b"gguf")
    result = _run_ds4_inspect(
        "ds4",
        tokenizer,
        tmp_path,
        run=lambda argv, **kwargs: SimpleNamespace(returncode=0, stdout="ok", stderr=""),
    )
    assert result is not None
    assert result["accepted"] is True
    assert "ds4_metadata_mode_required" not in result


def _hybrid_manifest(
    model: info.ModelInfo, tmp_path: Path, *, ctx: int = 32768
) -> dict:
    root = write_qwen36_config(tmp_path / "model", **{})
    write_qwen36_index(root, mtp=True)
    policy = defaults.resolve_policy(
        model,
        ctx=ctx,
        chunk=2048,
        output_dir=str(tmp_path / "out"),
        source_quant={"method": "gptq", "group_size": 128, "symmetric": True},
    )
    plan = info.build_net_plan(
        model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    resolved = SimpleNamespace(
        manifest_source=lambda: {
            "kind": "local_hf",
            "id": "tiny",
            "revision": "local",
            "files": {"config.json": "sha256:" + "a" * 64},
            "gguf_sha256": None,
            "quantization": {
                "method": "gptq",
                "bits": 4,
                "group_size": 128,
                "symmetric": True,
                "dynamic_patterns": ["-:.*attn.*", "lm_head"],
            },
            "mtp_weights_present": True,
        }
    )
    (tmp_path / "out").mkdir(parents=True, exist_ok=True)
    return manifest.build_manifest(
        model,
        policy,
        plan,
        resolved,
        artifacts={
            "bmodel": str(tmp_path / "out" / "model.bmodel"),
            "tokenizer_gguf": str(tmp_path / "out" / "tokenizer.gguf"),
            "config_dir": None,
        },
        stages={
            "32768": {
                "status": "complete",
                "bmodel_bytes": 21_000_000_000,
                "bmodel_sha256": "sha256:" + "b" * 64,
                "reason": None,
            },
            "262144": {"status": "not_attempted", "reason": "disk budget"},
        },
        reference_section={
            "path": "/refs/qwen36.bmodel",
            "sha256": "sha256:" + "c" * 64,
            "bytes": 20_000_000_000,
            "scope": "architecture",
            "target_ctx": ctx,
            "reference_ctx": 131072,
            "capacity_checked": False,
            "base_model": True,
        },
        mtp_section={
            "declared": True,
            "num_hidden_layers": 1,
            "weights_present": True,
            "deferred": True,
            "reason": "upstream v1 rejects --mtp with --use_history_kv",
        },
    )


def test_hybrid_manifest_records_moe_hybrid_quant_and_stages(
    qwen36_model: info.ModelInfo, tmp_path: Path
) -> None:
    document = _hybrid_manifest(qwen36_model, tmp_path)
    model = document["model"]
    assert model["moe"] == {
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
    }
    assert len(model["layer_types"]) == 40
    assert model["linear_attention"]["conv_kernel_dim"] == 4
    assert model["mtp"]["declared"] is True
    assert model["mtp"]["weights_present"] is True
    assert model["mtp"]["deferred"] is True

    quant = document["quant"]
    assert quant["weight_bits"] == 4
    assert quant["group_size"] == 128
    assert quant["symmetric"] is True
    assert quant["source_method"] == "gptq"
    assert quant["mixed_precision"] is True

    kv = document["kv"]
    assert kv["layout"] == "hybrid_full_kv_and_linear_state"
    assert kv["full_attention_layers"] == 10
    assert kv["linear_attention_layers"] == 30
    assert kv["full_kv_bytes"] == 10 * 32768 * 2048
    assert kv["total_bytes"] == 10 * 32768 * 2048
    assert kv["linear_state_bytes"] > 0
    assert kv["combined_total_bytes"] == kv["total_bytes"] + kv["linear_state_bytes"]

    assert document["stages"]["32768"]["status"] == "complete"
    assert document["stages"]["262144"]["status"] == "not_attempted"
    assert document["reference"]["scope"] == "architecture"
    assert document["reference"]["capacity_checked"] is False
    assert document["reference"]["base_model"] is True


def test_hybrid_kv_layer_count_must_be_the_full_count(
    qwen36_model: info.ModelInfo, tmp_path: Path
) -> None:
    document = _hybrid_manifest(qwen36_model, tmp_path)
    kv = document["kv"]
    kv["n_layers"] = 11
    kv["total_bytes"] = 11 * kv["ctx"] * kv["bytes_per_token_per_layer"]
    kv["full_kv_bytes"] = kv["total_bytes"]
    kv["combined_total_bytes"] = kv["total_bytes"] + kv["linear_state_bytes"]
    with pytest.raises(ManifestError, match="full-attention layer count"):
        manifest.validate_manifest(document)


def test_incomplete_stage_requires_a_reason(
    qwen36_model: info.ModelInfo, tmp_path: Path
) -> None:
    document = _hybrid_manifest(qwen36_model, tmp_path)
    document["stages"]["262144"].pop("reason")
    with pytest.raises(ManifestError, match="262144"):
        manifest.validate_manifest(document)


def test_reference_section_requires_capacity_checked(
    qwen36_model: info.ModelInfo, tmp_path: Path
) -> None:
    document = _hybrid_manifest(qwen36_model, tmp_path)
    document["reference"].pop("capacity_checked")
    with pytest.raises(ManifestError, match="capacity_checked"):
        manifest.validate_manifest(document)


def test_hybrid_manifest_is_written_and_reloadable(
    qwen36_model: info.ModelInfo, tmp_path: Path
) -> None:
    document = _hybrid_manifest(qwen36_model, tmp_path)
    (tmp_path / "out" / "model.bmodel").write_bytes(b"bmodel")
    (tmp_path / "out" / "tokenizer.gguf").write_bytes(b"gguf")
    path = manifest.write_manifest(document, tmp_path / "out" / "manifest.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["manifest_version"] == 1
    assert loaded["kv"]["layout"] == "hybrid_full_kv_and_linear_state"
    assert loaded["model"]["layer_types"][3] == "full_attention"
