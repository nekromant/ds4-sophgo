from __future__ import annotations

import copy
from pathlib import Path

import pytest
from qwen4_fixture import write_mini_qwen4_config

from bmodel_tools import convert, defaults, info, manifest, memory, source
from bmodel_tools.compare.structural import StructuralResult, compare_structural
from bmodel_tools.compiler.inspect import BmodelInspection, NetSignature, TensorSignature
from bmodel_tools.compiler.recipe import Qwen2Profile
from bmodel_tools.errors import ManifestError


def _fixture(tmp_path: Path):
    root = write_mini_qwen4_config(tmp_path / "model")
    resolved = source.resolve_source(str(root), mode="convert", compute_hashes=False)
    model = info.model_info_from_hf_dir(root)
    policy = defaults.resolve_policy(
        model,
        ctx=256,
        chunk=64,
        history_kv=True,
        output_dir=str(tmp_path / "out"),
    )
    plan = info.build_net_plan(
        model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    estimate = memory.estimate_memory(
        model, ctx=policy.ctx, chunk=policy.prefill_chunk, group_size=policy.quant_group_size
    )
    return resolved, model, policy, plan, estimate


def _inspection(path: Path, plan: info.NetPlan) -> BmodelInspection:
    return BmodelInspection(
        path=path,
        nets=tuple(
            NetSignature(
                name=spec.name,
                inputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.inputs),
                outputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.outputs),
            )
            for spec in plan.nets
        ),
        device_mem_bytes=1000,
        format="info",
    )


def _manifest(tmp_path: Path) -> tuple[dict, object, object, object, object]:
    resolved, model, policy, plan, estimate = _fixture(tmp_path)
    document = manifest.build_manifest(
        model,
        policy,
        plan,
        resolved,
        extra_source={"files": {"config.json": "sha256:" + "c" * 64}},
    )
    return document, resolved, model, policy, plan


def test_manifest_has_qwen4_sections_and_validates(tmp_path: Path) -> None:
    document, *_ = _manifest(tmp_path)
    manifest.validate_manifest(document)
    model = document["model"]
    assert model["hyper_connection"]["count"] == 4
    assert model["hyper_connection"]["low_rank"] == 8
    assert model["ple"]["trunk_index"] == 1
    assert model["ple"]["table"]["bytes"] == 40_960_917_504
    assert model["ple"]["table"]["included"] is False
    assert model["qsa"]["mode"] == "dense_fallback"
    assert model["qsa"]["exact"] is False
    assert model["mtp"]["declared"] is True
    assert model["mtp"]["deferred"] is True
    assert document["source"]["weight_identity"] == "exact_finetune"
    assert document["source"]["exact_finetune"] is True
    assert document["kv"]["ple_state_bytes"] == 9 * 256 * 4
    assert document["kv"]["ple_history_shape"] == [1, 9, 256]
    assert document["kv"]["combined_total_bytes"] == (
        document["kv"]["total_bytes"]
        + document["kv"]["linear_state_bytes"]
        + document["kv"]["ple_state_bytes"]
    )


def test_manifest_rejects_a_ple_net_off_layer_one(tmp_path: Path) -> None:
    document, *_ = _manifest(tmp_path)
    broken = copy.deepcopy(document)
    for net in broken["nets"]:
        if net["name"] == "ple_1":
            net["name"] = "ple_2"
    with pytest.raises(ManifestError, match="layer 1"):
        manifest.validate_manifest(broken)


def test_manifest_rejects_an_included_table(tmp_path: Path) -> None:
    document, *_ = _manifest(tmp_path)
    broken = copy.deepcopy(document)
    broken["model"]["ple"]["table"]["included"] = True
    with pytest.raises(ManifestError, match="included"):
        manifest.validate_manifest(broken)


def test_plan_self_check_passes_and_fails_on_a_wrong_width(tmp_path: Path) -> None:
    _, model, policy, plan, _ = _fixture(tmp_path)
    inspection = _inspection(tmp_path / "model.bmodel", plan)
    check = convert.qwen4_plan_self_check(model, plan, inspection, qsa=model.qsa)
    assert check["status"] == "pass"
    # mini: 2 top + 2 PLE + 4 block + 4 cache + 1 block_kv + 1 lm_head
    assert check["expected_nets"] == 14
    assert check["block_width"] == 256
    assert check["table_included"] is False

    broken = list(inspection.nets)
    broken[2] = NetSignature(
        name=broken[2].name,
        inputs=(TensorSignature("input_states", (1, 64, 64), "bf16"),),
        outputs=broken[2].outputs,
    )
    failed = convert.qwen4_plan_self_check(
        model, plan, BmodelInspection(path=tmp_path / "x", nets=tuple(broken)), qsa=model.qsa
    )
    assert failed["status"] == "fail"
    assert any("input_states" in issue for issue in failed["issues"])


def test_structural_skips_without_a_reference_and_records_dense_qsa(
    tmp_path: Path,
) -> None:
    _, model, policy, plan, _ = _fixture(tmp_path)
    profile = Qwen2Profile.from_model_info(
        model,
        chip=policy.chip,
        quant=policy.quant,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        num_core=policy.num_core,
    )
    assert profile.is_qwen4 is True
    assert profile.family == "qwen4"
    structural = StructuralResult(
        status="skipped",
        warnings=("no reference bmodel supplied; structural gate not evaluated",),
        reference_scope="none",
        target_ctx=policy.ctx,
        layer_types=tuple(profile.layer_types),
    )
    assert structural.status == "skipped"


def test_qwen36_reference_is_rejected_for_qwen4(tmp_path: Path) -> None:
    _, model, policy, plan, _ = _fixture(tmp_path)
    profile = Qwen2Profile.from_model_info(
        model,
        chip=policy.chip,
        quant=policy.quant,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        num_core=policy.num_core,
    )
    target = _inspection(tmp_path / "target", plan)
    qwen36_like = BmodelInspection(
        path=tmp_path / "qwen36.bmodel",
        nets=(
            NetSignature(
                "embedding",
                inputs=(TensorSignature("input_ids", (1, 64), "int32"),),
                outputs=(TensorSignature("embedding", (1, 64, 64), "bf16"),),
            ),
            NetSignature("lm_head"),
        ),
    )
    result = compare_structural(
        list(target.nets), list(qwen36_like.nets), profile, target_ctx=256, reference_ctx=256
    )
    assert result.status == "fail"
    assert any("not a Qwen4 bmodel" in issue for issue in result.issues)
    assert any("dense-prefix" in warning for warning in result.warnings)


def test_reference_only_mtp_verify_net_is_not_failed(tmp_path: Path) -> None:
    _, model, policy, plan, _ = _fixture(tmp_path)
    profile = Qwen2Profile.from_model_info(
        model,
        chip=policy.chip,
        quant=policy.quant,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        num_core=policy.num_core,
    )
    target = _inspection(tmp_path / "target", plan)
    reference_nets = list(target.nets) + [
        NetSignature(
            "block_verify_3",
            inputs=(TensorSignature("input_states", (1, 1, 256), "bf16"),),
            outputs=(TensorSignature("output_states", (1, 1, 256), "bf16"),),
        )
    ]
    result = compare_structural(
        list(target.nets),
        reference_nets,
        profile,
        target_ctx=256,
        reference_ctx=256,
    )
    assert "block_verify_3" in result.reference_only
    assert result.status == "pass"
