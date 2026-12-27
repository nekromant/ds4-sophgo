from __future__ import annotations

from dataclasses import replace

from bmodel_tools import info
from bmodel_tools.compare.structural import compare_structural, net_entry_from_signature
from bmodel_tools.compiler.inspect import NetSignature, TensorSignature
from bmodel_tools.compiler.recipe import Qwen2Profile


def _profile(history_kv: bool = False, n_layers: int = 2) -> Qwen2Profile:
    return Qwen2Profile(
        architecture="Qwen2ForCausalLM",
        model_type="qwen2",
        n_layers=n_layers,
        hidden_size=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=100,
        max_position_embeddings=32768,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        chip="bm1684x",
        quant="w4bf16",
        ctx=2048,
        chunk=2048,
        batch=1,
        num_device=1,
        num_core=64,
        history_kv=history_kv,
        validation=False,
    )


def _nets(profile: Qwen2Profile, *, legacy: bool = False) -> list[NetSignature]:
    plan = info.build_net_plan(
        info.ModelInfo(
            architecture=profile.architecture,
            model_type=profile.model_type,
            n_layers=profile.n_layers,
            hidden_size=profile.hidden_size,
            n_heads=profile.n_heads,
            n_kv_heads=profile.n_kv_heads,
            head_dim=profile.head_dim,
            intermediate_size=profile.intermediate_size,
            vocab_size=profile.vocab_size,
            max_position_embeddings=profile.max_position_embeddings,
            rope_theta=profile.rope_theta,
            tie_word_embeddings=profile.tie_word_embeddings,
        ),
        ctx=profile.ctx,
        chunk=profile.chunk,
        history_kv=profile.history_kv,
        include_sample_head=legacy,
    )
    return [
        NetSignature(
            name=spec.name,
            inputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.inputs),
            outputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.outputs),
        )
        for spec in plan.nets
    ]


def test_matching_inventory_passes() -> None:
    profile = _profile()
    result = compare_structural(_nets(profile), _nets(profile), profile)
    assert result.status == "pass"
    assert result.issues == ()
    assert result.target_lm_head_mode == "modern_topk"
    assert result.roles["prefill_block"] == 2


def test_missing_block_fails() -> None:
    profile = _profile()
    target = [net for net in _nets(profile) if net.name != "block_1"]
    result = compare_structural(target, _nets(profile), profile)
    assert result.status == "fail"
    assert any("prefill_block" in issue for issue in result.issues)


def test_wrong_kv_capacity_fails() -> None:
    profile = _profile()
    reference = _nets(profile)
    target = []
    for net in _nets(profile):
        if net.name == "block_cache_0":
            net = replace(
                net,
                inputs=tuple(
                    replace(tensor, shape=(1, 1024, 2, 16))
                    if tensor.name == "history_k"
                    else tensor
                    for tensor in net.inputs
                ),
            )
        target.append(net)
    result = compare_structural(target, reference, profile)
    assert result.status == "fail"
    assert any("history_k" in issue for issue in result.issues)


def test_unexpected_block_kv_fails_when_history_off() -> None:
    profile = _profile()
    target = _nets(profile)
    target.append(
        NetSignature(
            "block_kv_0",
            (TensorSignature("input_states", (1, 2048, 64), "bfloat16"),),
            (TensorSignature("output_states", (1, 2048, 64), "bfloat16"),),
        )
    )
    result = compare_structural(target, target, profile)
    assert result.status == "fail"
    assert any("prefill_history_block" in issue for issue in result.issues)


def test_legacy_vs_modern_lm_head_is_normalized_not_failed() -> None:
    profile = _profile()
    target = _nets(profile, legacy=False)
    reference = _nets(profile, legacy=True)
    result = compare_structural(target, reference, profile)
    assert result.status == "pass"
    assert result.target_lm_head_mode == "modern_topk"
    assert result.reference_lm_head_mode == "legacy_full_logits"
    assert any("lm_head mode differs" in warning for warning in result.warnings)


def test_cross_version_tensor_names_compare_by_position() -> None:
    profile = _profile()
    reference = []
    for net in _nets(profile):
        renamed = replace(
            net,
            inputs=tuple(
                replace(tensor, name=f"{tensor.name}.1") for tensor in net.inputs
            ),
            outputs=tuple(
                replace(tensor, name=f"{tensor.name}_out") for tensor in net.outputs
            ),
        )
        reference.append(renamed)
    result = compare_structural(_nets(profile), reference, profile)
    assert result.status == "pass"
    assert any("names differ" in warning for warning in result.warnings)


def test_legacy_target_requires_a_greedy_or_sample_head() -> None:
    profile = _profile()
    target = [
        net
        for net in _nets(profile, legacy=True)
        if net.name not in ("greedy_head", "sample_head")
    ]
    reference = _nets(profile, legacy=True)
    result = compare_structural(target, reference, profile)
    assert result.status == "fail"
    assert any("no greedy/sample head" in issue for issue in result.issues)


def test_memory_warning_and_failure_thresholds() -> None:
    profile = _profile()
    nets = _nets(profile)
    warned = compare_structural(
        nets,
        nets,
        profile,
        target_memory_bytes=1060,
        reference_memory_bytes=1000,
    )
    assert warned.status == "pass"
    assert any("device memory differs" in warning for warning in warned.warnings)

    failed = compare_structural(
        nets,
        nets,
        profile,
        target_memory_bytes=1200,
        reference_memory_bytes=1000,
    )
    assert failed.status == "fail"
    assert any("device memory differs" in issue for issue in failed.issues)


def test_dynamic_marker_mismatch_fails() -> None:
    profile = _profile()
    target = [replace(net, dynamic=True) for net in _nets(profile)]
    result = compare_structural(target, _nets(profile), profile)
    assert result.status == "fail"
    assert any("dynamic marker" in issue for issue in result.issues)


def test_unknown_target_net_fails() -> None:
    profile = _profile()
    target = _nets(profile)
    target.append(NetSignature("mystery", (), ()))
    result = compare_structural(target, _nets(profile), profile)
    assert result.status == "fail"
    assert any("unrecognized net" in issue for issue in result.issues)


def test_net_entry_from_signature_has_role_stage_and_seq_len() -> None:
    profile = _profile()
    decode = next(net for net in _nets(profile) if net.name == "block_cache_0")
    entry = net_entry_from_signature(
        decode,
        bmodel_sha256="sha256:" + "a" * 64,
        bmodel_bytes=123,
    )
    assert entry["role"] == "decode_block"
    assert entry["stage"] == "decode"
    assert entry["seq_len"] == 1
    assert entry["bmodel_bytes"] == 123
