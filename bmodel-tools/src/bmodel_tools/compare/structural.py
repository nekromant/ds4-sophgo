"""Structural comparison of a produced bmodel against a reference bmodel.

This is the hard M1 gate.  It is network- and device-free and operates only on
net names/shapes/dtypes parsed by ``compiler.inspect``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..compiler.inspect import NetSignature, TensorSignature
from ..compiler.recipe import (
    LM_HEAD_LOGITS,
    LM_HEAD_TOPK,
    Qwen2Profile,
    classify_net,
)
from ..errors import ComparisonError

_ROLE_STAGE = {
    "prefill_embedding": "prefill",
    "decode_embedding": "decode",
    "prefill_ple": "prefill",
    "decode_ple": "decode",
    "prefill_block": "prefill",
    "prefill_history_block": "prefill",
    "decode_block": "decode",
    "lm_head": "output",
    "sample_head": "output",
}
_LAYERED_ROLES = {
    "prefill_block": re.compile(r"^block_(\d+)$"),
    "decode_block": re.compile(r"^block_cache_(\d+)$"),
    "prefill_history_block": re.compile(r"^block_kv_(\d+)$"),
}
MEMORY_WARN_FRACTION = 0.05
MEMORY_FAIL_FRACTION = 0.10
_CAPACITY_TENSORS = ("history_k", "history_v", "attention_mask")
_FULL_ATTENTION = "full_attention"
_LINEAR_ATTENTION = "linear_attention"


def _shape_for_compare(tensor: TensorSignature, *, normalize_capacity: bool) -> tuple[int, ...]:
    shape = list(tensor.shape)
    # A leading batch-1 dimension on the MRoPE position tensor is accepted.
    if tensor.name == "position_ids" and len(shape) == 3 and shape[0] == 1:
        shape = shape[1:]
    if normalize_capacity:
        if tensor.name in ("history_k", "history_v") and len(shape) >= 2:
            shape[1] = 0
        elif tensor.name == "attention_mask" and len(shape) == 4:
            shape[-1] = 0
        elif tensor.name == "attention_mask" and len(shape) == 3:
            shape[-1] = 0
    return tuple(shape)


def _infer_layer_types(nets: list[NetSignature]) -> dict[int, str]:
    inferred: dict[int, str] = {}
    for net in nets:
        name = net.name
        if name.startswith("block_kv_"):
            suffix = name[len("block_kv_") :]
            if suffix.isdigit():
                inferred[int(suffix)] = _FULL_ATTENTION
            continue
        if not name.startswith("block_"):
            continue
        suffix = name[len("block_") :]
        if not suffix.isdigit():
            continue
        index = int(suffix)
        names = {tensor.name for tensor in net.inputs}
        if names & {"conv_state", "conv_states", "recurrent_state", "recurrent_states"}:
            inferred.setdefault(index, _LINEAR_ATTENTION)
        elif names & {"history_k", "history_v", "attention_mask"}:
            inferred.setdefault(index, _FULL_ATTENTION)
    return inferred


def _reference_context(nets: list[NetSignature]) -> int | None:
    contexts: list[int] = []
    for net in nets:
        for tensor in net.inputs:
            if tensor.name == "history_k" and len(tensor.shape) == 4:
                contexts.append(int(tensor.shape[1]))
            elif tensor.name == "attention_mask" and len(tensor.shape) == 4:
                contexts.append(max(0, int(tensor.shape[-1]) - 1))
    positive = [value for value in contexts if value > 0]
    return max(positive) if positive else None


@dataclass(frozen=True)
class StructuralResult:
    status: str
    issues: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    roles: dict[str, int] = field(default_factory=dict)
    target_lm_head_mode: str = ""
    reference_lm_head_mode: str = ""
    memory: dict[str, Any] = field(default_factory=dict)
    degraded: bool = False
    capacity_checked: bool = True
    reference_scope: str = "exact"
    target_ctx: int | None = None
    reference_ctx: int | None = None
    layer_types: tuple[str, ...] = ()
    reference_only: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
            "roles": dict(self.roles),
            "target_lm_head_mode": self.target_lm_head_mode,
            "reference_lm_head_mode": self.reference_lm_head_mode,
            "memory": dict(self.memory),
            "degraded": self.degraded,
            "capacity_checked": self.capacity_checked,
            "reference_scope": self.reference_scope,
            "target_ctx": self.target_ctx,
            "reference_ctx": self.reference_ctx,
            "layer_types": list(self.layer_types),
            "reference_only": list(self.reference_only),
        }


def net_seq_len(net: NetSignature, role: str) -> int:
    if role in ("decode_embedding", "decode_block"):
        return 1
    for tensor in net.inputs:
        if tensor.name == "input_states" and len(tensor.shape) >= 2:
            return int(tensor.shape[1])
        if tensor.name == "input_ids" and len(tensor.shape) >= 2:
            return int(tensor.shape[1])
    for tensor in net.outputs:
        if tensor.name in ("output_states", "input_states") and len(tensor.shape) >= 2:
            return int(tensor.shape[1])
    return 1


def net_entry_from_signature(
    net: NetSignature,
    *,
    role: str | None = None,
    bmodel_sha256: str | None = None,
    bmodel_bytes: int | None = None,
) -> dict[str, Any]:
    resolved_role = role or classify_net(net.name)
    if resolved_role is None:
        raise ComparisonError(f"cannot assign a manifest role to net {net.name!r}")
    stage = _ROLE_STAGE[resolved_role]
    entry: dict[str, Any] = {
        "name": net.name,
        "role": resolved_role,
        "stage": stage,
        "seq_len": net_seq_len(net, resolved_role),
        "inputs": [tensor.to_dict() for tensor in net.inputs],
        "outputs": [tensor.to_dict() for tensor in net.outputs],
    }
    if bmodel_sha256 is not None:
        entry["bmodel_sha256"] = bmodel_sha256
    if bmodel_bytes is not None:
        entry["bmodel_bytes"] = bmodel_bytes
    return entry


_ALIASES = {
    "key_cache": "k_cache",
    "value_cache": "v_cache",
    "token_ids": "token_id",
}


def _canonical_tensor_name(name: str, role: str) -> str:
    if role == "prefill_embedding" and name == "input_states":
        return "embedding"
    if role == "decode_embedding" and name == "input_states":
        return "embedding_cache"
    return _ALIASES.get(name, name)


def _compare_tensor_maps(
    role: str,
    target: NetSignature,
    reference: NetSignature,
    issues: list[str],
    warnings: list[str],
    *,
    normalize_capacity: bool = False,
) -> None:
    """Compare by position, not by compiler-generated tensor name.

    Reference bmodels may be built by a different upstream version whose
    generated names are ``out.1``/``hidden_states_Add``/``past_k_Add`` while the
    target uses ``embedding``/``output_states``/``k_cache``.  Names are reported
    as a warning; batch/sequence/hidden/KV-head/head-dim/capacity and dtype are
    compared exactly at each position.
    """

    for direction in ("inputs", "outputs"):
        target_tensors = getattr(target, direction)
        reference_tensors = getattr(reference, direction)
        if len(target_tensors) != len(reference_tensors):
            issues.append(
                f"{role} {target.name}: {direction} count {len(target_tensors)} != "
                f"reference {len(reference_tensors)}"
            )
            continue
        if not target_tensors:
            issues.append(f"{role} {target.name}: {direction} is empty")
            continue
        target_names = [_canonical_tensor_name(t.name, role) for t in target_tensors]
        reference_names = [_canonical_tensor_name(t.name, role) for t in reference_tensors]
        if target_names != reference_names:
            warnings.append(
                f"{role} {target.name}: {direction} names differ "
                f"(target={target_names}, reference={reference_names}); compared by position"
            )
        if target.dynamic or reference.dynamic:
            continue
        for index, (target_tensor, reference_tensor) in enumerate(
            zip(target_tensors, reference_tensors, strict=True)
        ):
            target_shape = _shape_for_compare(
                target_tensor, normalize_capacity=normalize_capacity
            )
            reference_shape = _shape_for_compare(
                reference_tensor, normalize_capacity=normalize_capacity
            )
            if target_shape != reference_shape:
                issues.append(
                    f"{role} {target.name}: {direction}[{index}] ({target_tensor.name!r}) "
                    f"shape {list(target_tensor.shape)} != reference "
                    f"{list(reference_tensor.shape)} ({reference_tensor.name!r})"
                )
            if target_tensor.dtype != reference_tensor.dtype:
                issues.append(
                    f"{role} {target.name}: {direction}[{index}] ({target_tensor.name!r}) "
                    f"dtype {target_tensor.dtype} != reference {reference_tensor.dtype} "
                    f"({reference_tensor.name!r})"
                )


def _lm_head_mode(net: NetSignature, vocab_size: int) -> str:
    for output in net.outputs:
        if "token" in output.name.lower():
            return LM_HEAD_TOPK
        if output.shape and output.shape[-1] == 1:
            return LM_HEAD_TOPK
        if output.shape and output.shape[-1] == vocab_size:
            return LM_HEAD_LOGITS
    return "unknown"


def _expected_layer_types(profile: Qwen2Profile) -> tuple[str, ...]:
    if profile.layer_types:
        return tuple(profile.layer_types)
    return (_FULL_ATTENTION,) * profile.n_layers


def compare_structural(
    target: list[NetSignature],
    reference: list[NetSignature],
    profile: Qwen2Profile,
    *,
    target_memory_bytes: int | None = None,
    reference_memory_bytes: int | None = None,
    reference_degraded: bool = False,
    target_ctx: int | None = None,
    reference_ctx: int | None = None,
    reference_base_model: bool | None = None,
) -> StructuralResult:
    issues: list[str] = []
    warnings: list[str] = []
    roles: dict[str, int] = {}

    target_by_name = {net.name: net for net in target}
    reference_by_name = {net.name: net for net in reference}

    for net in target:
        role = classify_net(net.name)
        if role is None:
            issues.append(f"target contains unrecognized net {net.name!r}")
        else:
            roles[role] = roles.get(role, 0) + 1
    reference_only: list[str] = []
    for net in reference:
        if classify_net(net.name) is not None:
            continue
        name = str(net.name)
        if name == "vit":
            if "vit" not in reference_only:
                reference_only.append("vit")
            warnings.append(
                "reference contains a vision tower (vit); the LLM-only target omits "
                "vision as a non-goal, recorded as reference_only"
            )
        elif re.fullmatch(r"block_cache_\d+_\d+", name):
            if name not in reference_only:
                reference_only.append(name)
            warnings.append(
                f"reference contains staged decode net {name}; the target uses one "
                "decode net per layer (reference_only, not a failure)"
            )
        elif name.startswith("block_verify_"):
            if name not in reference_only:
                reference_only.append(name)
            warnings.append(
                f"reference contains MTP verification net {name}; MTP is deferred and "
                "the net is reference_only"
            )
        else:
            warnings.append(f"reference contains ignored net {name!r}")

    expected_types = _expected_layer_types(profile)
    hybrid = bool(profile.layer_types)
    expected_full = [
        index for index, value in enumerate(expected_types) if value == _FULL_ATTENTION
    ]
    expected_linear = [
        index for index, value in enumerate(expected_types) if value == _LINEAR_ATTENTION
    ]

    for required in ("prefill_embedding", "decode_embedding", "lm_head"):
        if roles.get(required, 0) == 0:
            issues.append(f"target is missing required {required} net")
    for role in ("prefill_block", "decode_block"):
        count = roles.get(role, 0)
        if count != profile.n_layers:
            issues.append(f"target has {count} {role} nets; expected {profile.n_layers}")

    # Infer and check the per-layer attention pattern from the target signatures.
    target_types = _infer_layer_types(target)
    target_layer_types = tuple(
        target_types.get(index, expected_types[index] if index < len(expected_types) else "")
        for index in range(profile.n_layers)
    )
    for index in range(profile.n_layers):
        expected = expected_types[index] if index < len(expected_types) else _FULL_ATTENTION
        observed = target_types.get(index)
        if observed is not None and observed != expected:
            issues.append(
                f"target layer {index} is {observed} but the resolved policy expects {expected}"
            )
    if profile.history_kv:
        count = roles.get("prefill_history_block", 0)
        if hybrid:
            expected_count = len(expected_full)
        else:
            expected_count = profile.n_layers
        if count != expected_count:
            issues.append(
                f"history KV is on but target has {count} prefill_history_block nets; "
                f"expected {expected_count}"
            )
        for index in expected_linear:
            if f"block_kv_{index}" in target_by_name:
                issues.append(
                    f"target linear-attention layer {index} must not have block_kv_{index}"
                )
    elif roles.get("prefill_history_block", 0):
        issues.append("history KV is off but target contains prefill_history_block nets")

    # Reference must expose the same layer inventory.  Reference-only greedy or
    # sample heads are allowed when the target uses a top-k lm_head.
    reference_roles: dict[str, int] = {}
    for net in reference:
        role = classify_net(net.name)
        if role is not None:
            reference_roles[role] = reference_roles.get(role, 0) + 1
    for required in ("prefill_embedding", "decode_embedding"):
        if reference_roles.get(required, 0) == 0:
            warnings.append(f"reference is missing {required}; inventory check degraded")
    for role in ("prefill_block", "decode_block"):
        if reference_roles.get(role, 0) != profile.n_layers:
            warnings.append(
                f"reference has {reference_roles.get(role, 0)} {role} nets; "
                f"expected {profile.n_layers}"
            )
    if not profile.history_kv and reference_roles.get("prefill_history_block", 0):
        issues.append(
            "target has history KV off but the reference contains prefill_history_block nets"
        )
    if profile.is_qwen4:
        reference_ple = reference_roles.get("prefill_ple", 0) + reference_roles.get(
            "decode_ple", 0
        )
        reference_wide = any(
            any(
                tensor.name == "input_states"
                and len(tensor.shape) == 3
                and tensor.shape[-1] >= 8192
                for tensor in net.inputs
            )
            for net in reference
            if net.name.startswith("block_")
        )
        if reference_ple == 0 and not reference_wide:
            issues.append(
                "the supplied reference is not a Qwen4 bmodel (no PLE nets and no "
                "8192-wide block contract); a Qwen3.6 or other architecture cannot "
                "be used as a Qwen4 reference"
            )

    # Cross-context references are architecture-scoped: capacity dimensions are
    # masked and the difference is recorded rather than failed.
    resolved_target_ctx = int(target_ctx or profile.ctx)
    resolved_reference_ctx = int(
        reference_ctx or _reference_context(reference) or resolved_target_ctx
    )
    capacity_checked = resolved_target_ctx == resolved_reference_ctx
    scope = "exact" if capacity_checked else "architecture"
    if not capacity_checked:
        warnings.append(
            f"reference context {resolved_reference_ctx} differs from target context "
            f"{resolved_target_ctx}; capacity_checked=false, reference.scope=architecture"
        )

    # Compare the layer-type pattern with the reference when it is visible.
    reference_types = _infer_layer_types(reference)
    if reference_types and target_types:
        reference_pattern = tuple(
            reference_types.get(index, "") for index in range(profile.n_layers)
        )
        target_pattern = tuple(
            target_types.get(index, "") for index in range(profile.n_layers)
        )
        if reference_pattern != target_pattern:
            warnings.append(
                "reference layer-type pattern differs from the target "
                f"(target={list(target_pattern)}, reference={list(reference_pattern)}); "
                "compared by role/semantics"
            )

    target_lm = target_by_name.get("lm_head")
    reference_lm = reference_by_name.get("lm_head")
    target_mode = _lm_head_mode(target_lm, profile.vocab_size) if target_lm else "missing"
    reference_mode = (
        _lm_head_mode(reference_lm, profile.vocab_size) if reference_lm else "missing"
    )
    if target_lm is None:
        issues.append("target is missing lm_head")
    if reference_lm is None:
        warnings.append("reference is missing lm_head; cannot compare output head")
    if target_lm is not None and reference_lm is not None:
        if target_mode != reference_mode:
            # Semantic normalization: top-k vs full logits is reported, not a
            # shape failure, because both are valid output-head contracts.
            warnings.append(
                f"lm_head mode differs: target={target_mode}, reference={reference_mode}; "
                "compared by role/semantics"
            )
        else:
            _compare_output_contract(target_lm, reference_lm, issues)
    if target_mode == LM_HEAD_LOGITS and roles.get("sample_head", 0) == 0:
        issues.append(
            "target uses full logits but has no greedy/sample head for token selection"
        )
    if target_mode == LM_HEAD_TOPK and reference_mode == LM_HEAD_LOGITS:
        warnings.append(
            "target uses a top-k lm_head while the reference exposes full logits plus "
            "a greedy/sample head; allowed by semantic normalization"
        )

    _compare_role(
        "prefill_embedding",
        "embedding",
        target_by_name,
        reference_by_name,
        issues,
        warnings,
        normalize_capacity=not capacity_checked,
    )
    _compare_role(
        "decode_embedding",
        "embedding_cache",
        target_by_name,
        reference_by_name,
        issues,
        warnings,
        normalize_capacity=not capacity_checked,
    )
    if profile.is_qwen4:
        _compare_role(
            "prefill_ple",
            "ple_1",
            target_by_name,
            reference_by_name,
            issues,
            warnings,
            normalize_capacity=not capacity_checked,
        )
        _compare_role(
            "decode_ple",
            "ple_cache_1",
            target_by_name,
            reference_by_name,
            issues,
            warnings,
            normalize_capacity=not capacity_checked,
        )
    for layer in range(profile.n_layers):
        _compare_role(
            "prefill_block",
            f"block_{layer}",
            target_by_name,
            reference_by_name,
            issues,
            warnings,
            normalize_capacity=not capacity_checked,
        )
        _compare_role(
            "decode_block",
            f"block_cache_{layer}",
            target_by_name,
            reference_by_name,
            issues,
            warnings,
            normalize_capacity=not capacity_checked,
        )
        if profile.history_kv:
            layer_is_full = (
                expected_types[layer] == _FULL_ATTENTION
                if layer < len(expected_types)
                else True
            )
            if not hybrid or layer_is_full:
                _compare_role(
                    "prefill_history_block",
                    f"block_kv_{layer}",
                    target_by_name,
                    reference_by_name,
                    issues,
                    warnings,
                    normalize_capacity=not capacity_checked,
                )

    memory: dict[str, Any] = {
        "target_device_bytes": target_memory_bytes,
        "reference_device_bytes": reference_memory_bytes,
        "capacity_checked": capacity_checked,
    }
    if capacity_checked and target_memory_bytes and reference_memory_bytes:
        delta = abs(target_memory_bytes - reference_memory_bytes) / reference_memory_bytes
        memory["delta_fraction"] = delta
        if delta > MEMORY_FAIL_FRACTION:
            issues.append(
                f"device memory differs by {delta:.1%} (> {MEMORY_FAIL_FRACTION:.0%})"
            )
        elif delta > MEMORY_WARN_FRACTION:
            warnings.append(
                f"device memory differs by {delta:.1%} (> {MEMORY_WARN_FRACTION:.0%})"
            )
    elif not capacity_checked and target_memory_bytes and reference_memory_bytes:
        warnings.append(
            "device memory comparison is exact-context only; cross-context memory "
            "differences are reported but not gated"
        )
        memory["delta_fraction"] = abs(
            target_memory_bytes - reference_memory_bytes
        ) / reference_memory_bytes

    if reference_base_model:
        warnings.append(
            "the public reference is a base-model build; comparison is architecture "
            "parity, not weight identity, and no numeric claim is made"
        )
    if profile.is_qwen4:
        warnings.append(
            "Qwen4 QSA is a dense-prefix approximation (qsa.exact=false); dense "
            "attention is exact only up to the 2048-token budget. Indexer weights "
            "are not included and no Qwen4 parity/KLD claim is made."
        )

    return StructuralResult(
        status="fail" if issues else "pass",
        issues=tuple(issues),
        warnings=tuple(warnings),
        roles=roles,
        target_lm_head_mode=target_mode,
        reference_lm_head_mode=reference_mode,
        memory=memory,
        degraded=reference_degraded,
        capacity_checked=capacity_checked,
        reference_scope=scope,
        target_ctx=resolved_target_ctx,
        reference_ctx=resolved_reference_ctx,
        layer_types=target_layer_types,
        reference_only=tuple(reference_only),
    )


def _compare_output_contract(
    target: NetSignature,
    reference: NetSignature,
    issues: list[str],
) -> None:
    if not target.outputs:
        issues.append("lm_head has no outputs")
        return
    if not reference.outputs:
        issues.append("reference lm_head has no outputs")
        return
    target_output = target.outputs[0]
    reference_output = reference.outputs[0]
    if target.dynamic or reference.dynamic:
        return
    if target_output.shape != reference_output.shape:
        # Already normalized above for a genuine mode mismatch; only fail when
        # the modes agree but the dimensions do not.
        issues.append(
            f"lm_head output shape {list(target_output.shape)} != reference "
            f"{list(reference_output.shape)}"
        )


def _compare_role(
    role: str,
    name: str,
    target_by_name: dict[str, NetSignature],
    reference_by_name: dict[str, NetSignature],
    issues: list[str],
    warnings: list[str],
    *,
    normalize_capacity: bool = False,
) -> None:
    target = target_by_name.get(name)
    reference = reference_by_name.get(name)
    if target is None:
        return  # missing target already reported by the role counts
    if reference is None:
        issues.append(f"reference is missing {name!r} required for structural comparison")
        return
    if bool(target.dynamic) != bool(reference.dynamic):
        issues.append(
            f"{name}: dynamic marker target={target.dynamic} reference={reference.dynamic}"
        )
        return
    _compare_tensor_maps(
        role,
        target,
        reference,
        issues,
        warnings,
        normalize_capacity=normalize_capacity,
    )


__all__ = [
    "MEMORY_FAIL_FRACTION",
    "MEMORY_WARN_FRACTION",
    "StructuralResult",
    "compare_structural",
    "net_entry_from_signature",
    "net_seq_len",
]
