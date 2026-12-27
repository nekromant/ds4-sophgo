"""Structural comparison of a produced bmodel against a reference bmodel.

This is the hard M1 gate.  It is network- and device-free and operates only on
net names/shapes/dtypes parsed by ``compiler.inspect``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..compiler.inspect import NetSignature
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
            if target_tensor.shape != reference_tensor.shape:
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
        }


def _lm_head_mode(net: NetSignature, vocab_size: int) -> str:
    for output in net.outputs:
        if "token" in output.name.lower():
            return LM_HEAD_TOPK
        if output.shape and output.shape[-1] == 1:
            return LM_HEAD_TOPK
        if output.shape and output.shape[-1] == vocab_size:
            return LM_HEAD_LOGITS
    return "unknown"


def compare_structural(
    target: list[NetSignature],
    reference: list[NetSignature],
    profile: Qwen2Profile,
    *,
    target_memory_bytes: int | None = None,
    reference_memory_bytes: int | None = None,
    reference_degraded: bool = False,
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
    for net in reference:
        if classify_net(net.name) is None:
            warnings.append(f"reference contains ignored net {net.name!r}")

    for required in ("prefill_embedding", "decode_embedding", "lm_head"):
        if roles.get(required, 0) == 0:
            issues.append(f"target is missing required {required} net")
    for role in ("prefill_block", "decode_block"):
        count = roles.get(role, 0)
        if count != profile.n_layers:
            issues.append(
                f"target has {count} {role} nets; expected {profile.n_layers}"
            )
    if profile.history_kv:
        count = roles.get("prefill_history_block", 0)
        if count != profile.n_layers:
            issues.append(
                f"history KV is on but target has {count} prefill_history_block "
                f"nets; expected {profile.n_layers}"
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
    )
    _compare_role(
        "decode_embedding",
        "embedding_cache",
        target_by_name,
        reference_by_name,
        issues,
        warnings,
    )
    for layer in range(profile.n_layers):
        _compare_role(
            "prefill_block",
            f"block_{layer}",
            target_by_name,
            reference_by_name,
            issues,
            warnings,
        )
        _compare_role(
            "decode_block",
            f"block_cache_{layer}",
            target_by_name,
            reference_by_name,
            issues,
            warnings,
        )
        if profile.history_kv:
            _compare_role(
                "prefill_history_block",
                f"block_kv_{layer}",
                target_by_name,
                reference_by_name,
                issues,
                warnings,
            )

    memory: dict[str, Any] = {
        "target_device_bytes": target_memory_bytes,
        "reference_device_bytes": reference_memory_bytes,
    }
    if target_memory_bytes and reference_memory_bytes:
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

    return StructuralResult(
        status="fail" if issues else "pass",
        issues=tuple(issues),
        warnings=tuple(warnings),
        roles=roles,
        target_lm_head_mode=target_mode,
        reference_lm_head_mode=reference_mode,
        memory=memory,
        degraded=reference_degraded,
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
    _compare_tensor_maps(role, target, reference, issues, warnings)


__all__ = [
    "MEMORY_FAIL_FRACTION",
    "MEMORY_WARN_FRACTION",
    "StructuralResult",
    "compare_structural",
    "net_entry_from_signature",
    "net_seq_len",
]
