"""Qwen2.5-1.5B target profile, reference inspection, and deploy recipe.

The recipe is evidence-based: the reference bmodel is inspected first, and the
``lm_head`` mode, dynamic flag, layer-group flag, and address modes are derived
from that inspection plus the pinned upstream ``tpu_mlir==1.31`` flag set.  No
compiler binary is invoked here.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..info import ModelInfo
from .inspect import BmodelInspection, NetSignature

PINNED_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PINNED_DIMENSIONS: dict[str, Any] = {
    "n_layers": 28,
    "hidden_size": 1536,
    "n_heads": 12,
    "n_kv_heads": 2,
    "head_dim": 128,
    "intermediate_size": 8960,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "rope_theta": 1_000_000.0,
}

LM_HEAD_TOPK = "modern_topk"
LM_HEAD_LOGITS = "legacy_full_logits"
LM_HEAD_UNKNOWN = "unknown"

EMBEDDING = "embedding"
EMBEDDING_CACHE = "embedding_cache"
PLE = "ple_{i}"
PLE_CACHE = "ple_cache_{i}"
PLE_LAYER = 1
LM_HEAD = "lm_head"
GREEDY_HEAD = "greedy_head"
SAMPLE_HEAD = "sample_head"
BLOCK = "block_{i}"
BLOCK_CACHE = "block_cache_{i}"
BLOCK_KV = "block_kv_{i}"

ROLE_PREFILL_EMBEDDING = "prefill_embedding"
ROLE_DECODE_EMBEDDING = "decode_embedding"
ROLE_PREFILL_PLE = "prefill_ple"
ROLE_DECODE_PLE = "decode_ple"
ROLE_PREFILL_BLOCK = "prefill_block"
ROLE_PREFILL_HISTORY_BLOCK = "prefill_history_block"
ROLE_DECODE_BLOCK = "decode_block"
ROLE_LM_HEAD = "lm_head"
ROLE_SAMPLE_HEAD = "sample_head"


@dataclass(frozen=True)
class Qwen2Profile:
    architecture: str
    model_type: str
    n_layers: int
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    chip: str
    quant: str
    ctx: int
    chunk: int
    batch: int
    num_device: int
    num_core: int
    history_kv: bool
    validation: bool
    source_kind: str = "hf"
    quant_group_size: int = 64
    quant_symmetric: bool = False
    layer_types: tuple[str, ...] = ()
    moe: dict[str, Any] | None = None
    linear_attention: dict[str, Any] | None = None
    mtp: dict[str, Any] | None = None
    partial_rotary_factor: float = 1.0
    mrope_section: tuple[int, ...] = ()
    mask_size: int | None = None
    hyper_connection: dict[str, Any] | None = None
    ple: dict[str, Any] | None = None
    qsa: dict[str, Any] | None = None
    family: str = "qwen2"

    @property
    def is_qwen4(self) -> bool:
        return self.family == "qwen4" or self.model_type in (
            "qwen4_moe",
            "qwen4_moe_text",
            "qwen4exp",
        )

    @classmethod
    def from_model_info(
        cls,
        model: ModelInfo,
        *,
        chip: str,
        quant: str,
        ctx: int,
        chunk: int,
        batch: int = 1,
        num_device: int = 1,
        num_core: int = 1,
        history_kv: bool = False,
        validation: bool = False,
        rms_norm_eps: float = 1e-6,
        source_kind: str = "hf",
        quant_group_size: int | None = None,
        quant_symmetric: bool | None = None,
        mtp_weights_present: bool | None = None,
    ) -> Qwen2Profile:
        from ..info import mask_size_for_chip

        hybrid = bool(getattr(model, "layer_types", ()))
        qwen4 = bool(getattr(model, "is_qwen4", False))
        group_size = (
            int(quant_group_size)
            if quant_group_size is not None
            else (128 if hybrid else 64)
        )
        moe = None
        if bool(getattr(model, "is_moe", False)):
            moe = {
                "num_experts": int(model.num_experts),
                "num_experts_per_tok": int(model.num_experts_per_tok),
                "moe_intermediate_size": int(model.moe_intermediate_size),
                "shared_expert_intermediate_size": int(
                    model.shared_expert_intermediate_size
                ),
            }
        mtp = None
        if hybrid:
            mtp = {
                "declared": int(getattr(model, "mtp_num_hidden_layers", 0)) >= 1,
                "num_hidden_layers": int(getattr(model, "mtp_num_hidden_layers", 0)),
                "weights_present": mtp_weights_present,
                "deferred": bool(history_kv),
                "reason": (
                    (
                        "M3 Qwen4 graph does not implement MTP; upstream v1 also "
                        "rejects MTP with history KV"
                    )
                    if qwen4
                    else "upstream tpu_mlir==1.31 rejects --mtp together with --use_history_kv"
                    if history_kv
                    else None
                ),
            }
            if qwen4:
                mtp["deferred"] = True
        return cls(
            architecture=model.architecture,
            model_type=model.model_type,
            n_layers=model.n_layers,
            hidden_size=model.hidden_size,
            n_heads=model.n_heads,
            n_kv_heads=model.n_kv_heads,
            head_dim=model.head_dim,
            intermediate_size=model.intermediate_size,
            vocab_size=model.vocab_size,
            max_position_embeddings=model.max_position_embeddings,
            rope_theta=model.rope_theta,
            rms_norm_eps=rms_norm_eps,
            tie_word_embeddings=model.tie_word_embeddings,
            chip=chip,
            quant=quant,
            ctx=ctx,
            chunk=chunk,
            batch=batch,
            num_device=num_device,
            num_core=num_core,
            history_kv=history_kv,
            validation=validation,
            source_kind=source_kind,
            quant_group_size=group_size,
            quant_symmetric=(
                bool(quant_symmetric) if quant_symmetric is not None else False
            ),
            layer_types=tuple(getattr(model, "layer_types", ()) or ()),
            moe=moe,
            linear_attention=(
                dict(model.linear_attention) if getattr(model, "linear_attention", None) else None
            ),
            mtp=mtp,
            partial_rotary_factor=float(getattr(model, "partial_rotary_factor", 1.0)),
            mrope_section=tuple(getattr(model, "mrope_section", ()) or ()),
            mask_size=mask_size_for_chip(chip) if hybrid else None,
            hyper_connection=(
                dict(model.hyper_connection)
                if getattr(model, "hyper_connection", None)
                else None
            ),
            ple=dict(model.ple) if getattr(model, "ple", None) else None,
            qsa=dict(model.qsa) if getattr(model, "qsa", None) else None,
            family="qwen4" if qwen4 else "qwen2",
        )

    @property
    def is_hybrid(self) -> bool:
        return bool(self.layer_types)

    def layer_type(self, index: int) -> str:
        if not self.layer_types:
            return "full_attention"
        return self.layer_types[index]

    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(
            index
            for index in range(self.n_layers)
            if self.layer_type(index) == "full_attention"
        )

    def matches_pinned_target(self) -> bool:
        return all(getattr(self, key) == value for key, value in PINNED_DIMENSIONS.items())

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "architecture": self.architecture,
            "model_type": self.model_type,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.rms_norm_eps,
            "tie_word_embeddings": self.tie_word_embeddings,
            "chip": self.chip,
            "quant": self.quant,
            "ctx": self.ctx,
            "chunk": self.chunk,
            "batch": self.batch,
            "num_device": self.num_device,
            "num_core": self.num_core,
            "history_kv": self.history_kv,
            "validation": self.validation,
        }
        if self.is_hybrid or self.source_kind != "hf" or self.quant_group_size != 64:
            payload.update(
                {
                    "source_kind": self.source_kind,
                    "quant_group_size": self.quant_group_size,
                    "quant_symmetric": self.quant_symmetric,
                }
            )
        if self.layer_types:
            payload["layer_types"] = list(self.layer_types)
        if self.moe is not None:
            payload["moe"] = dict(self.moe)
        if self.linear_attention is not None:
            payload["linear_attention"] = dict(self.linear_attention)
        if self.hyper_connection is not None:
            payload["hyper_connection"] = dict(self.hyper_connection)
        if self.ple is not None:
            payload["ple"] = dict(self.ple)
        if self.qsa is not None:
            payload["qsa"] = dict(self.qsa)
        if self.family != "qwen2":
            payload["family"] = self.family
        if self.mtp is not None:
            payload["mtp"] = dict(self.mtp)
        if self.mask_size is not None:
            payload["mask_size"] = self.mask_size
        if self.partial_rotary_factor != 1.0:
            payload["partial_rotary_factor"] = self.partial_rotary_factor
        if self.mrope_section:
            payload["mrope_section"] = list(self.mrope_section)
        return payload


def classify_net(name: str) -> str | None:
    if name == EMBEDDING:
        return ROLE_PREFILL_EMBEDDING
    if name == EMBEDDING_CACHE:
        return ROLE_DECODE_EMBEDDING
    if name == LM_HEAD:
        return ROLE_LM_HEAD
    if re.fullmatch(r"ple_\d+", name):
        return ROLE_PREFILL_PLE
    if re.fullmatch(r"ple_cache_\d+", name):
        return ROLE_DECODE_PLE
    if name in (GREEDY_HEAD, SAMPLE_HEAD, "penalty_sample_head"):
        return ROLE_SAMPLE_HEAD
    if re.fullmatch(r"block_kv_\d+", name):
        return ROLE_PREFILL_HISTORY_BLOCK
    if re.fullmatch(r"block_cache_\d+", name):
        return ROLE_DECODE_BLOCK
    if re.fullmatch(r"block_\d+", name):
        return ROLE_PREFILL_BLOCK
    # MTP verification nets and staged decode-chunk variants are reference-only
    # for M2; they are recorded rather than planned or failed.
    return None


LINEAR_STATE_INPUTS = ("conv_state", "conv_states", "recurrent_state", "recurrent_states")
FULL_STATE_INPUTS = ("history_k", "history_v", "attention_mask")


def infer_layer_type(net: Any) -> str | None:
    """Infer full vs linear attention from a net's state inputs.

    ``block_kv`` is full-attention only.  A ``block``/``block_cache`` with
    conv/recurrent state is linear; one with history K/V or an attention mask is
    full.
    """

    names = {tensor.name for tensor in getattr(net, "inputs", ())}
    if str(getattr(net, "name", "")).startswith("block_kv_"):
        return "full_attention"
    if names & set(LINEAR_STATE_INPUTS):
        return "linear_attention"
    if names & set(FULL_STATE_INPUTS):
        return "full_attention"
    return None


def classify_net_signature(net: Any) -> str | None:
    role = classify_net(str(getattr(net, "name", "")))
    if role is not None:
        return role
    return None


def _lm_head_mode(net: NetSignature, vocab_size: int) -> str:
    if not net.outputs:
        return LM_HEAD_UNKNOWN
    for output in net.outputs:
        if "token" in output.name.lower():
            return LM_HEAD_TOPK
        if output.shape and output.shape[-1] == 1:
            return LM_HEAD_TOPK
        if output.shape and output.shape[-1] == vocab_size:
            return LM_HEAD_LOGITS
    return LM_HEAD_UNKNOWN


@dataclass(frozen=True)
class ReferenceProfile:
    path: str | None
    sha256: str | None
    bytes: int | None
    nets: tuple[NetSignature, ...] = field(default_factory=tuple)
    lm_head_mode: str = LM_HEAD_UNKNOWN
    has_greedy_head: bool = False
    has_sample_head: bool = False
    dynamic: bool = False
    addr_modes: dict[str, str | None] = field(default_factory=dict)
    device_mem_bytes: int | None = None
    weight_mem_bytes: int | None = None
    format: str = "info"
    degraded: bool = False
    context: int | None = None
    layer_types: tuple[str, ...] = ()
    base_model: bool | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(net.name for net in self.nets)

    def count_role(self, role: str) -> int:
        return sum(1 for net in self.nets if classify_net(net.name) == role)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "format": self.format,
            "degraded": self.degraded,
            "nets": [net.to_dict() for net in self.nets],
            "lm_head_mode": self.lm_head_mode,
            "has_greedy_head": self.has_greedy_head,
            "has_sample_head": self.has_sample_head,
            "dynamic": self.dynamic,
            "addr_modes": dict(self.addr_modes),
            "device_mem_bytes": self.device_mem_bytes,
            "weight_mem_bytes": self.weight_mem_bytes,
            "context": self.context,
            "layer_types": list(self.layer_types),
            "base_model": self.base_model,
        }


def _reference_context(inspection: BmodelInspection) -> int | None:
    contexts: list[int] = []
    for net in inspection.nets:
        for tensor in net.inputs:
            if tensor.name == "history_k" and len(tensor.shape) == 4:
                contexts.append(int(tensor.shape[1]))
            if tensor.name == "attention_mask" and len(tensor.shape) == 4:
                contexts.append(max(0, int(tensor.shape[3]) - 1))
    positive = [value for value in contexts if value > 0]
    return max(positive) if positive else None


def _reference_layer_types(inspection: BmodelInspection) -> tuple[str, ...]:
    inferred: dict[int, str] = {}
    for net in inspection.nets:
        name = str(net.name)
        match = None
        for prefix in ("block_cache_", "block_kv_", "block_"):
            if name.startswith(prefix):
                suffix = name[len(prefix) :]
                if suffix.isdigit():
                    match = (prefix, int(suffix))
                    break
        if match is None:
            continue
        prefix, index = match
        if prefix == "block_kv_":
            inferred[index] = "full_attention"
            continue
        layer_type = infer_layer_type(net)
        if layer_type is not None and index not in inferred:
            inferred[index] = layer_type
    if not inferred:
        return ()
    count = max(inferred) + 1
    return tuple(inferred.get(index, "full_attention") for index in range(count))


def profile_from_inspection(
    inspection: BmodelInspection,
    *,
    chip: str = "bm1684x",
    quant: str = "w4bf16",
    ctx: int | None = None,
    chunk: int | None = None,
    history_kv: bool | None = None,
) -> Qwen2Profile:
    """Reconstruct the comparison dimensions from a bmodel inspection."""

    by_name = inspection.by_name
    blocks = [
        net
        for net in inspection.nets
        if net.name.startswith("block_")
        and not net.name.startswith("block_cache_")
        and not net.name.startswith("block_kv_")
    ]
    n_layers = len(blocks)
    embedding = by_name.get(EMBEDDING) or by_name.get(EMBEDDING_CACHE)
    hidden = 0
    if embedding and embedding.outputs:
        shape = embedding.outputs[0].shape
        if len(shape) >= 3:
            hidden = int(shape[2])
    block = by_name.get("block_0")
    n_kv_heads = 0
    head_dim = 0
    sequence = int(ctx or 0)
    if block is not None:
        for tensor in block.outputs:
            if tensor.name == "key_cache" and len(tensor.shape) == 4:
                n_kv_heads = int(tensor.shape[2])
                head_dim = int(tensor.shape[3])
                sequence = sequence or int(tensor.shape[1])
        for tensor in block.inputs:
            if tensor.name == "input_states" and len(tensor.shape) == 3:
                hidden = hidden or int(tensor.shape[2])
            if tensor.name == "attention_mask" and len(tensor.shape) == 4:
                sequence = sequence or int(tensor.shape[3])
    lm_head = by_name.get(LM_HEAD)
    vocab = 0
    if lm_head is not None and lm_head.outputs:
        vocab = int(lm_head.outputs[0].shape[-1])
    resolved_ctx = int(ctx or sequence or 1)
    resolved_chunk = int(chunk or sequence or resolved_ctx)
    resolved_history = bool(history_kv) if history_kv is not None else any(
        net.name.startswith("block_kv_") for net in inspection.nets
    )
    return Qwen2Profile(
        architecture="Qwen2ForCausalLM",
        model_type="qwen2",
        n_layers=n_layers,
        hidden_size=hidden or 1,
        n_heads=0,
        n_kv_heads=n_kv_heads or 1,
        head_dim=head_dim or 1,
        intermediate_size=1,
        vocab_size=vocab or 1,
        max_position_embeddings=resolved_ctx,
        rope_theta=0.0,
        rms_norm_eps=0.0,
        tie_word_embeddings=False,
        chip=chip,
        quant=quant,
        ctx=resolved_ctx,
        chunk=resolved_chunk,
        batch=1,
        num_device=1,
        num_core=1,
        history_kv=resolved_history,
        validation=False,
        layer_types=_reference_layer_types(inspection),
    )


def build_reference_profile(
    inspection: BmodelInspection,
    *,
    vocab_size: int,
    sha256: str | None = None,
    size: int | None = None,
    base_model: bool | None = None,
) -> ReferenceProfile:
    lm_head = inspection.by_name.get(LM_HEAD)
    mode = _lm_head_mode(lm_head, vocab_size) if lm_head is not None else LM_HEAD_UNKNOWN
    has_greedy = any(net.name == GREEDY_HEAD for net in inspection.nets)
    has_sample = any(net.name in (SAMPLE_HEAD, "penalty_sample_head") for net in inspection.nets)
    if has_greedy or has_sample:
        mode = LM_HEAD_LOGITS if mode == LM_HEAD_UNKNOWN else mode
    addr_modes = {net.name: net.addr_mode for net in inspection.nets if net.addr_mode}
    prefill_roles = (
        ROLE_PREFILL_EMBEDDING,
        ROLE_DECODE_EMBEDDING,
        ROLE_PREFILL_BLOCK,
        ROLE_PREFILL_HISTORY_BLOCK,
        ROLE_DECODE_BLOCK,
    )
    prefill_dynamic = any(
        net.dynamic for net in inspection.nets if classify_net(net.name) in prefill_roles
    )
    return ReferenceProfile(
        path=str(inspection.path),
        sha256=sha256,
        bytes=size,
        nets=inspection.nets,
        lm_head_mode=mode,
        has_greedy_head=has_greedy,
        has_sample_head=has_sample,
        dynamic=prefill_dynamic,
        addr_modes=addr_modes,
        device_mem_bytes=inspection.device_mem_bytes,
        weight_mem_bytes=inspection.weight_mem_bytes,
        format=inspection.format,
        degraded=inspection.format != "print",
        context=_reference_context(inspection),
        layer_types=_reference_layer_types(inspection),
        base_model=base_model,
    )


@dataclass(frozen=True)
class DeployRecipe:
    profile: Qwen2Profile
    lm_head_mode: str
    dynamic: bool
    disable_layer_group: bool
    high_precision: bool
    skip_validation: bool
    common_addr_mode: str
    cache_addr_mode: str
    head_addr_mode: str
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def uses_topk_head(self) -> bool:
        return self.lm_head_mode != LM_HEAD_LOGITS

    def layer_type(self, layer: int) -> str:
        if not self.profile.layer_types:
            return "full_attention"
        return self.profile.layer_types[layer]

    def layer_nets(self, layer: int) -> list[str]:
        """Nets for one layer; ``block_kv`` is full-attention only.

        Qwen4 generates and compiles ``ple_1``/``ple_cache_1`` before its block
        nets at trunk layer 1.
        """

        names: list[str] = []
        if self.profile.is_qwen4 and layer == PLE_LAYER:
            names.extend([f"ple_{layer}", f"ple_cache_{layer}"])
        names.append(f"block_{layer}")
        if self.layer_type(layer) == "full_attention":
            if self.profile.history_kv:
                names.append(f"block_kv_{layer}")
            names.append(f"block_cache_{layer}")
        else:
            names.append(f"block_cache_{layer}")
        return names

    def is_linear_cache(self, net: str) -> bool:
        if not net.startswith("block_cache_"):
            return False
        suffix = net[len("block_cache_") :]
        if not suffix.isdigit():
            return False
        return self.layer_type(int(suffix)) == "linear_attention"

    def net_names(self) -> list[str]:
        names = [EMBEDDING, EMBEDDING_CACHE]
        if self.profile.is_qwen4:
            for layer in range(self.profile.n_layers):
                names.extend(self.layer_nets(layer))
            names.append(LM_HEAD)
            return names
        if self.uses_topk_head:
            names.append(LM_HEAD)
        else:
            names.extend([LM_HEAD, GREEDY_HEAD, SAMPLE_HEAD])
        for layer in range(self.profile.n_layers):
            names.extend(self.layer_nets(layer))
        return names

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "lm_head_mode": self.lm_head_mode,
            "dynamic": self.dynamic,
            "disable_layer_group": self.disable_layer_group,
            "high_precision": self.high_precision,
            "skip_validation": self.skip_validation,
            "common_addr_mode": self.common_addr_mode,
            "cache_addr_mode": self.cache_addr_mode,
            "head_addr_mode": self.head_addr_mode,
            "evidence": dict(self.evidence),
        }

    def recipe_hash(self) -> str:
        stable = {
            "profile": self.profile.to_dict(),
            "lm_head_mode": self.lm_head_mode,
            "dynamic": self.dynamic,
            "disable_layer_group": self.disable_layer_group,
            "high_precision": self.high_precision,
            "skip_validation": self.skip_validation,
            "common_addr_mode": self.common_addr_mode,
            "cache_addr_mode": self.cache_addr_mode,
            "head_addr_mode": self.head_addr_mode,
        }
        encoded = json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()
        return "sha256:" + hashlib.sha256(encoded).hexdigest()


def choose_recipe(
    profile: Qwen2Profile,
    *,
    reference: ReferenceProfile | None = None,
    upstream_version: str = "1.31",
) -> DeployRecipe:
    """Select flags from reference evidence and the pinned upstream default."""

    evidence: dict[str, Any] = {
        "upstream_version": upstream_version,
        "reference_inspected": reference is not None,
    }

    if reference is not None and reference.lm_head_mode != LM_HEAD_UNKNOWN:
        lm_head_mode = reference.lm_head_mode
        evidence["lm_head"] = (
            "reference exposes full logits plus a greedy/sample head"
            if lm_head_mode == LM_HEAD_LOGITS
            else "reference exposes a top-k token-id lm_head"
        )
    else:
        lm_head_mode = LM_HEAD_TOPK
        evidence["lm_head"] = "no decisive reference evidence; use upstream modern top-k default"

    dynamic = profile.chunk < profile.ctx
    evidence["dynamic"] = (
        "chunk < ctx requires a dynamic prefill block"
        if dynamic
        else "chunk == ctx and reference has no dynamic net; static prefill"
    )
    if profile.is_hybrid and profile.history_kv:
        dynamic = True
        evidence["dynamic"] = (
            "upstream llm_convert forces dynamic when history KV is enabled"
        )
    if reference is not None and reference.dynamic:
        dynamic = True
        evidence["dynamic"] = "reference inspection marks at least one net dynamic"

    # Upstream 1.31 always adds --high_precision in _deploy_common_flags; this is
    # the pinned version's own flag set, not an assumed requirement of the model.
    high_precision = True
    evidence["high_precision"] = (
        "tpu_mlir==1.31 _deploy_common_flags always emits --high_precision"
    )

    # Layer grouping is a lowering flag and is not visible in bmodel inspection.
    # Keep upstream's default (grouping enabled) rather than asserting the flag.
    disable_layer_group = False
    evidence["disable_layer_group"] = (
        "reference inspection cannot prove layer grouping; keep upstream default"
    )

    cache_addr_mode = "io_alone"
    if reference is not None and reference.addr_modes.get("block_cache_0"):
        observed = reference.addr_modes["block_cache_0"]
        if observed:
            cache_addr_mode = observed
            evidence["cache_addr_mode"] = f"reference block_cache_0 reports {observed}"
        else:
            evidence["cache_addr_mode"] = "default io_alone for cache nets"
    else:
        evidence["cache_addr_mode"] = "default io_alone for cache nets"

    head_addr_mode = "basic"
    if lm_head_mode == LM_HEAD_LOGITS:
        observed_head = None
        if reference is not None:
            observed_head = reference.addr_modes.get(GREEDY_HEAD)
        head_addr_mode = observed_head or "io_alone"
        evidence["head_addr_mode"] = "legacy greedy/sample head uses io_alone unless observed"
    else:
        evidence["head_addr_mode"] = "modern top-k lm_head keeps basic address mode"

    return DeployRecipe(
        profile=profile,
        lm_head_mode=lm_head_mode,
        dynamic=dynamic,
        disable_layer_group=disable_layer_group,
        high_precision=high_precision,
        skip_validation=not profile.validation,
        common_addr_mode="basic",
        cache_addr_mode=cache_addr_mode,
        head_addr_mode=head_addr_mode,
        evidence=evidence,
    )


__all__ = [
    "BLOCK",
    "BLOCK_CACHE",
    "BLOCK_KV",
    "DeployRecipe",
    "EMBEDDING",
    "EMBEDDING_CACHE",
    "GREEDY_HEAD",
    "LM_HEAD",
    "LM_HEAD_LOGITS",
    "LM_HEAD_TOPK",
    "LM_HEAD_UNKNOWN",
    "PINNED_DIMENSIONS",
    "PINNED_MODEL",
    "PLE",
    "PLE_CACHE",
    "PLE_LAYER",
    "Qwen2Profile",
    "ROLE_DECODE_BLOCK",
    "ROLE_DECODE_EMBEDDING",
    "ROLE_DECODE_PLE",
    "ROLE_LM_HEAD",
    "ROLE_PREFILL_BLOCK",
    "ROLE_PREFILL_EMBEDDING",
    "ROLE_PREFILL_HISTORY_BLOCK",
    "ROLE_PREFILL_PLE",
    "ROLE_SAMPLE_HEAD",
    "ReferenceProfile",
    "SAMPLE_HEAD",
    "build_reference_profile",
    "choose_recipe",
    "classify_net",
]
