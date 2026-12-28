"""Manifest v1 construction, strict validation, and stable serialization.

The manifest is an output contract for ds4.  It is deliberately never read back
as CLI input.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from . import TOOL_NAME, __version__
from .defaults import Policy, quant_recipe
from .errors import ManifestError
from .info import ModelInfo, NetPlan
from .memory import kv_bytes_per_token_per_layer, kv_cache_bytes, linear_state_bytes

MANIFEST_VERSION = 1
BMODEL_FILENAME = "model.bmodel"
TOKENIZER_GGUF_FILENAME = "tokenizer.gguf"
MANIFEST_FILENAME = "manifest.json"
CONFIG_DIR_NAME = "config"

SOURCE_KINDS = ("hf_repo", "local_hf", "local_gguf")
KNOWN_NET_ROLES = (
    "prefill_embedding",
    "decode_embedding",
    "prefill_ple",
    "decode_ple",
    "prefill_block",
    "prefill_history_block",
    "decode_block",
    "lm_head",
    "sample_head",
)
QWEN4_NET_ROLES = ("prefill_ple", "decode_ple")
KNOWN_STAGES = ("prefill", "decode", "output")
_REQUIRED_TOP = (
    "manifest_version",
    "tool",
    "source",
    "model",
    "policy",
    "quant",
    "nets",
    "kv",
    "artifacts",
)
_REQUIRED_MODEL_KEYS = (
    "architecture",
    "model_type",
    "n_layers",
    "hidden_size",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
    "rope_theta",
    "tie_word_embeddings",
)
_POSITIVE_MODEL_KEYS = (
    "n_layers",
    "hidden_size",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
)
_REQUIRED_POLICY_KEYS = (
    "chip",
    "ctx",
    "prefill_chunk",
    "history_kv",
    "workers",
    "validation",
    "resume",
    "output_dir",
)
_REQUIRED_QUANT_KEYS = (
    "recipe",
    "weight_bits",
    "group_size",
    "activation",
    "symmetric",
)
_REQUIRED_KV_KEYS = (
    "layout",
    "dtype",
    "n_layers",
    "n_kv_heads",
    "head_dim",
    "ctx",
    "bytes_per_token_per_layer",
    "total_bytes",
)
_REQUIRED_ARTIFACT_KEYS = ("bmodel", "tokenizer_gguf", "config_dir")
_KNOWN_KV_LAYOUTS = ("per_layer_k_v", "hybrid_full_kv_and_linear_state")


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ManifestError(f"manifest section {name!r} must be an object")
    return value


def _require_keys(mapping: dict[str, Any], keys: tuple[str, ...], section: str) -> None:
    for key in keys:
        if key not in mapping:
            raise ManifestError(f"manifest section {section!r} is missing required field {key!r}")


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"manifest field {name!r} must be an integer")
    if value <= 0:
        raise ManifestError(f"manifest field {name!r} must be positive, got {value}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ManifestError(f"manifest field {name!r} must be boolean")
    return value


def _require_string(value: Any, name: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ManifestError(f"manifest field {name!r} must be a non-empty string")
    return value


def _validate_hash(value: Any, name: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ManifestError(f"manifest field {name!r} must be a sha256:<hex> digest")


def portable_output_dir(output_dir: str) -> str:
    """Return a manifest-safe output directory.

    A relative user-supplied directory is preserved as given.  An absolute
    directory is reduced to its basename (or ``"."``) so the manifest never
    embeds a container-absolute build path.
    """

    value = str(output_dir).strip()
    if not value:
        return "."
    path = Path(value)
    if not path.is_absolute():
        return value
    return path.name or "."


def _portable_artifact(value: str, artifact_dir: str, *, is_dir: bool = False) -> str:
    path = Path(value)
    base = Path(artifact_dir)
    try:
        relative = path.relative_to(base)
    except (TypeError, ValueError):
        relative = Path(path.name)
    text = relative.as_posix()
    if not text:
        text = Path(path.name).as_posix() or "."
    if is_dir:
        return text.rstrip("/") + "/"
    return text


def default_artifacts(output_dir: str) -> dict[str, str | None]:
    del output_dir
    return {
        "bmodel": BMODEL_FILENAME,
        "tokenizer_gguf": TOKENIZER_GGUF_FILENAME,
        "config_dir": None,
    }


def _source_section(source: Any) -> dict[str, Any]:
    if hasattr(source, "manifest_source"):
        section = source.manifest_source()
    elif isinstance(source, dict):
        section = dict(source)
    else:
        raise ManifestError("source must be a ResolvedSource or a source manifest mapping")
    for key in ("kind", "id", "revision", "files", "gguf_sha256"):
        if key not in section:
            raise ManifestError(f"manifest source is missing required field {key!r}")
    return section


def build_manifest(
    model: ModelInfo,
    policy: Policy,
    plan: NetPlan,
    source: Any,
    *,
    artifacts: dict[str, str | None] | None = None,
    nets: list[dict[str, Any]] | None = None,
    extra_source: dict[str, Any] | None = None,
    compile_section: dict[str, Any] | None = None,
    comparison_section: dict[str, Any] | None = None,
    stages: dict[str, Any] | None = None,
    reference_section: dict[str, Any] | None = None,
    mtp_section: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a manifest v1 mapping from resolved metadata and actual nets."""

    source_section = _source_section(source)
    if extra_source:
        if "files" in extra_source:
            source_section["files"] = dict(extra_source["files"])
        if "weight_shards" in extra_source:
            source_section["weight_shards"] = list(extra_source["weight_shards"])
    raw_artifacts = artifacts or default_artifacts(policy.output_dir)
    artifact_section: dict[str, str | None] = {}
    for key, value in raw_artifacts.items():
        if value is None:
            artifact_section[key] = None
        else:
            artifact_section[key] = _portable_artifact(
                value,
                policy.output_dir,
                is_dir=key == "config_dir",
            )
    policy_section = policy.to_dict()
    policy_section["output_dir"] = portable_output_dir(policy.output_dir)
    kv_per_token = kv_bytes_per_token_per_layer(model)
    model_section = model.to_manifest_dict()
    if mtp_section is not None:
        model_section["mtp"] = dict(mtp_section)
    quant_section = quant_recipe(
        policy.quant,
        group_size=policy.quant_group_size,
        symmetric=policy.quant_symmetric,
    )
    source_quantization = source_section.get("quantization")
    if isinstance(source_quantization, dict):
        quant_section["source_method"] = source_quantization.get("method")
        quant_section["source_bits"] = source_quantization.get("bits")
        quant_section["source_group_size"] = source_quantization.get("group_size")
        quant_section["source_symmetric"] = source_quantization.get("symmetric")
        quant_section["dynamic_patterns"] = list(
            source_quantization.get("dynamic_patterns") or []
        )
        quant_section["mixed_precision"] = bool(
            source_quantization.get("dynamic_patterns")
        )
    full_layers = model.full_attention_layers()
    linear_layers = model.linear_attention_layers()
    hybrid = bool(model.layer_types)
    if hybrid:
        full_kv = int(len(full_layers)) * int(policy.ctx) * kv_per_token
        linear_state = linear_state_bytes(model)
        ple_state = 0
        if getattr(model, "is_qwen4", False):
            from .memory import ple_state_bytes as _ple_state_bytes

            ple_state = _ple_state_bytes(model)
        kv_section: dict[str, Any] = {
            "layout": "hybrid_full_kv_and_linear_state",
            "dtype": "bf16",
            # ``n_layers`` is the number of KV-bearing (full-attention) layers.
            "n_layers": len(full_layers),
            "n_kv_heads": model.n_kv_heads,
            "head_dim": model.head_dim,
            "ctx": policy.ctx,
            "bytes_per_token_per_layer": kv_per_token,
            "total_bytes": full_kv,
            "full_attention_layers": len(full_layers),
            "linear_attention_layers": len(linear_layers),
            "full_kv_bytes": full_kv,
            "linear_state_bytes": linear_state,
            "combined_total_bytes": full_kv + linear_state + ple_state,
        }
        if getattr(model, "is_qwen4", False):
            hc_dim = int(
                (getattr(model, "hyper_connection", None) or {}).get("dim")
                or model.hidden_size * 4
            )
            kv_section["ple_state_bytes"] = ple_state
            kv_section["ple_history_shape"] = [1, 9, hc_dim]
    else:
        kv_section = {
            "layout": "per_layer_k_v",
            "dtype": "bf16",
            "n_layers": model.n_layers,
            "n_kv_heads": model.n_kv_heads,
            "head_dim": model.head_dim,
            "ctx": policy.ctx,
            "bytes_per_token_per_layer": kv_per_token,
            "total_bytes": kv_cache_bytes(model, ctx=policy.ctx),
        }
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "tool": {"name": TOOL_NAME, "version": __version__},
        "source": source_section,
        "model": model_section,
        "policy": policy_section,
        "quant": quant_section,
        "nets": list(nets) if nets is not None else plan.to_manifest_nets(),
        "kv": kv_section,
        "artifacts": artifact_section,
    }
    if compile_section is not None:
        manifest["compile"] = compile_section
    if comparison_section is not None:
        manifest["comparison"] = comparison_section
    if stages is not None:
        manifest["stages"] = dict(stages)
    if reference_section is not None:
        manifest["reference"] = dict(reference_section)
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Raise ManifestError naming the first offending field."""

    manifest = _require_mapping(manifest, "manifest")
    _require_keys(manifest, _REQUIRED_TOP, "manifest")
    if manifest["manifest_version"] != MANIFEST_VERSION:
        raise ManifestError(
            f"unsupported manifest_version {manifest['manifest_version']!r}; "
            f"expected {MANIFEST_VERSION}"
        )

    tool = _require_mapping(manifest["tool"], "tool")
    _require_keys(tool, ("name", "version"), "tool")
    _require_string(tool["name"], "tool.name")
    _require_string(tool["version"], "tool.version")

    source = _require_mapping(manifest["source"], "source")
    _require_keys(source, ("kind", "id", "revision", "files", "gguf_sha256"), "source")
    if source["kind"] not in SOURCE_KINDS:
        raise ManifestError(f"manifest field 'source.kind' has unknown value {source['kind']!r}")
    _require_string(source["id"], "source.id")
    _require_string(source["revision"], "source.revision")
    files = _require_mapping(source["files"], "source.files")
    for name, digest in files.items():
        _validate_hash(digest, f"source.files.{name}")
    if (
        source["kind"] in ("hf_repo", "local_hf")
        and source["gguf_sha256"] is None
        and "config.json" not in files
    ):
        raise ManifestError("manifest source.files must include config.json")
    if source["gguf_sha256"] is not None:
        _validate_hash(source["gguf_sha256"], "source.gguf_sha256")
    if source["kind"] == "local_gguf" and source["gguf_sha256"] is None:
        raise ManifestError("manifest source.gguf_sha256 is required for a GGUF source")

    model = _require_mapping(manifest["model"], "model")
    _require_keys(model, _REQUIRED_MODEL_KEYS, "model")
    _require_string(model["architecture"], "model.architecture")
    _require_string(model["model_type"], "model.model_type")
    for key in _POSITIVE_MODEL_KEYS:
        _require_positive_int(model[key], f"model.{key}")
    if not isinstance(model["rope_theta"], (int, float)) or isinstance(model["rope_theta"], bool):
        raise ManifestError("manifest field 'model.rope_theta' must be numeric")
    _require_bool(model["tie_word_embeddings"], "model.tie_word_embeddings")
    if "moe" in model:
        moe = _require_mapping(model["moe"], "model.moe")
        _require_keys(
            moe,
            (
                "num_experts",
                "num_experts_per_tok",
                "moe_intermediate_size",
                "shared_expert_intermediate_size",
            ),
            "model.moe",
        )
        for key in (
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        ):
            _require_positive_int(moe[key], f"model.moe.{key}")
    if "layer_types" in model:
        layer_types = model["layer_types"]
        if not isinstance(layer_types, list) or not layer_types:
            raise ManifestError("manifest field 'model.layer_types' must be a non-empty array")
        if len(layer_types) != model["n_layers"]:
            raise ManifestError("model.layer_types length must match model.n_layers")
        for index, value in enumerate(layer_types):
            if value not in ("linear_attention", "full_attention"):
                raise ManifestError(
                    f"model.layer_types[{index}] has unknown value {value!r}"
                )
    if "linear_attention" in model:
        linear = _require_mapping(model["linear_attention"], "model.linear_attention")
        _require_keys(
            linear,
            (
                "num_key_heads",
                "num_value_heads",
                "key_head_dim",
                "value_head_dim",
                "conv_kernel_dim",
            ),
            "model.linear_attention",
        )
        for key in (
            "num_key_heads",
            "num_value_heads",
            "key_head_dim",
            "value_head_dim",
            "conv_kernel_dim",
        ):
            _require_positive_int(linear[key], f"model.linear_attention.{key}")
    if "mtp" in model:
        mtp = _require_mapping(model["mtp"], "model.mtp")
        _require_keys(mtp, ("declared", "num_hidden_layers"), "model.mtp")
        _require_bool(mtp["declared"], "model.mtp.declared")
        if isinstance(mtp["num_hidden_layers"], bool) or not isinstance(
            mtp["num_hidden_layers"], int
        ):
            raise ManifestError("manifest field 'model.mtp.num_hidden_layers' must be an integer")
        if mtp["num_hidden_layers"] < 0:
            raise ManifestError("manifest field 'model.mtp.num_hidden_layers' must be >= 0")
        if "deferred" in mtp:
            _require_bool(mtp["deferred"], "model.mtp.deferred")
        if "weights_present" in mtp and mtp["weights_present"] is not None:
            _require_bool(mtp["weights_present"], "model.mtp.weights_present")
        if "reason" in mtp and mtp["reason"] is not None:
            _require_string(mtp["reason"], "model.mtp.reason")
    if "hyper_connection" in model:
        hc = _require_mapping(model["hyper_connection"], "model.hyper_connection")
        for key in ("count", "low_rank", "dim"):
            _require_positive_int(hc.get(key), f"model.hyper_connection.{key}")
        _require_string(hc.get("mixer"), "model.hyper_connection.mixer")
    if "ple" in model:
        ple = _require_mapping(model["ple"], "model.ple")
        for key in ("trunk_index", "ngram_size", "heads_per_ngram", "num_heads", "head_dim"):
            _require_positive_int(ple.get(key), f"model.ple.{key}")
        _require_positive_int(ple.get("conv_kernel"), "model.ple.conv_kernel")
        _require_positive_int(ple.get("eos_token_id"), "model.ple.eos_token_id")
        for key in ("head_offsets", "head_vocab_sizes", "layer_multipliers"):
            values = ple.get(key)
            if not isinstance(values, list):
                raise ManifestError(f"manifest field 'model.ple.{key}' must be an array")
            for index, value in enumerate(values):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ManifestError(
                        f"model.ple.{key}[{index}] must be a non-negative integer"
                    )
        _require_bool(ple.get("runtime_gather_required"), "model.ple.runtime_gather_required")
        table = _require_mapping(ple.get("table"), "model.ple.table")
        for key in ("shard_count", "rows", "head_dim", "row_bytes", "bytes"):
            _require_positive_int(table.get(key), f"model.ple.table.{key}")
        _require_string(table.get("dtype"), "model.ple.table.dtype")
        _require_string(table.get("tensor_pattern"), "model.ple.table.tensor_pattern")
        _require_bool(table.get("included"), "model.ple.table.included")
        if table.get("present") is not None:
            _require_bool(table["present"], "model.ple.table.present")
        if table["rows"] * table["row_bytes"] != table["bytes"]:
            raise ManifestError(
                "model.ple.table.bytes must be rows * row_bytes (the external table "
                "is never part of weights_bytes)"
            )
        if table.get("included"):
            raise ManifestError("model.ple.table.included must be false in M3")
    if "qsa" in model:
        qsa = _require_mapping(model["qsa"], "model.qsa")
        for key in ("budget", "compress_ratio", "query_heads", "kv_heads", "head_dim"):
            _require_positive_int(qsa.get(key), f"model.qsa.{key}")
        if qsa.get("mode") != "dense_fallback":
            raise ManifestError("model.qsa.mode must be 'dense_fallback' in M3")
        _require_bool(qsa.get("exact"), "model.qsa.exact")
        _require_bool(
            qsa.get("indexer_weights_included"), "model.qsa.indexer_weights_included"
        )
        _require_string(qsa.get("reason"), "model.qsa.reason")

    policy = _require_mapping(manifest["policy"], "policy")
    _require_keys(policy, _REQUIRED_POLICY_KEYS, "policy")
    _require_string(policy["chip"], "policy.chip")
    for key in ("ctx", "prefill_chunk", "workers"):
        _require_positive_int(policy[key], f"policy.{key}")
    if policy["prefill_chunk"] > policy["ctx"]:
        raise ManifestError("manifest field 'policy.prefill_chunk' cannot exceed 'policy.ctx'")
    for key in ("history_kv", "validation", "resume"):
        _require_bool(policy[key], f"policy.{key}")
    _require_string(policy["output_dir"], "policy.output_dir")

    quant = _require_mapping(manifest["quant"], "quant")
    _require_keys(quant, _REQUIRED_QUANT_KEYS, "quant")
    _require_string(quant["recipe"], "quant.recipe")
    _require_positive_int(quant["weight_bits"], "quant.weight_bits")
    _require_positive_int(quant["group_size"], "quant.group_size")
    _require_string(quant["activation"], "quant.activation")
    _require_bool(quant["symmetric"], "quant.symmetric")

    nets = manifest["nets"]
    if not isinstance(nets, list) or not nets:
        raise ManifestError("manifest field 'nets' must be a non-empty array")
    names: set[str] = set()
    roles: dict[str, int] = {}
    for index, entry in enumerate(nets):
        entry = _require_mapping(entry, f"nets[{index}]")
        _require_keys(
            entry, ("name", "role", "stage", "seq_len", "inputs", "outputs"), f"nets[{index}]"
        )
        name = _require_string(entry["name"], f"nets[{index}].name")
        if name in names:
            raise ManifestError(f"duplicate net name in manifest: {name}")
        names.add(name)
        role = _require_string(entry["role"], f"nets[{index}].role")
        if role not in KNOWN_NET_ROLES:
            raise ManifestError(f"net {name!r} has unknown role {role!r}")
        roles[role] = roles.get(role, 0) + 1
        if entry["stage"] not in KNOWN_STAGES:
            raise ManifestError(f"net {name!r} has unknown stage {entry['stage']!r}")
        _require_positive_int(entry["seq_len"], f"nets[{index}].seq_len")
        for direction in ("inputs", "outputs"):
            tensors = entry[direction]
            if not isinstance(tensors, list) or not tensors:
                raise ManifestError(f"net {name!r} field {direction!r} must be a non-empty array")
            for tensor_index, tensor in enumerate(tensors):
                tensor = _require_mapping(tensor, f"nets[{index}].{direction}[{tensor_index}]")
                _require_keys(
                    tensor,
                    ("name", "shape", "dtype"),
                    f"nets[{index}].{direction}[{tensor_index}]",
                )
                _require_string(tensor["name"], f"net {name} tensor name")
                _require_string(tensor["dtype"], f"net {name} tensor dtype")
                shape = tensor["shape"]
                if not isinstance(shape, list) or not shape:
                    raise ManifestError(f"net {name!r} tensor shape must be a non-empty array")
                for dim_index, dim in enumerate(shape):
                    _require_positive_int(dim, f"net {name} tensor shape[{dim_index}]")
        if "bmodel_sha256" in entry and entry["bmodel_sha256"] is not None:
            _validate_hash(entry["bmodel_sha256"], f"net {name} bmodel_sha256")
        if "bmodel_bytes" in entry and entry["bmodel_bytes"] is not None:
            _require_positive_int(entry["bmodel_bytes"], f"net {name} bmodel_bytes")

    history_kv = policy["history_kv"]
    if history_kv:
        if roles.get("prefill_history_block", 0) == 0:
            raise ManifestError(
                "history KV is enabled but no prefill_history_block nets are present"
            )
    elif roles.get("prefill_history_block", 0):
        raise ManifestError("prefill_history_block nets are present but history KV is disabled")
    for required_role in ("prefill_embedding", "decode_embedding", "lm_head"):
        if roles.get(required_role, 0) == 0:
            raise ManifestError(f"manifest must contain {required_role} nets")
    if roles.get("prefill_block", 0) == 0:
        raise ManifestError("manifest must contain prefill_block nets")
    if roles.get("decode_block", 0) == 0:
        raise ManifestError("manifest must contain decode_block nets")
    qwen4 = "ple" in model or "hyper_connection" in model
    if qwen4:
        for role in QWEN4_NET_ROLES:
            if roles.get(role, 0) != 1:
                raise ManifestError(
                    f"Qwen4 manifests must contain exactly one {role} net at layer 1"
                )
        for entry in nets:
            name = str(entry["name"])
            if name.startswith("ple_") and name not in ("ple_1", "ple_cache_1"):
                raise ManifestError(f"Qwen4 PLE nets are only valid at layer 1, got {name}")
        if roles.get("sample_head", 0):
            raise ManifestError("Qwen4 M3 uses a top-k lm_head and plans no sample head")
    elif roles.get("prefill_ple", 0) or roles.get("decode_ple", 0):
        raise ManifestError("PLE nets require the Qwen4 manifest sections")

    kv = _require_mapping(manifest["kv"], "kv")
    _require_keys(kv, _REQUIRED_KV_KEYS, "kv")
    _require_string(kv["layout"], "kv.layout")
    if kv["layout"] not in _KNOWN_KV_LAYOUTS:
        raise ManifestError(f"manifest field 'kv.layout' has unknown value {kv['layout']!r}")
    _require_string(kv["dtype"], "kv.dtype")
    for key in (
        "n_layers",
        "n_kv_heads",
        "head_dim",
        "ctx",
        "bytes_per_token_per_layer",
        "total_bytes",
    ):
        _require_positive_int(kv[key], f"kv.{key}")
    expected_total = kv["n_layers"] * kv["ctx"] * kv["bytes_per_token_per_layer"]
    if expected_total != kv["total_bytes"]:
        raise ManifestError(
            "kv.total_bytes does not match n_layers * ctx * bytes_per_token_per_layer "
            f"({expected_total} != {kv['total_bytes']})"
        )
    if kv["layout"] == "hybrid_full_kv_and_linear_state":
        for key in ("full_attention_layers", "linear_attention_layers", "linear_state_bytes"):
            _require_positive_int(kv.get(key), f"kv.{key}")
        if kv["n_layers"] != kv["full_attention_layers"]:
            raise ManifestError(
                "kv.n_layers must be the full-attention layer count for a hybrid layout"
            )
        if kv["full_attention_layers"] + kv["linear_attention_layers"] != model["n_layers"]:
            raise ManifestError(
                "kv full+linear attention layer counts must sum to model.n_layers"
            )
        if kv.get("full_kv_bytes") != kv["total_bytes"]:
            raise ManifestError("kv.full_kv_bytes must match kv.total_bytes")
        if "ple_state_bytes" in kv:
            _require_positive_int(kv["ple_state_bytes"], "kv.ple_state_bytes")
            shape = kv.get("ple_history_shape")
            if shape is not None:
                if not isinstance(shape, list) or not shape:
                    raise ManifestError("kv.ple_history_shape must be a non-empty array")
                for index, dim in enumerate(shape):
                    _require_positive_int(dim, f"kv.ple_history_shape[{index}]")
        if "combined_total_bytes" in kv:
            expected_combined = (
                kv["total_bytes"]
                + kv["linear_state_bytes"]
                + int(kv.get("ple_state_bytes", 0) or 0)
            )
            if kv["combined_total_bytes"] != expected_combined:
                raise ManifestError(
                    "kv.combined_total_bytes must be full_kv_bytes + linear_state_bytes "
                    "+ ple_state_bytes"
                )
    elif kv["n_layers"] != model["n_layers"]:
        raise ManifestError("kv.n_layers must match model.n_layers")
    if kv["n_kv_heads"] != model["n_kv_heads"]:
        raise ManifestError("kv.n_kv_heads must match model.n_kv_heads")
    if kv["head_dim"] != model["head_dim"]:
        raise ManifestError("kv.head_dim must match model.head_dim")
    if kv["ctx"] != policy["ctx"]:
        raise ManifestError("kv.ctx must match policy.ctx")

    artifacts = _require_mapping(manifest["artifacts"], "artifacts")
    _require_keys(artifacts, _REQUIRED_ARTIFACT_KEYS, "artifacts")
    for key in ("bmodel", "tokenizer_gguf"):
        _require_string(artifacts[key], f"artifacts.{key}")
    if artifacts["config_dir"] is not None:
        _require_string(artifacts["config_dir"], "artifacts.config_dir")
    for optional_artifact in (
        "comparison",
        "model_tool_info",
        "state",
        "ds4_inspect_log",
    ):
        if optional_artifact in artifacts and artifacts[optional_artifact] is not None:
            _require_string(artifacts[optional_artifact], f"artifacts.{optional_artifact}")

    if "weight_shards" in source and source["weight_shards"] is not None:
        shards = source["weight_shards"]
        if not isinstance(shards, list):
            raise ManifestError("manifest field 'source.weight_shards' must be an array")
        for index, shard in enumerate(shards):
            shard = _require_mapping(shard, f"source.weight_shards[{index}]")
            _require_keys(shard, ("name", "bytes", "sha256"), f"source.weight_shards[{index}]")
            _require_string(shard["name"], f"source.weight_shards[{index}].name")
            _require_positive_int(shard["bytes"], f"source.weight_shards[{index}].bytes")
            _validate_hash(shard["sha256"], f"source.weight_shards[{index}].sha256")

    if "quantization" in source and source["quantization"] is not None:
        quantization = _require_mapping(source["quantization"], "source.quantization")
        if quantization.get("method") is not None:
            _require_string(quantization["method"], "source.quantization.method")
        for key in ("bits", "group_size"):
            if quantization.get(key) is not None:
                _require_positive_int(quantization[key], f"source.quantization.{key}")
        if quantization.get("symmetric") is not None:
            _require_bool(quantization["symmetric"], "source.quantization.symmetric")
        patterns = quantization.get("dynamic_patterns")
        if patterns is not None:
            if not isinstance(patterns, list):
                raise ManifestError("source.quantization.dynamic_patterns must be an array")
            for index, value in enumerate(patterns):
                _require_string(value, f"source.quantization.dynamic_patterns[{index}]")
    if "mtp_weights_present" in source and source["mtp_weights_present"] is not None:
        _require_bool(source["mtp_weights_present"], "source.mtp_weights_present")
    if "weight_identity" in source:
        if source["weight_identity"] not in (
            "exact_finetune",
            "base_or_other",
            "unknown",
        ):
            raise ManifestError(
                "manifest field 'source.weight_identity' has unknown value "
                f"{source['weight_identity']!r}"
            )
    if "exact_finetune" in source:
        _require_bool(source["exact_finetune"], "source.exact_finetune")
    if "external_table" in source and source["external_table"] is not None:
        table = _require_mapping(source["external_table"], "source.external_table")
        for key in ("shard_count", "rows", "head_dim", "bytes"):
            _require_positive_int(table.get(key), f"source.external_table.{key}")
        _require_bool(table.get("included"), "source.external_table.included")
        if table["included"]:
            raise ManifestError("source.external_table.included must be false in M3")
    if "metadata_only" in source and source["metadata_only"] is not None:
        _require_bool(source["metadata_only"], "source.metadata_only")

    if "stages" in manifest and manifest["stages"] is not None:
        stages = _require_mapping(manifest["stages"], "stages")
        for context, entry in stages.items():
            if not str(context).isdigit():
                raise ManifestError(f"stages key {context!r} must be a context length")
            entry = _require_mapping(entry, f"stages.{context}")
            _require_keys(entry, ("status",), f"stages.{context}")
            if entry["status"] not in ("complete", "not_attempted", "failed", "running"):
                raise ManifestError(
                    f"stages.{context}.status has unknown value {entry['status']!r}"
                )
            if entry.get("status") != "complete":
                _require_string(entry.get("reason"), f"stages.{context}.reason")
            for key in ("bmodel_bytes",):
                if entry.get(key) is not None:
                    _require_positive_int(entry[key], f"stages.{context}.{key}")
            if entry.get("bmodel_sha256") is not None:
                _validate_hash(entry["bmodel_sha256"], f"stages.{context}.bmodel_sha256")

    if "reference" in manifest and manifest["reference"] is not None:
        reference = _require_mapping(manifest["reference"], "reference")
        for key in ("scope", "target_ctx", "reference_ctx", "capacity_checked"):
            if key not in reference:
                raise ManifestError(
                    f"manifest section 'reference' is missing required field {key!r}"
                )
        if reference["scope"] not in ("exact", "architecture", "none"):
            raise ManifestError(
                f"manifest field 'reference.scope' has unknown value {reference['scope']!r}"
            )
        _require_bool(reference["capacity_checked"], "reference.capacity_checked")
        _require_positive_int(reference["target_ctx"], "reference.target_ctx")
        _require_positive_int(reference["reference_ctx"], "reference.reference_ctx")
        if reference.get("path") is not None:
            _require_string(reference["path"], "reference.path")
        if reference.get("sha256") is not None:
            _validate_hash(reference["sha256"], "reference.sha256")
        if reference.get("base_model") is not None:
            _require_bool(reference["base_model"], "reference.base_model")

    if "compile" in manifest and manifest["compile"] is not None:
        compile_section = _require_mapping(manifest["compile"], "compile")
        _require_keys(
            compile_section,
            (
                "python",
                "tpu_mlir",
                "binaries",
                "workers",
                "dynamic",
                "disable_layer_group",
                "addr_mode",
                "flags",
                "per_net_bmodel_bytes",
                "combined_bmodel_bytes",
                "started_at",
                "finished_at",
            ),
            "compile",
        )
        _require_string(compile_section["python"], "compile.python")
        _require_string(compile_section["tpu_mlir"], "compile.tpu_mlir")
        binaries = _require_mapping(compile_section["binaries"], "compile.binaries")
        for binary in ("model_deploy.py", "model_tool"):
            if binary in binaries:
                _require_string(binaries[binary], f"compile.binaries.{binary}")
        _require_positive_int(compile_section["workers"], "compile.workers")
        _require_bool(compile_section["dynamic"], "compile.dynamic")
        _require_bool(compile_section["disable_layer_group"], "compile.disable_layer_group")
        addr_mode = _require_mapping(compile_section["addr_mode"], "compile.addr_mode")
        for key in ("common", "cache", "head"):
            if key not in addr_mode:
                raise ManifestError(
                    f"manifest section 'compile.addr_mode' is missing required field "
                    f"'compile.addr_mode.{key}'"
                )
            _require_string(addr_mode[key], f"compile.addr_mode.{key}")
        if not isinstance(compile_section["flags"], list):
            raise ManifestError("manifest field 'compile.flags' must be an array")
        per_net = _require_mapping(
            compile_section["per_net_bmodel_bytes"], "compile.per_net_bmodel_bytes"
        )
        for name, size in per_net.items():
            _require_positive_int(size, f"compile.per_net_bmodel_bytes.{name}")
        _require_positive_int(
            compile_section["combined_bmodel_bytes"], "compile.combined_bmodel_bytes"
        )
        _require_string(compile_section["started_at"], "compile.started_at")
        _require_string(compile_section["finished_at"], "compile.finished_at")

    if "comparison" in manifest and manifest["comparison"] is not None:
        comparison = _require_mapping(manifest["comparison"], "comparison")
        _require_keys(
            comparison,
            ("status", "structural", "numeric_smoke", "reference", "report_path"),
            "comparison",
        )
        if comparison["status"] not in ("pass", "fail", "disabled", "skipped"):
            raise ManifestError(
                f"manifest field 'comparison.status' has unknown value {comparison['status']!r}"
            )
        if comparison["structural"] not in ("pass", "fail", "skipped"):
            raise ManifestError(
                "manifest field 'comparison.structural' has unknown value "
                f"{comparison['structural']!r}"
            )
        if comparison["numeric_smoke"] not in ("pass", "fail", "skipped", "error"):
            raise ManifestError(
                "manifest field 'comparison.numeric_smoke' has unknown value "
                f"{comparison['numeric_smoke']!r}"
            )
        _require_string(comparison["report_path"], "comparison.report_path")
        if comparison["reference"] is not None:
            _require_string(comparison["reference"], "comparison.reference")
        if "self_check" in comparison and comparison["self_check"] is not None:
            check = _require_mapping(comparison["self_check"], "comparison.self_check")
            if check.get("status") not in ("pass", "fail"):
                raise ManifestError(
                    "manifest field 'comparison.self_check.status' must be 'pass' or 'fail'"
                )
            _require_positive_int(
                check.get("expected_nets"), "comparison.self_check.expected_nets"
            )
            issues = check.get("issues")
            if not isinstance(issues, list):
                raise ManifestError("comparison.self_check.issues must be an array")
            for index, issue in enumerate(issues):
                _require_string(issue, f"comparison.self_check.issues[{index}]")
            if check.get("approximation") is not None:
                _require_string(
                    check["approximation"], "comparison.self_check.approximation"
                )


def write_manifest(
    manifest: dict[str, Any],
    path: Path | str,
    *,
    allow_missing_artifacts: bool = False,
) -> Path:
    """Validate and write stable JSON; refuse missing artifacts by default."""

    validate_manifest(manifest)
    path = Path(path)
    if not allow_missing_artifacts:
        artifacts = manifest["artifacts"]
        for key in _REQUIRED_ARTIFACT_KEYS:
            value = artifacts[key]
            if value is None:
                continue
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = path.parent / candidate
            if not candidate.exists():
                raise ManifestError(f"manifest artifact {key!r} does not exist: {value}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(manifest, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, path)
    except OSError as exc:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        raise ManifestError(f"cannot write manifest {path}: {exc}") from exc
    return path
