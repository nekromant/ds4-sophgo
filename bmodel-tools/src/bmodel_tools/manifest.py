"""Manifest v1 construction, strict validation, and stable serialization.

The manifest is an output contract for ds4.  It is deliberately never read back
as CLI input.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import TOOL_NAME, __version__
from .defaults import Policy, quant_recipe
from .errors import ManifestError
from .info import ModelInfo, NetPlan
from .memory import kv_bytes_per_token_per_layer, kv_cache_bytes

MANIFEST_VERSION = 1
BMODEL_FILENAME = "model.bmodel"
TOKENIZER_GGUF_FILENAME = "tokenizer.gguf"
MANIFEST_FILENAME = "manifest.json"
CONFIG_DIR_NAME = "config"

SOURCE_KINDS = ("hf_repo", "local_hf", "local_gguf")
KNOWN_NET_ROLES = (
    "prefill_embedding",
    "decode_embedding",
    "prefill_block",
    "prefill_history_block",
    "decode_block",
    "lm_head",
    "sample_head",
)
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


def default_artifacts(output_dir: str) -> dict[str, str | None]:
    base = str(output_dir).rstrip("/")
    return {
        "bmodel": f"{base}/{BMODEL_FILENAME}",
        "tokenizer_gguf": f"{base}/{TOKENIZER_GGUF_FILENAME}",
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
) -> dict[str, Any]:
    """Build a manifest v1 mapping from resolved metadata and plans."""

    source_section = _source_section(source)
    artifact_section = artifacts or default_artifacts(policy.output_dir)
    kv_per_token = kv_bytes_per_token_per_layer(model)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "tool": {"name": TOOL_NAME, "version": __version__},
        "source": source_section,
        "model": model.to_manifest_dict(),
        "policy": policy.to_dict(),
        "quant": quant_recipe(policy.quant),
        "nets": plan.to_manifest_nets(),
        "kv": {
            "layout": "per_layer_k_v",
            "dtype": "bf16",
            "n_layers": model.n_layers,
            "n_kv_heads": model.n_kv_heads,
            "head_dim": model.head_dim,
            "ctx": policy.ctx,
            "bytes_per_token_per_layer": kv_per_token,
            "total_bytes": kv_cache_bytes(model, ctx=policy.ctx),
        },
        "artifacts": artifact_section,
    }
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

    kv = _require_mapping(manifest["kv"], "kv")
    _require_keys(kv, _REQUIRED_KV_KEYS, "kv")
    _require_string(kv["layout"], "kv.layout")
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
    if kv["n_layers"] != model["n_layers"]:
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
            if not Path(value).exists():
                raise ManifestError(f"manifest artifact {key!r} does not exist: {value}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise ManifestError(f"cannot write manifest {path}: {exc}") from exc
    return path
