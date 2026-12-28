"""Artifact contract, deterministic metadata, and staging helpers.

The module is intentionally host-only.  It consumes ``manifest.json`` exactly as
written by the converter and never rewrites it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bmodel_tools import TOOL_NAME, __version__
from bmodel_tools.errors import ManifestError
from bmodel_tools.manifest import validate_manifest

from .errors import (
    DistributionStagingError,
    DistributionValidationError,
)

DISTRIBUTION_VERSION = 1
DISTRIBUTION_FILENAME = "distribution.json"
CHECKSUMS_FILENAME = "CHECKSUMS.sha256"
MODEL_CARD_FILENAME = "README.md"
LICENSE_FILENAME = "LICENSE"
NOTICE_FILENAME = "NOTICE"

KINDS = ("public_analogue_baseline", "converter_proof", "target_model")

REQUIRED_SOURCE_FILES = (
    "model.bmodel",
    "tokenizer.gguf",
    "manifest.json",
    "comparison.json",
)
REQUIRED_SOURCE_DIRS = ("config",)
OPTIONAL_SOURCE_FILES = (
    "state.json",
    "logs/model_tool_info.txt",
    "logs/ds4_inspect.txt",
)
GENERATED_FILES = (
    MODEL_CARD_FILENAME,
    LICENSE_FILENAME,
    NOTICE_FILENAME,
    DISTRIBUTION_FILENAME,
    CHECKSUMS_FILENAME,
)
REQUIRED_PUBLISHED_FILES = REQUIRED_SOURCE_FILES + GENERATED_FILES
REQUIRED_PUBLISHED_DIRS = ("config",)

FORBIDDEN_DIR_NAMES = frozenset({"layers", "tree", "combine-tmp", "combine_tmp"})
FORBIDDEN_SUFFIXES = (".safetensors", ".mlir", ".npz")

SNAPSHOT_ALLOW_PATTERNS = (
    "LICENSE",
    "NOTICE",
    "model.bmodel",
    "tokenizer.gguf",
    "manifest.json",
    "comparison.json",
    "state.json",
    "config/**",
    "logs/**",
)

FULL_QWEN4_REASON = (
    "needs ~128.23 GiB free disk (>=160 GiB recommended) and >=32 GiB RAM; "
    "host measured 61.67 GiB free and ~12.5 GiB available"
)
FULL_QWEN4_GAP = {
    "full_qwen4_8k": {
        "status": "not_available",
        "reason": FULL_QWEN4_REASON,
        "required": [
            "95 nets",
            "ctx=8192",
            "plan self-check pass",
            "authoritative qwen4exp tokenizer",
        ],
        "next_step": (
            "larger host (>=160 GiB free disk, >=32 GiB RAM) + authoritative "
            "qwen4exp tokenizer + optional qwen4exp GGUF weight reader"
        ),
    }
}

LFS_THRESHOLD_BYTES = 10 * 1024 * 1024

_SHA256_RE = re.compile(r"sha256:([0-9a-f]{64})")
_BARE_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_HF_REPO_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*"
)


def utc_now() -> str:
    """Return a stable ISO-8601 UTC timestamp with second precision."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_sha256(value: Any, field: str = "hash") -> str:
    """Return ``sha256:<hex>`` or raise a typed validation error."""

    if not isinstance(value, str):
        raise DistributionValidationError(f"{field} must be a sha256:<hex> value")
    text = value.strip()
    if _SHA256_RE.fullmatch(text):
        return text
    if _BARE_SHA256_RE.fullmatch(text):
        return f"sha256:{text}"
    raise DistributionValidationError(f"{field} must be a sha256:<hex> value, got {value!r}")


def is_hf_repo_id(value: Any) -> bool:
    """True for an ``org/name`` identity; absolute paths are not HF ids."""

    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or text.startswith(("/", ".", "~")):
        return False
    return bool(_HF_REPO_RE.fullmatch(text))


def repo_slug(repo_id: str) -> str:
    """Derive a deterministic local staging directory name from a repo id."""

    value = repo_id.rstrip("/").split("/")[-1].lower()
    value = re.sub(r"[^a-z0-9._-]+", "-", value)
    value = re.sub(r"[-._]{2,}", "-", value).strip("-._")
    return value or "bmodel"


def file_mode_summary(path: Path) -> str:
    """Return ``mode uid:gid`` for actionable permission diagnostics."""

    try:
        info = path.stat()
    except OSError:
        return "unknown"
    return f"{oct(stat.S_IMODE(info.st_mode))} {info.st_uid}:{info.st_gid}"


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash a regular file as ``sha256:<hex>`` without loading it into memory."""

    import hashlib

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                block = handle.read(chunk_size)
                if not block:
                    break
                digest.update(block)
    except PermissionError as exc:
        raise DistributionValidationError(
            f"cannot read {path} (mode {file_mode_summary(path)}): permission denied"
        ) from exc
    except OSError as exc:
        raise DistributionValidationError(f"cannot hash {path}: {exc}") from exc
    return f"sha256:{digest.hexdigest()}"


def is_lfs_pointer(path: Path) -> bool:
    """Return True when a file is a Git-LFS pointer instead of its payload."""

    try:
        with path.open("rb") as handle:
            head = handle.read(256)
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs.github.com/spec/v1")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes through a same-directory temporary file and atomic replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        if temporary is not None and temporary.exists():
            temporary.unlink(missing_ok=True)
        raise DistributionStagingError(f"cannot write {path}: {exc}") from exc


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def stable_json_text(mapping: Any) -> str:
    return json.dumps(mapping, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def atomic_write_json(path: Path, mapping: Any) -> None:
    atomic_write_text(path, stable_json_text(mapping))


def read_json(path: Path, *, label: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except PermissionError as exc:
        raise DistributionValidationError(
            f"cannot read {label} {path} (mode {file_mode_summary(path)}): permission denied"
        ) from exc
    except OSError as exc:
        raise DistributionValidationError(f"cannot read {label} {path}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise DistributionValidationError(f"{label} {path} is not valid JSON: {exc}") from exc


def load_manifest(path: Path) -> dict[str, Any]:
    """Load and strictly validate a manifest without changing it."""

    document = read_json(path, label="manifest")
    if not isinstance(document, dict):
        raise DistributionValidationError(f"manifest {path} must be a JSON object")
    try:
        validate_manifest(document)
    except ManifestError as exc:
        raise DistributionValidationError(f"manifest {path} is invalid: {exc.message}") from exc
    return document


def load_comparison(path: Path) -> dict[str, Any]:
    document = read_json(path, label="comparison")
    if not isinstance(document, dict):
        raise DistributionValidationError(f"comparison {path} must be a JSON object")
    return document


def comparison_structural_status(comparison: dict[str, Any] | None) -> str | None:
    if not isinstance(comparison, dict):
        return None
    structural = comparison.get("structural")
    if isinstance(structural, dict):
        value = structural.get("status")
        if isinstance(value, str):
            return value
    if isinstance(structural, str):
        return structural
    value = comparison.get("status")
    return value if isinstance(value, str) else None


def comparison_numeric_status(
    comparison: dict[str, Any] | None,
    manifest: dict[str, Any] | None = None,
) -> str:
    if isinstance(comparison, dict):
        numeric = comparison.get("numeric")
        if isinstance(numeric, dict) and isinstance(numeric.get("status"), str):
            return numeric["status"]
        if isinstance(comparison.get("numeric_smoke"), str):
            return comparison["numeric_smoke"]
    if isinstance(manifest, dict):
        manifest_comparison = manifest.get("comparison")
        if isinstance(manifest_comparison, dict) and isinstance(
            manifest_comparison.get("numeric_smoke"), str
        ):
            return manifest_comparison["numeric_smoke"]
    return "skipped"


def comparison_self_check(
    comparison: dict[str, Any] | None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if isinstance(comparison, dict):
        for key in ("plan_self_check", "self_check"):
            value = comparison.get(key)
            if isinstance(value, dict):
                return value
    if isinstance(manifest, dict):
        manifest_comparison = manifest.get("comparison")
        if isinstance(manifest_comparison, dict):
            value = manifest_comparison.get("self_check")
            if isinstance(value, dict):
                return value
    return None


def comparison_target_sha256(comparison: dict[str, Any] | None) -> str | None:
    if not isinstance(comparison, dict):
        return None
    target = comparison.get("target")
    if isinstance(target, dict):
        value = target.get("sha256")
        if isinstance(value, str) and value:
            return value
    value = comparison.get("target_sha256")
    if isinstance(value, str) and value:
        return value
    return None


def comparison_target_bytes(comparison: dict[str, Any] | None) -> int | None:
    if not isinstance(comparison, dict):
        return None
    target = comparison.get("target")
    if isinstance(target, dict):
        value = target.get("bytes")
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    value = comparison.get("target_bytes")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def manifest_stage(manifest: dict[str, Any], ctx: int) -> dict[str, Any]:
    stages = manifest.get("stages")
    if not isinstance(stages, dict):
        return {}
    value = stages.get(str(ctx))
    return value if isinstance(value, dict) else {}


def validate_comparison(comparison: dict[str, Any]) -> None:
    structural = comparison_structural_status(comparison)
    self_check = comparison_self_check(comparison)
    if structural is None and self_check is None:
        raise DistributionValidationError(
            "comparison.json must record a structural status or a plan self-check"
        )
    if structural not in (None, "pass", "fail", "skipped", "disabled"):
        raise DistributionValidationError(
            f"comparison structural status has unknown value {structural!r}"
        )
    if structural == "fail":
        raise DistributionValidationError("comparison structural status is fail")
    if self_check is not None and self_check.get("status") == "fail":
        issues = self_check.get("issues")
        detail = f": {issues}" if issues else ""
        raise DistributionValidationError(f"comparison plan self-check failed{detail}")


def _resolve_inside(root: Path, value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise DistributionValidationError(f"manifest artifact {label!r} must be a path")
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise DistributionValidationError(
            f"manifest artifact {label!r} escapes the output directory: {value}"
        )
    return resolved


def artifact_paths(input_dir: Path, manifest: dict[str, Any]) -> dict[str, Path]:
    """Resolve the allowlisted artifact paths named by the manifest."""

    artifacts = manifest.get("artifacts") or {}
    return {
        "manifest.json": _resolve_inside(input_dir, "manifest.json", label="manifest"),
        "model.bmodel": _resolve_inside(
            input_dir, artifacts.get("bmodel", "model.bmodel"), label="bmodel"
        ),
        "tokenizer.gguf": _resolve_inside(
            input_dir, artifacts.get("tokenizer_gguf", "tokenizer.gguf"), label="tokenizer_gguf"
        ),
        "comparison.json": _resolve_inside(
            input_dir, artifacts.get("comparison", "comparison.json"), label="comparison"
        ),
        "config": _resolve_inside(
            input_dir, artifacts.get("config_dir") or "config", label="config_dir"
        ),
        "state.json": _resolve_inside(
            input_dir, artifacts.get("state") or "state.json", label="state"
        ),
        "logs/model_tool_info.txt": _resolve_inside(
            input_dir,
            artifacts.get("model_tool_info") or "logs/model_tool_info.txt",
            label="model_tool_info",
        ),
        "logs/ds4_inspect.txt": _resolve_inside(
            input_dir,
            artifacts.get("ds4_inspect_log") or "logs/ds4_inspect.txt",
            label="ds4_inspect_log",
        ),
    }


def relative_to_root(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise DistributionValidationError(f"{path} is outside {root}") from exc


def _walk_files(root: Path) -> Iterable[Path]:
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        for name in dirnames:
            yield current / name
        for name in filenames:
            yield current / name


def find_forbidden_path(input_dir: Path, *, staging_dir: Path | None = None) -> str | None:
    """Return the first forbidden intermediate, or None.

    Only names and sizes are inspected, never file content.  The staging tree is
    skipped so a previous dry-run cannot make its own output invalid.
    """

    staging_resolved = staging_dir.resolve() if staging_dir is not None else None
    for path in _walk_files(input_dir):
        resolved = path.resolve()
        if staging_resolved is not None and (
            resolved == staging_resolved or staging_resolved in resolved.parents
        ):
            continue
        name = path.name.lower()
        if path.is_dir() and name in FORBIDDEN_DIR_NAMES:
            return relative_to_root(input_dir, path)
        if path.is_file():
            relative = relative_to_root(input_dir, path)
            if name.endswith(FORBIDDEN_SUFFIXES):
                return relative
            if name.endswith(".bmodel") and relative != "model.bmodel":
                return relative
            if name.endswith(".gguf") and relative != "tokenizer.gguf":
                return relative
    return None


def _check_regular(path: Path, relative: str, *, required: bool) -> None:
    if not path.exists():
        if required:
            raise DistributionValidationError(
                f"required artifact is missing: {relative} (expected at {path})"
            )
        return
    if not path.is_file():
        raise DistributionValidationError(f"artifact is not a regular file: {relative}")
    if path.stat().st_size == 0:
        raise DistributionValidationError(f"artifact is empty: {relative}")


def check_required_source_tree(input_dir: Path, paths: dict[str, Path]) -> None:
    for name in REQUIRED_SOURCE_FILES:
        path = paths[name]
        relative = relative_to_root(input_dir, path)
        _check_regular(path, relative, required=True)
    config_dir = paths["config"]
    if not config_dir.exists() or not config_dir.is_dir():
        raise DistributionValidationError(
            f"required artifact directory is missing: {relative_to_root(input_dir, config_dir)}/"
        )
    config_files = [p for p in config_dir.rglob("*") if p.is_file()]
    if not config_files:
        raise DistributionValidationError(
            f"required artifact directory is empty: {relative_to_root(input_dir, config_dir)}/"
        )


def _read_state(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        document = read_json(path, label="state")
    except DistributionValidationError:
        return None
    return document if isinstance(document, dict) else None


def verify_artifact_set(
    input_dir: Path,
    manifest: dict[str, Any],
    comparison: dict[str, Any],
    *,
    expect_bmodel_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the bmodel/tokenizer/manifest/comparison contract.

    The bmodel hash must match every available authoritative source and the
    actual file.  Missing sources are not silently ignored: at least one source
    is required and every source that exists must agree.
    """

    paths = artifact_paths(input_dir, manifest)
    check_required_source_tree(input_dir, paths)
    validate_comparison(comparison)

    bmodel_path = paths["model.bmodel"]
    tokenizer_path = paths["tokenizer.gguf"]
    manifest_path = input_dir / "manifest.json"
    comparison_path = paths["comparison.json"]

    for path, relative in (
        (bmodel_path, "model.bmodel"),
        (tokenizer_path, "tokenizer.gguf"),
    ):
        if is_lfs_pointer(path):
            raise DistributionValidationError(
                f"{relative} is a Git-LFS pointer, not the artifact payload"
            )

    bmodel_bytes = bmodel_path.stat().st_size
    bmodel_sha = sha256_file(bmodel_path)
    tokenizer_bytes = tokenizer_path.stat().st_size
    tokenizer_sha = sha256_file(tokenizer_path)
    manifest_sha = sha256_file(manifest_path)
    comparison_sha = sha256_file(comparison_path)

    policy = manifest.get("policy") or {}
    ctx = int(policy.get("ctx") or 0)
    if ctx <= 0:
        raise DistributionValidationError("manifest policy.ctx must be positive")

    hash_sources: list[tuple[str, str]] = []
    comparison_hash = comparison_target_sha256(comparison)
    if comparison_hash is not None:
        hash_sources.append(
            (
                "comparison.target.sha256",
                normalize_sha256(comparison_hash, "comparison.target.sha256"),
            )
        )
    stage = manifest_stage(manifest, ctx)
    stage_hash = stage.get("bmodel_sha256")
    if isinstance(stage_hash, str) and stage_hash:
        hash_sources.append(
            (
                f"manifest.stages.{ctx}.bmodel_sha256",
                normalize_sha256(stage_hash, f"manifest.stages.{ctx}.bmodel_sha256"),
            )
        )
    if expect_bmodel_sha256:
        hash_sources.append(
            (
                "--expect-bmodel-sha256",
                normalize_sha256(expect_bmodel_sha256, "--expect-bmodel-sha256"),
            )
        )
    if not hash_sources:
        raise DistributionValidationError(
            "no authoritative bmodel hash source exists; expected one of "
            "comparison.target.sha256, manifest.stages.<ctx>.bmodel_sha256, or "
            "--expect-bmodel-sha256"
        )
    for source, value in hash_sources:
        if value != bmodel_sha:
            raise DistributionValidationError(
                f"{source} disagrees with model.bmodel: expected {value}, actual {bmodel_sha}"
            )

    compile_section = manifest.get("compile")
    if isinstance(compile_section, dict):
        declared = compile_section.get("combined_bmodel_bytes")
        if isinstance(declared, int) and not isinstance(declared, bool):
            if declared != bmodel_bytes:
                raise DistributionValidationError(
                    "manifest compile.combined_bmodel_bytes disagrees with model.bmodel: "
                    f"expected {declared}, actual {bmodel_bytes}"
                )
    for field, value in (
        (f"manifest.stages.{ctx}.bmodel_bytes", stage.get("bmodel_bytes")),
        ("comparison.target.bytes", comparison_target_bytes(comparison)),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and value != bmodel_bytes:
            raise DistributionValidationError(
                f"{field} disagrees with model.bmodel: expected {value}, actual {bmodel_bytes}"
            )

    nets = manifest.get("nets") or []
    if not isinstance(nets, list) or not nets:
        raise DistributionValidationError("manifest nets must be a non-empty array")
    net_count = len(nets)
    self_check = comparison_self_check(comparison, manifest)
    if self_check is not None:
        expected_nets = self_check.get("expected_nets")
        if isinstance(expected_nets, int) and not isinstance(expected_nets, bool):
            if expected_nets != net_count:
                raise DistributionValidationError(
                    "comparison self-check expected_nets disagrees with the manifest: "
                    f"expected {expected_nets}, actual {net_count}"
                )
    stage_nets = stage.get("nets")
    if isinstance(stage_nets, int) and not isinstance(stage_nets, bool) and stage_nets != net_count:
        raise DistributionValidationError(
            f"manifest.stages.{ctx}.nets disagrees with the manifest: "
            f"expected {stage_nets}, actual {net_count}"
        )
    state = _read_state(paths["state.json"])
    if state is not None:
        final = state.get("final")
        if isinstance(final, dict):
            final_nets = final.get("nets")
            if isinstance(final_nets, int) and not isinstance(final_nets, bool):
                if final_nets != net_count:
                    raise DistributionValidationError(
                        "state.json final.nets disagrees with the manifest: "
                        f"expected {final_nets}, actual {net_count}"
                    )
            final_sha = final.get("sha256")
            if isinstance(final_sha, str) and final_sha:
                if normalize_sha256(final_sha, "state.final.sha256") != bmodel_sha:
                    raise DistributionValidationError(
                        "state.json final.sha256 disagrees with model.bmodel"
                    )

    roles: dict[str, int] = {}
    for entry in nets:
        role = str(entry.get("role"))
        roles[role] = roles.get(role, 0) + 1

    return {
        "bmodel": {"path": "model.bmodel", "bytes": bmodel_bytes, "sha256": bmodel_sha},
        "tokenizer_gguf": {
            "path": "tokenizer.gguf",
            "bytes": tokenizer_bytes,
            "sha256": tokenizer_sha,
        },
        "manifest": {
            "path": "manifest.json",
            "bytes": manifest_path.stat().st_size,
            "sha256": manifest_sha,
        },
        "comparison": {
            "path": relative_to_root(input_dir, comparison_path),
            "bytes": comparison_path.stat().st_size,
            "sha256": comparison_sha,
        },
        "nets": net_count,
        "roles": roles,
        "ctx": ctx,
        "chunk": int(policy.get("prefill_chunk") or 0),
        "chip": str(policy.get("chip") or ""),
        "architecture": str((manifest.get("model") or {}).get("model_type") or ""),
        "model_name": str((manifest.get("model") or {}).get("name") or ""),
        "compile": compile_section if isinstance(compile_section, dict) else {},
        "comparison_status": comparison_structural_status(comparison),
        "numeric_status": comparison_numeric_status(comparison, manifest),
        "self_check": self_check,
        "paths": paths,
    }


def artifact_is_qwen4(manifest: dict[str, Any]) -> bool:
    model = manifest.get("model") or {}
    model_type = str(model.get("model_type") or "").lower()
    architecture = str(model.get("architecture") or "").lower()
    return (
        "qwen4" in model_type
        or "qwen4" in architecture
        or "ple" in model
        or "hyper_connection" in model
    )


def default_model_name(kind: str, manifest: dict[str, Any]) -> str:
    model = manifest.get("model") or {}
    qwen4 = artifact_is_qwen4(manifest)
    if kind == "public_analogue_baseline" and not qwen4:
        return "Qwen3.6-35B-A3B 8K public analogue baseline"
    if kind == "converter_proof" and qwen4:
        return "Qwen4 mini converter proof"
    if kind == "target_model" and qwen4:
        return "Qwen4-35B-A3B 8K target model"
    name = model.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    model_type = str(model.get("model_type") or "bmodel")
    return f"{model_type} {kind.replace('_', ' ')}"


def resolve_source_repo(manifest: dict[str, Any], source_repo: str | None) -> str:
    if source_repo:
        return source_repo.strip()
    source = manifest.get("source") or {}
    source_id = source.get("id")
    if is_hf_repo_id(source_id):
        return str(source_id).strip()
    return "local"


def reproduction_command(manifest: dict[str, Any], kind: str) -> str:
    policy = manifest.get("policy") or {}
    ctx = policy.get("ctx", "?")
    chunk = policy.get("prefill_chunk", "?")
    chip = policy.get("chip", "?")
    output = policy.get("output_dir", "./out/<slug>")
    if kind == "converter_proof" and artifact_is_qwen4(manifest):
        return (
            "BMODEL_TOOLS_RUN_INTEGRATION=1 python -m pytest -q "
            "tests/test_integration_qwen4.py::test_mini_qwen4_conversion_is_compiler_gated"
        )
    prefix = (
        "BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1 "
        if kind == "public_analogue_baseline"
        else ""
    )
    return (
        f"{prefix}python -m bmodel_tools <source-model-dir> --out {output} "
        f"--ctx {ctx} --chunk {chunk} --chip {chip} --combine-mode auto"
    )


def build_distribution(
    *,
    kind: str,
    hf_repo: str,
    created_at: str,
    facts: dict[str, Any],
    manifest: dict[str, Any],
    labels: dict[str, Any],
    source_repo: str,
    model_name: str,
    approval_note: str | None,
    files: list[dict[str, Any]],
) -> dict[str, Any]:
    if kind not in KINDS:
        raise DistributionValidationError(f"kind must be one of {', '.join(KINDS)}")
    compile_section = facts.get("compile") or {}
    source = manifest.get("source") or {}
    source_quant = source.get("quantization")
    source_quant_method = (
        source_quant.get("method") if isinstance(source_quant, dict) else None
    )
    if not source_quant_method:
        source_quant_method = (manifest.get("quant") or {}).get("source_method")
    shards = source.get("weight_shards")
    shard_records = []
    if isinstance(shards, list):
        for shard in shards:
            if isinstance(shard, dict):
                shard_records.append(
                    {
                        "name": shard.get("name"),
                        "bytes": shard.get("bytes"),
                        "sha256": shard.get("sha256"),
                    }
                )

    publication_status = "staged"
    license_approval = "approved" if approval_note else "pending"
    if kind == "target_model":
        target_gap: dict[str, Any] = {
            "full_qwen4_8k": {
                "status": "available",
                "reason": (
                    "this repository is the separately produced target artifact; the "
                    "M4 apply host could not produce it"
                ),
                "required": FULL_QWEN4_GAP["full_qwen4_8k"]["required"],
                "next_step": (
                    "verify the fetched 95-net artifact and its external PLE prerequisites"
                ),
            }
        }
    else:
        target_gap = json.loads(json.dumps(FULL_QWEN4_GAP))
    return {
        "distribution_version": DISTRIBUTION_VERSION,
        "kind": kind,
        "hf_repo": hf_repo,
        "created_at": created_at,
        "artifact": {
            "model_name": model_name,
            "architecture": facts["architecture"],
            "target_chip": facts["chip"],
            "ctx": facts["ctx"],
            "chunk": facts["chunk"],
            "nets": facts["nets"],
            "net_roles": dict(sorted(facts["roles"].items())),
            "bmodel": dict(facts["bmodel"]),
            "tokenizer_gguf": dict(facts["tokenizer_gguf"]),
            "manifest": dict(facts["manifest"]),
            "comparison": dict(facts["comparison"]),
        },
        "provenance": {
            "source_repo": source_repo,
            "source_revision": str(source.get("revision") or "local"),
            "source_quant": source_quant_method or "unknown",
            "source_shards": shard_records,
            "tool": {"name": TOOL_NAME, "version": __version__},
            "python": str(compile_section.get("python") or "unknown"),
            "tpu_mlir": str(compile_section.get("tpu_mlir") or "unknown"),
            "combine_mode": str(compile_section.get("combine_mode") or "unknown"),
            "chip": facts["chip"],
            "ctx": facts["ctx"],
            "chunk": facts["chunk"],
            "nets": facts["nets"],
            "reproduction_command": reproduction_command(manifest, kind),
            "packaging_command": (
                f"bmodel-publish --input <output-dir> --repo-id {hf_repo} --kind {kind}"
            ),
        },
        "publication": {
            "status": publication_status,
            "license_approval": license_approval,
            "approval_note": approval_note,
        },
        "target_gap": target_gap,
        "labels": dict(labels),
        "files": sorted(files, key=lambda item: str(item["path"])),
    }


def collect_records(
    root: Path,
    *,
    exclude: Iterable[str] = (DISTRIBUTION_FILENAME, CHECKSUMS_FILENAME),
) -> list[dict[str, Any]]:
    excluded = set(exclude)
    records: list[dict[str, Any]] = []
    for path in _walk_files(root):
        if not path.is_file():
            continue
        relative = relative_to_root(root, path)
        if relative in excluded:
            continue
        records.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return sorted(records, key=lambda item: item["path"])


def checksums_text(records: list[dict[str, Any]]) -> str:
    lines = []
    for record in sorted(records, key=lambda item: item["path"]):
        digest = normalize_sha256(record["sha256"], f"checksum {record['path']}")
        lines.append(f"{digest.split(':', 1)[1]}  {record['path']}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_checksums(root: Path, records: list[dict[str, Any]]) -> Path:
    path = root / CHECKSUMS_FILENAME
    atomic_write_text(path, checksums_text(records))
    return path


def parse_checksums(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "  " in line:
            digest, path = line.split("  ", 1)
        else:
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise DistributionValidationError(
                    f"CHECKSUMS.sha256 line {number} is not sha256sum-compatible"
                )
            digest, path = parts
        if not _BARE_SHA256_RE.fullmatch(digest):
            raise DistributionValidationError(
                f"CHECKSUMS.sha256 line {number} has an invalid SHA-256 digest"
            )
        path = path.strip()
        candidate = Path(path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise DistributionValidationError(
                f"CHECKSUMS.sha256 line {number} has an unsafe path: {path}"
            )
        if path in seen:
            raise DistributionValidationError(
                f"CHECKSUMS.sha256 lists {path!r} more than once"
            )
        seen.add(path)
        entries.append((path, f"sha256:{digest}"))
    return sorted(entries, key=lambda item: item[0])


def verify_checksums(root: Path, *, allow_missing: bool = False) -> dict[str, dict[str, Any]]:
    """Verify CHECKSUMS.sha256 and the set of published regular files."""

    checksums_path = root / CHECKSUMS_FILENAME
    if not checksums_path.is_file():
        raise DistributionValidationError(f"required artifact is missing: {CHECKSUMS_FILENAME}")
    try:
        text = checksums_path.read_text(encoding="utf-8")
    except PermissionError as exc:
        raise DistributionValidationError(
            f"cannot read {checksums_path} (mode {file_mode_summary(checksums_path)}): "
            "permission denied"
        ) from exc
    entries = parse_checksums(text)
    listed = {path: digest for path, digest in entries}
    actual = {
        relative_to_root(root, path)
        for path in _walk_files(root)
        if path.is_file() and path.name != CHECKSUMS_FILENAME
    }
    missing = sorted(set(listed) - actual)
    extra = sorted(actual - set(listed))
    if extra:
        raise DistributionValidationError(
            "CHECKSUMS.sha256 does not cover published files: " + ", ".join(extra[:5])
        )
    if missing and not allow_missing:
        raise DistributionValidationError(
            "CHECKSUMS.sha256 lists missing files: " + ", ".join(missing[:5])
        )
    records: dict[str, dict[str, Any]] = {}
    for path, expected in entries:
        file_path = root / path
        if not file_path.is_file():
            if allow_missing:
                continue
            raise DistributionValidationError(f"required artifact is missing: {path}")
        if is_lfs_pointer(file_path):
            raise DistributionValidationError(
                f"{path} is a Git-LFS pointer, not the verified artifact payload"
            )
        actual_hash = sha256_file(file_path)
        if actual_hash != expected:
            raise DistributionValidationError(
                f"{path} SHA-256 mismatch: expected {expected}, actual {actual_hash}"
            )
        records[path] = {
            "path": path,
            "bytes": file_path.stat().st_size,
            "sha256": actual_hash,
        }
    return records


def _required_published_paths(distribution: dict[str, Any]) -> list[str]:
    artifact = distribution.get("artifact") or {}
    paths = ["README.md", "LICENSE", "NOTICE", "distribution.json"]
    for key in ("bmodel", "tokenizer_gguf", "manifest", "comparison"):
        record = artifact.get(key)
        if isinstance(record, dict) and isinstance(record.get("path"), str):
            paths.append(record["path"])
    return sorted(set(paths))


def verify_staged_tree(
    root: Path,
    distribution: dict[str, Any],
    *,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Verify a staged tree against distribution.json and CHECKSUMS.sha256."""

    validate_distribution_metadata(distribution)
    checksum_records = verify_checksums(root, allow_missing=not require_complete)
    missing: list[str] = []
    for relative in _required_published_paths(distribution):
        path = root / relative
        if not path.is_file():
            missing.append(relative)
    config_dir = root / "config"
    if not config_dir.is_dir() or not any(path.is_file() for path in config_dir.rglob("*")):
        missing.append("config/")
    if missing and require_complete:
        raise DistributionValidationError(
            "required artifact is missing: " + ", ".join(sorted(set(missing)))
        )

    records: dict[str, dict[str, Any]] = {}
    for record in distribution.get("files") or []:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise DistributionValidationError("distribution.files entries must be objects")
        relative = record["path"]
        path = root / relative
        if not path.is_file():
            if require_complete:
                raise DistributionValidationError(
                    f"distribution.files lists missing file: {relative}"
                )
            missing.append(relative)
            continue
        actual_bytes = path.stat().st_size
        actual_sha = checksum_records.get(relative, {}).get("sha256")
        if actual_sha is None:
            actual_sha = sha256_file(path)
        if record.get("bytes") != actual_bytes:
            raise DistributionValidationError(
                f"{relative} size mismatch: expected {record.get('bytes')}, actual {actual_bytes}"
            )
        if normalize_sha256(record.get("sha256"), f"distribution.files.{relative}") != actual_sha:
            raise DistributionValidationError(
                f"{relative} SHA-256 mismatch: expected {record.get('sha256')}, actual {actual_sha}"
            )
        records[relative] = {
            "path": relative,
            "bytes": actual_bytes,
            "sha256": actual_sha,
        }
    return {
        "records": records,
        "checksum_records": checksum_records,
        "missing": sorted(set(missing)),
    }


def validate_distribution_metadata(distribution: dict[str, Any]) -> None:
    """Validate the versioned machine contract before trusting any file hash."""

    if not isinstance(distribution, dict):
        raise DistributionValidationError("distribution.json must be a JSON object")
    required = (
        "distribution_version",
        "kind",
        "hf_repo",
        "created_at",
        "artifact",
        "provenance",
        "publication",
        "target_gap",
        "labels",
        "files",
    )
    for key in required:
        if key not in distribution:
            raise DistributionValidationError(
                f"distribution.json is missing required field {key!r}"
            )
    if distribution["distribution_version"] != DISTRIBUTION_VERSION:
        raise DistributionValidationError(
            "unsupported distribution_version "
            f"{distribution['distribution_version']!r}; expected {DISTRIBUTION_VERSION}"
        )
    kind = distribution["kind"]
    if kind not in KINDS:
        raise DistributionValidationError(
            f"distribution.json kind has unknown value {kind!r}"
        )
    if not isinstance(distribution["hf_repo"], str) or not distribution["hf_repo"].strip():
        raise DistributionValidationError("distribution.json hf_repo must be a non-empty string")
    if not isinstance(distribution["created_at"], str) or not distribution["created_at"].strip():
        raise DistributionValidationError("distribution.json created_at must be a non-empty string")
    labels = distribution["labels"]
    if not isinstance(labels, dict):
        raise DistributionValidationError("distribution.json labels must be an object")
    for key in (
        "is_target_model",
        "is_full_qwen4",
        "runtime_execution",
        "numeric_parity",
        "qsa",
        "mtp",
        "ple_table",
    ):
        if key not in labels:
            raise DistributionValidationError(
                f"distribution.json labels is missing required field {key!r}"
            )
    artifact = distribution["artifact"]
    if not isinstance(artifact, dict):
        raise DistributionValidationError("distribution.json artifact must be an object")
    for key in (
        "model_name",
        "architecture",
        "target_chip",
        "ctx",
        "nets",
        "bmodel",
        "tokenizer_gguf",
        "manifest",
        "comparison",
    ):
        if key not in artifact:
            raise DistributionValidationError(
                f"distribution.json artifact is missing required field {key!r}"
            )
    for key in ("bmodel", "tokenizer_gguf", "manifest", "comparison"):
        record = artifact[key]
        if not isinstance(record, dict):
            raise DistributionValidationError(
                f"distribution.json artifact.{key} must be an object"
            )
        if not isinstance(record.get("path"), str) or not record["path"]:
            raise DistributionValidationError(
                f"distribution.json artifact.{key}.path must be a non-empty string"
            )
        normalize_sha256(record.get("sha256"), f"artifact.{key}.sha256")
        if not isinstance(record.get("bytes"), int) or isinstance(record.get("bytes"), bool):
            raise DistributionValidationError(
                f"distribution.json artifact.{key}.bytes must be an integer"
            )
    if not isinstance(artifact.get("nets"), int) or isinstance(artifact.get("nets"), bool):
        raise DistributionValidationError("distribution.json artifact.nets must be an integer")
    if not isinstance(artifact.get("ctx"), int) or isinstance(artifact.get("ctx"), bool):
        raise DistributionValidationError("distribution.json artifact.ctx must be an integer")
    target_gap = distribution["target_gap"]
    if not isinstance(target_gap, dict):
        raise DistributionValidationError("distribution.json target_gap must be an object")
    full = target_gap.get("full_qwen4_8k")
    allowed_gap_status = (
        ("not_available",)
        if kind != "target_model"
        else ("not_available", "available")
    )
    if not isinstance(full, dict) or full.get("status") not in allowed_gap_status:
        raise DistributionValidationError(
            "distribution.json target_gap.full_qwen4_8k.status must be "
            + " or ".join(repr(value) for value in allowed_gap_status)
        )
    if not isinstance(distribution["files"], list):
        raise DistributionValidationError("distribution.json files must be an array")


def assert_safe_staging_dir(input_dir: Path, staging_dir: Path) -> None:
    """Refuse staging paths that would overwrite the source or escape its parent."""

    input_resolved = input_dir.resolve()
    staging_resolved = staging_dir.resolve()
    if staging_resolved == input_resolved:
        raise DistributionStagingError("staging directory cannot be the input directory")
    if staging_resolved in input_resolved.parents:
        raise DistributionStagingError(
            "staging directory cannot be a parent of the input directory"
        )
    if staging_resolved == Path(staging_resolved.anchor):
        raise DistributionStagingError("refusing to use a filesystem root as staging")


def _copy_file(source: Path, destination: Path, *, expected_sha: str, force: bool) -> None:
    if destination.exists():
        if destination.is_dir():
            raise DistributionStagingError(f"staging path is a directory: {destination}")
        if destination.stat().st_size == source.stat().st_size:
            if sha256_file(destination) == expected_sha:
                return
        if not force:
            raise DistributionStagingError(
                f"staging file already exists with different content: {destination}; "
                "pass --force to replace the staging tree"
            )
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(source, destination)
    except PermissionError as exc:
        raise DistributionStagingError(
            f"cannot read {source} (mode {file_mode_summary(source)}): permission denied"
        ) from exc
    except OSError as exc:
        raise DistributionStagingError(f"cannot copy {source} to {destination}: {exc}") from exc


def unexpected_staged_paths(staging_dir: Path) -> list[str]:
    """Return staging files outside the required/optional/config/generated allowlist."""

    allowed = set(REQUIRED_SOURCE_FILES) | set(OPTIONAL_SOURCE_FILES) | set(GENERATED_FILES)
    unexpected: list[str] = []
    for path in _walk_files(staging_dir):
        if not path.is_file():
            continue
        relative = relative_to_root(staging_dir, path)
        if relative in allowed:
            continue
        if relative.startswith("config/"):
            continue
        unexpected.append(relative)
    return sorted(unexpected)


def stage_source_tree(
    input_dir: Path,
    staging_dir: Path,
    manifest: dict[str, Any],
    facts: dict[str, Any],
    *,
    force: bool = False,
) -> list[str]:
    """Copy only the required/optional allowlisted files into the staging tree."""

    assert_safe_staging_dir(input_dir, staging_dir)
    paths = facts.get("paths") or artifact_paths(input_dir, manifest)
    if staging_dir.exists():
        if not staging_dir.is_dir():
            raise DistributionStagingError(f"staging path is not a directory: {staging_dir}")
        if force:
            shutil.rmtree(staging_dir)
        else:
            existing = [path for path in staging_dir.iterdir()]
            if existing and not (staging_dir / DISTRIBUTION_FILENAME).exists():
                raise DistributionStagingError(
                    f"staging directory is not empty and has no {DISTRIBUTION_FILENAME}: "
                    f"{staging_dir}; pass --force to replace it"
                )
    staging_dir.mkdir(parents=True, exist_ok=True)

    source_hash_by_relative: dict[str, str] = {
        "model.bmodel": facts["bmodel"]["sha256"],
        "tokenizer.gguf": facts["tokenizer_gguf"]["sha256"],
        "manifest.json": facts["manifest"]["sha256"],
        facts["comparison"]["path"]: facts["comparison"]["sha256"],
    }
    copies: list[tuple[Path, str]] = [
        (paths["model.bmodel"], "model.bmodel"),
        (paths["tokenizer.gguf"], "tokenizer.gguf"),
        (input_dir / "manifest.json", "manifest.json"),
        (paths["comparison.json"], facts["comparison"]["path"]),
    ]
    config_dir = paths["config"]
    for path in sorted(config_dir.rglob("*")):
        if path.is_file():
            relative = relative_to_root(input_dir, path)
            copies.append((path, relative))
    for name in OPTIONAL_SOURCE_FILES:
        path = paths[name]
        if path.exists() and path.is_file():
            copies.append((path, name))

    staged: list[str] = []
    for source, relative in copies:
        if not source.is_file():
            raise DistributionStagingError(f"source file disappeared: {source}")
        expected = source_hash_by_relative.get(relative)
        if expected is None:
            expected = sha256_file(source)
        destination = staging_dir / relative
        _copy_file(source, destination, expected_sha=expected, force=force)
        staged.append(relative)
    return sorted(staged)
