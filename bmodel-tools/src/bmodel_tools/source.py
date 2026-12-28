"""Deterministic source resolution and provenance hashing.

HF repo ids use ``huggingface_hub.snapshot_download``.  Local directories and
local GGUF files are read in place and never trigger a network call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import SourceResolutionError

INFO_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer*",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "*.model",
)

CONVERSION_ALLOW_PATTERNS: tuple[str, ...] = INFO_ALLOW_PATTERNS + (
    "*.safetensors",
    "*.safetensors.index.json",
    "model.safetensors.index.json",
)

# Files whose hashes are recorded in manifest v1.  Weight payloads are large and
# are covered by the weight index rather than hashed one by one.
HASH_FILE_NAMES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
)

SOURCE_KINDS = ("hf_repo", "local_hf", "local_gguf")

SOURCE_PREFERENCES = ("auto", "gptq", "autoround", "gguf", "bf16")

# Exact-finetune sources for the pinned M2 target, in the D3 preference order.
PINNED_FINETUNE = "hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled"
SOURCE_CANDIDATES: dict[str, dict[str, Any]] = {
    "gptq": {
        "repo": "Sociopacific/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-Int4",
        "file": None,
        "shards": 6,
        "bytes": 22_765_455_909,
        "kind": "gptq",
        "bits": 4,
        "group_size": 128,
        "symmetric": True,
    },
    "autoround": {
        "repo": (
            "LeaderboardModel1/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-"
            "AutoRound-W4A16-RTN"
        ),
        "file": None,
        "shards": 5,
        "bytes": 20_900_000_000,
        "kind": "auto-round",
        "bits": 4,
        "group_size": 128,
        "symmetric": True,
    },
    "gguf": {
        "repo": "hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GGUF",
        "file": "Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-Q4_K_M.gguf",
        "shards": 1,
        "bytes": 21_200_000_000,
        "kind": "gguf",
        "bits": 4,
        "group_size": 32,
        "symmetric": True,
    },
    "bf16": {
        "repo": PINNED_FINETUNE,
        "file": None,
        "shards": 0,
        "bytes": 72_000_000_000,
        "kind": "bf16",
        "bits": 16,
        "group_size": 0,
        "symmetric": False,
    },
}
SOURCE_PREFERENCE_ORDER = ("gptq", "autoround", "gguf", "bf16")

# Qwen4-35B-A3B source identities.  This table is deliberately separate from the
# pinned Qwen3.6 table above; adding Qwen4 must not change Qwen3.6 resolution.
QWEN4_SWIFT_REPO = "ukisai/Swift-Qwen4-35B-A3B"
QWEN4_BASE_REPO = "Qwen/Qwen4-35B-A3B"
QWEN4_GGUF_REPO = "antirez/qwen4-35b-a3b-gguf"
QWEN4_GGUF_FILE = "Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
QWEN4_GGUF_BF16_FILE = "Qwen4-35B-A3B-BF16.gguf"
QWEN4_GGUF_BYTES = 66_253_000_000
QWEN4_GGUF_BYTES_WITHOUT_TABLE = 25_300_000_000
QWEN4_HF_BYTES = 113_646_523_896
QWEN4_TABLE_BYTES = 40_960_917_504
QWEN4_TABLE_ROWS = 160_003_584
QWEN4_TABLE_HEAD_DIM = 128
QWEN4_TABLE_SHARDS = 128
QWEN4_TABLE_PATTERN = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
)
QWEN4_GGUF_TABLE_TENSOR = "per_layer_token_embd.weight"

QWEN4_SOURCE_CANDIDATES: dict[str, dict[str, Any]] = {
    "auto": {
        "repo": QWEN4_SWIFT_REPO,
        "file": None,
        "shards": 33,
        "bytes": QWEN4_HF_BYTES,
        "kind": "bf16",
        "bits": 16,
        "group_size": 0,
        "symmetric": False,
        "weight_identity": "exact_finetune",
        "exact_finetune": True,
    },
    "bf16": {
        "repo": QWEN4_SWIFT_REPO,
        "file": None,
        "shards": 33,
        "bytes": QWEN4_HF_BYTES,
        "kind": "bf16",
        "bits": 16,
        "group_size": 0,
        "symmetric": False,
        "weight_identity": "exact_finetune",
        "exact_finetune": True,
    },
    "gguf": {
        "repo": QWEN4_GGUF_REPO,
        "file": QWEN4_GGUF_FILE,
        "shards": 1,
        "bytes": QWEN4_GGUF_BYTES,
        "kind": "gguf",
        "bits": 4,
        "group_size": 32,
        "symmetric": True,
        "weight_identity": "base_or_other",
        "exact_finetune": False,
        "metadata_only": True,
    },
}
# No exact-finetune Qwen4 GPTQ/AutoRound repo is pinned or verified.  An
# operator may pass one explicitly; it is accepted as a weight-identity mismatch
# and the local converter's read_quantized path must accept its packing.
QWEN4_PREQUANTIZED_CANDIDATES: tuple[dict[str, Any], ...] = ()
QWEN4_SOURCE_REPOS = (QWEN4_SWIFT_REPO, QWEN4_BASE_REPO, QWEN4_GGUF_REPO)
QWEN4_BASE_CANDIDATE: dict[str, Any] = {
    "repo": QWEN4_BASE_REPO,
    "file": None,
    "shards": 33,
    "bytes": QWEN4_HF_BYTES,
    "kind": "bf16",
    "bits": 16,
    "group_size": 0,
    "symmetric": False,
    "weight_identity": "base_or_other",
    "exact_finetune": False,
}


def is_qwen4_source_id(source: str) -> bool:
    return str(source) in QWEN4_SOURCE_REPOS

QUANT_CONFIG_FILENAMES = (
    "quantize_config.json",
    "quantization_config.json",
)


def normalize_source_preference(value: str | None) -> str:
    normalized = str(value or "auto").strip().lower()
    if normalized not in SOURCE_PREFERENCES:
        raise SourceResolutionError(
            f"unsupported source preference {value!r}; expected one of "
            + ", ".join(SOURCE_PREFERENCES)
        )
    return normalized


source_preference = normalize_source_preference


def _known_finetune_source(source: str) -> bool:
    if source == PINNED_FINETUNE:
        return True
    return any(candidate["repo"] == source for candidate in SOURCE_CANDIDATES.values())


def preferred_source(source: str, preference: str | None = "auto") -> dict[str, Any] | None:
    """Map a known exact-finetune repo onto the preferred source.

    Local paths and unrelated repo ids are returned unchanged by the caller.
    ``auto`` picks the first supported pre-quantized source; the BF16 checkpoint
    is only selected with an explicit ``bf16`` preference.
    """

    resolved = normalize_source_preference(preference)
    if source == QWEN4_SWIFT_REPO:
        # ``auto`` for the Swift finetune selects BF16: no exact-finetune
        # Qwen4 GPTQ/AutoRound repo is pinned.  Explicit gptq/autoround is
        # returned as None so the caller uses the operator's source unchanged.
        if resolved in ("auto", "bf16"):
            return dict(QWEN4_SOURCE_CANDIDATES["bf16"])
        return None
    if source == QWEN4_BASE_REPO:
        return dict(QWEN4_BASE_CANDIDATE)
    if source == QWEN4_GGUF_REPO:
        if resolved in ("auto", "gguf"):
            return dict(QWEN4_SOURCE_CANDIDATES["gguf"])
        return None
    if not _known_finetune_source(source):
        return None
    if resolved == "auto":
        resolved = SOURCE_PREFERENCE_ORDER[0]
    candidate = dict(SOURCE_CANDIDATES[resolved])
    return candidate


def parse_quantization_config(root: Path | str) -> dict[str, Any] | None:
    """Parse HF/GPTQ/AutoRound/GGUF quantization metadata, without weights."""

    root = Path(root)
    config: dict[str, Any] = {}
    config_path = root / "config.json"
    if config_path.is_file():
        try:
            document = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            document = {}
        if isinstance(document, dict):
            nested = document.get("text_config")
            for candidate in (document, nested):
                if isinstance(candidate, dict) and isinstance(
                    candidate.get("quantization_config"), dict
                ):
                    config.update(candidate["quantization_config"])
                    break
    for name in QUANT_CONFIG_FILENAMES:
        path = root / name
        if not path.is_file():
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(document, dict):
            config.update(document)
            break
    if not config:
        return None

    method = config.get("quant_method") or config.get("method")
    group_size = config.get("group_size")
    bits = config.get("bits") or config.get("w_bit") or config.get("weight_bits")
    if method and "auto" in str(method) and "round" in str(method):
        method = "auto-round"
    symmetric = config.get("sym")
    if symmetric is None:
        symmetric = config.get("symmetric")
    dynamic = config.get("dynamic")
    dynamic_patterns: list[str] = []
    if isinstance(dynamic, dict):
        dynamic_patterns = sorted(str(key) for key in dynamic)
    elif isinstance(dynamic, list):
        dynamic_patterns = [str(key) for key in dynamic]
    return {
        "method": str(method) if method else None,
        "bits": int(bits) if bits is not None else None,
        "group_size": int(group_size) if group_size is not None else None,
        "symmetric": bool(symmetric) if symmetric is not None else None,
        "dynamic_patterns": dynamic_patterns,
        "checkpoint_format": config.get("checkpoint_format"),
        "pack_dtype": config.get("pack_dtype"),
    }


SUPPORTED_QUANT_METHODS = ("gptq", "awq", "auto-round", "compressed-tensors", "fp8")


def validate_quantization(quantization: dict[str, Any] | None, *, source_id: str) -> None:
    if not quantization:
        return
    method = quantization.get("method")
    if method is None:
        return
    normalized = str(method).strip().lower()
    if normalized == "auto-round":
        normalized = "auto-round"
    if normalized not in SUPPORTED_QUANT_METHODS:
        raise SourceResolutionError(
            f"source {source_id} declares quantization method {method!r}, which the "
            "pinned tpu_mlir==1.31 converter cannot read; select the GPTQ/AutoRound/GGUF "
            "exact-finetune fallback explicitly instead of letting the tool re-quantize "
            "a different checkpoint"
        )
    if normalized == "awq" and (quantization.get("checkpoint_format") or "gemm") != "gemm":
        raise SourceResolutionError(
            f"source {source_id} uses AWQ checkpoint_format "
            f"{quantization.get('checkpoint_format')!r}; only AWQ gemm is supported"
        )


def mtp_weights_present(root: Path | str) -> bool | None:
    """Return whether the safetensors index names ``mtp.*`` tensors."""

    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return None
    try:
        document = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    weight_map = document.get("weight_map") if isinstance(document, dict) else None
    if not isinstance(weight_map, dict):
        return None
    return any(".mtp." in str(name) or str(name).startswith("mtp.") for name in weight_map)


def qwen4_table_identity(root: Path | str) -> dict[str, Any] | None:
    """Record the PLE n-gram table from the HF index without reading payloads."""

    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return None
    try:
        document = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    weight_map = document.get("weight_map") if isinstance(document, dict) else None
    if not isinstance(weight_map, dict):
        return None
    shards = sorted(
        name
        for name in weight_map
        if "ple_embedding.ngram_embedding.shard_" in str(name)
        and str(name).endswith(".weight")
    )
    if not shards:
        return None
    return {
        "tensor_pattern": QWEN4_TABLE_PATTERN,
        "gguf_tensor": QWEN4_GGUF_TABLE_TENSOR,
        "shard_count": len(shards),
        "rows": QWEN4_TABLE_ROWS,
        "head_dim": QWEN4_TABLE_HEAD_DIM,
        "row_bytes": QWEN4_TABLE_HEAD_DIM * 2,
        "dtype": "bf16",
        "bytes": QWEN4_TABLE_BYTES,
        "present": True,
        "included": False,
        "shards": shards,
    }


def qwen4_table_shard_files(root: Path | str) -> set[str]:
    """Return the safetensors files named by the PLE table index entries."""

    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return set()
    try:
        document = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    weight_map = document.get("weight_map") if isinstance(document, dict) else None
    if not isinstance(weight_map, dict):
        return set()
    files: set[str] = set()
    for name, shard in weight_map.items():
        if "ple_embedding.ngram_embedding" in str(name):
            files.add(str(shard))
    return files


def _config_model_type(root: Path | str) -> str | None:
    path = Path(root) / "config.json"
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(document, dict):
        return None
    model_type = document.get("model_type")
    if model_type:
        return str(model_type).lower()
    nested = document.get("text_config")
    if isinstance(nested, dict) and nested.get("model_type"):
        return str(nested["model_type"]).lower()
    return None


def _qwen4_weight_identity(
    *, source_id: str, root: Path | str | None, is_gguf: bool
) -> tuple[str, bool]:
    if source_id == QWEN4_BASE_REPO or is_gguf:
        return "base_or_other", False
    if source_id == QWEN4_SWIFT_REPO:
        return "exact_finetune", True
    if root is not None and _config_model_type(root) in (
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4exp",
    ):
        return "exact_finetune", True
    return "unknown", False


def _gguf_architecture(path: Path) -> str | None:
    from .gguf_writer import read_gguf

    try:
        document = read_gguf(path, read_tensors=False)
    except Exception:
        return None
    value = document.metadata.get("general.architecture")
    return str(value) if value else None


def qwen4_gguf_metadata_only(path: Path | str) -> bool:
    return _gguf_architecture(Path(path)) == "qwen4exp"


def reject_qwen4_gguf_weight_conversion(path: Path | str) -> None:
    from .errors import Qwen4GGUFWeightsNotImplemented

    raise Qwen4GGUFWeightsNotImplemented(
        "qwen4exp GGUF weight conversion is not implemented in M3; use the HF "
        f"BF16/GPTQ source ({QWEN4_SWIFT_REPO}), the GGUF {Path(path).name} is "
        "metadata/tokenizer/table only"
    )


@dataclass
class ResolvedSource:
    kind: str
    id: str
    root: Path
    revision: str | None = None
    resolved_revision: str | None = None
    config_path: Path | None = None
    gguf_path: Path | None = None
    files: dict[str, str] = field(default_factory=dict)
    gguf_sha256: str | None = None
    allow_patterns: tuple[str, ...] = ()
    quantization: dict[str, Any] | None = None
    mtp_weights_present: bool | None = None
    weight_identity: str = "unknown"
    exact_finetune: bool = False
    external_table: dict[str, Any] | None = None
    metadata_only: bool = False

    @property
    def is_gguf(self) -> bool:
        return self.gguf_path is not None

    def manifest_source(self) -> dict[str, Any]:
        section = {
            "kind": self.kind,
            "id": self.id,
            "revision": self.resolved_revision or self.revision or "local",
            "files": dict(self.files),
            "gguf_sha256": self.gguf_sha256,
            "quantization": dict(self.quantization) if self.quantization else None,
            "mtp_weights_present": self.mtp_weights_present,
            "weight_identity": self.weight_identity,
            "exact_finetune": self.exact_finetune,
        }
        if self.external_table is not None:
            section["external_table"] = dict(self.external_table)
        if self.metadata_only:
            section["metadata_only"] = True
        return section


def _load_snapshot_download() -> Callable[..., str]:
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised on minimal hosts
        raise SourceResolutionError(
            "huggingface_hub is required to resolve HF repo ids; install the host "
            "requirements with 'pip install -r requirements.txt'"
        ) from exc
    return snapshot_download


def _looks_like_missing_path(source: str) -> bool:
    return (
        source.endswith(".gguf")
        or source.startswith(("./", "../", "/", "~"))
        or os.path.isabs(source)
        or "\\" in source
    )


def _validate_file_option(file: str | None) -> None:
    if file is not None and Path(file).suffix.lower() != ".gguf":
        raise SourceResolutionError(f"--file currently names only GGUF files, got {file!r}")


def _resolved_revision_from_snapshot(path: Path, requested: str | None) -> str | None:
    """Read the commit id from a standard HF cache snapshot path when present."""

    parts = path.parts
    if "snapshots" in parts:
        index = parts.index("snapshots")
        if index + 1 < len(parts):
            candidate = parts[index + 1]
            if re.fullmatch(r"[0-9a-f]{40}", candidate):
                return candidate
    if requested and re.fullmatch(r"[0-9a-f]{40}", requested):
        return requested
    return requested


def _find_gguf_files(root: Path) -> list[Path]:
    try:
        return sorted(path for path in root.rglob("*.gguf") if path.is_file())
    except OSError as exc:
        raise SourceResolutionError(f"cannot scan {root} for GGUF files: {exc}") from exc


def _select_gguf(root: Path, file: str | None) -> Path | None:
    if file is not None:
        candidate = Path(file)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.is_file():
            raise SourceResolutionError(f"requested GGUF file does not exist: {file}")
        return candidate

    candidates = _find_gguf_files(root)
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        names = ", ".join(str(path.relative_to(root)) for path in candidates)
        raise SourceResolutionError("multiple GGUF files found; select one with --file: " + names)
    return None


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                block = handle.read(chunk_size)
                if not block:
                    break
                digest.update(block)
    except OSError as exc:
        raise SourceResolutionError(f"cannot hash {path}: {exc}") from exc
    return "sha256:" + digest.hexdigest()


def _hash_paths(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for name in HASH_FILE_NAMES:
        path = root / name
        if path.is_file():
            candidates.append(path)
    for pattern in ("tokenizer*", "*.model"):
        candidates.extend(path for path in sorted(root.glob(pattern)) if path.is_file())
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def _collect_hashes(root: Path, gguf_path: Path | None) -> tuple[dict[str, str], str | None]:
    if gguf_path is not None:
        digest = sha256_file(gguf_path)
        key = gguf_path.name if gguf_path.parent == root else gguf_path.relative_to(root).as_posix()
        return {key: digest}, digest

    files: dict[str, str] = {}
    for path in _hash_paths(root):
        try:
            key = path.relative_to(root).as_posix()
        except ValueError:
            key = path.name
        files[key] = sha256_file(path)
    return files, None


def _make_source(
    *,
    kind: str,
    source_id: str,
    root: Path,
    revision: str | None,
    resolved_revision: str | None,
    config_path: Path | None = None,
    gguf_path: Path | None = None,
    allow_patterns: tuple[str, ...] = (),
    compute_hashes: bool = True,
) -> ResolvedSource:
    if compute_hashes:
        files, gguf_sha = _collect_hashes(root, gguf_path)
    else:
        files, gguf_sha = {}, None
    quantization = parse_quantization_config(root) if gguf_path is None else None
    if quantization is not None:
        validate_quantization(quantization, source_id=source_id)
    weight_identity, exact_finetune = _qwen4_weight_identity(
        source_id=source_id,
        root=root if gguf_path is None else None,
        is_gguf=gguf_path is not None,
    )
    table = (
        qwen4_table_identity(root)
        if gguf_path is None and exact_finetune
        else None
    )
    metadata_only = bool(
        gguf_path is not None and qwen4_gguf_metadata_only(gguf_path)
    )
    return ResolvedSource(
        kind=kind,
        id=source_id,
        root=root,
        revision=revision,
        resolved_revision=resolved_revision,
        config_path=config_path,
        gguf_path=gguf_path,
        files=files,
        gguf_sha256=gguf_sha,
        allow_patterns=allow_patterns,
        quantization=quantization,
        mtp_weights_present=(
            mtp_weights_present(root) if gguf_path is None and root.is_dir() else None
        ),
        weight_identity=weight_identity,
        exact_finetune=exact_finetune,
        external_table=table,
        metadata_only=metadata_only,
    )


def _resolve_local(
    source: str,
    path: Path,
    file: str | None,
    revision: str | None,
    *,
    compute_hashes: bool,
) -> ResolvedSource:
    del revision  # Local sources have no hub revision.

    if path.is_file():
        if file is not None:
            raise SourceResolutionError("--file is only valid for a repo or directory source")
        if path.suffix.lower() != ".gguf":
            raise SourceResolutionError(
                f"unsupported local source {path}; expected a GGUF file or an HF directory"
            )
        return _make_source(
            kind="local_gguf",
            source_id=source,
            root=path.parent,
            revision="local",
            resolved_revision="local",
            gguf_path=path,
            compute_hashes=compute_hashes,
        )

    if not path.is_dir():
        raise SourceResolutionError(f"source path is neither a file nor a directory: {source}")

    if file is not None:
        gguf_path = _select_gguf(path, file)
        assert gguf_path is not None
        return _make_source(
            kind="local_gguf",
            source_id=source,
            root=path,
            revision="local",
            resolved_revision="local",
            gguf_path=gguf_path,
            compute_hashes=compute_hashes,
        )

    config_path = path / "config.json"
    if config_path.is_file():
        return _make_source(
            kind="local_hf",
            source_id=source,
            root=path,
            revision="local",
            resolved_revision="local",
            config_path=config_path,
            compute_hashes=compute_hashes,
        )

    gguf_path = _select_gguf(path, None)
    if gguf_path is not None:
        return _make_source(
            kind="local_gguf",
            source_id=source,
            root=path,
            revision="local",
            resolved_revision="local",
            gguf_path=gguf_path,
            compute_hashes=compute_hashes,
        )

    raise SourceResolutionError(f"directory has no config.json and no GGUF file: {source}")


def ensure_conversion_files(
    resolved: ResolvedSource,
    *,
    snapshot_download: Callable[..., str] | None = None,
) -> ResolvedSource:
    """Fetch the weight shards for an HF repo after the compiler probe passed.

    ``create_plan`` deliberately resolves metadata only.  Conversion calls this
    helper after the Python 3.10/``tpu_mlir`` probe so a missing compiler never
    triggers a multi-gigabyte download.
    """

    if resolved.kind != "hf_repo":
        return resolved
    downloader = snapshot_download or _load_snapshot_download()
    try:
        snapshot = downloader(
            repo_id=resolved.id,
            revision=resolved.revision,
            allow_patterns=list(CONVERSION_ALLOW_PATTERNS),
        )
    except Exception as exc:
        raise SourceResolutionError(
            f"failed to fetch conversion files for {resolved.id!r} at "
            f"{resolved.revision or 'main'}: {exc}"
        ) from exc
    root = Path(snapshot)
    config_path = root / "config.json"
    quantization = parse_quantization_config(root)
    if quantization is not None:
        validate_quantization(quantization, source_id=resolved.id)
    return ResolvedSource(
        kind=resolved.kind,
        id=resolved.id,
        root=root,
        revision=resolved.revision,
        resolved_revision=resolved.resolved_revision,
        config_path=config_path if config_path.is_file() else resolved.config_path,
        gguf_path=resolved.gguf_path,
        files={},
        gguf_sha256=None,
        allow_patterns=CONVERSION_ALLOW_PATTERNS,
        quantization=quantization or resolved.quantization,
        mtp_weights_present=(
            mtp_weights_present(root) if root.is_dir() else resolved.mtp_weights_present
        ),
        weight_identity=resolved.weight_identity,
        exact_finetune=resolved.exact_finetune,
        external_table=(
            qwen4_table_identity(root)
            if resolved.external_table is not None
            else resolved.external_table
        ),
        metadata_only=resolved.metadata_only,
    )


def _resolve_qwen4_gguf_metadata_repo(
    source: str,
    *,
    revision: str | None,
    snapshot_download: Callable[..., str] | None,
) -> ResolvedSource:
    """Populate only metadata/tokenizer files for the public Qwen4 GGUF.

    The 61.7 GiB GGUF (including the 41 GB table) is never fetched by
    ``--info``/``--download``; the operator passes ``--tokenizer-gguf`` with an
    explicitly fetched GGUF for conversion.
    """

    downloader = snapshot_download or _load_snapshot_download()
    patterns = INFO_ALLOW_PATTERNS
    try:
        snapshot = downloader(
            repo_id=source,
            revision=revision,
            allow_patterns=list(patterns),
        )
    except Exception as exc:
        raise SourceResolutionError(
            f"failed to resolve Qwen4 GGUF metadata for {source!r} at "
            f"{revision or 'main'}: {exc}"
        ) from exc
    root = Path(snapshot)
    if not root.exists():
        raise SourceResolutionError(f"snapshot_download returned a missing path: {snapshot}")
    resolved = _make_source(
        kind="hf_repo",
        source_id=source,
        root=root,
        revision=revision,
        resolved_revision=_resolved_revision_from_snapshot(root, revision),
        allow_patterns=patterns,
        compute_hashes=False,
    )
    resolved.weight_identity = "base_or_other"
    resolved.exact_finetune = False
    resolved.metadata_only = True
    return resolved


def _resolve_hf_repo(
    source: str,
    *,
    file: str | None,
    revision: str | None,
    mode: str,
    snapshot_download: Callable[..., str] | None,
    compute_hashes: bool,
) -> ResolvedSource:
    downloader = snapshot_download or _load_snapshot_download()

    if file is not None:
        patterns = tuple(dict.fromkeys(INFO_ALLOW_PATTERNS + (file,)))
    elif mode == "download":
        patterns = CONVERSION_ALLOW_PATTERNS
    else:
        patterns = INFO_ALLOW_PATTERNS

    # HF_HOME is honored inside huggingface_hub.  Do not invent a cache_dir.
    try:
        snapshot = downloader(
            repo_id=source,
            revision=revision,
            allow_patterns=list(patterns),
        )
    except Exception as exc:
        raise SourceResolutionError(
            f"failed to resolve HF repo {source!r} at revision {revision or 'main'}: {exc}"
        ) from exc

    snapshot_path = Path(snapshot)
    if not snapshot_path.exists():
        raise SourceResolutionError(f"snapshot_download returned a missing path: {snapshot}")
    resolved_revision = _resolved_revision_from_snapshot(snapshot_path, revision)

    if file is not None:
        gguf_path = _select_gguf(snapshot_path, file)
        assert gguf_path is not None
        return _make_source(
            kind="hf_repo",
            source_id=source,
            root=snapshot_path,
            revision=revision,
            resolved_revision=resolved_revision,
            gguf_path=gguf_path,
            allow_patterns=patterns,
            compute_hashes=compute_hashes,
        )

    config_path = snapshot_path / "config.json"
    if config_path.is_file():
        return _make_source(
            kind="hf_repo",
            source_id=source,
            root=snapshot_path,
            revision=revision,
            resolved_revision=resolved_revision,
            config_path=config_path,
            allow_patterns=patterns,
            compute_hashes=compute_hashes,
        )

    gguf_path = _select_gguf(snapshot_path, None)
    if gguf_path is not None:
        return _make_source(
            kind="hf_repo",
            source_id=source,
            root=snapshot_path,
            revision=revision,
            resolved_revision=resolved_revision,
            gguf_path=gguf_path,
            allow_patterns=patterns,
            compute_hashes=compute_hashes,
        )

    raise SourceResolutionError(
        f"resolved snapshot has no config.json and no GGUF file: {source}; "
        "pass --file for a GGUF repository"
    )


def resolve_source(
    source: str,
    *,
    mode: str = "info",
    file: str | None = None,
    revision: str | None = None,
    snapshot_download: Callable[..., str] | None = None,
    compute_hashes: bool = True,
) -> ResolvedSource:
    """Resolve a repo id, local HF directory, or local GGUF file.

    ``mode`` is ``info`` (metadata only), ``download`` (conversion allow-pattern
    set), or ``convert`` (metadata first; the compiler boundary is checked before
    weights are fetched).  Local paths never call the downloader.
    """

    if mode not in {"info", "download", "convert"}:
        raise SourceResolutionError(f"unknown resolution mode {mode!r}")
    if not str(source).strip():
        raise SourceResolutionError("source cannot be empty")
    _validate_file_option(file)

    metadata_mode = mode in ("info", "download")
    local_path = Path(source).expanduser()
    if local_path.exists():
        local_compute = compute_hashes
        if (
            metadata_mode
            and local_path.is_file()
            and local_path.suffix.lower() == ".gguf"
            and qwen4_gguf_metadata_only(local_path)
        ):
            # --info/--download on the public Qwen4 GGUF must read the header
            # only; never hash or copy the 41 GB table payload.
            local_compute = False
        return _resolve_local(
            source,
            local_path,
            file,
            revision,
            compute_hashes=local_compute,
        )

    if _looks_like_missing_path(source):
        raise SourceResolutionError(f"source path does not exist: {source}")

    qwen4_gguf_metadata = source == QWEN4_GGUF_REPO or (
        file is not None and "qwen4" in str(file).lower()
    )
    if mode == "download" and qwen4_gguf_metadata:
        return _resolve_qwen4_gguf_metadata_repo(
            source,
            revision=revision,
            snapshot_download=snapshot_download,
        )
    if metadata_mode and qwen4_gguf_metadata:
        compute_hashes = False

    return _resolve_hf_repo(
        source,
        file=file,
        revision=revision,
        mode=mode,
        snapshot_download=snapshot_download,
        compute_hashes=compute_hashes,
    )
