"""Deterministic source resolution and provenance hashing.

HF repo ids use ``huggingface_hub.snapshot_download``.  Local directories and
local GGUF files are read in place and never trigger a network call.
"""

from __future__ import annotations

import hashlib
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

    @property
    def is_gguf(self) -> bool:
        return self.gguf_path is not None

    def manifest_source(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "revision": self.resolved_revision or self.revision or "local",
            "files": dict(self.files),
            "gguf_sha256": self.gguf_sha256,
        }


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
    )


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

    local_path = Path(source).expanduser()
    if local_path.exists():
        return _resolve_local(
            source,
            local_path,
            file,
            revision,
            compute_hashes=compute_hashes,
        )

    if _looks_like_missing_path(source):
        raise SourceResolutionError(f"source path does not exist: {source}")

    return _resolve_hf_repo(
        source,
        file=file,
        revision=revision,
        mode=mode,
        snapshot_download=snapshot_download,
        compute_hashes=compute_hashes,
    )
