"""Versioned resume state and atomic artifact writes.

Only a completed net with a matching recipe hash and matching bmodel digest is
skipped on resume.  Temporary MLIR/weight files are never part of validity.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..errors import CompileError

STATE_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def file_sha256(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            while True:
                block = handle.read(chunk_size)
                if not block:
                    break
                digest.update(block)
    except OSError as exc:
        raise CompileError(f"cannot hash {path}: {exc}") from exc
    return "sha256:" + digest.hexdigest()


def write_json_atomic(path: Path | str, document: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=destination.name + ".",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(document, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        os.replace(temporary, destination)
    except OSError as exc:
        if temporary.exists():
            temporary.unlink()
        raise CompileError(f"cannot write {destination}: {exc}") from exc
    return destination


def empty_state(recipe_hash: str) -> dict[str, Any]:
    return {"version": STATE_VERSION, "recipe_hash": recipe_hash, "nets": {}}


def load_state(path: Path | str, *, recipe_hash: str) -> dict[str, Any]:
    state_path = Path(path)
    if not state_path.is_file():
        return empty_state(recipe_hash)
    try:
        document = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty_state(recipe_hash)
    if not isinstance(document, dict) or document.get("version") != STATE_VERSION:
        return empty_state(recipe_hash)
    if document.get("recipe_hash") != recipe_hash:
        return empty_state(recipe_hash)
    if not isinstance(document.get("nets"), dict):
        return empty_state(recipe_hash)
    return document


def save_state(path: Path | str, state: dict[str, Any]) -> Path:
    return write_json_atomic(path, state)


def is_net_complete(
    state: dict[str, Any],
    net: str,
    bmodel_path: Path | str,
    *,
    recipe_hash: str,
) -> bool:
    if state.get("recipe_hash") != recipe_hash:
        return False
    entry = state.get("nets", {}).get(net)
    if not isinstance(entry, dict) or entry.get("status") != "complete":
        return False
    path = Path(bmodel_path)
    if not path.is_file():
        return False
    recorded = entry.get("bmodel_sha256")
    size = entry.get("size")
    if not isinstance(recorded, str) or size != path.stat().st_size:
        return False
    return file_sha256(path) == recorded


def record_success(
    state: dict[str, Any],
    *,
    net: str,
    mlir_path: Path | str,
    bmodel_path: Path | str,
    argv: list[str],
    recipe_hash: str,
    with_size: bool = True,
) -> None:
    state["recipe_hash"] = recipe_hash
    state.setdefault("version", STATE_VERSION)
    nets = state.setdefault("nets", {})
    mlir = Path(mlir_path)
    bmodel = Path(bmodel_path)
    nets[net] = {
        "status": "complete",
        "mlir_sha256": file_sha256(mlir) if mlir.is_file() else None,
        "bmodel_sha256": file_sha256(bmodel),
        "size": bmodel.stat().st_size,
        "argv": list(argv),
        "with_size": bool(with_size),
        "completed_at": utc_now(),
    }


def record_failure(state: dict[str, Any], *, net: str, reason: str) -> None:
    nets = state.setdefault("nets", {})
    previous = nets.get(net) if isinstance(nets.get(net), dict) else {}
    nets[net] = {
        **previous,
        "status": "failed",
        "reason": reason,
        "failed_at": utc_now(),
    }


__all__ = [
    "STATE_VERSION",
    "empty_state",
    "file_sha256",
    "is_net_complete",
    "load_state",
    "record_failure",
    "record_success",
    "save_state",
    "utc_now",
    "write_json_atomic",
]
