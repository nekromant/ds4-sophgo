"""Compiler environment probe.

The probe is intentionally strict and read-only.  It never imports a model, runs
a compiler binary, downloads weights, or writes artifacts; it only verifies the
interpreter, the installed ``tpu_mlir==1.31`` surface, and the three binaries the
adapter needs.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import CompilerAdapterError, CompilerEnvironmentError

REQUIRED_PYTHON = (3, 10)
REQUIRED_TPU_MLIR = "1.31"

BINARY_NAMES: tuple[str, ...] = ("model_deploy.py", "model_tool", "tpuc-opt")

# Imported module -> (class name, required instance attributes/methods).
REQUIRED_LLM_SURFACE: dict[str, tuple[str, tuple[str, ...]]] = {
    "llm.LlmConverter": (
        "LlmConverter",
        ("gen_embedding_lmhead_mlir", "gen_block_mlir", "gen_config", "load_pretrained"),
    ),
    "llm.LlmLoad": ("LlmLoad", ("read", "is_exist")),
    "llm.ModelHandle": ("SafetensorsModelHandle", ()),
}


@dataclass(frozen=True)
class CompilerRuntime:
    python_version: tuple[int, int]
    tpu_mlir_version: str
    binaries: dict[str, str] = field(default_factory=dict)
    module_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "python": ".".join(str(part) for part in self.python_version),
            "tpu_mlir": self.tpu_mlir_version,
            "binaries": dict(self.binaries),
            "modules": dict(self.module_paths),
        }


def _default_importer(name: str) -> Any:
    return importlib.import_module(name)


def _default_which(name: str) -> str | None:
    import shutil

    return shutil.which(name)


def _tpu_mlir_candidate(name: str, tpu_root: str | None) -> Path | None:
    """Prefer the real tool over the console-script wrapper.

    Wheels ship both ``bin/<tool>`` and a thin ``/usr/local/bin/<tool>`` wrapper.
    The wrapper re-executes Python with the wheel's bundled libraries in
    ``LD_LIBRARY_PATH``, which can be less robust than invoking the real tool
    directly.  ``TPUC_ROOT`` is set by importing ``tpu_mlir``.
    """

    if not tpu_root:
        return None
    root = Path(tpu_root)
    if name == "model_deploy.py":
        return root / "python" / "tools" / name
    if name in ("model_tool", "tpuc-opt"):
        return root / "bin" / name
    return None


def find_binary(
    name: str,
    *,
    which: Callable[[str], str | None] | None = None,
    executable: str | None = None,
    tpu_root: str | None = None,
) -> str | None:
    """Resolve a real compiler binary, then PATH, then next to the interpreter."""

    candidate = _tpu_mlir_candidate(name, tpu_root)
    if candidate is not None and candidate.is_file():
        return str(candidate)
    finder = which or _default_which
    found = finder(name)
    if found:
        return str(found)
    executable = executable or sys.executable
    if executable:
        sibling = Path(executable).resolve().parent / name
        if sibling.is_file() and sibling.stat().st_mode & 0o111:
            return str(sibling)
    return None


def resolve_binaries(
    *,
    which: Callable[[str], str | None] | None = None,
    executable: str | None = None,
    tpu_root: str | None = None,
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    missing: list[str] = []
    root = tpu_root if tpu_root is not None else os.environ.get("TPUC_ROOT")
    for name in BINARY_NAMES:
        path = find_binary(name, which=which, executable=executable, tpu_root=root)
        if path is None:
            missing.append(name)
        else:
            resolved[name] = path
    if missing:
        raise CompilerEnvironmentError(
            "conversion requires the tpu_mlir==1.31 compiler binaries; missing from "
            f"PATH: {', '.join(missing)}. Use the sophgo/tpuc_dev:latest image or a "
            "Python 3.10 environment with requirements-tpu.txt installed."
        )
    return resolved


def _import_or_fail(importer: Callable[[str], Any], name: str) -> Any:
    try:
        return importer(name)
    except ImportError as exc:
        raise CompilerEnvironmentError(
            f"conversion requires the Python 3.10 tpu_mlir==1.31 wheel; cannot import "
            f"{name!r} in this environment. Use sophgo/tpuc_dev:latest or install "
            "requirements-tpu.txt into Python 3.10."
        ) from exc


def _require_surface(
    module_name: str,
    class_name: str,
    module: Any,
    attributes: tuple[str, ...],
) -> None:
    qualname = f"{module_name}.{class_name}"
    target = getattr(module, class_name, None)
    if target is None:
        raise CompilerAdapterError(
            f"tpu_mlir==1.31 is missing required class {qualname}; the adapter "
            "will not fall back to llm_convert.py or a different graph."
        )
    if not callable(target):
        raise CompilerAdapterError(f"{qualname} is not callable in tpu_mlir==1.31")
    for attribute in attributes:
        if not hasattr(target, attribute):
            raise CompilerAdapterError(
                f"tpu_mlir==1.31 class {qualname} is missing required attribute "
                f"{attribute!r}; the pinned wheel changed its LLM API. Update the "
                "adapter deliberately instead of silently falling back."
            )


def probe(
    *,
    python_version: tuple[int, int] | None = None,
    module_importer: Callable[[str], Any] | None = None,
    which: Callable[[str], str | None] | None = None,
    executable: str | None = None,
    require_binaries: bool = True,
) -> CompilerRuntime:
    """Verify Python 3.10, the upstream LLM surface, and compiler binaries."""

    version = tuple(python_version or sys.version_info[:2])
    if version != REQUIRED_PYTHON:
        current = ".".join(str(part) for part in version)
        raise CompilerEnvironmentError(
            "conversion requires Python 3.10 and tpu_mlir==1.31; "
            f"this interpreter is Python {current}. Use the sophgo/tpuc_dev:latest "
            "image or a Python 3.10 environment with requirements-tpu.txt installed."
        )

    importer = module_importer or _default_importer
    tpu_mlir = _import_or_fail(importer, "tpu_mlir")

    modules: dict[str, Any] = {"tpu_mlir": tpu_mlir}
    for module_name, (class_name, attributes) in REQUIRED_LLM_SURFACE.items():
        module = _import_or_fail(importer, module_name)
        _require_surface(module_name, class_name, module, attributes)
        modules[module_name] = module

    version_value = getattr(tpu_mlir, "__version__", None)
    if not version_value:
        try:
            pymlir = importer("pymlir")
            version_value = getattr(pymlir, "__version__", None)
        except ImportError:
            pymlir = None
            version_value = None
    version_text = str(version_value) if version_value else "unknown"
    pinned = re.search(r"(?<![\d.])1\.31(?![\d.])", version_text) is not None
    if version_text != "unknown" and not pinned:
        raise CompilerEnvironmentError(
            f"tpu_mlir {version_text} is installed but this adapter is pinned to "
            f"tpu_mlir=={REQUIRED_TPU_MLIR}; pin the wheel or add an explicit adapter"
        )

    binaries = resolve_binaries(which=which, executable=executable) if require_binaries else {}
    module_paths = {
        name: str(getattr(module, "__file__", "unknown"))
        for name, module in modules.items()
        if name != "tpu_mlir"
    }
    return CompilerRuntime(
        python_version=version,
        tpu_mlir_version=version_text,
        binaries=binaries,
        module_paths=module_paths,
    )


__all__ = [
    "BINARY_NAMES",
    "CompilerRuntime",
    "REQUIRED_PYTHON",
    "REQUIRED_TPU_MLIR",
    "find_binary",
    "probe",
    "resolve_binaries",
]
