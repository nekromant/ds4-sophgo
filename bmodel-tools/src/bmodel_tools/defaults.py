"""Deterministic policy defaults, validation, and output-path derivation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import PolicyError

DEFAULT_CHIP = "bm1684x"
DEFAULT_QUANT = "w4bf16"
DEFAULT_CTX_LIMIT = 8192
DEFAULT_PREFILL_CHUNK = 2048
HISTORY_KV_THRESHOLD = 4096
MAX_DEFAULT_WORKERS = 2
DEFAULT_MEMORY_RESERVE_FRACTION = 0.25

SUPPORTED_CHIPS = ("bm1684x",)
SUPPORTED_QUANTS = ("w4bf16",)

QUANT_RECIPES: dict[str, dict[str, Any]] = {
    "w4bf16": {
        "recipe": "w4bf16",
        "weight_bits": 4,
        "group_size": 64,
        "activation": "bf16",
        "symmetric": False,
    }
}


@dataclass(frozen=True)
class Policy:
    chip: str
    quant: str
    ctx: int
    prefill_chunk: int
    history_kv: bool
    workers: int
    validation: bool
    resume: bool
    output_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chip": self.chip,
            "ctx": self.ctx,
            "prefill_chunk": self.prefill_chunk,
            "history_kv": self.history_kv,
            "workers": self.workers,
            "validation": self.validation,
            "resume": self.resume,
            "output_dir": self.output_dir,
        }


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PolicyError(f"{name} must be an integer, got {value!r}")
    if value <= 0:
        raise PolicyError(f"{name} must be positive, got {value}")
    return value


def _normalize_choice(value: str, supported: tuple[str, ...], name: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in supported:
        choices = ", ".join(supported)
        raise PolicyError(f"unsupported {name} {value!r}; supported values: {choices}")
    return normalized


def slugify(text: str) -> str:
    """Lowercase, replace separators, and collapse runs into a stable slug."""

    lowered = text.strip().lower()
    chars: list[str] = []
    for char in lowered:
        if char.isascii() and (char.isalnum() or char in "._-"):
            chars.append(char)
        else:
            chars.append("-")
    slug = re.sub(r"-+", "-", "".join(chars))
    slug = slug.strip("-._")
    return slug or "model"


def slug_from_source(source: str) -> str:
    """Derive the deterministic slug from a source argument.

    For an HF repo id the final component is used, so
    ``Qwen/Qwen2.5-1.5B-Instruct`` becomes ``qwen2.5-1.5b-instruct``.  Local
    directories use their basename and local GGUF files use their stem.
    """

    path = Path(source).expanduser()
    if path.is_dir():
        return slugify(path.name)
    if path.is_file():
        return slugify(path.stem)
    if "/" in source or "\\" in source:
        return slugify(source.replace("\\", "/").rstrip("/").split("/")[-1])
    return slugify(source)


def default_output_dir(slug: str, quant: str, chip: str) -> str:
    return f"./out/{slug}_{quant}_{chip}"


def quant_recipe(quant: str) -> dict[str, Any]:
    normalized = _normalize_choice(quant, SUPPORTED_QUANTS, "quantization")
    return dict(QUANT_RECIPES[normalized])


def read_available_memory_bytes() -> int | None:
    """Return available system memory without requiring any extra dependency."""

    try:  # psutil is a hard dependency only in the compiler environment.
        import psutil  # type: ignore[import-not-found]

        return int(psutil.virtual_memory().available)
    except Exception:
        pass

    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def reduce_workers_for_memory(
    requested: int,
    per_worker_bytes: int,
    available_bytes: int | None,
    *,
    reserve_fraction: float = DEFAULT_MEMORY_RESERVE_FRACTION,
) -> int:
    """Reduce a requested worker count to fit the available memory budget."""

    requested = _require_positive_int(requested, "workers")
    if per_worker_bytes <= 0 or available_bytes is None or available_bytes <= 0:
        return requested
    if not 0.0 <= reserve_fraction < 1.0:
        raise PolicyError("memory reserve fraction must be in [0, 1)")
    budget = int(available_bytes * (1.0 - reserve_fraction))
    allowed = max(1, budget // per_worker_bytes)
    return max(1, min(requested, allowed))


def _default_workers(cpu_count: int | None) -> int:
    count = cpu_count if cpu_count is not None else os.cpu_count()
    if not count or count < 1:
        count = 1
    return max(1, min(MAX_DEFAULT_WORKERS, count))


def resolve_policy(
    model_info: Any,
    *,
    chip: str | None = None,
    quant: str | None = None,
    ctx: int | None = None,
    chunk: int | None = None,
    workers: int | None = None,
    output_dir: str | None = None,
    validation: bool | None = None,
    resume: bool | None = None,
    history_kv: bool | None = None,
    source_slug: str | None = None,
    cpu_count: int | None = None,
    available_memory_bytes: int | None = None,
    per_worker_bytes: int | None = None,
    apply_memory_reduction: bool = True,
) -> Policy:
    """Resolve defaults, apply explicit overrides, and validate the result.

    ``chunk`` is never silently raised to ``ctx``.  Explicit worker counts are
    treated as an operator override and skip the automatic memory reduction.
    """

    resolved_chip = _normalize_choice(chip or DEFAULT_CHIP, SUPPORTED_CHIPS, "chip")
    resolved_quant = _normalize_choice(quant or DEFAULT_QUANT, SUPPORTED_QUANTS, "quantization")

    max_position = getattr(model_info, "max_position_embeddings", None)
    max_position = _require_positive_int(max_position, "max_position_embeddings")

    if ctx is None:
        resolved_ctx = min(max_position, DEFAULT_CTX_LIMIT)
    else:
        resolved_ctx = _require_positive_int(ctx, "ctx")
        if resolved_ctx > max_position:
            raise PolicyError(
                f"ctx {resolved_ctx} exceeds the model's max_position_embeddings "
                f"({max_position})"
            )

    if chunk is None:
        resolved_chunk = min(DEFAULT_PREFILL_CHUNK, resolved_ctx)
    else:
        resolved_chunk = _require_positive_int(chunk, "prefill_chunk")
        if resolved_chunk > resolved_ctx:
            raise PolicyError(
                f"prefill_chunk {resolved_chunk} cannot exceed ctx {resolved_ctx}; "
                "lower the chunk or raise the context explicitly"
            )

    if history_kv is None:
        resolved_history = resolved_ctx > HISTORY_KV_THRESHOLD
    else:
        resolved_history = bool(history_kv)

    resolved_validation = bool(validation) if validation is not None else False
    resolved_resume = bool(resume) if resume is not None else True

    slug = source_slug or slugify(
        getattr(model_info, "name", None) or getattr(model_info, "architecture", "model")
    )
    resolved_output = output_dir or default_output_dir(slug, resolved_quant, resolved_chip)
    if not str(resolved_output).strip():
        raise PolicyError("output directory cannot be empty")

    explicit_workers = workers is not None
    resolved_workers = (
        _require_positive_int(workers, "workers")
        if explicit_workers
        else _default_workers(cpu_count)
    )

    if apply_memory_reduction and not explicit_workers:
        if per_worker_bytes is None:
            from . import memory  # local import keeps defaults independent otherwise

            estimate = memory.estimate_memory(
                model_info,
                ctx=resolved_ctx,
                chunk=resolved_chunk,
                quant=resolved_quant,
            )
            per_worker_bytes = memory.per_worker_peak_bytes(estimate, model_info)
        if available_memory_bytes is None:
            available_memory_bytes = read_available_memory_bytes()
        resolved_workers = reduce_workers_for_memory(
            resolved_workers,
            per_worker_bytes,
            available_memory_bytes,
        )

    return Policy(
        chip=resolved_chip,
        quant=resolved_quant,
        ctx=resolved_ctx,
        prefill_chunk=resolved_chunk,
        history_kv=resolved_history,
        workers=resolved_workers,
        validation=resolved_validation,
        resume=resolved_resume,
        output_dir=str(resolved_output),
    )
