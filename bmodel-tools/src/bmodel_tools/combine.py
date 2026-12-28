"""Bounded-memory final-combine strategies for the hybrid net set.

The final `model_tool --combine` step can exceed a small host's RAM: upstream
`ModelGen` keeps the whole output binary in a `std::vector` and its reserve
argument is 32-bit, so a ~20 GiB output cannot be preallocated.  This module
selects between the stock incremental fold and a balanced-tree fold under a
file-backed allocator shim, and records the measured peak.

The strategy is an implementation detail of conversion, not a new CLI mode.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import CombineError

COMBINE_MODES = ("auto", "stock", "tree")
DEFAULT_SHIM_THRESHOLD = 1024 * 1024
# Stock combine needs roughly the accumulator plus the next input plus the
# output; keep a safety margin for the flatbuffer builder and page cache.
STOCK_RAM_MULTIPLIER = 2.2
STOCK_RAM_FRACTION = 0.75
# The tree fold still needs inputs plus the level outputs.
TREE_DISK_MULTIPLIER = 3.0


@dataclass(frozen=True)
class CombineDecision:
    requested: str
    mode: str
    estimated_bytes: int
    available_ram_bytes: int | None
    free_disk_bytes: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "mode": self.mode,
            "estimated_bytes": self.estimated_bytes,
            "available_ram_bytes": self.available_ram_bytes,
            "free_disk_bytes": self.free_disk_bytes,
            "reason": self.reason,
        }


@dataclass
class CombineSummary:
    mode: str
    output: Path
    bytes: int
    peak_rss_bytes: int
    elapsed_s: float
    shim_used: bool
    levels: list[dict[str, Any]] = field(default_factory=list)
    final: dict[str, Any] | None = None
    preserved_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "output": str(self.output),
            "bytes": self.bytes,
            "peak_rss_bytes": self.peak_rss_bytes,
            "elapsed_s": round(self.elapsed_s, 3),
            "shim_used": self.shim_used,
            "levels": self.levels,
            "final": self.final,
            "preserved_dir": self.preserved_dir,
        }


def resolve_combine_mode(
    requested: str,
    *,
    estimated_bytes: int,
    available_ram_bytes: int | None,
    free_disk_bytes: int | None,
) -> CombineDecision:
    """Resolve ``auto``/``stock``/``tree`` from the output and host budgets."""

    normalized = str(requested or "auto").strip().lower()
    if normalized not in COMBINE_MODES:
        raise CombineError(
            f"unsupported combine mode {requested!r}; expected one of "
            + ", ".join(COMBINE_MODES)
        )
    if normalized == "stock":
        return CombineDecision(
            requested=normalized,
            mode="stock",
            estimated_bytes=estimated_bytes,
            available_ram_bytes=available_ram_bytes,
            free_disk_bytes=free_disk_bytes,
            reason="explicit --combine-mode stock",
        )
    if normalized == "tree":
        return CombineDecision(
            requested=normalized,
            mode="tree",
            estimated_bytes=estimated_bytes,
            available_ram_bytes=available_ram_bytes,
            free_disk_bytes=free_disk_bytes,
            reason="explicit --combine-mode tree",
        )
    if estimated_bytes <= 0:
        return CombineDecision(
            requested=normalized,
            mode="stock",
            estimated_bytes=estimated_bytes,
            available_ram_bytes=available_ram_bytes,
            free_disk_bytes=free_disk_bytes,
            reason="no final-size estimate; keep the stock combine",
        )
    if available_ram_bytes is not None:
        stock_need = int(estimated_bytes * STOCK_RAM_MULTIPLIER)
        budget = int(available_ram_bytes * STOCK_RAM_FRACTION)
        if stock_need > budget:
            return CombineDecision(
                requested=normalized,
                mode="tree",
                estimated_bytes=estimated_bytes,
                available_ram_bytes=available_ram_bytes,
                free_disk_bytes=free_disk_bytes,
                reason=(
                    f"stock combine would need about {stock_need} bytes of host RAM "
                    f"(2.2x a {estimated_bytes}-byte output) above the "
                    f"{budget}-byte budget; use the tree/shim path"
                ),
            )
    if free_disk_bytes is not None and estimated_bytes * TREE_DISK_MULTIPLIER > free_disk_bytes:
        return CombineDecision(
            requested=normalized,
            mode="tree",
            estimated_bytes=estimated_bytes,
            available_ram_bytes=available_ram_bytes,
            free_disk_bytes=free_disk_bytes,
            reason=(
                "free disk is below three times the estimated final size; use the "
                "tree fold to keep the combine peak bounded"
            ),
        )
    return CombineDecision(
        requested=normalized,
        mode="stock",
        estimated_bytes=estimated_bytes,
        available_ram_bytes=available_ram_bytes,
        free_disk_bytes=free_disk_bytes,
        reason="stock combine fits the host RAM and disk budget",
    )


def native_source_dir() -> Path:
    """Return the repository's ``bmodel-tools/native`` directory."""

    return Path(__file__).resolve().parents[2] / "native"


def ensure_shim(output_dir: Path | str) -> tuple[Path | None, str | None]:
    """Build the file-backed allocator shim if it is missing.

    Returns ``(path, None)`` on success or ``(None, reason)`` when the helper
    source or a C++ compiler is unavailable.  The shim is a small shared library;
    it does not rebuild or replace tpu-mlir.
    """

    output_dir = Path(output_dir)
    destination = output_dir / "native" / "libfile_backed_malloc.so"
    if destination.is_file():
        return destination, None
    source = native_source_dir() / "file_backed_malloc.cpp"
    build_script = native_source_dir() / "build.sh"
    if not source.is_file() or not build_script.is_file():
        return None, (
            f"file-backed allocator source is missing under {native_source_dir()}; "
            "use --combine-mode stock or restore bmodel-tools/native"
        )
    if shutil.which("g++") is None:
        return None, "g++ is not available to build the file-backed allocator shim"
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            ["bash", str(build_script), str(destination.parent)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return None, f"cannot execute {build_script}: {exc}"
    if completed.returncode != 0 or not destination.is_file():
        return None, (
            "failed to build the file-backed allocator shim: "
            + ((completed.stdout or "") + (completed.stderr or ""))[-2000:]
        )
    return destination, None


def shim_environment(
    shim: Path,
    *,
    tmp_dir: Path | str,
    threshold: int = DEFAULT_SHIM_THRESHOLD,
) -> dict[str, str]:
    environment = dict(os.environ)
    environment["LD_PRELOAD"] = str(Path(shim).resolve())
    environment["FILE_BACKED_MALLOC_DIR"] = str(Path(tmp_dir).resolve())
    environment["FILE_BACKED_MALLOC_THRESHOLD"] = str(int(threshold))
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    return environment


def _read_vm_rss(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        completed = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
        return int(completed.stdout.strip() or 0) * 1024
    except (OSError, ValueError):
        return 0


def run_combine(
    model_tool: Path | str,
    inputs: list[Path],
    output: Path,
    *,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    run: Any | None = None,
) -> dict[str, Any]:
    """Run one ``model_tool --combine`` atomically and sample its peak RSS."""

    if not inputs:
        raise CombineError("combine needs at least one input bmodel")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    argv = [str(model_tool), "--combine", *[str(path) for path in inputs], "-o", str(temporary)]
    started = time.monotonic()
    peak = 0
    if run is not None:
        completed = run(
            argv,
            cwd=str(output.parent),
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        elapsed = time.monotonic() - started
        returncode = int(getattr(completed, "returncode", 1))
        stdout = getattr(completed, "stdout", "") or ""
        stderr = getattr(completed, "stderr", "") or ""
        if returncode != 0 or not temporary.is_file():
            if temporary.exists():
                temporary.unlink()
            raise CombineError(
                f"model_tool --combine failed (exit {returncode}) for "
                f"{[path.name for path in inputs]}:\n"
                + ((stdout + stderr)[-4000:])
            )
        size = temporary.stat().st_size
        if size <= 0:
            temporary.unlink()
            raise CombineError("model_tool --combine produced an empty bmodel")
        os.replace(temporary, output)
        return {
            "inputs": [path.name for path in inputs],
            "input_bytes": sum(path.stat().st_size for path in inputs),
            "output": output.name,
            "output_bytes": size,
            "elapsed_s": round(elapsed, 3),
            "peak_rss_bytes": 0,
        }
    process = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    deadline = started + timeout if timeout else None
    while process.poll() is None:
        peak = max(peak, _read_vm_rss(process.pid))
        if deadline is not None and time.monotonic() > deadline:
            process.kill()
            process.wait()
            if temporary.exists():
                temporary.unlink()
            raise CombineError(
                f"model_tool --combine exceeded the {timeout}s timeout for "
                + ", ".join(path.name for path in inputs)
            )
        time.sleep(0.05)
    stdout, stderr = process.communicate()
    elapsed = time.monotonic() - started
    if process.returncode != 0 or not temporary.is_file():
        if temporary.exists():
            temporary.unlink()
        detail = ((stdout or "") + (stderr or ""))[-4000:]
        raise CombineError(
            f"model_tool --combine failed (exit {process.returncode}) for "
            f"{[path.name for path in inputs]}:\n{detail}"
        )
    size = temporary.stat().st_size
    if size <= 0:
        temporary.unlink()
        raise CombineError("model_tool --combine produced an empty bmodel")
    os.replace(temporary, output)
    return {
        "inputs": [path.name for path in inputs],
        "input_bytes": sum(path.stat().st_size for path in inputs),
        "output": output.name,
        "output_bytes": size,
        "elapsed_s": round(elapsed, 3),
        "peak_rss_bytes": peak,
    }


def preserve_inputs(paths: list[Path], preserve_dir: Path) -> Path:
    """Hard-link (or copy) inputs so a failed stock fold can be retried."""

    preserve_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        destination = preserve_dir / path.name
        if destination.exists():
            continue
        try:
            os.link(path, destination)
        except OSError:
            shutil.copy2(path, destination)
    return preserve_dir


def _pairwise_tree(
    model_tool: str,
    inputs: list[Path],
    work_dir: Path,
    *,
    env: dict[str, str] | None,
    timeout: int | None,
    keep_working: bool,
    summary: CombineSummary,
    run: Any | None = None,
) -> Path:
    current = list(inputs)
    level = 0
    while len(current) > 1:
        next_level: list[Path] = []
        records: list[dict[str, Any]] = []
        for index in range(0, len(current), 2):
            if index + 1 >= len(current):
                next_level.append(current[index])
                continue
            left, right = current[index], current[index + 1]
            destination = work_dir / f"level{level}_{index // 2}.bmodel"
            record = run_combine(
                model_tool,
                [left, right],
                destination,
                env=env,
                timeout=timeout,
                run=run,
            )
            records.append(record)
            summary.peak_rss_bytes = max(
                summary.peak_rss_bytes, int(record.get("peak_rss_bytes", 0))
            )
            next_level.append(destination)
            if not keep_working:
                for path in (left, right):
                    try:
                        path.unlink()
                    except OSError:
                        pass
        summary.levels.append({"level": level, "combines": records})
        current = next_level
        level += 1
    return current[0]


def combine_tree(
    model_tool: str,
    *,
    accumulator: Path | None,
    layers: list[Path],
    output: Path,
    work_dir: Path,
    preserve_dir: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    keep_working: bool = False,
    shim_used: bool = False,
    run: Any | None = None,
) -> CombineSummary:
    """Balanced-tree fold over an accumulator and layer bmodels.

    Inputs are hard-linked into ``preserve_dir`` before any working copy is
    deleted, so a failed fold can be retried without recompiling.  The final
    output is written to a temporary path and renamed atomically.
    """

    if not layers:
        raise CombineError("tree combine needs at least one layer bmodel")
    output.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    preserved = None
    if preserve_dir is not None:
        preserve_inputs(
            ([accumulator] if accumulator is not None else []) + layers,
            preserve_dir,
        )
        preserved = str(preserve_dir)

    summary = CombineSummary(
        mode="tree",
        output=output,
        bytes=0,
        peak_rss_bytes=0,
        elapsed_s=0.0,
        shim_used=shim_used,
        preserved_dir=preserved,
    )
    started = time.monotonic()
    tree_root = _pairwise_tree(
        model_tool,
        layers,
        work_dir,
        env=env,
        timeout=timeout,
        keep_working=keep_working,
        summary=summary,
        run=run,
    )
    if accumulator is not None:
        final_tmp = output.with_name(output.name + ".tmp")
        record = run_combine(
            model_tool,
            [accumulator, tree_root],
            final_tmp,
            env=env,
            timeout=timeout,
            run=run,
        )
        summary.peak_rss_bytes = max(
            summary.peak_rss_bytes, int(record.get("peak_rss_bytes", 0))
        )
        summary.final = record
        summary.bytes = int(record["output_bytes"])
        os.replace(final_tmp, output)
        if not keep_working:
            for path in (accumulator, tree_root):
                try:
                    path.unlink()
                except OSError:
                    pass
    else:
        os.replace(tree_root, output)
        summary.bytes = output.stat().st_size
        summary.final = {"source": tree_root.name, "output_bytes": summary.bytes}
    summary.elapsed_s = time.monotonic() - started
    return summary


def combine_stock(
    model_tool: str,
    *,
    accumulator: Path,
    layers: list[Path],
    output: Path,
    preserve_dir: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    keep_working: bool = False,
    run: Any | None = None,
) -> CombineSummary:
    """Incremental stock fold with preserved inputs for a tree fallback."""

    if not layers:
        raise CombineError("stock combine needs at least one layer bmodel")
    output.parent.mkdir(parents=True, exist_ok=True)
    if preserve_dir is not None:
        preserve_inputs([accumulator, *layers], preserve_dir)
    summary = CombineSummary(
        mode="stock",
        output=output,
        bytes=0,
        peak_rss_bytes=0,
        elapsed_s=0.0,
        shim_used=False,
        final=None,
        preserved_dir=str(preserve_dir) if preserve_dir else None,
    )
    started = time.monotonic()
    current = accumulator
    for index, layer in enumerate(layers):
        next_path = output.parent / f".{output.stem}.accum{index}.bmodel"
        record = run_combine(
            model_tool,
            [current, layer],
            next_path,
            env=env,
            timeout=timeout,
            run=run,
        )
        summary.peak_rss_bytes = max(
            summary.peak_rss_bytes, int(record.get("peak_rss_bytes", 0))
        )
        summary.levels.append({"level": index, "combines": [record]})
        if current != accumulator:
            try:
                current.unlink()
            except OSError:
                pass
        if not keep_working:
            try:
                layer.unlink()
            except OSError:
                pass
        current = next_path
    os.replace(current, output)
    summary.bytes = output.stat().st_size
    summary.final = {"source": current.name, "output_bytes": summary.bytes}
    summary.elapsed_s = time.monotonic() - started
    return summary


def write_combine_summary(summary: CombineSummary, path: Path) -> None:
    path.write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "COMBINE_MODES",
    "CombineDecision",
    "CombineSummary",
    "combine_stock",
    "combine_tree",
    "ensure_shim",
    "native_source_dir",
    "preserve_inputs",
    "resolve_combine_mode",
    "run_combine",
    "shim_environment",
    "write_combine_summary",
]
