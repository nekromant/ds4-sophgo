"""Deterministic deploy argv construction and a bounded subprocess runner.

Every deploy invocation is an argv array; no shell string is ever built.  The
runner writes one log per net, enforces the worker cap, and stops on the first
failure so the per-layer barrier cannot silently continue.
"""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from ..errors import CompileError
from .recipe import (
    EMBEDDING,
    EMBEDDING_CACHE,
    GREEDY_HEAD,
    LM_HEAD,
    SAMPLE_HEAD,
    DeployRecipe,
)

FORBIDDEN_FLAGS = ("--gen_test_input",)
SMALL_VALIDATION_NETS = (EMBEDDING_CACHE, LM_HEAD, GREEDY_HEAD, SAMPLE_HEAD)


def _is_ple_cache(net: str) -> bool:
    return net.startswith("ple_cache_")


def _is_ple_prefill(net: str) -> bool:
    return net.startswith("ple_") and not _is_ple_cache(net)


@dataclass(frozen=True)
class DeployTask:
    net: str
    argv: tuple[str, ...]
    cwd: Path
    log_path: Path
    with_size: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for flag in FORBIDDEN_FLAGS:
            if flag in self.argv:
                raise CompileError(
                    f"deploy task for {self.net} attempted forbidden flag {flag}; "
                    "full-context prefill test-input generation is never allowed"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "net": self.net,
            "argv": list(self.argv),
            "cwd": str(self.cwd),
            "log": str(self.log_path),
            "with_size": self.with_size,
        }


def _base_argv(
    model_deploy: str,
    net: str,
    recipe: DeployRecipe,
    *,
    addr_mode: str,
) -> list[str]:
    profile = recipe.profile
    return [
        model_deploy,
        "--mlir",
        f"{net}.mlir",
        "--chip",
        profile.chip,
        "--model",
        f"{net}.bmodel",
        "--addr_mode",
        addr_mode,
        "--num_core",
        str(profile.num_core),
    ]


def _quant_flags(net: str, recipe: DeployRecipe) -> list[str]:
    profile = recipe.profile
    if net in (EMBEDDING, EMBEDDING_CACHE):
        return ["--quantize", "bf16", "--quant_input", "--quant_output"]
    if net == LM_HEAD:
        return ["--quantize", "bf16", "--quant_input"]
    if _is_ple_prefill(net) or _is_ple_cache(net):
        return ["--quantize", "bf16", "--quant_input", "--quant_output"]
    if net.startswith("block_"):
        flags = [
            "--quantize",
            profile.quant,
            "--q_group_size",
            str(profile.quant_group_size),
            "--quant_input",
            "--quant_output",
        ]
        if profile.quant_symmetric:
            flags.append("--q_symmetric")
        return flags
    if net in (GREEDY_HEAD, SAMPLE_HEAD):
        return []
    raise CompileError(f"no quant recipe for net {net!r}")


def _validation_flags(net: str, recipe: DeployRecipe) -> list[str]:
    if recipe.skip_validation:
        return ["--skip_validation"]
    if net in SMALL_VALIDATION_NETS:
        return []
    return ["--skip_validation"]


def _conditional_flags(net: str, recipe: DeployRecipe) -> list[str]:
    flags: list[str] = []
    # Upstream compile_block/compile_block_kv pass dynamic; compile_block_cache
    # does not.  Keep that distinction and never add --dynamic to cache nets.
    if (net.startswith("block_") and not net.startswith("block_cache_")) and recipe.dynamic:
        flags.append("--dynamic")
    if _is_ple_prefill(net) and recipe.dynamic:
        flags.append("--dynamic")
    if net.startswith("block_") and recipe.disable_layer_group:
        flags.append("--disable_layer_group")
    if recipe.is_linear_cache(net):
        flags.extend(["--same_addr", "0:0,1:1"])
    if net == SAMPLE_HEAD:
        flags.append("--dynamic")
    return flags


def build_deploy_task(
    model_deploy: str,
    net: str,
    recipe: DeployRecipe,
    *,
    layer_dir: Path,
    log_dir: Path,
) -> DeployTask:
    if net.startswith("block_cache_") or _is_ple_cache(net):
        addr_mode = recipe.cache_addr_mode
    elif net in (GREEDY_HEAD, SAMPLE_HEAD):
        addr_mode = recipe.head_addr_mode
    else:
        addr_mode = recipe.common_addr_mode

    argv = _base_argv(model_deploy, net, recipe, addr_mode=addr_mode)
    argv += _quant_flags(net, recipe)
    argv += _validation_flags(net, recipe)
    if recipe.high_precision:
        argv.append("--high_precision")
    argv.append("--disable_gdma_check")
    argv += _conditional_flags(net, recipe)

    if net == EMBEDDING:
        with_size = True
    elif net == LM_HEAD:
        with_size = not recipe.profile.tie_word_embeddings
    elif net.startswith("block_cache_"):
        with_size = True
    else:
        with_size = False

    return DeployTask(
        net=net,
        argv=tuple(argv),
        cwd=layer_dir,
        log_path=log_dir / f"{net}.log",
        with_size=with_size,
        metadata={
            "addr_mode": addr_mode,
            "layer_type": recipe.layer_type(int(net.rsplit("_", 1)[-1]))
            if net.startswith("block_") and net.rsplit("_", 1)[-1].isdigit()
            else None,
        },
    )


def build_top_tasks(
    model_deploy: str,
    recipe: DeployRecipe,
    *,
    bmodel_dir: Path,
    log_dir: Path,
) -> list[DeployTask]:
    nets = [EMBEDDING, EMBEDDING_CACHE]
    if recipe.uses_topk_head:
        nets.append(LM_HEAD)
    else:
        nets.extend([LM_HEAD, GREEDY_HEAD, SAMPLE_HEAD])
    tasks = []
    for net in nets:
        tasks.append(
            build_deploy_task(
                model_deploy,
                net,
                recipe,
                layer_dir=bmodel_dir / net,
                log_dir=log_dir,
            )
        )
    return tasks


def build_layer_tasks(
    model_deploy: str,
    recipe: DeployRecipe,
    layer: int,
    *,
    bmodel_dir: Path,
    log_dir: Path,
    workers: int,
) -> list[DeployTask]:
    del workers  # callers bound the runner; this builder only emits the layer nets
    nets = recipe.layer_nets(layer)
    return [
        build_deploy_task(
            model_deploy,
            net,
            recipe,
            layer_dir=bmodel_dir / net,
            log_dir=log_dir,
        )
        for net in nets
    ]


@dataclass(frozen=True)
class TaskResult:
    net: str
    argv: tuple[str, ...]
    returncode: int
    log_path: Path
    duration_s: float
    ok: bool
    output_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "net": self.net,
            "argv": list(self.argv),
            "returncode": self.returncode,
            "log": str(self.log_path),
            "duration_s": self.duration_s,
            "ok": self.ok,
        }


def _tail(text: str, limit: int = 40) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-limit:])


def _child_env() -> dict[str, str] | None:
    """Optional compatibility escape hatch for non-tpuc_dev Python images.

    Importing ``tpu_mlir`` adds the wheel's bundled libraries to
    ``LD_LIBRARY_PATH``.  Some host glibc/loader combinations then fail to start
    a fresh Python for ``model_deploy.py``.  Setting
    ``BMODEL_TOOLS_STRIP_LD_LIBRARY_PATH=1`` starts the deploy script with a clean
    loader search path; ``model_deploy.py`` re-adds the wheel paths itself.
    """

    if os.environ.get("BMODEL_TOOLS_STRIP_LD_LIBRARY_PATH") != "1":
        return None
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    return environment


def _execute(task: DeployTask, run: Callable[..., Any]) -> TaskResult:
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        completed = run(
            list(task.argv),
            cwd=str(task.cwd),
            capture_output=True,
            text=True,
            check=False,
            env=_child_env(),
        )
        returncode = int(getattr(completed, "returncode", 1))
        stdout = getattr(completed, "stdout", "") or ""
        stderr = getattr(completed, "stderr", "") or ""
        combined = stdout + stderr
    except OSError as exc:
        returncode = 127
        combined = f"failed to execute {task.argv[0]}: {exc}\n"
    duration = time.monotonic() - started
    task.log_path.write_text(combined, encoding="utf-8")
    return TaskResult(
        net=task.net,
        argv=task.argv,
        returncode=returncode,
        log_path=task.log_path,
        duration_s=duration,
        ok=returncode == 0,
        output_tail=_tail(combined),
    )


def run_deploy_tasks(
    tasks: list[DeployTask],
    *,
    workers: int,
    run: Callable[..., Any] | None = None,
    stop_on_failure: bool = True,
    stream: TextIO | None = None,
) -> list[TaskResult]:
    """Run tasks with at most ``workers`` concurrent processes."""

    if workers < 1:
        raise CompileError(f"worker count must be positive, got {workers}")
    if not tasks:
        return []
    runner = run or subprocess.run
    cap = max(1, min(workers, len(tasks)))
    results: list[TaskResult] = []
    stop = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=cap) as pool:
        futures = {pool.submit(_execute, task, runner): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            if stream is not None:
                status = "ok" if result.ok else f"failed ({result.returncode})"
                stream.write(f"  {result.net}: {status} in {result.duration_s:.1f}s\n")
                stream.flush()
            if not result.ok and stop_on_failure:
                stop = True
                for pending in futures:
                    pending.cancel()
                break

    order = {task.net: index for index, task in enumerate(tasks)}
    results.sort(key=lambda item: order.get(item.net, 0))
    if stop and stop_on_failure:
        failure = next(item for item in results if not item.ok)
        raise CompileError(
            f"model_deploy.py failed for {failure.net} with exit code "
            f"{failure.returncode}; see {failure.log_path}\n{failure.output_tail}"
        )
    return results


@dataclass(frozen=True)
class CombineResult:
    output: Path
    size: int
    argv: tuple[str, ...]
    log_path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": str(self.output),
            "size": self.size,
            "argv": list(self.argv),
            "log": str(self.log_path),
        }


def combine_bmodels(
    model_tool: str,
    bmodels: list[Path],
    output: Path,
    *,
    log_dir: Path,
    run: Callable[..., Any] | None = None,
) -> CombineResult:
    """Combine in the given deterministic order, writing atomically."""

    if not bmodels:
        raise CompileError("model_tool --combine needs at least one bmodel")
    runner = run or subprocess.run
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    argv = [model_tool, "--combine", *[str(path) for path in bmodels], "-o", str(temporary)]
    log_path = log_dir / "model_tool_combine.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = runner(
            argv,
            cwd=str(output.parent),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise CompileError(f"failed to execute {model_tool} --combine: {exc}") from exc
    text = (getattr(completed, "stdout", "") or "") + (getattr(completed, "stderr", "") or "")
    log_path.write_text(text, encoding="utf-8")
    returncode = int(getattr(completed, "returncode", 1))
    if returncode != 0 or not temporary.is_file():
        if temporary.exists():
            temporary.unlink()
        raise CompileError(
            f"model_tool --combine failed with exit code {returncode}; see {log_path}\n"
            f"{_tail(text)}"
        )
    size = temporary.stat().st_size
    if size <= 0:
        temporary.unlink()
        raise CompileError("model_tool --combine produced an empty bmodel")
    os.replace(temporary, output)
    return CombineResult(
        output=output,
        size=size,
        argv=tuple(argv),
        log_path=log_path,
    )


__all__ = [
    "CombineResult",
    "DeployTask",
    "FORBIDDEN_FLAGS",
    "TaskResult",
    "build_deploy_task",
    "build_layer_tasks",
    "build_top_tasks",
    "combine_bmodels",
    "run_deploy_tasks",
]
