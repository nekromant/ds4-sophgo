"""M0 conversion boundary.

The function resolves metadata and the policy, prints the plan, checks the
Python 3.10 / ``tpu_mlir`` boundary, and then stops with a typed pending error.
It never creates the output directory, a bmodel, or a success manifest.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from . import defaults, info, manifest, memory, source
from .errors import CompilerEnvironmentError, CompilerIntegrationPending

OUTPUT_BMODEL_NAME = manifest.BMODEL_FILENAME
OUTPUT_TOKENIZER_GGUF_NAME = manifest.TOKENIZER_GGUF_FILENAME
OUTPUT_MANIFEST_NAME = manifest.MANIFEST_FILENAME
OUTPUT_CONFIG_DIR_NAME = manifest.CONFIG_DIR_NAME
RESUME_STATE_NAME = "state.json"

REQUIRED_PYTHON = (3, 10)
REQUIRED_TPU_MLIR = "1.31"
COMPILER_ENVIRONMENT = "sophgo/tpuc_dev:latest"


@dataclass(frozen=True)
class ConversionPlan:
    resolved: source.ResolvedSource
    model: info.ModelInfo
    policy: defaults.Policy
    net_plan: info.NetPlan
    estimate: memory.MemoryEstimate


def output_layout(output_dir: str) -> dict[str, str]:
    base = str(output_dir).rstrip("/")
    return {
        "bmodel": f"{base}/{OUTPUT_BMODEL_NAME}",
        "tokenizer_gguf": f"{base}/{OUTPUT_TOKENIZER_GGUF_NAME}",
        "manifest": f"{base}/{OUTPUT_MANIFEST_NAME}",
        "config_dir": f"{base}/{OUTPUT_CONFIG_DIR_NAME}",
    }


def resume_state_path(output_dir: str) -> Path:
    return Path(output_dir) / RESUME_STATE_NAME


def load_resume_state(output_dir: str) -> dict[str, Any]:
    """M0 no-op: M1 will read recognized per-net intermediates."""

    del output_dir
    return {}


def create_plan(
    source_name: str,
    *,
    file: str | None = None,
    revision: str | None = None,
    chip: str | None = None,
    quant: str | None = None,
    ctx: int | None = None,
    chunk: int | None = None,
    workers: int | None = None,
    output_dir: str | None = None,
    validation: bool | None = None,
    resume: bool | None = None,
    snapshot_download: Callable[..., str] | None = None,
) -> ConversionPlan:
    resolved = source.resolve_source(
        source_name,
        mode="convert",
        file=file,
        revision=revision,
        snapshot_download=snapshot_download,
        compute_hashes=False,
    )
    model = info.load_model_info(resolved)
    policy = defaults.resolve_policy(
        model,
        chip=chip,
        quant=quant,
        ctx=ctx,
        chunk=chunk,
        workers=workers,
        output_dir=output_dir,
        validation=validation,
        resume=resume,
        source_slug=defaults.slug_from_source(source_name),
    )
    plan = info.build_net_plan(
        model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
    )
    estimate = memory.estimate_memory(
        model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        quant=policy.quant,
    )
    return ConversionPlan(
        resolved=resolved, model=model, policy=policy, net_plan=plan, estimate=estimate
    )


def check_compiler_boundary(
    *,
    python_version: tuple[int, int] | None = None,
    module_importer: Callable[[str], Any] | None = None,
) -> Any:
    """Enforce Python 3.10 and tpu_mlir lazily, before any weight download."""

    version = tuple(python_version or sys.version_info[:2])
    if version != REQUIRED_PYTHON:
        current = ".".join(str(part) for part in version)
        raise CompilerEnvironmentError(
            "conversion requires Python 3.10 and tpu_mlir==1.31; "
            f"this interpreter is Python {current}. Use the {COMPILER_ENVIRONMENT} "
            "image or a Python 3.10 environment with requirements-tpu.txt installed; "
            "compiler integration lands in M1 once this boundary passes."
        )

    importer = module_importer or importlib.import_module
    try:
        return importer("tpu_mlir")
    except ImportError as exc:
        raise CompilerEnvironmentError(
            "conversion requires the Python 3.10 tpu_mlir==1.31 wheel; "
            f"tpu_mlir is not importable in this environment. Use {COMPILER_ENVIRONMENT} "
            "or install requirements-tpu.txt into Python 3.10; "
            "compiler integration lands in M1 once this boundary passes."
        ) from exc


def run_convert(
    plan: ConversionPlan,
    *,
    stream: TextIO | None = None,
    python_version: tuple[int, int] | None = None,
    module_importer: Callable[[str], Any] | None = None,
) -> None:
    """Print the plan, enforce the compiler boundary, and stop in M0."""

    output = stream or sys.stdout
    output.write(info.format_model_summary(plan.model, plan.policy, plan.net_plan, plan.estimate))
    output.write("\n\nConversion plan:\n")
    output.write(f"  output_layout: {output_layout(plan.policy.output_dir)}\n")
    output.write(f"  resume_state (M0 no-op): {resume_state_path(plan.policy.output_dir)}\n")
    output.write("  boundary: Python 3.10 + tpu_mlir==1.31 before weight download\n")
    output.flush()

    check_compiler_boundary(
        python_version=python_version,
        module_importer=module_importer,
    )

    display_name = plan.model.name or plan.model.architecture
    raise CompilerIntegrationPending(
        f"resolved plan for {display_name}; compiler integration lands in M1"
    )
