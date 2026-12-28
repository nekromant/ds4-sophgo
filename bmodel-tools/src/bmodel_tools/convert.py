"""M1 conversion orchestration: plan -> per-layer compile -> artifacts -> compare.

The orchestrator owns scheduling, resume, provenance, and reporting.  All
``tpu_mlir`` imports and compiler subprocesses live behind ``bmodel_tools.compiler``.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TextIO

from . import defaults, info, manifest, memory, source
from .errors import (
    CombineError,
    ComparisonError,
    CompileError,
    Qwen4GGUFWeightsNotImplemented,
    SourceResolutionError,
)

OUTPUT_BMODEL_NAME = manifest.BMODEL_FILENAME
OUTPUT_TOKENIZER_GGUF_NAME = manifest.TOKENIZER_GGUF_FILENAME
OUTPUT_MANIFEST_NAME = manifest.MANIFEST_FILENAME
OUTPUT_CONFIG_DIR_NAME = manifest.CONFIG_DIR_NAME
OUTPUT_COMPARISON_NAME = "comparison.json"
MATRIX_FILENAME = "matrix.json"
LAYERS_DIR_NAME = "layers"
LOGS_DIR_NAME = "logs"
RESUME_STATE_NAME = "state.json"

REQUIRED_PYTHON = (3, 10)
REQUIRED_TPU_MLIR = "1.31"
COMPILER_ENVIRONMENT = "sophgo/tpuc_dev:latest"

KEEP_LOG_NAMES = ("model_tool_info.txt", "ds4_inspect.txt", "model_tool_combine.log")
MIN_FREE_DISK_GB = 0.0
DEFAULT_STAGE_TIME_LIMIT_S = 0.0
PROBE_STAGE_CTX = 262144


@dataclass(frozen=True)
class ConversionPlan:
    resolved: source.ResolvedSource
    model: info.ModelInfo
    policy: defaults.Policy
    net_plan: info.NetPlan
    estimate: memory.MemoryEstimate


@dataclass(frozen=True)
class ConversionOptions:
    reference: str | None = None
    require_numeric: bool = False
    validate_nets: bool = False
    keep_intermediates: bool = False
    numeric_backend: str = "auto"
    ds4: str | None = None
    force: bool = False
    stages: tuple[int, ...] = ()
    require_stage: int | None = None
    require_exact_reference: bool = False
    source_quant: str = "auto"
    two_level_combine: bool | None = None
    combine_mode: str = "auto"
    probe_only: bool = False
    reference_base_model: bool | None = None
    tokenizer_gguf: str | None = None
    ple_table: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "require_numeric": self.require_numeric,
            "validate_nets": self.validate_nets,
            "keep_intermediates": self.keep_intermediates,
            "numeric_backend": self.numeric_backend,
            "ds4": self.ds4,
            "stages": list(self.stages),
            "require_stage": self.require_stage,
            "require_exact_reference": self.require_exact_reference,
            "source_quant": self.source_quant,
            "two_level_combine": self.two_level_combine,
            "combine_mode": self.combine_mode,
            "probe_only": self.probe_only,
            "reference_base_model": self.reference_base_model,
            "tokenizer_gguf": self.tokenizer_gguf,
            "ple_table": self.ple_table,
        }


@dataclass(frozen=True)
class ConversionResult:
    output_dir: Path
    bmodel: Path
    tokenizer_gguf: Path
    manifest_path: Path
    comparison_path: Path
    state_path: Path
    model_tool_info: Path
    nets: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    comparison: dict[str, Any] = field(default_factory=dict)
    ds4_inspect: dict[str, Any] | None = None

    @property
    def bmodel_size(self) -> int:
        return self.bmodel.stat().st_size


def output_layout(output_dir: str) -> dict[str, str]:
    base = str(output_dir).rstrip("/")
    return {
        "bmodel": f"{base}/{OUTPUT_BMODEL_NAME}",
        "tokenizer_gguf": f"{base}/{OUTPUT_TOKENIZER_GGUF_NAME}",
        "manifest": f"{base}/{OUTPUT_MANIFEST_NAME}",
        "config_dir": f"{base}/{OUTPUT_CONFIG_DIR_NAME}",
        "comparison": f"{base}/{OUTPUT_COMPARISON_NAME}",
    }


def resume_state_path(output_dir: str) -> Path:
    return Path(output_dir) / RESUME_STATE_NAME


def load_resume_state(output_dir: str) -> dict[str, Any]:
    path = resume_state_path(output_dir)
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return document if isinstance(document, dict) else {}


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
    history_kv: bool | None = None,
    snapshot_download: Callable[..., str] | None = None,
    stages: tuple[int, ...] | None = None,
    source_quant: str = "auto",
    preflight: bool = True,
) -> ConversionPlan:
    if (
        source_name == source.QWEN4_GGUF_REPO
        or (file is not None and "qwen4" in str(file).lower())
    ) and not Path(source_name).expanduser().exists():
        raise Qwen4GGUFWeightsNotImplemented(
            "qwen4exp GGUF weight conversion is not implemented in M3; the public "
            "GGUF is metadata/tokenizer/table only. Use the HF BF16 source "
            f"({source.QWEN4_SWIFT_REPO}) or fetch the header locally for --info."
        )
    preference = source.source_preference(source_quant)
    candidate = source.preferred_source(source_name, preference)
    if (
        candidate is None
        and source_name == source.QWEN4_SWIFT_REPO
        and preference in ("gptq", "autoround")
    ):
        raise SourceResolutionError(
            f"no exact-finetune Qwen4 {preference} source is pinned; the Swift "
            "finetune resolves to BF16 with --source-quant auto|bf16, and the base "
            "or another pre-quantized repo must be passed explicitly instead of "
            "being substituted silently"
        )
    effective_source = source_name
    effective_file = file
    if candidate is not None:
        effective_source = candidate["repo"]
        effective_file = candidate.get("file")
    resolved = source.resolve_source(
        effective_source,
        mode="convert",
        file=effective_file,
        revision=revision,
        snapshot_download=snapshot_download,
        compute_hashes=False,
    )
    if candidate is not None:
        if candidate.get("weight_identity"):
            resolved.weight_identity = str(candidate["weight_identity"])
        if candidate.get("exact_finetune") is not None:
            resolved.exact_finetune = bool(candidate["exact_finetune"])
        if candidate.get("metadata_only"):
            resolved.metadata_only = True
    model = info.load_model_info(resolved)
    if model.is_qwen4:
        ple = dict(model.ple or {})
        table = dict(ple.get("table") or {})
        if resolved.external_table is not None:
            table.update(resolved.external_table)
            table["included"] = False
        elif resolved.gguf_path is not None:
            table.setdefault("present", False)
        ple["table"] = table
        model = replace(
            model,
            ple=ple,
            mtp_weights_present=resolved.mtp_weights_present,
            mtp_deferred=bool(model.mtp_num_hidden_layers),
            mtp_reason=(
                "M3 Qwen4 graph does not implement MTP; upstream v1 also rejects "
                "MTP with history KV"
                if model.mtp_num_hidden_layers
                else None
            ),
        )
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
        history_kv=history_kv,
        source_slug=defaults.slug_from_source(effective_source),
        source_quant=resolved.quantization,
        stages=stages,
        preflight=preflight,
    )
    plan = info.build_net_plan(
        model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    estimate = memory.estimate_memory(
        model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        quant=policy.quant,
        group_size=policy.quant_group_size,
    )
    return ConversionPlan(
        resolved=resolved, model=model, policy=policy, net_plan=plan, estimate=estimate
    )


def plan_for_ctx(plan: ConversionPlan, ctx: int, output_dir: str) -> ConversionPlan:
    """Re-resolve one stage of the staged matrix at a new context."""

    policy = replace(
        plan.policy,
        ctx=int(ctx),
        prefill_chunk=min(int(plan.policy.prefill_chunk), int(ctx)),
        output_dir=str(output_dir),
    )
    net_plan = info.build_net_plan(
        plan.model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    estimate = memory.estimate_memory(
        plan.model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        quant=policy.quant,
        group_size=policy.quant_group_size,
    )
    return ConversionPlan(
        resolved=plan.resolved,
        model=plan.model,
        policy=policy,
        net_plan=net_plan,
        estimate=estimate,
    )


def stage_output_dir(base: str, ctx: int, *, multiple: bool) -> str:
    base = str(base).rstrip("/")
    return f"{base}/ctx_{int(ctx)}" if multiple else base


def check_compiler_boundary(
    *,
    python_version: tuple[int, int] | None = None,
    module_importer: Callable[[str], Any] | None = None,
) -> Any:
    """Compatibility wrapper around the strict compiler probe (no binaries)."""

    from .compiler.runtime import probe

    runtime = probe(
        python_version=python_version,
        module_importer=module_importer,
        require_binaries=False,
    )
    return runtime


def _stream(stream: TextIO | None) -> TextIO:
    return stream or sys.stdout


def _resolve_reference(
    *,
    options: ConversionOptions,
    env: dict[str, str],
) -> Path | None:
    candidate = options.reference or env.get("BMODEL_TOOLS_REFERENCE_BMODEL")
    if not candidate:
        return None
    path = Path(candidate).expanduser()
    if not path.is_file():
        raise CompileError(f"reference bmodel does not exist: {path}")
    return path


def _source_provenance(resolved: source.ResolvedSource) -> dict[str, Any]:
    root = Path(resolved.root)
    files: dict[str, str] = {}
    weight_shards: list[dict[str, Any]] = []
    if resolved.gguf_path is not None:
        digest = source.sha256_file(Path(resolved.gguf_path))
        key = Path(resolved.gguf_path).name
        files[key] = digest
        resolved.files = dict(files)
        resolved.gguf_sha256 = digest
        return {"files": files, "weight_shards": weight_shards}
    try:
        for name in source.HASH_FILE_NAMES:
            path = root / name
            if path.is_file():
                files[name] = source.sha256_file(path)
        for name in ("quantize_config.json", "quantization_config.json"):
            path = root / name
            if path.is_file():
                files[name] = source.sha256_file(path)
        for pattern in ("tokenizer*", "chat_template*", "*.model"):
            for path in sorted(root.glob(pattern)):
                if path.is_file():
                    files[path.name] = source.sha256_file(path)
        table_shards = source.qwen4_table_shard_files(root)
        for path in sorted(root.glob("*.safetensors")):
            if not path.is_file():
                continue
            # The PLE table shards are recorded by identity in the manifest and
            # are never hashed or copied by default.
            if (
                path.name in table_shards
                or "ngram_embedding" in path.name
                or "per_layer_token_embd" in path.name
            ):
                continue
            weight_shards.append(
                {
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": source.sha256_file(path),
                }
            )
    except OSError as exc:
        raise CompileError(f"cannot hash source provenance under {root}: {exc}") from exc
    resolved.files = files
    return {"files": files, "weight_shards": weight_shards}


def _verify_qwen4_tokenizer_gguf(path: Path) -> None:
    from .gguf_writer import read_gguf

    document = read_gguf(path, read_tensors=True)
    if document.n_tensors != 0:
        raise CompileError(
            f"compact Qwen4 tokenizer GGUF {path} has {document.n_tensors} tensors; "
            "expected n_tensors=0"
        )
    metadata = document.metadata
    if metadata.get("general.architecture") != "qwen4exp":
        raise CompileError(
            f"compact Qwen4 tokenizer GGUF {path} has architecture "
            f"{metadata.get('general.architecture')!r}"
        )
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise CompileError(f"compact Qwen4 tokenizer GGUF {path} has no tokenizer tokens")
    if len(tokens) > 248320:
        raise CompileError(
            f"compact Qwen4 tokenizer GGUF {path} has {len(tokens)} tokens; "
            "expected at most 248320"
        )
    if any("per_layer_token_embd" in tensor.name for tensor in document.tensors):
        raise CompileError(
            f"compact Qwen4 tokenizer GGUF {path} unexpectedly contains the PLE table"
        )


def _write_tokenizer_and_config(
    plan: ConversionPlan,
    output_dir: Path,
    *,
    stream: TextIO,
    options: ConversionOptions | None = None,
    env: dict[str, str] | None = None,
) -> tuple[Path, Path | None, str]:
    from .gguf_writer import (
        copy_hf_config,
        copy_qwen4_tokenizer_gguf,
        synthesize_hf_tokenizer_gguf,
        write_compact_gguf,
    )

    options = options or ConversionOptions()
    environment = dict(env or os.environ)
    tokenizer_path = output_dir / OUTPUT_TOKENIZER_GGUF_NAME
    config_dir: Path | None = None
    qwen4 = plan.model.is_qwen4

    tokenizer_gguf = (
        options.tokenizer_gguf
        or environment.get("BMODEL_TOOLS_QWEN4_TOKENIZER_GGUF")
    )
    if qwen4 and tokenizer_gguf:
        source_path = Path(tokenizer_gguf).expanduser()
        if not source_path.is_file():
            raise CompileError(f"--tokenizer-gguf does not exist: {source_path}")
        copy_qwen4_tokenizer_gguf(source_path, tokenizer_path)
        _verify_qwen4_tokenizer_gguf(tokenizer_path)
        stream.write(
            f"  tokenizer.gguf: compact qwen4exp copy of {source_path} "
            "(n_tensors=0, table excluded)\n"
        )
        return tokenizer_path, None, "qwen4exp_gguf"

    if plan.resolved.gguf_path is not None:
        if qwen4:
            copy_qwen4_tokenizer_gguf(plan.resolved.gguf_path, tokenizer_path)
            _verify_qwen4_tokenizer_gguf(tokenizer_path)
            stream.write(
                f"  tokenizer.gguf: compact qwen4exp copy of {plan.resolved.gguf_path} "
                "(n_tensors=0, table excluded)\n"
            )
            return tokenizer_path, None, "qwen4exp_gguf"
        write_compact_gguf(plan.resolved.gguf_path, tokenizer_path)
        stream.write(f"  tokenizer.gguf: compact copy of {plan.resolved.gguf_path}\n")
        return tokenizer_path, None, "gguf_compact"

    config_dir = output_dir / OUTPUT_CONFIG_DIR_NAME
    result = synthesize_hf_tokenizer_gguf(
        plan.resolved.root,
        tokenizer_path,
        model_info=plan.model,
        context_length=plan.policy.ctx,
    )
    if qwen4:
        _verify_qwen4_tokenizer_gguf(tokenizer_path)
    copied = copy_hf_config(plan.resolved.root, config_dir)
    for warning in result.warnings:
        stream.write(f"  warning: {warning}\n")
    stream.write(
        f"  tokenizer.gguf: vocab={result.vocab_size} merges={result.merges} "
        f"chat_template={result.chat_template_present} tensors=0 "
        f"source={result.tokenizer_source}\n"
    )
    if qwen4 and result.tokenizer_source == "hf_compat":
        stream.write(
            "  warning: tokenizer_source=hf_compat; ds4 tokenizer parity is not "
            "proven, pass --tokenizer-gguf for the authoritative qwen4exp tokenizer\n"
        )
    stream.write(f"  config/: copied {len(copied)} files\n")
    return tokenizer_path, config_dir, result.tokenizer_source


def _verify_bmodels(tasks: list[Any], adapter: Any) -> None:
    missing = [task.net for task in tasks if not adapter.bmodel_path(task.net).is_file()]
    if missing:
        raise CompileError(
            "model_deploy.py returned success but these bmodels are missing: "
            + ", ".join(missing)
        )


def _compile_tasks(
    tasks: list[Any],
    *,
    adapter: Any,
    state: dict[str, Any],
    state_path: Path,
    recipe_hash: str,
    workers: int,
    stream: TextIO,
    run: Callable[..., Any] | None,
) -> None:
    from .compiler.deploy import run_deploy_tasks
    from .compiler.state import record_failure, record_success, save_state

    try:
        run_deploy_tasks(tasks, workers=workers, run=run, stream=stream)
    except CompileError as exc:
        for task in tasks:
            if not adapter.bmodel_path(task.net).is_file():
                record_failure(state, net=task.net, reason=str(exc))
        save_state(state_path, state)
        raise
    _verify_bmodels(tasks, adapter)
    for task in tasks:
        record_success(
            state,
            net=task.net,
            mlir_path=adapter.mlir_path(task.net),
            bmodel_path=adapter.bmodel_path(task.net),
            argv=list(task.argv),
            recipe_hash=recipe_hash,
            with_size=task.with_size,
        )
    save_state(state_path, state)


def _stage_record(
    *,
    status: str,
    reason: str | None = None,
    result: ConversionResult | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {"status": status, "reason": reason}
    if result is not None:
        document = result.comparison
        record.update(
            {
                "bmodel_bytes": result.bmodel_size,
                "bmodel_sha256": document.get("target", {}).get("sha256"),
                "inspection": "model_tool --info/--print",
                "structural": document.get("structural", {}).get("status"),
                "reference_scope": document.get("reference_scope"),
                "self_check": (document.get("self_check") or {}).get("status"),
                "comparison": str(result.comparison_path),
            }
        )
    return record


def run_matrix(
    plan: ConversionPlan,
    *,
    stream: TextIO | None = None,
    options: ConversionOptions | None = None,
    env: dict[str, str] | None = None,
    **kwargs: Any,
) -> ConversionResult:
    """Run the staged 8K -> 32K -> 256K matrix and write ``matrix.json``.

    Each stage has its own output directory, manifest, comparison, and resume
    state.  A stage that cannot be budgeted is recorded as ``not_attempted`` or
    ``failed`` with the measured reason; it is never claimed as complete.
    """

    from .compiler.state import write_json_atomic
    from .errors import BmodelToolsError

    output = _stream(stream)
    options = options or ConversionOptions()
    environment = dict(env or os.environ)
    stages = tuple(options.stages or plan.policy.stages or (plan.policy.ctx,))
    base_output = str(plan.policy.output_dir)
    multiple = len(stages) > 1
    matrix: dict[str, Any] = {}
    primary: ConversionResult | None = None
    previous_complete = True

    for ctx in stages:
        stage_dir = stage_output_dir(base_output, ctx, multiple=multiple)
        if not previous_complete:
            matrix[str(ctx)] = _stage_record(
                status="not_attempted",
                reason=f"previous stage did not complete; ctx={ctx} was not started",
            )
            continue
        subplan = plan if (not multiple and ctx == plan.policy.ctx) else plan_for_ctx(
            plan, ctx, stage_dir
        )
        if multiple:
            subplan = plan_for_ctx(plan, ctx, stage_dir)
        preflight = stage_preflight(subplan, output_dir=stage_dir, env=environment)
        if not preflight["ok"]:
            matrix[str(ctx)] = _stage_record(
                status="not_attempted",
                reason=str(preflight["reason"]),
            )
            previous_complete = False
            output.write(f"  stage {ctx}: not_attempted - {preflight['reason']}\n")
            continue
        if ctx >= PROBE_STAGE_CTX:
            try:
                probe_report = probe_256k(
                    subplan,
                    stream=stream,
                    options=replace(options, probe_only=True),
                    env=environment,
                    **kwargs,
                )
            except BmodelToolsError as exc:
                probe_report = {"ok": False, "reason": str(exc)}
            if not probe_report["ok"]:
                reason = (
                    f"256K single-layer probe failed or exceeded its cap: "
                    f"{probe_report['reason'] or 'unknown'}"
                )
                matrix[str(ctx)] = _stage_record(status="not_attempted", reason=reason)
                previous_complete = False
                output.write(f"  stage {ctx}: not_attempted - {reason}\n")
                continue
        try:
            result = run_convert(
                subplan,
                stream=stream,
                options=replace(options, stages=()),
                env=environment,
                **kwargs,
            )
        except BmodelToolsError as exc:
            matrix[str(ctx)] = _stage_record(status="failed", reason=str(exc))
            previous_complete = False
            output.write(f"  stage {ctx}: failed - {exc}\n")
            continue
        matrix[str(ctx)] = _stage_record(status="complete", result=result)
        previous_complete = True
        if primary is None:
            primary = result
        output.write(f"  stage {ctx}: complete\n")

    parent = Path(base_output)
    parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        parent / MATRIX_FILENAME,
        {
            "target": {
                "source": plan.resolved.id,
                "chip": plan.policy.chip,
                "quant": plan.policy.quant,
                "quant_group_size": plan.policy.quant_group_size,
                "quant_symmetric": plan.policy.quant_symmetric,
            },
            "stages": matrix,
        },
    )
    output.write(f"  matrix: {parent / MATRIX_FILENAME}\n")

    if options.require_stage is not None:
        key = str(int(options.require_stage))
        entry = matrix.get(key)
        if entry is None or entry.get("status") != "complete":
            reason = entry.get("reason") if isinstance(entry, dict) else "not requested"
            raise CompileError(
                f"--require-stage {options.require_stage} is not complete: {reason}"
            )
    if primary is None:
        first = matrix.get(str(stages[0]), {})
        raise CompileError(
            "no stage completed; first stage status="
            f"{first.get('status')}: {first.get('reason')}"
        )
    return primary


def run_layer_smoke(
    plan: ConversionPlan,
    *,
    stream: TextIO | None = None,
    options: ConversionOptions | None = None,
    env: dict[str, str] | None = None,
    adapter: Any | None = None,
    deploy_runner: Callable[..., Any] | None = None,
    combine_runner: Callable[..., Any] | None = None,
    inspector: Callable[..., Any] | None = None,
    module_importer: Callable[[str], Any] | None = None,
    combine: bool = False,
) -> dict[str, Any]:
    """Generate and compile one full + one linear layer (real source smoke)."""

    from .compiler.adapter import ConverterAdapter, smoke_layer_choice
    from .compiler.deploy import build_layer_tasks, run_deploy_tasks
    from .compiler.recipe import Qwen2Profile, choose_recipe
    from .compiler.runtime import probe

    output = _stream(stream)
    options = options or ConversionOptions()
    del env
    output_dir = Path(plan.policy.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / LOGS_DIR_NAME
    logs_dir.mkdir(parents=True, exist_ok=True)

    runtime = getattr(adapter, "runtime", None) if adapter is not None else probe(
        module_importer=module_importer
    )
    profile = Qwen2Profile.from_model_info(
        plan.model,
        chip=plan.policy.chip,
        quant=plan.policy.quant,
        ctx=plan.policy.ctx,
        chunk=plan.policy.prefill_chunk,
        history_kv=plan.policy.history_kv,
        num_core=plan.policy.num_core,
        source_kind=plan.resolved.kind,
        quant_group_size=plan.policy.quant_group_size,
        quant_symmetric=plan.policy.quant_symmetric,
        mtp_weights_present=plan.resolved.mtp_weights_present,
    )
    recipe = choose_recipe(profile, upstream_version=runtime.tpu_mlir_version)
    if adapter is None:
        adapter = ConverterAdapter(
            runtime=runtime,
            source_dir=plan.resolved.root,
            output_dir=output_dir,
            recipe=recipe,
            module_importer=module_importer,
            source_kind=plan.resolved.kind,
            gguf_path=plan.resolved.gguf_path,
        )
    adapter.initialize()
    recipe = getattr(adapter, "recipe", recipe)
    model_deploy = runtime.binaries.get("model_deploy.py", "model_deploy.py")
    model_tool = runtime.binaries.get("model_tool", "model_tool")
    inspect_fn = inspector or __import__(
        "bmodel_tools.compiler.inspect", fromlist=["inspect_bmodel"]
    ).inspect_bmodel

    full_layer, linear_layer = smoke_layer_choice(recipe)
    report: dict[str, Any] = {
        "full_layer": full_layer,
        "linear_layer": linear_layer,
        "layers": {},
        "forbidden_calls": [],
    }
    for layer in (full_layer, linear_layer):
        nets = adapter.generate_layer(layer)
        output.write(f"  smoke layer {layer}: generated {nets}\n")
        tasks = build_layer_tasks(
            model_deploy,
            recipe,
            layer,
            bmodel_dir=Path(adapter.bmodel_dir),
            log_dir=logs_dir,
            workers=1,
        )
        for task in tasks:
            task.cwd.mkdir(parents=True, exist_ok=True)
        run_deploy_tasks(tasks, workers=1, run=deploy_runner, stream=output)
        layer_report: dict[str, Any] = {
            "nets": nets,
            "argv": {task.net: list(task.argv) for task in tasks},
            "signatures": {},
        }
        for task in tasks:
            path = adapter.bmodel_path(task.net)
            if not path.is_file():
                raise CompileError(f"smoke compile produced no {task.net}.bmodel")
            inspection = inspect_fn(model_tool, path)
            layer_report["signatures"][task.net] = [
                net.to_dict() for net in inspection.nets
            ]
        layer_report["per_net_sizes"] = {
            task.net: adapter.bmodel_path(task.net).stat().st_size for task in tasks
        }
        if combine:
            from .compiler.deploy import combine_bmodels

            layers_dir = output_dir / LAYERS_DIR_NAME
            layers_dir.mkdir(parents=True, exist_ok=True)
            combined = layers_dir / f"layer_{layer}.bmodel"
            per_net_total = sum(layer_report["per_net_sizes"].values())
            try:
                result = combine_bmodels(
                    model_tool,
                    [adapter.bmodel_path(task.net) for task in tasks],
                    combined,
                    log_dir=logs_dir,
                    run=combine_runner,
                )
                inspection = inspect_fn(model_tool, combined)
                layer_report["combine"] = {
                    "ok": True,
                    "bytes": result.size,
                    "per_net_total_bytes": per_net_total,
                    "ratio_to_per_net_sum": (
                        result.size / per_net_total if per_net_total else None
                    ),
                    "nets": [net.name for net in inspection.nets],
                }
            except CompileError as exc:
                layer_report["combine"] = {
                    "ok": False,
                    "reason": str(exc),
                    "per_net_total_bytes": per_net_total,
                }
        report["layers"][str(layer)] = layer_report
    linear_nets = set(report["layers"][str(linear_layer)]["nets"])
    report["linear_has_block_kv"] = any(name.startswith("block_kv_") for name in linear_nets)
    report["full_has_block_kv"] = any(
        name == f"block_kv_{full_layer}"
        for name in report["layers"][str(full_layer)]["nets"]
    )
    linear_cache = report["layers"][str(linear_layer)]["argv"].get(
        f"block_cache_{linear_layer}", []
    )
    report["linear_cache_same_addr"] = "0:0,1:1" in linear_cache
    if report["linear_has_block_kv"]:
        raise CompileError("the one-layer smoke found block_kv on a linear-attention layer")
    if not report["full_has_block_kv"]:
        raise CompileError("the one-layer smoke found no block_kv on the full-attention layer")
    if not report["linear_cache_same_addr"]:
        raise CompileError("the linear block_cache task is missing --same_addr 0:0,1:1")
    return report


def probe_256k(
    plan: ConversionPlan,
    *,
    stream: TextIO | None = None,
    options: ConversionOptions | None = None,
    env: dict[str, str] | None = None,
    adapter: Any | None = None,
    deploy_runner: Callable[..., Any] | None = None,
    inspector: Callable[..., Any] | None = None,
    module_importer: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Single-full-layer ``block_kv``/``block_cache`` probe at 256K.

    The probe only generates and compiles the two full-attention nets of one
    layer plus the linear cache net of one linear layer.  It records the measured
    duration and artifact sizes; the caller decides whether the full stage may
    run.
    """

    import time

    from .compiler.adapter import ConverterAdapter, smoke_layer_choice
    from .compiler.deploy import build_deploy_task, run_deploy_tasks
    from .compiler.recipe import Qwen2Profile, choose_recipe
    from .compiler.runtime import probe

    output = _stream(stream)
    options = options or ConversionOptions()
    environment = dict(env or os.environ)
    ctx = int(plan.policy.ctx)
    output_dir = Path(plan.policy.output_dir)
    logs_dir = output_dir / LOGS_DIR_NAME
    logs_dir.mkdir(parents=True, exist_ok=True)
    runtime = getattr(adapter, "runtime", None) if adapter is not None else probe(
        module_importer=module_importer
    )
    profile = Qwen2Profile.from_model_info(
        plan.model,
        chip=plan.policy.chip,
        quant=plan.policy.quant,
        ctx=ctx,
        chunk=plan.policy.prefill_chunk,
        history_kv=plan.policy.history_kv,
        num_core=plan.policy.num_core,
        source_kind=plan.resolved.kind,
        quant_group_size=plan.policy.quant_group_size,
        quant_symmetric=plan.policy.quant_symmetric,
        mtp_weights_present=plan.resolved.mtp_weights_present,
    )
    recipe = choose_recipe(profile, upstream_version=runtime.tpu_mlir_version)
    if adapter is None:
        adapter = ConverterAdapter(
            runtime=runtime,
            source_dir=plan.resolved.root,
            output_dir=output_dir,
            recipe=recipe,
            module_importer=module_importer,
            source_kind=plan.resolved.kind,
            gguf_path=plan.resolved.gguf_path,
        )
    adapter.initialize()
    recipe = getattr(adapter, "recipe", recipe)
    model_deploy = runtime.binaries.get("model_deploy.py", "model_deploy.py")
    full_layer, linear_layer = smoke_layer_choice(recipe)
    adapter.generate_layer(full_layer)
    adapter.generate_layer(linear_layer)
    probe_nets = [
        f"block_{full_layer}",
        f"block_kv_{full_layer}",
        f"block_cache_{full_layer}",
        f"block_cache_{linear_layer}",
    ]
    tasks = [
        build_deploy_task(
            model_deploy,
            net,
            recipe,
            layer_dir=Path(adapter.bmodel_dir) / net,
            log_dir=logs_dir,
        )
        for net in probe_nets
    ]
    started = time.monotonic()
    results = run_deploy_tasks(tasks, workers=1, run=deploy_runner, stream=output)
    duration = time.monotonic() - started
    sizes = {
        task.net: adapter.bmodel_path(task.net).stat().st_size
        for task in tasks
        if adapter.bmodel_path(task.net).is_file()
    }
    cap = 0.0
    cap_text = environment.get("BMODEL_TOOLS_STAGE_TIME_LIMIT_S")
    if cap_text:
        try:
            cap = float(cap_text)
        except ValueError as exc:
            raise CompileError(
                f"BMODEL_TOOLS_STAGE_TIME_LIMIT_S is not numeric: {cap_text!r}"
            ) from exc
    ok = bool(results) and len(sizes) == len(probe_nets) and (cap <= 0 or duration <= cap)
    reason = None
    if len(sizes) != len(probe_nets):
        reason = "the 256K probe did not produce every probe bmodel"
    elif cap > 0 and duration > cap:
        reason = (
            f"the 256K probe took {duration:.1f}s, above the "
            f"BMODEL_TOOLS_STAGE_TIME_LIMIT_S cap of {cap:.1f}s"
        )
    return {
        "ctx": ctx,
        "probe_nets": probe_nets,
        "duration_s": duration,
        "cap_s": cap or None,
        "sizes": sizes,
        "ok": ok,
        "reason": reason,
    }


def _cleanup_intermediates(adapter: Any, output_dir: Path, stream: TextIO) -> None:
    bmodel_dir = Path(adapter.bmodel_dir)
    removed = 0
    for pattern in ("*.npz", "*.mlir", "*/*.mlir", "*/*_test.mlir"):
        for path in bmodel_dir.glob(pattern):
            if path.is_file():
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
    logs = output_dir / LOGS_DIR_NAME
    if logs.is_dir():
        for path in logs.glob("*.log"):
            if path.name in KEEP_LOG_NAMES:
                continue
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    if removed:
        stream.write(f"  cleaned {removed} temporary MLIR/npz/log files\n")


def _existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def _qwen4_source_bytes(plan: ConversionPlan) -> int:
    from .source import (
        QWEN4_GGUF_BYTES,
        QWEN4_GGUF_REPO,
        QWEN4_HF_BYTES,
        QWEN4_SWIFT_REPO,
    )

    resolved = plan.resolved
    if resolved.gguf_path is not None:
        if resolved.kind == "hf_repo" and resolved.id == QWEN4_GGUF_REPO:
            return QWEN4_GGUF_BYTES
        try:
            return int(Path(resolved.gguf_path).stat().st_size)
        except OSError:
            return QWEN4_GGUF_BYTES
    if resolved.kind == "hf_repo" and resolved.id == QWEN4_SWIFT_REPO:
        return QWEN4_HF_BYTES
    total = 0
    try:
        for pattern in ("*.safetensors", "*.json", "tokenizer*"):
            for path in Path(resolved.root).glob(pattern):
                if path.is_file():
                    total += path.stat().st_size
    except OSError:
        return 0
    return total


def stage_preflight(
    plan: ConversionPlan,
    *,
    output_dir: Path | str,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Check free disk, host RAM, device budget, and output estimate."""

    environment = dict(env or os.environ)
    estimate = plan.estimate
    artifact_bytes = int(estimate.weights_bytes * 1.15) + estimate.linear_state_bytes
    temp_bytes = max(
        int(estimate.per_worker_peak_bytes),
        estimate.prefill_activation_bytes,
    )
    # A two-level combine needs the layer bmodels plus the final artifact.  A
    # one-shot combine needs every per-net variant (block, block_kv,
    # block_cache) plus the final artifact; on this wheel it is roughly 4x.
    required_bytes = 2 * artifact_bytes + temp_bytes
    one_shot_bytes = 4 * artifact_bytes + temp_bytes
    directory = _existing_ancestor(Path(output_dir))
    try:
        usage = shutil.disk_usage(directory)
        free_bytes = int(usage.free)
    except OSError as exc:
        raise CompileError(f"cannot read free disk for {directory}: {exc}") from exc

    min_free_gb = environment.get("BMODEL_TOOLS_MIN_FREE_DISK_GB")
    min_free_bytes = 0
    if min_free_gb:
        try:
            min_free_bytes = int(float(min_free_gb) * memory.GIB)
        except ValueError as exc:
            raise CompileError(
                f"BMODEL_TOOLS_MIN_FREE_DISK_GB is not numeric: {min_free_gb!r}"
            ) from exc

    device = memory.preflight_device_budget(
        plan.model,
        estimate,
        chip=plan.policy.chip,
        ctx=plan.policy.ctx,
    )

    available_memory = defaults.read_available_memory_bytes()
    max_rss_gb = environment.get("BMODEL_TOOLS_MAX_HOST_RSS_GB")
    host_required = int(estimate.per_worker_peak_bytes)
    if max_rss_gb:
        try:
            host_required = max(host_required, int(float(max_rss_gb) * memory.GIB))
        except ValueError as exc:
            raise CompileError(
                f"BMODEL_TOOLS_MAX_HOST_RSS_GB is not numeric: {max_rss_gb!r}"
            ) from exc

    qwen4 = bool(getattr(plan.model, "is_qwen4", False))
    qwen4_required = None
    qwen4_source = None
    recommended_disk = None
    recommended_ram = None
    if qwen4:
        qwen4_source = _qwen4_source_bytes(plan)
        qwen4_required = int(qwen4_source + artifact_bytes + temp_bytes)
        recommended_disk = max(int(qwen4_required * 1.15), 160 * memory.GIB)
        recommended_ram = 32 * memory.GIB

    result: dict[str, Any] = {
        "ctx": plan.policy.ctx,
        "free_disk_bytes": free_bytes,
        "required_disk_bytes": required_bytes,
        "one_shot_disk_bytes": one_shot_bytes,
        "artifact_bytes": artifact_bytes,
        "temp_bytes": temp_bytes,
        "host_available_bytes": available_memory,
        "host_required_bytes": host_required,
        "device": device,
        "qwen4_source_bytes": qwen4_source,
        "qwen4_required_disk_bytes": qwen4_required,
        "recommended_disk_bytes": recommended_disk,
        "recommended_ram_bytes": recommended_ram,
        "ok": True,
        "reason": None,
    }
    if qwen4 and qwen4_required is not None and free_bytes < qwen4_required:
        result["ok"] = False
        result["reason"] = (
            "Qwen4 needs about "
            f"{memory.format_bytes(qwen4_required)} free disk for the source, "
            "per-layer artifacts, and temporary weights (measured free: "
            f"{memory.format_bytes(free_bytes)}); the HF 8K path recommends at least "
            f"{memory.format_bytes(recommended_disk or qwen4_required)} free and "
            f"{memory.format_bytes(recommended_ram or 0)} RAM"
        )
    elif (
        qwen4
        and plan.policy.ctx >= 8192
        and qwen4_source
        and qwen4_source >= 100 * 1024**3
        and available_memory is not None
        and recommended_ram is not None
        and available_memory < recommended_ram
    ):
        result["ok"] = False
        result["reason"] = (
            "the full Qwen4 8K HF path recommends at least "
            f"{memory.format_bytes(recommended_ram)} RAM (measured available: "
            f"{memory.format_bytes(available_memory or 0)}); lower the context or "
            "run on a larger host"
        )
    elif free_bytes < min_free_bytes:
        result["ok"] = False
        result["reason"] = (
            f"free disk {memory.format_bytes(free_bytes)} is below the configured "
            f"BMODEL_TOOLS_MIN_FREE_DISK_GB minimum {memory.format_bytes(min_free_bytes)}"
        )
    elif free_bytes < required_bytes:
        result["ok"] = False
        result["reason"] = (
            f"free disk {memory.format_bytes(free_bytes)} is below the estimated "
            f"{memory.format_bytes(required_bytes)} for the combined artifact, the "
            "per-layer bmodels, and temporary weights"
        )
    elif available_memory is not None and available_memory < host_required:
        result["ok"] = False
        result["reason"] = (
            f"available host memory {memory.format_bytes(available_memory)} is below the "
            f"estimated per-worker peak {memory.format_bytes(host_required)}"
        )
    elif not device["ok"]:
        result["ok"] = False
        result["reason"] = str(device["reason"])
    return result


def _verify_combined(path: Path, *, model_tool: str, inspector: Any, log_path: Path) -> Any:
    inspection = inspector(model_tool, path, log_path=log_path)
    if not inspection.nets:
        raise CompileError(f"combined bmodel {path} has no nets")
    return inspection


def combine_per_layer(
    adapter: Any,
    layer: int,
    *,
    model_tool: str,
    layers_dir: Path,
    log_dir: Path,
    run: Callable[..., Any] | None,
    inspector: Any,
) -> Path:
    """Combine one layer's nets into ``layer_{i}.bmodel`` and verify it."""

    from .compiler.deploy import combine_bmodels

    bmodel_dir = Path(adapter.bmodel_dir)
    layer_nets = [
        bmodel_dir / net / f"{net}.bmodel" for net in adapter.layer_nets(layer)
    ]
    missing = [str(path) for path in layer_nets if not path.is_file()]
    if missing:
        raise CompileError("per-layer combine is missing: " + ", ".join(missing))
    layers_dir.mkdir(parents=True, exist_ok=True)
    output = layers_dir / f"layer_{layer}.bmodel"
    result = combine_bmodels(
        model_tool,
        layer_nets,
        output,
        log_dir=log_dir,
        run=run,
    )
    del result
    _verify_combined(
        output,
        model_tool=model_tool,
        inspector=inspector,
        log_path=log_dir / f"layer_{layer}_info.txt",
    )
    return output


def combine_two_level(
    *,
    model_tool: str,
    top_bmodels: list[Path],
    layer_bmodels: list[Path],
    output: Path,
    log_dir: Path,
    run: Callable[..., Any] | None,
) -> Any:
    from .compiler.deploy import combine_bmodels

    return combine_bmodels(
        model_tool,
        [*top_bmodels, *layer_bmodels],
        output,
        log_dir=log_dir,
        run=run,
    )


def combine_incremental(
    *,
    model_tool: str,
    top_bmodel: Path,
    layer_bmodels: list[Path],
    output: Path,
    log_dir: Path,
    run: Callable[..., Any] | None,
) -> Any:
    """Fold each layer bmodel into a growing accumulator, deleting inputs.

    The peak disk is roughly the source plus the layer bmodels (the accumulator
    replaces the consumed layer bmodels), instead of the sum of all inputs plus
    the final output.  Every call passes distinct net names, which the installed
    model_tool accepts; duplicate or single-input combines are not attempted.
    """

    from .compiler.deploy import CombineResult, combine_bmodels

    accumulator = top_bmodel
    last: Any = None
    for index, layer in enumerate(layer_bmodels):
        next_path = output.parent / f".{output.stem}.accum{index}.bmodel"
        last = combine_bmodels(
            model_tool,
            [accumulator, layer],
            next_path,
            log_dir=log_dir,
            run=run,
        )
        if accumulator != top_bmodel:
            try:
                accumulator.unlink()
            except OSError:
                pass
        try:
            layer.unlink()
        except OSError:
            pass
        accumulator = next_path
    if last is None:
        raise CompileError("incremental combine received no layer bmodels")
    size = accumulator.stat().st_size
    os.replace(accumulator, output)
    return CombineResult(
        output=output,
        size=size,
        argv=last.argv,
        log_path=last.log_path,
    )


def _run_ds4_inspect(
    ds4: str | None,
    tokenizer_path: Path,
    output_dir: Path,
    *,
    run: Callable[..., Any] | None,
) -> dict[str, Any] | None:
    if not ds4:
        return None
    logs = output_dir / LOGS_DIR_NAME
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / "ds4_inspect.txt"
    runner = run or __import__("subprocess").run
    argv = [ds4, "--inspect", "--tpu", "-m", str(tokenizer_path)]
    # ds4 is a host runtime binary, not part of the compiler environment.  Its
    # loader must not inherit tpu_mlir's bundled-library search path.
    ds4_env = os.environ.copy()
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"):
        ds4_env.pop(name, None)
    try:
        completed = runner(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env=ds4_env,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic only; never fail conversion
        text = f"failed to execute ds4 inspect: {exc}\n"
        log_path.write_text(text, encoding="utf-8")
        return {
            "argv": argv,
            "accepted": False,
            "returncode": None,
            "log": str(log_path),
            "error": str(exc),
        }
    text = (getattr(completed, "stdout", "") or "") + (getattr(completed, "stderr", "") or "")
    log_path.write_text(text, encoding="utf-8")
    accepted = int(getattr(completed, "returncode", 1)) == 0
    result = {
        "argv": argv,
        "accepted": accepted,
        "returncode": int(getattr(completed, "returncode", 1)),
        "log": str(log_path),
    }
    if not accepted:
        result["limitation"] = (
            "ds4 config_validate_model() does not dispatch the compact metadata "
            "architecture (qwen2, qwen35moe, or qwen4exp); the compact GGUF is "
            "expected to be rejected. config/ fallback was emitted; a metadata-only "
            "ds4 inspect mode is a separate follow-up."
        )
        result["ds4_metadata_mode_required"] = True
    return result


def qwen4_plan_self_check(
    model: info.ModelInfo,
    plan: info.NetPlan,
    inspection: Any,
    *,
    qsa: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hard structural gate for a Qwen4 artifact with no bmodel reference."""

    from .compiler.recipe import classify_net

    issues: list[str] = []
    expected = {net.name: net for net in plan.nets}
    observed = {net.name: net for net in inspection.nets}
    expected_nets = len(expected)
    if len(observed) != expected_nets:
        issues.append(
            f"inspected {len(observed)} nets; the resolved Qwen4 plan has {expected_nets}"
        )
    for name in expected:
        if name not in observed:
            issues.append(f"missing planned net {name}")
    for name in observed:
        if name not in expected:
            issues.append(f"unexpected net {name} in the Qwen4 artifact")
    for name, spec in expected.items():
        net = observed.get(name)
        if net is None:
            continue
        expected_inputs = [tensor.name for tensor in spec.inputs]
        expected_outputs = [tensor.name for tensor in spec.outputs]
        observed_inputs = [tensor.name for tensor in net.inputs]
        observed_outputs = [tensor.name for tensor in net.outputs]
        if observed_inputs != expected_inputs:
            issues.append(
                f"{name} inputs {observed_inputs} do not match the plan {expected_inputs}"
            )
        if observed_outputs != expected_outputs:
            issues.append(
                f"{name} outputs {observed_outputs} do not match the plan {expected_outputs}"
            )
            continue
        for direction, expected_tensors, observed_tensors in (
            ("input", spec.inputs, net.inputs),
            ("output", spec.outputs, net.outputs),
        ):
            for expected_tensor, observed_tensor in zip(
                expected_tensors, observed_tensors, strict=False
            ):
                if list(expected_tensor.shape) != list(observed_tensor.shape):
                    issues.append(
                        f"{name} {direction} {observed_tensor.name} shape "
                        f"{list(observed_tensor.shape)} does not match the plan "
                        f"{list(expected_tensor.shape)}"
                    )

    roles: dict[str, int] = {}
    for name in observed:
        role = classify_net(name)
        if role is None:
            issues.append(f"unrecognized net role for {name}")
            continue
        roles[role] = roles.get(role, 0) + 1
    if roles.get("prefill_ple", 0) != 1:
        issues.append("expected exactly one prefill_ple net at layer 1")
    if roles.get("decode_ple", 0) != 1:
        issues.append("expected exactly one decode_ple net at layer 1")
    for name in observed:
        if (name.startswith("ple_") or name.startswith("ple_cache_")) and name not in (
            "ple_1",
            "ple_cache_1",
        ):
            issues.append(f"PLE net {name} is not at trunk layer 1")
    expected_full = model.full_attention_layers()
    observed_kv = {
        int(name.rsplit("_", 1)[-1])
        for name in observed
        if name.startswith("block_kv_") and name.rsplit("_", 1)[-1].isdigit()
    }
    if observed_kv != set(expected_full):
        issues.append(
            "block_kv layers "
            f"{sorted(observed_kv)} do not match the full-attention layers "
            f"{list(expected_full)}"
        )
    hc_dim = int((model.hyper_connection or {}).get("dim") or model.hidden_size * 4)
    for name, net in observed.items():
        if not name.startswith("block_"):
            continue
        input_states = next((t for t in net.inputs if t.name == "input_states"), None)
        if input_states is None or list(input_states.shape) != [1, net_seq_len_value(net), hc_dim]:
            issues.append(f"{name} input_states is not [1,T,{hc_dim}]")
        position = next((t for t in net.inputs if t.name == "position_ids"), None)
        if position is not None and position.shape[0] != 4:
            issues.append(f"{name} position_ids is not [4,T]")
        if name == "lm_head":
            continue
    lm_head = observed.get("lm_head")
    if lm_head is None:
        issues.append("missing lm_head")
    else:
        tensor = next((t for t in lm_head.inputs if t.name == "input_states"), None)
        if tensor is None or tensor.shape[-1] != hc_dim:
            issues.append(f"lm_head input_states is not {hc_dim}-wide")
    forbidden = ("ple_embedding.ngram_embedding", "per_layer_token_embd")
    for name, net in observed.items():
        for tensor in [*net.inputs, *net.outputs]:
            if any(marker in tensor.name for marker in forbidden):
                issues.append(f"{name} contains the external PLE table tensor {tensor.name}")
    qsa_section = dict(qsa or model.qsa or {})
    if qsa_section.get("mode") != "dense_fallback":
        issues.append("qsa.mode is not dense_fallback")
    if qsa_section.get("exact") is not False:
        issues.append("qsa.exact is not false")
    if qsa_section.get("indexer_weights_included") is not False:
        issues.append("qsa.indexer_weights_included is not false")
    return {
        "status": "pass" if not issues else "fail",
        "expected_nets": expected_nets,
        "issues": issues,
        "roles": roles,
        "block_width": hc_dim,
        "qsa_approximation": (
            "dense-prefix gated GQA over history; exact only up to the "
            f"{qsa_section.get('budget', 2048)}-token QSA budget"
        ),
        "table_included": False,
    }


def net_seq_len_value(net: Any) -> int:
    for tensor in net.inputs:
        if tensor.name == "input_states" and len(tensor.shape) >= 2:
            return int(tensor.shape[1])
    return 1


def _compile_section(
    *,
    runtime: Any,
    plan: ConversionPlan,
    recipe: Any,
    reference_profile: Any,
    started_at: str,
    finished_at: str,
    state: dict[str, Any],
    combined_bytes: int,
    flags: list[str],
) -> dict[str, Any]:
    per_net = {
        net: entry.get("size")
        for net, entry in state.get("nets", {}).items()
        if isinstance(entry, dict)
    }
    return {
        **runtime.to_dict(),
        "workers": plan.policy.workers,
        "dynamic": recipe.dynamic,
        "disable_layer_group": recipe.disable_layer_group,
        "high_precision": recipe.high_precision,
        "addr_mode": {
            "common": recipe.common_addr_mode,
            "cache": recipe.cache_addr_mode,
            "head": recipe.head_addr_mode,
        },
        "lm_head_mode": recipe.lm_head_mode,
        "flags": flags,
        "reference_profile": reference_profile.to_dict() if reference_profile else None,
        "per_net_bmodel_bytes": per_net,
        "combined_bmodel_bytes": combined_bytes,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def run_convert(
    plan: ConversionPlan,
    *,
    stream: TextIO | None = None,
    options: ConversionOptions | None = None,
    python_version: tuple[int, int] | None = None,
    module_importer: Callable[[str], Any] | None = None,
    which: Callable[[str], str | None] | None = None,
    env: dict[str, str] | None = None,
    adapter: Any | None = None,
    deploy_runner: Callable[..., Any] | None = None,
    combine_runner: Callable[..., Any] | None = None,
    inspector: Callable[..., Any] | None = None,
    numeric_smoke: Callable[..., Any] | None = None,
    ds4_runner: Callable[..., Any] | None = None,
) -> ConversionResult:
    """Run the real per-layer conversion and comparison pipeline."""

    from .compiler.recipe import Qwen2Profile, build_reference_profile, choose_recipe
    from .compiler.runtime import probe
    from .compiler.state import (
        empty_state,
        load_state,
        save_state,
        utc_now,
    )

    output = _stream(stream)
    options = options or ConversionOptions()
    environment = dict(env or os.environ)
    output.write(info.format_model_summary(plan.model, plan.policy, plan.net_plan, plan.estimate))
    output.write("\n\nConversion pipeline:\n")
    output.write(f"  output: {plan.policy.output_dir}\n")
    output.flush()

    # Qwen4 M3 supports the HF weight path.  The public qwen4exp GGUF is a
    # metadata/tokenizer/table source; direct weight conversion fails typed after
    # metadata/tokenizer-option resolution and before any output directory exists.
    if plan.model.is_qwen4 and plan.resolved.gguf_path is not None:
        tokenizer_option = options.tokenizer_gguf or environment.get(
            "BMODEL_TOOLS_QWEN4_TOKENIZER_GGUF"
        )
        if tokenizer_option and not Path(tokenizer_option).expanduser().is_file():
            raise CompileError(f"--tokenizer-gguf does not exist: {tokenizer_option}")
        output.write(
            "  source: qwen4exp GGUF metadata/tokenizer/table only; "
            "weight conversion is not implemented in M3\n"
        )
        source.reject_qwen4_gguf_weight_conversion(plan.resolved.gguf_path)

    # 1. Probe before creating any output directory.
    if adapter is not None:
        runtime = getattr(adapter, "runtime", None)
        if runtime is None:
            from .compiler.runtime import CompilerRuntime

            runtime = CompilerRuntime(
                python_version=(3, 10),
                tpu_mlir_version="fake",
                binaries={"model_deploy.py": "model_deploy.py", "model_tool": "model_tool"},
            )
    else:
        runtime = probe(
            python_version=python_version,
            module_importer=module_importer,
            which=which,
        )
    output.write(
        f"  compiler: Python {'.'.join(str(p) for p in runtime.python_version)}, "
        f"tpu_mlir {runtime.tpu_mlir_version}\n"
    )
    for name, path in runtime.binaries.items():
        output.write(f"    {name}: {path}\n")

    # 1b. Stage preflight (disk/RAM/device/output estimate) before any download
    # or compile.  A failed preflight preserves previous stages.
    preflight = stage_preflight(
        plan,
        output_dir=plan.policy.output_dir,
        env=environment,
    )
    output.write(
        f"  preflight: disk free={memory.format_bytes(preflight['free_disk_bytes'])} "
        f"required={memory.format_bytes(preflight['required_disk_bytes'])} "
        f"device_ok={preflight['device']['ok']}\n"
    )
    if not preflight["ok"]:
        raise CompileError(
            f"stage preflight failed at ctx={plan.policy.ctx}: {preflight['reason']}"
        )
    requested_two_level = options.two_level_combine
    if requested_two_level is None:
        requested_two_level = (
            plan.model.is_hybrid
            and environment.get("BMODEL_TOOLS_TWO_LEVEL_COMBINE", "1") != "0"
        )
    if (
        not requested_two_level
        and preflight["free_disk_bytes"] < preflight["one_shot_disk_bytes"]
    ):
        raise CompileError(
            "the one-shot combine requires about "
            f"{memory.format_bytes(preflight['one_shot_disk_bytes'])} but only "
            f"{memory.format_bytes(preflight['free_disk_bytes'])} is free; the "
            "the two-level combine is disabled (BMODEL_TOOLS_TWO_LEVEL_COMBINE=0) "
            "or its acceptance probe is not available; enable the two-level "
            "combine or free the required disk"
        )

    # Only now may an HF repo id fetch its weight shards.
    if plan.resolved.kind == "hf_repo":
        output.write("  fetching conversion files (weights) for the HF source\n")
        plan = replace(plan, resolved=source.ensure_conversion_files(plan.resolved))

    # 2. Inspect the reference before compiling.
    qwen_profile = Qwen2Profile.from_model_info(
        plan.model,
        chip=plan.policy.chip,
        quant=plan.policy.quant,
        ctx=plan.policy.ctx,
        chunk=plan.policy.prefill_chunk,
        history_kv=plan.policy.history_kv,
        validation=plan.policy.validation,
        num_core=plan.policy.num_core,
        source_kind=plan.resolved.kind,
        quant_group_size=plan.policy.quant_group_size,
        quant_symmetric=plan.policy.quant_symmetric,
        mtp_weights_present=plan.resolved.mtp_weights_present,
    )
    reference_path = _resolve_reference(options=options, env=environment)
    reference_inspection = None
    reference_profile = None
    reference_sha = None
    reference_bytes = None
    if reference_path is not None:
        from .compiler.inspect import inspect_bmodel

        model_tool = runtime.binaries.get("model_tool", "model_tool")
        output.write(f"  inspecting reference: {reference_path}\n")
        inspect_fn = inspector or inspect_bmodel
        reference_inspection = inspect_fn(model_tool, reference_path)
        reference_sha = source.sha256_file(reference_path)
        reference_bytes = reference_path.stat().st_size
        reference_profile = build_reference_profile(
            reference_inspection,
            vocab_size=plan.model.vocab_size,
            sha256=reference_sha,
            size=reference_bytes,
            base_model=options.reference_base_model,
        )
        output.write(
            f"    nets={len(reference_inspection.nets)} "
            f"lm_head={reference_profile.lm_head_mode} "
            f"dynamic={reference_profile.dynamic} format={reference_inspection.format} "
            f"context={reference_profile.context}\n"
        )
        if (
            reference_profile.context is not None
            and reference_profile.context != plan.policy.ctx
        ):
            if options.require_exact_reference:
                raise ComparisonError(
                    f"--require-exact-reference was requested but the reference context "
                    f"{reference_profile.context} differs from the target ctx "
                    f"{plan.policy.ctx}"
                )
            output.write(
                f"    reference context {reference_profile.context} != target ctx "
                f"{plan.policy.ctx}; comparison is architecture-scoped "
                "(capacity_checked=false)\n"
            )
    else:
        output.write("  reference: none supplied; structural comparison will be skipped\n")

    recipe = choose_recipe(
        qwen_profile,
        reference=reference_profile,
        upstream_version=runtime.tpu_mlir_version,
    )

    output_dir = Path(plan.policy.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / LOGS_DIR_NAME
    logs_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / RESUME_STATE_NAME

    # 3. Tokenizer + config are produced before compiler streaming.
    tokenizer_path, config_dir, tokenizer_source = _write_tokenizer_and_config(
        plan, output_dir, stream=output, options=options, env=environment
    )

    # 4. Instantiate the converter and load the real recipe (num_core).
    if adapter is None:
        from .compiler.adapter import ConverterAdapter

        adapter = ConverterAdapter(
            runtime=runtime,
            source_dir=plan.resolved.root,
            output_dir=output_dir,
            recipe=recipe,
            module_importer=module_importer,
            source_kind=plan.resolved.kind,
            gguf_path=plan.resolved.gguf_path,
        )
    adapter.initialize()
    recipe = getattr(adapter, "recipe", recipe)
    recipe_hash = recipe.recipe_hash()

    # Rebuild the plan with the resolved recipe flags (num_core etc.).
    resolved_plan = info.build_net_plan(
        plan.model,
        ctx=plan.policy.ctx,
        chunk=plan.policy.prefill_chunk,
        history_kv=plan.policy.history_kv,
        include_sample_head=not recipe.uses_topk_head,
        chip=recipe.profile.chip,
    )

    state = empty_state(recipe_hash) if not plan.policy.resume else load_state(
        state_path, recipe_hash=recipe_hash
    )
    save_state(state_path, state)

    # 6. Per-layer barrier: generate one layer, compile prefill+decode, verify,
    #    persist, combine this layer, delete npz, then advance.
    from .compiler.deploy import build_layer_tasks, build_top_tasks
    from .compiler.state import is_net_complete
    from .compiler.state import save_state as save_state_fn

    model_deploy = runtime.binaries.get("model_deploy.py", "model_deploy.py")
    workers = plan.policy.workers

    two_level = options.two_level_combine
    if two_level is None:
        two_level = (
            plan.model.is_hybrid
            and environment.get("BMODEL_TOOLS_TWO_LEVEL_COMBINE", "1") != "0"
        )
    layers_dir = output_dir / LAYERS_DIR_NAME
    inspect_fn = inspector or __import__(
        "bmodel_tools.compiler.inspect", fromlist=["inspect_bmodel"]
    ).inspect_bmodel
    model_tool = runtime.binaries.get("model_tool", "model_tool")
    top_bmodel: Path | None = None
    layer_bmodels: list[Path] = []
    two_level_fallback_reason: str | None = None
    two_level_probe_done = False
    started_at = utc_now()
    keep_intermediates = options.keep_intermediates or (
        environment.get("BMODEL_TOOLS_KEEP_INTERMEDIATES") == "1"
    )

    # 5. Top nets: generate once, compile bounded, then delete their npz.
    top_tasks = build_top_tasks(
        model_deploy,
        recipe,
        bmodel_dir=Path(adapter.bmodel_dir),
        log_dir=logs_dir,
    )
    top_complete = all(
        is_net_complete(state, task.net, adapter.bmodel_path(task.net), recipe_hash=recipe_hash)
        for task in top_tasks
    )
    if (
        not top_complete
        and two_level
        and (layers_dir / "top.bmodel").is_file()
        and all(
            isinstance(state.get("nets", {}).get(task.net), dict)
            and state["nets"][task.net].get("status") == "complete"
            for task in top_tasks
        )
    ):
        top_complete = True
        top_bmodel = layers_dir / "top.bmodel"
    if top_complete:
        output.write("  top nets: all complete; skipping generation and compile\n")
    else:
        generated = adapter.generate_top()
        output.write(
            "  top nets generated: " + ", ".join(str(name) for name in generated) + "\n"
        )
        for task in top_tasks:
            task.cwd.mkdir(parents=True, exist_ok=True)
        pending = [
            task
            for task in top_tasks
            if not is_net_complete(
                state, task.net, adapter.bmodel_path(task.net), recipe_hash=recipe_hash
            )
        ]
        _compile_tasks(
            pending,
            adapter=adapter,
            state=state,
            state_path=state_path,
            recipe_hash=recipe_hash,
            workers=workers,
            stream=output,
            run=deploy_runner,
        )
        adapter.cleanup_npz()
        gc.collect()

    if two_level and top_bmodel is None:
        from .compiler.deploy import combine_bmodels

        top_nets = (
            ["embedding", "embedding_cache", "lm_head"]
            if recipe.uses_topk_head
            else ["embedding", "embedding_cache", "lm_head", "greedy_head", "sample_head"]
        )
        top_paths = [adapter.bmodel_path(name) for name in top_nets]
        missing = [str(path) for path in top_paths if not path.is_file()]
        if missing:
            raise CompileError("cannot combine top nets; missing: " + ", ".join(missing))
        layers_dir.mkdir(parents=True, exist_ok=True)
        top_bmodel = layers_dir / "top.bmodel"
        try:
            top_combine = combine_bmodels(
                model_tool,
                top_paths,
                top_bmodel,
                log_dir=logs_dir,
                run=combine_runner,
            )
            _verify_combined(
                top_bmodel,
                model_tool=model_tool,
                inspector=inspect_fn,
                log_path=logs_dir / "top_info.txt",
            )
        except CompileError as exc:
            two_level = False
            top_bmodel = None
            two_level_fallback_reason = str(exc)
            output.write(
                "  warning: model_tool --combine rejected a combined input on the "
                "top nets; falling back to the one-shot combine and keeping per-net "
                f"bmodels (disk peak increases): {exc}\n"
            )
        else:
            output.write(f"  top combined: {top_bmodel} ({top_combine.size} bytes)\n")
            if not keep_intermediates:
                for net in top_nets:
                    try:
                        adapter.mlir_path(net).unlink()
                    except OSError:
                        pass
        # Keep the top per-net bmodels until the first per-layer combine proves
        # that model_tool accepts an already-combined input.
        gc.collect()
    for layer in range(plan.model.n_layers):
        layer_tasks = build_layer_tasks(
            model_deploy,
            recipe,
            layer,
            bmodel_dir=Path(adapter.bmodel_dir),
            log_dir=logs_dir,
            workers=workers,
        )
        complete = all(
            is_net_complete(
                state, task.net, adapter.bmodel_path(task.net), recipe_hash=recipe_hash
            )
            for task in layer_tasks
        )
        combined_layer = layers_dir / f"layer_{layer}.bmodel"
        if (
            not complete
            and two_level
            and combined_layer.is_file()
            and all(
                isinstance(state.get("nets", {}).get(task.net), dict)
                and state["nets"][task.net].get("status") == "complete"
                for task in layer_tasks
            )
        ):
            complete = True
        if complete:
            output.write(f"  layer {layer}: complete; skipping\n")
            if two_level:
                layer_bmodels.append(
                    combined_layer
                    if combined_layer.is_file()
                    else combine_per_layer(
                        adapter,
                        layer,
                        model_tool=model_tool,
                        layers_dir=layers_dir,
                        log_dir=logs_dir,
                        run=combine_runner,
                        inspector=inspect_fn,
                    )
                )
            continue
        adapter.generate_layer(layer)
        output.write(f"  layer {layer}: generated MLIR/weights\n")
        for task in layer_tasks:
            task.cwd.mkdir(parents=True, exist_ok=True)
        pending = [
            task
            for task in layer_tasks
            if not is_net_complete(
                state, task.net, adapter.bmodel_path(task.net), recipe_hash=recipe_hash
            )
        ]
        _compile_tasks(
            pending,
            adapter=adapter,
            state=state,
            state_path=state_path,
            recipe_hash=recipe_hash,
            workers=workers,
            stream=output,
            run=deploy_runner,
        )
        save_state_fn(state_path, state)
        if two_level and not two_level_probe_done:
            # Evidence-based acceptance probe: the pinned model_tool crashes on
            # some combined inputs, so prove that a combined input plus a distinct
            # per-net bmodel is accepted before deleting any per-net bmodel.
            from .compiler.deploy import combine_bmodels

            probe_path = layers_dir / "combine_acceptance.bmodel"
            try:
                combine_bmodels(
                    model_tool,
                    [top_bmodel, adapter.bmodel_path(f"block_{layer}")],
                    probe_path,
                    log_dir=logs_dir,
                    run=combine_runner,
                )
            except CompileError as exc:
                two_level = False
                top_bmodel = None
                two_level_fallback_reason = str(exc)
                output.write(
                    "  warning: model_tool --combine rejected a combined input in "
                    "the acceptance probe; falling back to the one-shot combine and "
                    f"keeping per-net bmodels: {exc}\n"
                )
                if preflight["free_disk_bytes"] < preflight["one_shot_disk_bytes"]:
                    raise CompileError(
                        "the two-level combine acceptance probe failed and the "
                        "one-shot combine needs about "
                        f"{memory.format_bytes(preflight['one_shot_disk_bytes'])} while "
                        f"only {memory.format_bytes(preflight['free_disk_bytes'])} is free; "
                        "no per-net bmodel was deleted"
                    ) from exc
            else:
                try:
                    probe_path.unlink()
                except OSError:
                    pass
            two_level_probe_done = True
        if two_level:
            try:
                layer_path = combine_per_layer(
                    adapter,
                    layer,
                    model_tool=model_tool,
                    layers_dir=layers_dir,
                    log_dir=logs_dir,
                    run=combine_runner,
                    inspector=inspect_fn,
                )
            except CompileError as exc:
                if layer != 0:
                    raise
                two_level = False
                top_bmodel = None
                two_level_fallback_reason = str(exc)
                output.write(
                    "  warning: per-layer combine failed on the first layer; "
                    "falling back to the one-shot combine and keeping per-net "
                    f"bmodels (disk peak increases): {exc}\n"
                )
            else:
                layer_bmodels.append(layer_path)
                output.write(f"  layer {layer}: combined to {layer_path.name}\n")
                if not keep_intermediates:
                    for net in adapter.layer_nets(layer):
                        try:
                            adapter.bmodel_path(net).unlink()
                        except OSError:
                            pass
                        adapter.cleanup_net(net)
            if not keep_intermediates and two_level:
                for net in ("embedding", "embedding_cache", "lm_head"):
                    try:
                        adapter.bmodel_path(net).unlink()
                    except OSError:
                        pass
                    adapter.cleanup_net(net)
        adapter.cleanup_npz()
        gc.collect()

    # 6b. Hash the source now, then optionally delete the weight shards when the
    # operator explicitly trades resumability for the final-combine disk peak.
    provenance = _source_provenance(plan.resolved)
    if plan.model.is_qwen4 and options.ple_table:
        table = dict(plan.resolved.external_table or {})
        table.setdefault("shard_count", source.QWEN4_TABLE_SHARDS)
        table.setdefault("rows", source.QWEN4_TABLE_ROWS)
        table.setdefault("head_dim", source.QWEN4_TABLE_HEAD_DIM)
        table.setdefault("bytes", source.QWEN4_TABLE_BYTES)
        table["local_path"] = str(Path(options.ple_table).expanduser())
        table["included"] = False
        plan.resolved.external_table = table
    delete_source = environment.get("BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS") == "1"
    if delete_source and provenance.get("weight_shards"):
        root = Path(plan.resolved.root)
        deleted = 0
        for shard in provenance["weight_shards"]:
            path = root / str(shard["name"])
            try:
                path.unlink()
                deleted += 1
            except OSError:
                pass
        output.write(
            f"  deleted {deleted} source weight shards after layer compilation "
            "(BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1; the source hashes are recorded)\n"
        )

    # 7. Deterministic combine into a temporary path, then rename.
    from .compiler.deploy import combine_bmodels

    output_path = output_dir / OUTPUT_BMODEL_NAME
    combine_size = 0
    combine_peak_rss: int | None = None
    combine_shim_used = False
    combine_decision = None
    combine_summary_doc: dict[str, Any] = {}
    if two_level:
        from . import combine as combine_mod

        if top_bmodel is None or not top_bmodel.is_file():
            raise CompileError("two-level combine has no top.bmodel")
        if len(layer_bmodels) != plan.model.n_layers:
            raise CompileError(
                f"two-level combine has {len(layer_bmodels)} layer bmodels; "
                f"expected {plan.model.n_layers}"
            )
        estimated = top_bmodel.stat().st_size + sum(
            path.stat().st_size for path in layer_bmodels
        )
        try:
            free_disk = int(shutil.disk_usage(output_dir).free)
        except OSError:
            free_disk = None
        available_ram = defaults.read_available_memory_bytes()
        combine_decision = combine_mod.resolve_combine_mode(
            options.combine_mode,
            estimated_bytes=estimated,
            available_ram_bytes=available_ram,
            free_disk_bytes=free_disk,
        )
        output.write(
            f"  combine strategy: requested={combine_decision.requested} "
            f"resolved={combine_decision.mode} estimate={memory.format_bytes(estimated)} "
            f"ram={memory.format_bytes(available_ram or 0)}\n"
        )
        output.write(f"    reason: {combine_decision.reason}\n")
        preserved_dir = output_dir / "layers-preserved"
        tree_dir = output_dir / "tree"
        if (
            combine_decision.mode == "tree"
            and free_disk is not None
            and free_disk < int(estimated * 3.0)
        ):
            raise CompileError(
                "the tree combine needs about "
                f"{memory.format_bytes(int(estimated * 3.0))} of free disk "
                f"(preserved inputs, one tree level, and the final output) but only "
                f"{memory.format_bytes(free_disk)} is free; free disk or set "
                "BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1 when the source is on the "
                "same filesystem"
            )
        shim: Path | None = None
        shim_reason: str | None = None
        shim_env: dict[str, str] | None = None
        if combine_decision.mode == "tree":
            shim, shim_reason = combine_mod.ensure_shim(output_dir)
            if shim is None:
                output.write(
                    f"  warning: {shim_reason}; falling back to the stock combine\n"
                )
                combine_decision = combine_mod.resolve_combine_mode(
                    "stock",
                    estimated_bytes=estimated,
                    available_ram_bytes=available_ram,
                    free_disk_bytes=free_disk,
                )
            else:
                shim_env = combine_mod.shim_environment(
                    shim, tmp_dir=output_dir / "combine-tmp"
                )
        summary = None
        if combine_decision.mode == "tree":
            try:
                summary = combine_mod.combine_tree(
                    model_tool,
                    accumulator=top_bmodel,
                    layers=layer_bmodels,
                    output=output_path,
                    work_dir=tree_dir,
                    preserve_dir=preserved_dir,
                    env=shim_env,
                    shim_used=shim is not None,
                    run=combine_runner,
                )
            except CombineError as exc:
                output.write(
                    f"  warning: tree combine failed ({exc}); attempting the stock "
                    "path from preserved inputs\n"
                )
                preserved_top = preserved_dir / top_bmodel.name
                preserved_layers = [
                    preserved_dir / path.name for path in layer_bmodels
                ]
                if not preserved_top.is_file() or any(
                    not path.is_file() for path in preserved_layers
                ):
                    raise
                summary = combine_mod.combine_stock(
                    model_tool,
                    accumulator=preserved_top,
                    layers=preserved_layers,
                    output=output_path,
                    preserve_dir=None,
                    env=None,
                    run=combine_runner,
                )
        else:
            try:
                summary = combine_mod.combine_stock(
                    model_tool,
                    accumulator=top_bmodel,
                    layers=layer_bmodels,
                    output=output_path,
                    preserve_dir=preserved_dir,
                    env=None,
                    run=combine_runner,
                )
            except CombineError as stock_exc:
                output.write(
                    f"  warning: stock combine failed ({stock_exc}); retrying with "
                    "the low-memory tree/shim path from preserved inputs\n"
                )
                preserved_top = preserved_dir / top_bmodel.name
                preserved_layers = [
                    preserved_dir / path.name for path in layer_bmodels
                ]
                if not preserved_top.is_file() or any(
                    not path.is_file() for path in preserved_layers
                ):
                    raise
                shim, shim_reason = combine_mod.ensure_shim(output_dir)
                if shim is None:
                    raise CombineError(
                        f"stock combine failed and the low-memory shim is unavailable: "
                        f"{shim_reason}"
                    ) from stock_exc
                shim_env = combine_mod.shim_environment(
                    shim, tmp_dir=output_dir / "combine-tmp"
                )
                summary = combine_mod.combine_tree(
                    model_tool,
                    accumulator=preserved_top,
                    layers=preserved_layers,
                    output=output_path,
                    work_dir=output_dir / "tree-fallback",
                    preserve_dir=None,
                    env=shim_env,
                    shim_used=True,
                    run=combine_runner,
                )
        combine_size = int(summary.bytes)
        combine_peak_rss = int(summary.peak_rss_bytes or 0) or None
        combine_shim_used = bool(summary.shim_used)
        combine_mode = f"two_level_{summary.mode}"
        combine_summary_doc = {
            "decision": combine_decision.to_dict(),
            "summary": summary.to_dict(),
        }
        combine_mod.write_combine_summary(
            summary, output_dir / "combine-summary.json"
        )
    else:
        combine_order = recipe.net_names()
        bmodels = [adapter.bmodel_path(name) for name in combine_order]
        missing = [str(path) for path in bmodels if not path.is_file()]
        if missing:
            raise CompileError(
                "cannot combine; per-net bmodels are missing: " + ", ".join(missing)
            )
        combine = combine_bmodels(
            model_tool,
            bmodels,
            output_path,
            log_dir=logs_dir,
            run=combine_runner,
        )
        combine_size = combine.size
        combine_mode = "one_shot_fallback" if two_level_fallback_reason else "one_shot"
    output.write(
        f"  combined ({combine_mode}): {output_path} ({combine_size} bytes)\n"
    )

    # 8. Inspect the combined artifact and build the actual manifest nets.
    inspection = inspect_fn(
        model_tool,
        output_path,
        log_path=logs_dir / "model_tool_info.txt",
    )
    if not keep_intermediates:
        # Inputs were preserved until the final artifact was inspected.
        for name in ("layers-preserved", "tree", "tree-fallback"):
            shutil.rmtree(output_dir / name, ignore_errors=True)
    from .compare.structural import net_entry_from_signature

    nets_state = state.get("nets", {})
    net_entries: list[dict[str, Any]] = []
    per_net_bytes: dict[str, int] = {}
    for net in inspection.nets:
        recorded = nets_state.get(net.name, {})
        bmodel_path = Path(adapter.bmodel_dir) / net.name / f"{net.name}.bmodel"
        digest = recorded.get("bmodel_sha256")
        size = recorded.get("size")
        if digest is None and bmodel_path.is_file():
            from .compiler.state import file_sha256

            digest = file_sha256(bmodel_path)
            size = bmodel_path.stat().st_size
        if isinstance(size, int):
            per_net_bytes[net.name] = size
        entry = net_entry_from_signature(
            net,
            bmodel_sha256=digest if isinstance(digest, str) else None,
            bmodel_bytes=size if isinstance(size, int) else None,
        )
        net_entries.append(entry)

    qwen4_self_check = None
    if plan.model.is_qwen4:
        qwen4_self_check = qwen4_plan_self_check(
            plan.model, resolved_plan, inspection, qsa=plan.model.qsa
        )
        output.write(
            "  Qwen4 plan self-check: "
            f"{qwen4_self_check['status']} "
            f"({qwen4_self_check['expected_nets']} expected nets)\n"
        )
        for issue in qwen4_self_check["issues"]:
            output.write(f"    issue: {issue}\n")

    # 9. Manifest.
    finished_at = utc_now()
    flags = []
    if recipe.high_precision:
        flags.append("--high_precision")
    if recipe.dynamic:
        flags.append("--dynamic")
    if recipe.disable_layer_group:
        flags.append("--disable_layer_group")
    compile_section = _compile_section(
        runtime=runtime,
        plan=plan,
        recipe=recipe,
        reference_profile=reference_profile,
        started_at=started_at,
        finished_at=finished_at,
        state=state,
        combined_bytes=combine_size,
        flags=flags,
    )
    compile_section["per_net_bmodel_bytes"] = per_net_bytes
    per_net_total = sum(per_net_bytes.values())
    compile_section["bmodel_size_consistent"] = per_net_total > 0 and (
        combine_size <= per_net_total * 1.2
    )
    compile_section["combine_strategy"] = (
        combine_decision.to_dict() if combine_decision is not None else None
    )
    compile_section["combine_mode"] = combine_mode
    compile_section["shim_used"] = combine_shim_used
    compile_section["combine_peak_rss_bytes"] = combine_peak_rss
    if combine_summary_doc:
        compile_section["combine_summary"] = combine_summary_doc
    if per_net_total > 0 and combine_size > per_net_total * 1.2:
        raise CompileError(
            "combined bmodel is larger than 1.2x the sum of per-net bmodels "
            f"({combine_size} > {per_net_total} * 1.2); inspect the combine log at "
            f"{logs_dir / 'model_tool_combine.log'}"
        )

    artifacts = {
        "bmodel": str(output_path),
        "tokenizer_gguf": str(tokenizer_path),
        "config_dir": str(config_dir) if config_dir is not None else None,
        "comparison": str(output_dir / OUTPUT_COMPARISON_NAME),
        "model_tool_info": str(logs_dir / "model_tool_info.txt"),
        "state": str(state_path),
    }
    ds4_binary = options.ds4 or environment.get("BMODEL_TOOLS_DS4") or shutil.which("ds4")
    ds4_result = _run_ds4_inspect(
        ds4_binary,
        tokenizer_path,
        output_dir,
        run=ds4_runner,
    )
    if ds4_result is not None:
        artifacts["ds4_inspect_log"] = ds4_result["log"]

    mtp_section = None
    if qwen_profile.mtp:
        mtp_section = dict(qwen_profile.mtp)
        mtp_section["weights_present"] = plan.resolved.mtp_weights_present
        mtp_section["deferred"] = bool(plan.policy.history_kv) or plan.model.is_qwen4
        mtp_section["reason"] = (
            "M3 Qwen4 graph does not implement MTP; upstream v1 also rejects MTP "
            "with history KV"
            if plan.model.is_qwen4
            else (
                "upstream tpu_mlir==1.31 rejects --mtp together with --use_history_kv"
                if plan.policy.history_kv
                else None
            )
        )
    reference_section = None
    if reference_profile is not None:
        reference_ctx = int(reference_profile.context or plan.policy.ctx)
        reference_section = {
            "path": str(reference_path) if reference_path is not None else None,
            "sha256": reference_sha,
            "bytes": reference_bytes,
            "scope": "exact" if reference_ctx == plan.policy.ctx else "architecture",
            "target_ctx": plan.policy.ctx,
            "reference_ctx": reference_ctx,
            "capacity_checked": reference_ctx == plan.policy.ctx,
            "base_model": options.reference_base_model,
            "url": environment.get("BMODEL_TOOLS_REFERENCE_URL"),
        }

    manifest_document = manifest.build_manifest(
        plan.model,
        plan.policy,
        resolved_plan,
        plan.resolved,
        artifacts=artifacts,
        nets=net_entries,
        extra_source=provenance,
        compile_section=compile_section,
        comparison_section=None,
        stages=None,
        reference_section=reference_section,
        mtp_section=mtp_section,
    )
    manifest_document["compile"]["combine_mode"] = combine_mode
    manifest_document["compile"]["source_deleted_after_layers"] = bool(delete_source)
    manifest_document["compile"]["two_level_combine"] = bool(two_level)
    if two_level_fallback_reason is not None:
        manifest_document["compile"]["combine_fallback_reason"] = two_level_fallback_reason

    # 10. Structural (hard) and optional numeric comparison.
    from .compare.numeric import run_numeric_smoke
    from .compare.report import build_comparison_report, write_comparison
    from .compare.structural import compare_structural

    structural = None
    if reference_profile is not None:
        structural = compare_structural(
            list(inspection.nets),
            list(reference_profile.nets),
            qwen_profile,
            target_memory_bytes=inspection.device_mem_bytes,
            reference_memory_bytes=reference_profile.device_mem_bytes,
            reference_degraded=reference_profile.degraded,
            target_ctx=plan.policy.ctx,
            reference_ctx=reference_profile.context,
            reference_base_model=options.reference_base_model,
        )
        output.write(
            f"  structural comparison: {structural.status} "
            f"(issues={len(structural.issues)}, warnings={len(structural.warnings)})\n"
        )
        for issue in structural.issues:
            output.write(f"    issue: {issue}\n")
        for warning in structural.warnings:
            output.write(f"    warning: {warning}\n")
    else:
        from .compare.structural import StructuralResult

        structural = StructuralResult(
            status="skipped",
            issues=(),
            warnings=("no reference bmodel supplied; structural gate not evaluated",),
            target_lm_head_mode=recipe.lm_head_mode,
            reference_lm_head_mode="missing",
            capacity_checked=False,
            reference_scope="none",
            target_ctx=plan.policy.ctx,
            reference_ctx=None,
            layer_types=tuple(qwen_profile.layer_types),
        )

    numeric_fn = numeric_smoke or run_numeric_smoke
    numeric = numeric_fn(
        output_path,
        reference_path,
        backend=options.numeric_backend,
        env=environment,
    )
    output.write(f"  numeric smoke: {numeric.status} ({numeric.backend})")
    if numeric.reason:
        output.write(f" - {numeric.reason}")
    output.write("\n")

    comparison_document = build_comparison_report(
        structural=structural,
        numeric=numeric,
        reference_path=reference_path,
        reference_sha256=reference_sha,
        reference_bytes=reference_bytes,
        target_path=output_path,
        target_sha256=source.sha256_file(output_path),
        target_manifest=output_dir / OUTPUT_MANIFEST_NAME,
        ds4_inspect=ds4_result,
    )
    comparison_document["capacity_checked"] = structural.capacity_checked
    comparison_document["reference_scope"] = structural.reference_scope
    comparison_document["target_ctx"] = structural.target_ctx
    comparison_document["reference_ctx"] = structural.reference_ctx
    comparison_document["layer_types"] = list(structural.layer_types)
    comparison_document["reference_only"] = list(structural.reference_only)
    comparison_document["tokenizer_source"] = tokenizer_source
    if qwen_profile.moe is not None:
        comparison_document["moe"] = dict(qwen_profile.moe)
    if plan.model.is_qwen4:
        comparison_document["self_check"] = qwen4_self_check
        comparison_document["qsa"] = dict(plan.model.qsa or {})
        comparison_document["mtp"] = {
            "declared": int(plan.model.mtp_num_hidden_layers) >= 1,
            "num_hidden_layers": int(plan.model.mtp_num_hidden_layers),
            "weights_present": plan.resolved.mtp_weights_present,
            "deferred": bool(plan.model.mtp_num_hidden_layers),
            "reason": plan.model.mtp_reason,
        }
        comparison_document["qsa_approximation"] = True
        comparison_document["dense_prefix_only"] = True
    comparison_document["numeric"]["kld_status"] = "skipped"
    comparison_document["numeric"]["kld_reason"] = (
        "top-k lm_head exposes no logits"
        if recipe.uses_topk_head
        else "the selected numeric runner exposes no logits path"
    )
    if ds4_result is not None and not ds4_result.get("accepted", False):
        comparison_document["ds4_metadata_mode_required"] = True
    comparison_path = output_dir / OUTPUT_COMPARISON_NAME
    write_comparison(comparison_document, comparison_path)
    output.write(f"  comparison: {comparison_path}\n")

    self_check_failed = (
        qwen4_self_check is not None and qwen4_self_check["status"] != "pass"
    )
    stage_entry = {
        "status": "failed" if self_check_failed else "complete",
        "bmodel_bytes": combine_size,
        "bmodel_sha256": comparison_document["target"]["sha256"],
        "inspection": "model_tool --info/--print",
        "structural": structural.status,
        "reference_scope": structural.reference_scope,
        "reason": (
            "Qwen4 plan self-check failed: "
            + "; ".join(qwen4_self_check["issues"])
            if self_check_failed
            else None
        ),
    }
    if qwen4_self_check is not None:
        stage_entry["self_check"] = qwen4_self_check["status"]
    manifest_document["stages"] = {str(plan.policy.ctx): stage_entry}
    comparison_status = (
        "disabled"
        if reference_profile is None
        else ("pass" if structural.passed else "fail")
    )
    if qwen4_self_check is not None:
        comparison_status = "pass" if qwen4_self_check["status"] == "pass" else "fail"
    manifest_document["comparison"] = {
        "status": comparison_status,
        "structural": structural.status,
        "numeric_smoke": numeric.status,
        "numeric_backend": numeric.backend,
        "reference": reference_path and str(reference_path),
        "report_path": OUTPUT_COMPARISON_NAME,
        "capacity_checked": structural.capacity_checked,
        "reference_scope": structural.reference_scope,
        "tokenizer_source": tokenizer_source,
    }
    if qwen4_self_check is not None:
        manifest_document["comparison"]["self_check"] = qwen4_self_check
    if plan.model.is_qwen4:
        manifest_document["comparison"]["qsa"] = dict(plan.model.qsa or {})
        manifest_document["comparison"]["mtp"] = comparison_document["mtp"]
    if ds4_result is not None:
        manifest_document["comparison"]["ds4_inspect"] = (
            "accepted" if ds4_result.get("accepted") else "rejected"
        )
        if not ds4_result.get("accepted"):
            manifest_document["comparison"]["ds4_metadata_mode_required"] = True
    manifest_path = manifest.write_manifest(
        manifest_document,
        output_dir / OUTPUT_MANIFEST_NAME,
    )
    output.write(f"  manifest: {manifest_path}\n")

    # 11. Clean only on success unless intermediates were requested.
    keep = options.keep_intermediates or environment.get("BMODEL_TOOLS_KEEP_INTERMEDIATES") == "1"
    if not keep:
        _cleanup_intermediates(adapter, output_dir, output)
    else:
        output.write("  keeping intermediate MLIR/npz/logs (--keep-intermediates)\n")

    # 12. Enforce the comparison gates after artifacts are durable.
    from .compare.report import ComparisonReport

    report = ComparisonReport(document=comparison_document, path=comparison_path)
    failure = report.failure_reason(require_numeric=options.require_numeric)
    if failure is not None:
        raise ComparisonError(failure)
    if self_check_failed:
        raise ComparisonError(
            "Qwen4 plan self-check failed: " + "; ".join(qwen4_self_check["issues"])
        )

    return ConversionResult(
        output_dir=output_dir,
        bmodel=output_path,
        tokenizer_gguf=tokenizer_path,
        manifest_path=manifest_path,
        comparison_path=comparison_path,
        state_path=state_path,
        model_tool_info=logs_dir / "model_tool_info.txt",
        nets=tuple(net_entries),
        comparison=comparison_document,
        ds4_inspect=ds4_result,
    )
