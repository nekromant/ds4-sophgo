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
from .errors import ComparisonError, CompileError

OUTPUT_BMODEL_NAME = manifest.BMODEL_FILENAME
OUTPUT_TOKENIZER_GGUF_NAME = manifest.TOKENIZER_GGUF_FILENAME
OUTPUT_MANIFEST_NAME = manifest.MANIFEST_FILENAME
OUTPUT_CONFIG_DIR_NAME = manifest.CONFIG_DIR_NAME
OUTPUT_COMPARISON_NAME = "comparison.json"
LOGS_DIR_NAME = "logs"
RESUME_STATE_NAME = "state.json"

REQUIRED_PYTHON = (3, 10)
REQUIRED_TPU_MLIR = "1.31"
COMPILER_ENVIRONMENT = "sophgo/tpuc_dev:latest"

KEEP_LOG_NAMES = ("model_tool_info.txt", "ds4_inspect.txt", "model_tool_combine.log")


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "require_numeric": self.require_numeric,
            "validate_nets": self.validate_nets,
            "keep_intermediates": self.keep_intermediates,
            "numeric_backend": self.numeric_backend,
            "ds4": self.ds4,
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
        for pattern in ("tokenizer*", "chat_template*", "*.model"):
            for path in sorted(root.glob(pattern)):
                if path.is_file():
                    files[path.name] = source.sha256_file(path)
        for path in sorted(root.glob("*.safetensors")):
            if not path.is_file():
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


def _write_tokenizer_and_config(
    plan: ConversionPlan,
    output_dir: Path,
    *,
    stream: TextIO,
) -> tuple[Path, Path | None]:
    from .gguf_writer import (
        copy_hf_config,
        synthesize_hf_tokenizer_gguf,
        write_compact_gguf,
    )

    tokenizer_path = output_dir / OUTPUT_TOKENIZER_GGUF_NAME
    config_dir: Path | None = None
    if plan.resolved.gguf_path is not None:
        write_compact_gguf(plan.resolved.gguf_path, tokenizer_path)
        stream.write(f"  tokenizer.gguf: compact copy of {plan.resolved.gguf_path}\n")
        return tokenizer_path, None

    config_dir = output_dir / OUTPUT_CONFIG_DIR_NAME
    result = synthesize_hf_tokenizer_gguf(
        plan.resolved.root,
        tokenizer_path,
        model_info=plan.model,
        context_length=plan.policy.ctx,
    )
    copied = copy_hf_config(plan.resolved.root, config_dir)
    for warning in result.warnings:
        stream.write(f"  warning: {warning}\n")
    stream.write(
        f"  tokenizer.gguf: vocab={result.vocab_size} merges={result.merges} "
        f"chat_template={result.chat_template_present} tensors=0\n"
    )
    stream.write(f"  config/: copied {len(copied)} files\n")
    return tokenizer_path, config_dir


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
            "ds4 config_validate_model() currently understands deepseek41/glm-dsa/"
            "glm5-next/qwen4exp/mistral5 only; a qwen2 compact GGUF is expected to "
            "be rejected. config/ fallback was emitted; a metadata-only ds4 inspect "
            "mode is a separate follow-up."
        )
        result["ds4_metadata_mode_required"] = True
    return result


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
        )
        output.write(
            f"    nets={len(reference_inspection.nets)} "
            f"lm_head={reference_profile.lm_head_mode} "
            f"dynamic={reference_profile.dynamic} format={reference_inspection.format}\n"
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
    tokenizer_path, config_dir = _write_tokenizer_and_config(plan, output_dir, stream=output)

    # 4. Instantiate the converter and load the real recipe (num_core).
    if adapter is None:
        from .compiler.adapter import ConverterAdapter

        adapter = ConverterAdapter(
            runtime=runtime,
            source_dir=plan.resolved.root,
            output_dir=output_dir,
            recipe=recipe,
            module_importer=module_importer,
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
    )

    state = empty_state(recipe_hash) if not plan.policy.resume else load_state(
        state_path, recipe_hash=recipe_hash
    )
    save_state(state_path, state)

    from .compiler.deploy import build_layer_tasks, build_top_tasks
    from .compiler.state import is_net_complete
    from .compiler.state import save_state as save_state_fn

    model_deploy = runtime.binaries.get("model_deploy.py", "model_deploy.py")
    workers = plan.policy.workers
    started_at = utc_now()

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

    # 6. Per-layer barrier: generate one layer, compile prefill+decode, verify,
    #    persist, delete npz, then advance.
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
        if complete:
            output.write(f"  layer {layer}: complete; skipping\n")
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
        adapter.cleanup_npz()
        gc.collect()

    # 7. Deterministic combine into a temporary path, then rename.
    from .compiler.deploy import combine_bmodels

    combine_order = recipe.net_names()
    bmodels = [adapter.bmodel_path(name) for name in combine_order]
    missing = [str(path) for path in bmodels if not path.is_file()]
    if missing:
        raise CompileError("cannot combine; per-net bmodels are missing: " + ", ".join(missing))
    output_path = output_dir / OUTPUT_BMODEL_NAME
    combine = combine_bmodels(
        runtime.binaries.get("model_tool", "model_tool"),
        bmodels,
        output_path,
        log_dir=logs_dir,
        run=combine_runner,
    )
    output.write(f"  combined: {output_path} ({combine.size} bytes)\n")

    # 8. Inspect the combined artifact and build the actual manifest nets.
    inspect_fn = inspector or __import__(
        "bmodel_tools.compiler.inspect", fromlist=["inspect_bmodel"]
    ).inspect_bmodel
    model_tool = runtime.binaries.get("model_tool", "model_tool")
    inspection = inspect_fn(
        model_tool,
        output_path,
        log_path=logs_dir / "model_tool_info.txt",
    )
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

    # 9. Provenance and manifest.
    provenance = _source_provenance(plan.resolved)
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
        combined_bytes=combine.size,
        flags=flags,
    )
    compile_section["per_net_bmodel_bytes"] = per_net_bytes
    per_net_total = sum(per_net_bytes.values())
    compile_section["bmodel_size_consistent"] = per_net_total > 0 and (
        combine.size <= per_net_total * 1.2
    )
    if per_net_total > 0 and combine.size > per_net_total * 1.2:
        raise CompileError(
            "combined bmodel is larger than 1.2x the sum of per-net bmodels "
            f"({combine.size} > {per_net_total} * 1.2); inspect the combine log at "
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
    )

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
    if ds4_result is not None and not ds4_result.get("accepted", False):
        comparison_document["ds4_metadata_mode_required"] = True
    comparison_path = output_dir / OUTPUT_COMPARISON_NAME
    write_comparison(comparison_document, comparison_path)
    output.write(f"  comparison: {comparison_path}\n")

    manifest_document["comparison"] = {
        "status": (
            "disabled"
            if reference_profile is None
            else ("pass" if structural.passed else "fail")
        ),
        "structural": structural.status,
        "numeric_smoke": numeric.status,
        "numeric_backend": numeric.backend,
        "reference": reference_path and str(reference_path),
        "report_path": OUTPUT_COMPARISON_NAME,
    }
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
