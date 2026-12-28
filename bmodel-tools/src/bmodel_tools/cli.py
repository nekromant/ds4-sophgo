"""Command-line interface with exactly three modes.

``--info`` and ``--download`` are host-only and compiler-free.  A bare source
(or ``--convert``) dispatches to the real per-layer conversion pipeline.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from . import defaults, info, memory, source
from .errors import BmodelToolsError, UsageError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bmodel-tools",
        description=(
            "Resolve, inspect, download, and compile Sophgo TPU bmodels. "
            "Conversion needs Python 3.10 and tpu_mlir==1.31."
        ),
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--info",
        action="store_true",
        help="inspect model metadata and print the plan without weights or output",
    )
    modes.add_argument(
        "--download",
        action="store_true",
        help="populate the HF cache with the conversion allow-pattern set; no compile",
    )
    modes.add_argument(
        "--convert",
        action="store_true",
        help="compile the bmodel and compare it with the reference (default mode)",
    )

    parser.add_argument(
        "source",
        help="HF repo id, local HF model directory, or local .gguf file",
    )
    parser.add_argument(
        "--file",
        metavar="GGUF",
        help="GGUF file inside an HF repo or local directory (required when ambiguous)",
    )
    parser.add_argument(
        "--revision",
        help="HF revision/tag/commit passed through to snapshot_download",
    )
    parser.add_argument(
        "--chip",
        help=f"target chip (default: {defaults.DEFAULT_CHIP})",
    )
    parser.add_argument(
        "--quant",
        help=f"quantization recipe (default: {defaults.DEFAULT_QUANT})",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        help="context length; default min(max_position_embeddings, 8192)",
    )
    parser.add_argument(
        "--stages",
        metavar="CTXS",
        help=(
            "staged conversion matrix as comma-separated contexts "
            "(for example 8192,32768,262144); mutually exclusive with --ctx"
        ),
    )
    parser.add_argument(
        "--source-quant",
        choices=("auto", "gptq", "autoround", "gguf", "bf16"),
        default="auto",
        help=(
            "source preference for the pinned exact finetune; auto prefers GPTQ, "
            "then AutoRound, then GGUF Q4_K_M, then BF16 (default: auto)"
        ),
    )
    parser.add_argument(
        "--chunk",
        type=int,
        help="prefill chunk length; default min(2048, ctx), never raised silently",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="compile workers; default min(2, cpu_count), explicitly overrides memory reduction",
    )
    parser.add_argument(
        "--out",
        dest="output_dir",
        help="output directory; default ./out/<slug>_<quant>_<chip>",
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="skip validation (already the default; full-context validation is opt-in in M1)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="disable resume of completed per-net intermediates (default: resume on)",
    )

    convert_options = parser.add_argument_group("conversion options")
    convert_options.add_argument(
        "--reference",
        metavar="BMODEL",
        help=(
            "reference bmodel for the structural comparison; also via "
            "BMODEL_TOOLS_REFERENCE_BMODEL"
        ),
    )
    convert_options.add_argument(
        "--require-numeric",
        action="store_true",
        help="fail when the optional numeric smoke check is skipped (opt-in hard gate)",
    )
    convert_options.add_argument(
        "--validate-nets",
        action="store_true",
        help="validate tiny embedding_cache/lm_head nets only; full-context blocks stay off",
    )
    convert_options.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="keep MLIR/weights/per-net logs after a successful conversion",
    )
    convert_options.add_argument(
        "--numeric-backend",
        choices=("auto", "bmrt", "sim", "none"),
        default="auto",
        help="existing numeric smoke backend; never a home-grown session (default: auto)",
    )
    convert_options.add_argument(
        "--ds4",
        metavar="PATH",
        help="ds4 binary for the compact-GGUF inspect check; also via BMODEL_TOOLS_DS4",
    )
    convert_options.add_argument(
        "--require-stage",
        type=int,
        metavar="CTX",
        help="fail when the requested staged context is not complete",
    )
    convert_options.add_argument(
        "--require-exact-reference",
        action="store_true",
        help="fail when a supplied reference context differs from the target ctx",
    )
    convert_options.add_argument(
        "--reference-base-model",
        action="store_true",
        help="record that the reference bmodel was built from the base model, not the finetune",
    )
    convert_options.add_argument(
        "--combine-mode",
        choices=("auto", "stock", "tree"),
        default="auto",
        help=(
            "final-combine strategy: auto (default, bounded-memory when needed), "
            "stock (model_tool incremental), or tree (balanced tree + file-backed shim)"
        ),
    )
    convert_options.add_argument(
        "--smoke-layers",
        action="store_true",
        help="generate and compile one full + one linear layer before the full matrix",
    )
    convert_options.add_argument(
        "--probe-256k",
        action="store_true",
        help="run the single-layer block_kv/block_cache probe at --ctx before the full stage",
    )
    convert_options.add_argument(
        "--tokenizer-gguf",
        metavar="PATH",
        help=(
            "Qwen4 conversion only: copy metadata/tokenizer from a qwen4exp GGUF "
            "(n_tensors=0); also via BMODEL_TOOLS_QWEN4_TOKENIZER_GGUF"
        ),
    )
    convert_options.add_argument(
        "--ple-table",
        metavar="PATH",
        help=(
            "Qwen4 conversion only: record the external PLE table path without "
            "copying, hashing, or including it in the bmodel"
        ),
    )
    return parser


def _reject_plan_input(source: str) -> None:
    if source.strip().lower().endswith(".json"):
        raise UsageError(
            "JSON plans and manifest.json are outputs, not CLI inputs; pass a model "
            "source (HF repo id, local HF directory, or .gguf file) plus explicit options"
        )
    existing = Path(source).expanduser()
    if existing.is_file() and existing.suffix.lower() == ".json":
        raise UsageError(
            "JSON plans and manifest.json are outputs, not CLI inputs; pass a model "
            "source instead"
        )


def _selected_mode(args: argparse.Namespace) -> str:
    if args.info:
        return "info"
    if args.download:
        return "download"
    return "convert"


def _policy_kwargs(args: argparse.Namespace) -> dict[str, object]:
    if args.no_validation:
        validation: bool | None = False
    elif getattr(args, "validate_nets", False):
        validation = True
    else:
        validation = None
    return {
        "chip": args.chip,
        "quant": args.quant,
        "ctx": args.ctx,
        "chunk": args.chunk,
        "workers": args.workers,
        "output_dir": args.output_dir,
        "validation": validation,
        "resume": False if args.no_resume else None,
    }


def _reject_convert_only_options(args: argparse.Namespace, mode: str) -> None:
    if mode == "convert":
        return
    rejected = []
    if getattr(args, "reference", None) is not None:
        rejected.append("--reference")
    if getattr(args, "require_numeric", False):
        rejected.append("--require-numeric")
    if getattr(args, "validate_nets", False):
        rejected.append("--validate-nets")
    if getattr(args, "keep_intermediates", False):
        rejected.append("--keep-intermediates")
    if getattr(args, "ds4", None) is not None:
        rejected.append("--ds4")
    if getattr(args, "numeric_backend", "auto") != "auto":
        rejected.append("--numeric-backend")
    if getattr(args, "stages", None) is not None:
        rejected.append("--stages")
    if getattr(args, "require_stage", None) is not None:
        rejected.append("--require-stage")
    if getattr(args, "require_exact_reference", False):
        rejected.append("--require-exact-reference")
    if getattr(args, "reference_base_model", False):
        rejected.append("--reference-base-model")
    if getattr(args, "smoke_layers", False):
        rejected.append("--smoke-layers")
    if getattr(args, "probe_256k", False):
        rejected.append("--probe-256k")
    if getattr(args, "combine_mode", "auto") != "auto":
        rejected.append("--combine-mode")
    if getattr(args, "source_quant", "auto") != "auto":
        rejected.append("--source-quant")
    if getattr(args, "tokenizer_gguf", None) is not None:
        rejected.append("--tokenizer-gguf")
    if getattr(args, "ple_table", None) is not None:
        rejected.append("--ple-table")
    if rejected:
        raise UsageError(
            f"{', '.join(rejected)} only applies to conversion; remove it for --{mode}"
        )


def _parse_stages(raw: str | None) -> tuple[int, ...]:
    if raw is None:
        return ()
    values: list[int] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise UsageError(f"--stages entries must be integers, got {token!r}") from exc
        if value <= 0:
            raise UsageError(f"--stages entries must be positive, got {value}")
        values.append(value)
    if not values:
        raise UsageError("--stages needs at least one context length")
    if len(set(values)) != len(values):
        raise UsageError("--stages entries must be unique")
    return tuple(values)


def _summary(
    resolved: source.ResolvedSource,
    model: info.ModelInfo,
    policy: defaults.Policy,
    net_plan: info.NetPlan,
    estimate: memory.MemoryEstimate,
) -> str:
    source_line = (
        f"Source: {resolved.kind} {resolved.id} "
        f"(revision={resolved.resolved_revision or resolved.revision or 'local'})"
    )
    return source_line + "\n\n" + info.format_model_summary(model, policy, net_plan, estimate)


def _run_info(args: argparse.Namespace) -> int:
    resolved = source.resolve_source(
        args.source,
        mode="info",
        file=args.file,
        revision=args.revision,
        compute_hashes=False,
    )
    model = info.load_model_info(resolved)
    if model.is_qwen4:
        ple = dict(model.ple or {})
        table = dict(ple.get("table") or {})
        if resolved.external_table is not None:
            table.update(resolved.external_table)
            table["included"] = False
        else:
            table.setdefault("present", False)
        ple["table"] = table
        model = replace(
            model,
            ple=ple,
            mtp_weights_present=resolved.mtp_weights_present,
        )
    policy = defaults.resolve_policy(
        model,
        source_slug=defaults.slug_from_source(args.source),
        source_quant=resolved.quantization,
        **_policy_kwargs(args),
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
    print(_summary(resolved, model, policy, plan, estimate))
    return 0


def _run_download(args: argparse.Namespace) -> int:
    resolved = source.resolve_source(
        args.source,
        mode="download",
        file=args.file,
        revision=args.revision,
    )
    revision = resolved.resolved_revision or resolved.revision or "local"
    print(f"Resolved {resolved.kind} source {resolved.id} at {resolved.root}")
    print(f"  revision: {revision}")
    print(f"  allow_patterns: {list(resolved.allow_patterns) or 'local source (no download)'}")
    if resolved.gguf_path is not None:
        print(f"  gguf: {resolved.gguf_path}")
        print(f"  gguf_sha256: {resolved.gguf_sha256}")
    for name, digest in sorted(resolved.files.items()):
        print(f"  {name}: {digest}")
    if resolved.kind != "hf_repo":
        print("  no network access was required for this local source")
    return 0


def _run_convert(args: argparse.Namespace) -> int:
    # Imported lazily so --info/--download never load the compiler module graph.
    from . import convert

    stages = _parse_stages(args.stages)
    plan = convert.create_plan(
        args.source,
        file=args.file,
        revision=args.revision,
        stages=stages or None,
        source_quant=args.source_quant,
        **_policy_kwargs(args),
    )
    options = convert.ConversionOptions(
        reference=args.reference,
        require_numeric=args.require_numeric,
        validate_nets=args.validate_nets,
        keep_intermediates=args.keep_intermediates,
        numeric_backend=args.numeric_backend,
        ds4=args.ds4,
        stages=stages,
        require_stage=args.require_stage,
        require_exact_reference=args.require_exact_reference,
        source_quant=args.source_quant,
        combine_mode=args.combine_mode,
        reference_base_model=True if args.reference_base_model else None,
        tokenizer_gguf=args.tokenizer_gguf,
        ple_table=args.ple_table,
    )
    if args.smoke_layers:
        report = convert.run_layer_smoke(plan, options=options)
        print("")
        print("One-layer smoke complete:")
        print(
            f"  full layer {report['full_layer']}: block_kv={report['full_has_block_kv']}"
        )
        print(
            f"  linear layer {report['linear_layer']}: "
            f"block_kv={report['linear_has_block_kv']} "
            f"same_addr={report['linear_cache_same_addr']}"
        )
        return 0
    if args.probe_256k:
        report = convert.probe_256k(plan, options=options)
        print("")
        print(f"256K probe: ok={report['ok']} duration={report['duration_s']:.1f}s")
        if report["reason"]:
            print(f"  reason: {report['reason']}")
        return 0 if report["ok"] else 1
    if len(stages) > 1:
        result = convert.run_matrix(plan, options=options)
    else:
        result = convert.run_convert(plan, options=options)
    print("")
    print("Conversion complete:")
    print(f"  bmodel: {result.bmodel} ({result.bmodel_size} bytes)")
    print(f"  tokenizer: {result.tokenizer_gguf}")
    print(f"  manifest: {result.manifest_path}")
    print(f"  comparison: {result.comparison_path}")
    structural = result.comparison.get("structural", {}).get("status")
    numeric = result.comparison.get("numeric", {}).get("status")
    print(f"  structural: {structural}; numeric: {numeric}")
    if result.ds4_inspect is not None:
        accepted = "accepted" if result.ds4_inspect.get("accepted") else "rejected"
        print(f"  ds4 inspect: {accepted} ({result.ds4_inspect.get('log')})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _reject_plan_input(args.source)
        mode = _selected_mode(args)
        _reject_convert_only_options(args, mode)
        if args.stages is not None and args.ctx is not None:
            raise UsageError("--stages and --ctx are mutually exclusive")
        if mode == "info":
            return _run_info(args)
        if mode == "download":
            return _run_download(args)
        return _run_convert(args)
    except BmodelToolsError as exc:
        print(f"bmodel-tools: error: {exc.message}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
