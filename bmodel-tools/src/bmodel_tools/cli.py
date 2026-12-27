"""Command-line interface with exactly three modes.

``--info`` and ``--download`` are host-only and compiler-free.  A bare source
(or ``--convert``) dispatches to the real per-layer conversion pipeline.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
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
    if rejected:
        raise UsageError(
            f"{', '.join(rejected)} only applies to conversion; remove it for --{mode}"
        )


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
    policy = defaults.resolve_policy(
        model,
        source_slug=defaults.slug_from_source(args.source),
        **_policy_kwargs(args),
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

    plan = convert.create_plan(
        args.source,
        file=args.file,
        revision=args.revision,
        **_policy_kwargs(args),
    )
    options = convert.ConversionOptions(
        reference=args.reference,
        require_numeric=args.require_numeric,
        validate_nets=args.validate_nets,
        keep_intermediates=args.keep_intermediates,
        numeric_backend=args.numeric_backend,
        ds4=args.ds4,
    )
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
