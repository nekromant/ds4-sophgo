"""``bmodel-compare`` helper entry point.

This re-runs the structural/numeric comparison library against an existing
target bmodel.  It is deliberately separate from ``bmodel-tools`` so the public
CLI keeps exactly three modes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import source
from .compare.numeric import run_numeric_smoke
from .compare.report import build_comparison_report, write_comparison
from .compare.structural import compare_structural
from .compiler.inspect import inspect_bmodel
from .compiler.recipe import (
    Qwen2Profile,
    build_reference_profile,
    choose_recipe,
    profile_from_inspection,
)
from .compiler.runtime import find_binary
from .errors import BmodelToolsError, ComparisonError, UsageError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bmodel-compare",
        description="Compare an existing bmodel against a reference bmodel.",
    )
    parser.add_argument("--target", required=True, help="produced model.bmodel")
    parser.add_argument(
        "--reference",
        help="reference bmodel; also via BMODEL_TOOLS_REFERENCE_BMODEL",
    )
    parser.add_argument(
        "--manifest",
        help="optional manifest.json used for exact model dimensions",
    )
    parser.add_argument(
        "--out",
        default="comparison.json",
        help="comparison.json output path (default: ./comparison.json)",
    )
    parser.add_argument(
        "--require-numeric",
        action="store_true",
        help="fail when the optional numeric smoke check is skipped",
    )
    parser.add_argument(
        "--numeric-backend",
        choices=("auto", "bmrt", "sim", "none"),
        default="auto",
    )
    parser.add_argument("--ds4", help="ds4 binary for the compact-GGUF inspect check")
    parser.add_argument("--tokenizer", help="compact tokenizer.gguf for the ds4 check")
    parser.add_argument("--model-tool", help="explicit model_tool binary path")
    return parser


def _profile_from_manifest(path: Path) -> Qwen2Profile | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    model = document.get("model")
    policy = document.get("policy")
    if not isinstance(model, dict) or not isinstance(policy, dict):
        return None
    try:
        return Qwen2Profile(
            architecture=str(model["architecture"]),
            model_type=str(model["model_type"]),
            n_layers=int(model["n_layers"]),
            hidden_size=int(model["hidden_size"]),
            n_heads=int(model["n_heads"]),
            n_kv_heads=int(model["n_kv_heads"]),
            head_dim=int(model["head_dim"]),
            intermediate_size=int(model["intermediate_size"]),
            vocab_size=int(model["vocab_size"]),
            max_position_embeddings=int(model["max_position_embeddings"]),
            rope_theta=float(model["rope_theta"]),
            rms_norm_eps=0.0,
            tie_word_embeddings=bool(model.get("tie_word_embeddings", False)),
            chip=str(policy["chip"]),
            quant=str(document.get("quant", {}).get("recipe", "w4bf16")),
            ctx=int(policy["ctx"]),
            chunk=int(policy["prefill_chunk"]),
            batch=1,
            num_device=1,
            num_core=1,
            history_kv=bool(policy.get("history_kv", False)),
            validation=bool(policy.get("validation", False)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _run_ds4(ds4: str | None, tokenizer: Path | None, out: Path) -> dict | None:
    if not ds4 or tokenizer is None or not tokenizer.is_file():
        return None
    import subprocess

    log_path = out.parent / "logs" / "ds4_inspect.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [ds4, "--inspect", "--tpu", "-m", str(tokenizer)]
    ds4_env = os.environ.copy()
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"):
        ds4_env.pop(name, None)
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env=ds4_env,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        log_path.write_text(f"failed to execute ds4 inspect: {exc}\n", encoding="utf-8")
        return {"argv": argv, "accepted": False, "log": str(log_path), "error": str(exc)}
    text = (completed.stdout or "") + (completed.stderr or "")
    log_path.write_text(text, encoding="utf-8")
    return {
        "argv": argv,
        "accepted": completed.returncode == 0,
        "returncode": completed.returncode,
        "log": str(log_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        target = Path(args.target).expanduser()
        if not target.is_file():
            raise UsageError(f"target bmodel does not exist: {target}")
        reference_value = args.reference or os.environ.get("BMODEL_TOOLS_REFERENCE_BMODEL")
        if not reference_value:
            raise UsageError(
                "a reference bmodel is required; pass --reference or set "
                "BMODEL_TOOLS_REFERENCE_BMODEL"
            )
        reference = Path(reference_value).expanduser()
        if not reference.is_file():
            raise UsageError(f"reference bmodel does not exist: {reference}")

        model_tool = args.model_tool or find_binary("model_tool")
        if not model_tool:
            raise ComparisonError(
                "model_tool is not on PATH; run bmodel-compare inside the "
                "tpu_mlir==1.31 environment"
            )

        profile = None
        if args.manifest:
            profile = _profile_from_manifest(Path(args.manifest))
        target_inspection = inspect_bmodel(model_tool, target)
        reference_inspection = inspect_bmodel(model_tool, reference)
        if profile is None:
            profile = profile_from_inspection(target_inspection)

        reference_profile = build_reference_profile(
            reference_inspection,
            vocab_size=profile.vocab_size,
            sha256=source.sha256_file(reference),
            size=reference.stat().st_size,
        )
        recipe = choose_recipe(profile, reference=reference_profile)
        structural = compare_structural(
            list(target_inspection.nets),
            list(reference_inspection.nets),
            profile,
            target_memory_bytes=target_inspection.device_mem_bytes,
            reference_memory_bytes=reference_inspection.device_mem_bytes,
            reference_degraded=reference_inspection.format != "print",
        )
        numeric = run_numeric_smoke(
            target,
            reference,
            backend=args.numeric_backend,
        )
        tokenizer = Path(args.tokenizer) if args.tokenizer else None
        ds4_result = _run_ds4(args.ds4, tokenizer, Path(args.out))
        document = build_comparison_report(
            structural=structural,
            numeric=numeric,
            reference_path=reference,
            reference_sha256=source.sha256_file(reference),
            reference_bytes=reference.stat().st_size,
            target_path=target,
            target_sha256=source.sha256_file(target),
            target_manifest=args.manifest,
            ds4_inspect=ds4_result,
        )
        document["recipe"] = recipe.to_dict()
        report = write_comparison(document, args.out)
        print(
            f"comparison: structural={structural.status} numeric={numeric.status} "
            f"-> {report.path}"
        )
        failure = report.failure_reason(require_numeric=args.require_numeric)
        if failure is not None:
            print(f"bmodel-compare: error: {failure}", file=sys.stderr)
            return ComparisonError.exit_code
        return 0
    except BmodelToolsError as exc:
        print(f"bmodel-compare: error: {exc.message}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
