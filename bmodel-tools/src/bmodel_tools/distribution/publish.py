"""Dry-run-first publication of one bmodel artifact to one HF repo."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from bmodel_tools.errors import BmodelToolsError

from . import package
from .errors import (
    DistributionStagingError,
    DistributionUploadError,
    DistributionUsageError,
    DistributionValidationError,
)
from .model_card import (
    build_labels,
    render_model_card,
    validate_labels,
    write_legal_files,
)

UploadFactory = Callable[[], Any]

UPLOAD_COMMIT_MESSAGE = "Publish validated bmodel distribution"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bmodel-publish",
        description=(
            "Validate, stage, and optionally upload one bmodel distribution. "
            "Dry-run local staging is the default; no HF API is called without --upload."
        ),
    )
    parser.add_argument("--input", required=True, help="completed converter output directory")
    parser.add_argument("--repo-id", required=True, help="explicit Hugging Face model repo id")
    parser.add_argument(
        "--kind",
        required=True,
        choices=package.KINDS,
        help="honest artifact label",
    )
    parser.add_argument(
        "--staging",
        help="staging directory (default: <input>/dist/<repo-slug>)",
    )
    parser.add_argument("--revision", default="main", help="HF revision (default: main)")
    parser.add_argument(
        "--source-repo",
        help="upstream HF source repo identity when the manifest source is local",
    )
    parser.add_argument(
        "--expect-bmodel-sha256",
        help="explicit expected bmodel SHA-256; must agree with the manifest/comparison",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="perform the explicit HF upload after validation (requires token + approval)",
    )
    parser.add_argument(
        "--approve-license",
        metavar="NOTE",
        help="written license/redistribution approval note recorded in the distribution",
    )
    parser.add_argument(
        "--create-repo",
        action="store_true",
        help="explicitly create the model repo; without it the repo must already exist",
    )
    parser.add_argument("--token", help="HF token for this explicit upload (never logged)")
    parser.add_argument("--model-name", help="display name for the model card")
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing staging tree; never bypasses validation",
    )
    parser.add_argument(
        "--print-plan",
        action="store_true",
        help="validate and print the planned files without creating a staging tree",
    )
    return parser


def _resolve_token(args: argparse.Namespace) -> str | None:
    token = getattr(args, "token", None)
    if isinstance(token, str) and token.strip():
        return token.strip()
    value = os.environ.get("HF_TOKEN")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _default_staging(args: argparse.Namespace) -> Path:
    return Path(args.input) / "dist" / package.repo_slug(args.repo_id)


def _upload_command(args: argparse.Namespace, staging: Path, approval: str) -> str:
    parts = [
        "bmodel-publish",
        "--input",
        str(Path(args.input)),
        "--repo-id",
        args.repo_id,
        "--kind",
        args.kind,
        "--staging",
        str(staging),
        "--revision",
        args.revision,
        "--upload",
        "--approve-license",
        approval,
    ]
    if args.create_repo:
        parts.append("--create-repo")
    return "HF_TOKEN=<token> " + " ".join(shlex.quote(part) for part in parts)


def _source_records(
    input_dir: Path,
    facts: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {
        "model.bmodel": dict(facts["bmodel"]),
        "tokenizer.gguf": dict(facts["tokenizer_gguf"]),
        "manifest.json": dict(facts["manifest"]),
        facts["comparison"]["path"]: dict(facts["comparison"]),
    }
    for name in package.OPTIONAL_SOURCE_FILES:
        path = paths[name]
        if path.is_file():
            records[name] = {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": package.sha256_file(path),
            }
    for record in _collect_config_records(input_dir, facts):
        records[record["path"]] = record
    return records


def _collect_config_records(input_dir: Path, facts: dict[str, Any]) -> list[dict[str, Any]]:
    paths = facts["paths"]
    config_dir = paths["config"]
    records = []
    for path in sorted(config_dir.rglob("*")):
        if path.is_file():
            relative = package.relative_to_root(input_dir, path)
            records.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": package.sha256_file(path),
                }
            )
    return records


def _print_plan(
    input_dir: Path,
    staging: Path,
    args: argparse.Namespace,
    facts: dict[str, Any],
    labels: dict[str, Any],
) -> None:
    paths = facts["paths"]
    records = _source_records(input_dir, facts, paths)
    total = sum(int(record["bytes"]) for record in records.values())
    print("Publication plan (no staging tree written):")
    print(f"  input: {input_dir}")
    print(f"  repo: {args.repo_id}")
    print(f"  kind: {args.kind}")
    print(f"  staging: {staging}")
    print(f"  labels: {json.dumps(labels, sort_keys=True)}")
    print(f"  source files: {len(records)}; total bytes: {total:,}")
    for relative in sorted(records):
        record = records[relative]
        print(f"    {relative}  {int(record['bytes']):,} bytes  {record['sha256']}")
    for name in package.GENERATED_FILES:
        print(f"    {name}  (generated)")
    print("No HF API call was made; no token was read.")


def _print_summary(
    staging: Path,
    args: argparse.Namespace,
    distribution: dict[str, Any],
    approval_note: str | None,
) -> None:
    artifact = distribution["artifact"]
    records = list(distribution["files"]) + [
        {
            "path": package.DISTRIBUTION_FILENAME,
            "bytes": (staging / package.DISTRIBUTION_FILENAME).stat().st_size,
        },
        {
            "path": package.CHECKSUMS_FILENAME,
            "bytes": (staging / package.CHECKSUMS_FILENAME).stat().st_size,
        },
    ]
    total = sum(int(record["bytes"]) for record in records)
    lfs = sorted(
        record["path"]
        for record in records
        if int(record["bytes"]) >= package.LFS_THRESHOLD_BYTES
    )
    print("Distribution dry-run complete.")
    print(f"  staging: {staging}")
    print(f"  repo: {args.repo_id}")
    print(f"  kind: {args.kind}")
    print(f"  labels: {json.dumps(distribution['labels'], sort_keys=True)}")
    print(f"  bmodel: {artifact['bmodel']['path']} "
          f"({artifact['bmodel']['bytes']:,} bytes, {artifact['bmodel']['sha256']})")
    print(f"  tokenizer: {artifact['tokenizer_gguf']['path']} "
          f"({artifact['tokenizer_gguf']['bytes']:,} bytes)")
    print(f"  nets: {artifact['nets']}; ctx: {artifact['ctx']}; chip: {artifact['target_chip']}")
    print(f"  files: {len(records)}; total bytes: {total:,}")
    print(f"  LFS-sized files (>=10 MiB): {', '.join(lfs) if lfs else 'none'}")
    print("  checksums: CHECKSUMS.sha256 (verify with `sha256sum -c CHECKSUMS.sha256`)")
    print("No Hugging Face API call was made; no token was read.")
    print("Upload command for a later approved run (token is supplied through HF_TOKEN):")
    print(
        "  "
        + _upload_command(
            args,
            staging,
            approval_note or "<written license/redistribution approval note>",
        )
    )


def _ensure_upload_gate(args: argparse.Namespace) -> str:
    if not args.approve_license or not str(args.approve_license).strip():
        raise DistributionUploadError(
            "--upload requires an explicit --approve-license NOTE recording written "
            "license/redistribution approval"
        )
    token = _resolve_token(args)
    if token is None:
        raise DistributionUploadError(
            "--upload requires a readable HF token via --token or HF_TOKEN"
        )
    return token


def _load_hf_api() -> Any:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - optional publication dependency
        raise DistributionUploadError(
            "huggingface_hub is required for --upload; install requirements.txt"
        ) from exc
    return HfApi()


def _ensure_repo(api: Any, repo_id: str) -> None:
    try:
        api.repo_info(repo_id=repo_id, repo_type="model")
    except Exception as exc:  # noqa: BLE001 - HF surfaces several exception types
        raise DistributionUploadError(
            f"model repo {repo_id!r} is absent or not accessible; pass --create-repo "
            "only after confirming the destination"
        ) from exc


def _upload(
    staging: Path,
    args: argparse.Namespace,
    distribution: dict[str, Any],
    *,
    hf_api_factory: UploadFactory | None,
) -> str:
    token = _ensure_upload_gate(args)
    # Re-verify immediately before the only network write.
    package.verify_staged_tree(staging, distribution, require_complete=True)
    api = (hf_api_factory or _load_hf_api)()
    if args.create_repo:
        try:
            api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            raise DistributionUploadError(
                f"cannot create model repo {args.repo_id!r}: {exc}"
            ) from exc
    else:
        _ensure_repo(api, args.repo_id)
    try:
        result = api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(staging),
            revision=args.revision,
            commit_message=UPLOAD_COMMIT_MESSAGE,
            token=token,
        )
    except Exception as exc:  # noqa: BLE001
        raise DistributionUploadError(
            f"upload to {args.repo_id!r} failed: {exc}"
        ) from exc
    commit = (
        getattr(result, "oid", None)
        or getattr(result, "commit_id", None)
        or getattr(result, "commit", None)
    )
    return str(commit) if commit else "upload accepted (no commit id returned)"


def run_publish(
    args: argparse.Namespace,
    *,
    hf_api_factory: UploadFactory | None = None,
) -> int:
    input_dir = Path(args.input).expanduser()
    if not input_dir.exists() or not input_dir.is_dir():
        raise DistributionUsageError(f"--input is not a directory: {input_dir}")
    if not args.repo_id or not str(args.repo_id).strip():
        raise DistributionUsageError("--repo-id is required")
    if args.kind not in package.KINDS:
        raise DistributionUsageError(f"--kind must be one of {', '.join(package.KINDS)}")

    staging = (
        Path(args.staging).expanduser()
        if args.staging
        else _default_staging(args)
    )
    package.assert_safe_staging_dir(input_dir, staging)

    if args.upload:
        _ensure_upload_gate(args)

    manifest = package.load_manifest(input_dir / "manifest.json")
    paths = package.artifact_paths(input_dir, manifest)
    comparison = package.load_comparison(paths["comparison.json"])

    forbidden = package.find_forbidden_path(input_dir, staging_dir=staging)
    if forbidden is not None:
        raise DistributionValidationError(
            f"forbidden intermediate in output directory: {forbidden}; remove the "
            "layers/tree/combine scratch, per-net bmodels, MLIR/npz, or *.safetensors "
            "source shards before publishing"
        )

    facts = package.verify_artifact_set(
        input_dir,
        manifest,
        comparison,
        expect_bmodel_sha256=args.expect_bmodel_sha256,
    )
    labels = build_labels(args.kind, manifest, comparison)
    validate_labels(args.kind, manifest, comparison, labels)
    source_repo = package.resolve_source_repo(manifest, args.source_repo)
    model_name = args.model_name or package.default_model_name(args.kind, manifest)
    created_at = package.utc_now()

    if args.print_plan:
        _print_plan(input_dir, staging, args, facts, labels)
        return 0

    approval_note = (
        str(args.approve_license).strip()
        if args.upload and args.approve_license
        else None
    )
    distribution = package.build_distribution(
        kind=args.kind,
        hf_repo=args.repo_id,
        created_at=created_at,
        facts=facts,
        manifest=manifest,
        labels=labels,
        source_repo=source_repo,
        model_name=model_name,
        approval_note=approval_note,
        files=[],
    )
    card = render_model_card(args.kind, manifest, comparison, distribution)

    staged = package.stage_source_tree(
        input_dir, staging, manifest, facts, force=args.force
    )
    package.atomic_write_text(staging / package.MODEL_CARD_FILENAME, card)
    write_legal_files(staging, distribution, manifest)
    unexpected = package.unexpected_staged_paths(staging)
    if unexpected:
        raise DistributionStagingError(
            "staging tree contains files outside the publication allowlist: "
            + ", ".join(unexpected[:8])
            + ("; pass --force to replace the staging tree" if not args.force else "")
        )

    files = package.collect_records(
        staging, exclude=(package.DISTRIBUTION_FILENAME, package.CHECKSUMS_FILENAME)
    )
    distribution = package.build_distribution(
        kind=args.kind,
        hf_repo=args.repo_id,
        created_at=created_at,
        facts=facts,
        manifest=manifest,
        labels=labels,
        source_repo=source_repo,
        model_name=model_name,
        approval_note=approval_note,
        files=files,
    )
    package.atomic_write_json(staging / package.DISTRIBUTION_FILENAME, distribution)
    checksum_records = package.collect_records(
        staging, exclude=(package.CHECKSUMS_FILENAME,)
    )
    package.write_checksums(staging, checksum_records)
    package.verify_staged_tree(staging, distribution, require_complete=True)

    _print_summary(staging, args, distribution, approval_note)
    if not args.upload:
        return 0
    commit = _upload(
        staging, args, distribution, hf_api_factory=hf_api_factory
    )
    print(f"Uploaded {len(staged)} source files to {args.repo_id} at revision {args.revision}.")
    print(f"Resolved commit/revision: {commit}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_publish(args)
    except BmodelToolsError as exc:
        print(f"bmodel-publish: error: {exc.message}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
