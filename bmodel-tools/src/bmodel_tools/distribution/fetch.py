"""Fetch, verify, stage, and print the ds4 invocation for a published artifact."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bmodel_tools.errors import BmodelToolsError

from . import package
from .errors import (
    DistributionFetchError,
    DistributionUsageError,
    DistributionValidationError,
)
from .model_card import validate_distribution_labels, validate_labels

PARTIAL_ALLOW_PATTERNS = (
    "LICENSE",
    "NOTICE",
    "manifest.json",
    "comparison.json",
    "state.json",
    "config/**",
    "logs/**",
)

DS4_WARNINGS = (
    "Current ds4 config_validate_model() is expected to reject the compact metadata GGUF: "
    "qwen2/qwen35moe fall through to DeepSeek validation (observed key: "
    "deepseek4.block_count), and known qwen4exp shapes require exact HC/PLE/QSA/SSM "
    "metadata.",
    "config/ is available for converter/reproduction fallback, but it is not a ds4 -m "
    "substitute.",
    "A compatible tokenizer GGUF is still needed for ds4 -m until ds4 accepts the compact "
    "one; use --ds4-gguf PATH to select it.",
    "The TPU executor is not implemented. Fetch is download + parse/load/inspect, not "
    "inference; no generation command is printed as a working path.",
)


class HuggingFaceClient:
    """Thin fakeable wrapper around the two huggingface_hub calls fetch needs."""

    def __init__(self) -> None:
        try:
            import huggingface_hub
        except ImportError as exc:  # pragma: no cover - optional host dependency
            raise DistributionFetchError(
                "huggingface_hub is required for a network fetch; install requirements.txt "
                "or use --from-dir for offline verification"
            ) from exc
        self._hub = huggingface_hub

    def hf_hub_download(self, repo_id: str, filename: str, revision: str) -> Path:
        return Path(
            self._hub.hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
            )
        )

    def snapshot_download(
        self,
        repo_id: str,
        revision: str,
        allow_patterns: Sequence[str],
    ) -> Path:
        return Path(
            self._hub.snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=list(allow_patterns),
            )
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bmodel-fetch",
        description=(
            "Fetch or verify one published bmodel repository, verify its manifest/hashes, "
            "and print the ds4 inspect command. --from-dir is offline."
        ),
    )
    parser.add_argument("repo", nargs="?", help="Hugging Face model repo id")
    parser.add_argument("--repo", dest="repo_option", help="Hugging Face model repo id")
    parser.add_argument("--revision", default="main", help="HF revision (default: main)")
    parser.add_argument("--local-dir", help="copy/hard-link the verified files here")
    parser.add_argument(
        "--from-dir",
        help="offline snapshot directory; never calls the Hugging Face API",
    )
    parser.add_argument(
        "--ds4-gguf",
        metavar="PATH",
        help="compatible tokenizer GGUF to print in the ds4 command",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify only; do not create a --local-dir staging copy",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="metadata-only staging; exit 2 and never report a complete artifact",
    )
    parser.add_argument("--json", action="store_true", help="emit a JSON summary")
    return parser


def _selected_repo(args: argparse.Namespace) -> str | None:
    if args.repo and args.repo_option:
        raise DistributionUsageError("use either the positional repo or --repo, not both")
    value = args.repo_option or args.repo
    return str(value).strip() if value else None


def _read_text(path: Path, label: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except PermissionError as exc:
        raise DistributionValidationError(
            f"cannot read {label} {path} (mode {package.file_mode_summary(path)}): "
            "permission denied"
        ) from exc
    except OSError as exc:
        raise DistributionValidationError(f"cannot read {label} {path}: {exc}") from exc


def _phase_one(
    distribution_path: Path,
    checksums_path: Path,
    readme_path: Path,
) -> tuple[dict[str, Any], str]:
    distribution = package.read_json(distribution_path, label="distribution")
    if not isinstance(distribution, dict):
        raise DistributionValidationError("distribution.json must be a JSON object")
    package.validate_distribution_metadata(distribution)
    if not checksums_path.is_file():
        raise DistributionValidationError("CHECKSUMS.sha256 is missing")
    readme = _read_text(readme_path, "README")
    validate_distribution_labels(distribution, readme_text=readme)
    return distribution, readme


def _verify_local_metadata(root: Path) -> tuple[dict[str, Any], str]:
    return _phase_one(
        root / package.DISTRIBUTION_FILENAME,
        root / package.CHECKSUMS_FILENAME,
        root / package.MODEL_CARD_FILENAME,
    )


def _load_and_cross_check(
    root: Path,
    distribution: dict[str, Any],
    readme: str,
    *,
    require_complete: bool,
) -> dict[str, Any]:
    artifact = distribution["artifact"]
    # Fail fast on pointers/truncation before hashing a multi-GB file, and report
    # the recorded expected size rather than only a digest mismatch.
    for key in ("bmodel", "tokenizer_gguf"):
        record = artifact[key]
        path = root / record["path"]
        if not path.is_file():
            continue
        if package.is_lfs_pointer(path):
            raise DistributionValidationError(
                f"{record['path']} is a Git-LFS pointer, not the verified artifact payload"
            )
        actual_bytes = path.stat().st_size
        if actual_bytes != record.get("bytes"):
            raise DistributionValidationError(
                f"{record['path']} size mismatch: expected {record.get('bytes')}, "
                f"actual {actual_bytes}"
            )
    result = package.verify_staged_tree(
        root, distribution, require_complete=require_complete
    )
    validate_distribution_labels(distribution, readme_text=readme)
    for key in ("bmodel", "tokenizer_gguf", "manifest", "comparison"):
        record = artifact[key]
        relative = record["path"]
        path = root / relative
        if not path.is_file():
            if require_complete:
                raise DistributionValidationError(f"required artifact is missing: {relative}")
            continue
        actual_sha = result["checksum_records"].get(relative, {}).get("sha256")
        if actual_sha is None:
            actual_sha = package.sha256_file(path)
        expected = package.normalize_sha256(record["sha256"], f"artifact.{key}.sha256")
        if actual_sha != expected:
            raise DistributionValidationError(
                f"{relative} SHA-256 mismatch: expected {expected}, actual {actual_sha}"
            )
        actual_bytes = path.stat().st_size
        if actual_bytes != record.get("bytes"):
            raise DistributionValidationError(
                f"{relative} size mismatch: expected {record.get('bytes')}, "
                f"actual {actual_bytes}"
            )

    manifest_path = root / artifact["manifest"]["path"]
    comparison_path = root / artifact["comparison"]["path"]
    if require_complete or manifest_path.is_file():
        manifest = package.load_manifest(manifest_path)
        comparison = package.load_comparison(comparison_path)
        package.validate_comparison(comparison)
        validate_labels(distribution["kind"], manifest, comparison, distribution["labels"])
        ctx = (manifest.get("policy") or {}).get("ctx")
        stage = package.manifest_stage(manifest, int(ctx or 0))
        bmodel_sha = package.normalize_sha256(
            artifact["bmodel"]["sha256"], "artifact.bmodel.sha256"
        )
        stage_sha = stage.get("bmodel_sha256")
        if isinstance(stage_sha, str) and stage_sha:
            stage_sha = package.normalize_sha256(
                stage_sha, f"manifest.stages.{ctx}.bmodel_sha256"
            )
            if stage_sha != bmodel_sha:
                raise DistributionValidationError(
                    "manifest stage bmodel hash disagrees with distribution.artifact.bmodel"
                )
        comparison_sha = package.comparison_target_sha256(comparison)
        if comparison_sha is not None:
            comparison_sha = package.normalize_sha256(
                comparison_sha, "comparison.target.sha256"
            )
            if comparison_sha != bmodel_sha:
                raise DistributionValidationError(
                    "comparison.target.sha256 disagrees with distribution.artifact.bmodel"
                )
        if len(manifest.get("nets") or []) != int(artifact.get("nets") or 0):
            raise DistributionValidationError(
                "manifest net count disagrees with distribution.artifact.nets"
            )
        if int(ctx or 0) != int(artifact.get("ctx") or 0):
            raise DistributionValidationError(
                "manifest ctx disagrees with distribution.artifact.ctx"
            )
    return result


def _snapshot_stage(
    root: Path,
    local_dir: Path,
    *,
    allow_missing: bool,
) -> dict[str, str]:
    if local_dir.resolve() == root.resolve():
        raise DistributionFetchError("--local-dir cannot be the same as --from-dir")
    local_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        destination = local_dir / relative
        if destination.exists():
            if destination.is_file():
                try:
                    same = os.path.samefile(path, destination)
                except OSError:
                    same = False
                if same:
                    copied[relative] = "existing"
                    continue
                if destination.stat().st_size == path.stat().st_size and (
                    package.sha256_file(destination) == package.sha256_file(path)
                ):
                    copied[relative] = "existing"
                    continue
            raise DistributionFetchError(
                f"--local-dir already contains a different file: {destination}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, destination)
            copied[relative] = "hardlink"
        except OSError:
            try:
                shutil.copyfile(path, destination)
                copied[relative] = "copy"
            except OSError as exc:
                if allow_missing:
                    copied[relative] = f"skipped: {exc}"
                    continue
                raise DistributionFetchError(
                    f"cannot stage {relative} into {local_dir}: {exc}"
                ) from exc
    return copied


def _verification_paths(
    distribution: dict[str, Any],
    root: Path,
) -> dict[str, str]:
    artifact = distribution["artifact"]
    paths = {
        "distribution": str(root / package.DISTRIBUTION_FILENAME),
        "checksums": str(root / package.CHECKSUMS_FILENAME),
        "manifest": str(root / artifact["manifest"]["path"]),
        "comparison": str(root / artifact["comparison"]["path"]),
    }
    bmodel = root / artifact["bmodel"]["path"]
    tokenizer = root / artifact["tokenizer_gguf"]["path"]
    if bmodel.is_file():
        paths["bmodel"] = str(bmodel)
    if tokenizer.is_file():
        paths["tokenizer"] = str(tokenizer)
    return paths


def _ds4_command(directory: Path, ds4_gguf: str | None) -> str:
    model_path = Path(ds4_gguf).expanduser() if ds4_gguf else directory / "tokenizer.gguf"
    return (
        f"ds4 -m {model_path} --tpu --bmodel {directory / 'model.bmodel'} --inspect"
    )


def _emit(
    summary: dict[str, Any],
    *,
    json_output: bool,
) -> None:
    if json_output:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    status = summary["status"]
    print(f"Fetch status: {status}")
    print(f"  repo: {summary.get('repo') or 'local'}")
    print(f"  revision: {summary.get('revision')}")
    print(f"  kind: {summary.get('kind')}")
    print(f"  labels: {json.dumps(summary.get('labels') or {}, sort_keys=True)}")
    print(f"  directory: {summary.get('directory')}")
    for key, value in sorted((summary.get("verified_hashes") or {}).items()):
        print(f"  {key}: {value}")
    if summary.get("missing"):
        print("  missing: " + ", ".join(summary["missing"]))
    if summary.get("ds4_command") and status != "partial":
        print("  ds4 command:")
        print(f"    {summary['ds4_command']}")
    for warning in summary.get("warnings") or []:
        print(f"  warning: {warning}")
    if status == "partial":
        print("PARTIAL: metadata-only staging; this is not a complete artifact and no ds4")
        print("command is reported as ready to use.")


def run_fetch(args: argparse.Namespace, *, client: Any | None = None) -> int:
    from_dir = Path(args.from_dir).expanduser() if args.from_dir else None
    repo = _selected_repo(args)
    if from_dir is None and repo is None:
        raise DistributionUsageError("provide a repo id or --from-dir")
    if from_dir is not None and not from_dir.is_dir():
        raise DistributionUsageError(f"--from-dir is not a directory: {from_dir}")

    if from_dir is not None:
        root = from_dir
        distribution, readme = _verify_local_metadata(root)
        metadata_repo = distribution.get("hf_repo")
    else:
        assert repo is not None
        hub = client or HuggingFaceClient()
        distribution_path = Path(
            hub.hf_hub_download(repo, package.DISTRIBUTION_FILENAME, args.revision)
        )
        checksums_path = Path(
            hub.hf_hub_download(repo, package.CHECKSUMS_FILENAME, args.revision)
        )
        readme_path = Path(
            hub.hf_hub_download(repo, package.MODEL_CARD_FILENAME, args.revision)
        )
        distribution, readme = _phase_one(distribution_path, checksums_path, readme_path)
        patterns = PARTIAL_ALLOW_PATTERNS if args.allow_partial else package.SNAPSHOT_ALLOW_PATTERNS
        root = Path(hub.snapshot_download(repo, args.revision, patterns))
        if not root.is_dir():
            raise DistributionFetchError(f"snapshot_download returned a missing directory: {root}")
        # hf_hub_download and snapshot_download normally share the same snapshot
        # directory.  If they do not, use the metadata paths we already validated
        # rather than mutating the cache.
        if not (root / package.DISTRIBUTION_FILENAME).is_file():
            metadata_root = distribution_path.parent
            if metadata_root.resolve() != root.resolve():
                raise DistributionFetchError(
                    "the snapshot directory did not retain distribution.json; re-run the "
                    "metadata download or use --from-dir on the verified snapshot"
                )
        metadata_repo = distribution.get("hf_repo")

    require_complete = not args.allow_partial
    result = _load_and_cross_check(
        root, distribution, readme, require_complete=require_complete
    )
    missing = result["missing"]
    if require_complete and missing:
        raise DistributionValidationError(
            "required artifact is missing: " + ", ".join(missing)
        )
    partial = bool(args.allow_partial) or bool(missing)

    directory = root
    staged: dict[str, str] = {}
    if args.local_dir and not args.verify_only:
        directory = Path(args.local_dir).expanduser()
        staged = _snapshot_stage(root, directory, allow_missing=partial)

    bmodel_rel = distribution["artifact"]["bmodel"]["path"]
    tokenizer_rel = distribution["artifact"]["tokenizer_gguf"]["path"]
    checksum_hashes = {
        relative: record["sha256"]
        for relative, record in result["checksum_records"].items()
    }
    verified_hashes = {}
    for key, relative in (
        ("bmodel", bmodel_rel),
        ("tokenizer_gguf", tokenizer_rel),
        ("manifest", distribution["artifact"]["manifest"]["path"]),
        ("comparison", distribution["artifact"]["comparison"]["path"]),
        ("distribution", package.DISTRIBUTION_FILENAME),
    ):
        path = root / relative
        if not path.is_file():
            continue
        verified_hashes[key] = checksum_hashes.get(relative) or package.sha256_file(path)
    checksums_path = root / package.CHECKSUMS_FILENAME
    if checksums_path.is_file():
        verified_hashes["CHECKSUMS.sha256"] = package.sha256_file(checksums_path)

    summary: dict[str, Any] = {
        "status": "partial" if partial else "verified",
        "repo": repo or metadata_repo,
        "revision": args.revision,
        "kind": distribution.get("kind"),
        "labels": distribution.get("labels"),
        "directory": str(directory),
        "verified_hashes": verified_hashes,
        "missing": missing,
        "staged": staged,
        "ds4_command": None if partial else _ds4_command(directory, args.ds4_gguf),
        "warnings": list(DS4_WARNINGS),
    }
    _emit(summary, json_output=args.json)
    if partial:
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_fetch(args)
    except BmodelToolsError as exc:
        print(f"bmodel-fetch: error: {exc.message}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
