"""``comparison.json`` schema, pass/fail gate, and atomic writer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..compiler.state import utc_now, write_json_atomic
from .numeric import NumericResult
from .structural import StructuralResult

COMPARISON_VERSION = 1


@dataclass(frozen=True)
class ComparisonReport:
    document: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def structural_status(self) -> str:
        return str(self.document.get("structural", {}).get("status", "fail"))

    @property
    def numeric_status(self) -> str:
        return str(self.document.get("numeric", {}).get("status", "skipped"))

    def failure_reason(self, *, require_numeric: bool) -> str | None:
        if self.structural_status == "fail":
            issues = self.document.get("structural", {}).get("issues", [])
            return "structural comparison failed: " + "; ".join(str(issue) for issue in issues)
        if require_numeric and self.numeric_status != "pass":
            reason = self.document.get("numeric", {}).get("reason")
            return (
                "--require-numeric was requested but numeric status is "
                f"{self.numeric_status!r}"
                + (f": {reason}" if reason else "")
            )
        return None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.document)


def build_comparison_report(
    *,
    structural: StructuralResult,
    numeric: NumericResult,
    reference_path: Path | str | None,
    reference_sha256: str | None,
    reference_bytes: int | None,
    target_path: Path | str,
    target_sha256: str | None,
    target_manifest: Path | str | None = None,
    backend: str = "model_tool",
    ds4_inspect: dict[str, Any] | None = None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "comparison_version": COMPARISON_VERSION,
        "created_at": utc_now(),
        "backend": backend,
        "reference": {
            "path": str(reference_path) if reference_path is not None else None,
            "sha256": reference_sha256,
            "bytes": reference_bytes,
        },
        "target": {
            "bmodel": str(target_path),
            "sha256": target_sha256,
            "manifest": str(target_manifest) if target_manifest is not None else None,
        },
        "structural": structural.to_dict(),
        "numeric": numeric.to_dict(),
    }
    if ds4_inspect is not None:
        document["ds4_inspect"] = dict(ds4_inspect)
    return document


def write_comparison(document: dict[str, Any], path: Path | str) -> ComparisonReport:
    destination = write_json_atomic(path, document)
    return ComparisonReport(document=document, path=destination)


__all__ = [
    "COMPARISON_VERSION",
    "ComparisonReport",
    "build_comparison_report",
    "write_comparison",
]
