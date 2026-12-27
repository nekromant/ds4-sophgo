"""Reference comparison library (structural hard gate + optional numeric smoke)."""

from __future__ import annotations

from .report import ComparisonReport, build_comparison_report, write_comparison
from .structural import StructuralResult, compare_structural, net_entry_from_signature

__all__ = [
    "ComparisonReport",
    "StructuralResult",
    "build_comparison_report",
    "compare_structural",
    "net_entry_from_signature",
    "write_comparison",
]
