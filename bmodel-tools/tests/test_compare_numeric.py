from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from bmodel_tools.compare.numeric import (
    NumericResult,
    resolve_backend,
    run_numeric_smoke,
)
from bmodel_tools.compare.report import (
    ComparisonReport,
    build_comparison_report,
    write_comparison,
)
from bmodel_tools.compare.structural import StructuralResult


def test_none_backend_is_skipped() -> None:
    backend, reason = resolve_backend("none", runner=None)
    assert backend == "none"
    assert "disabled" in reason


def test_auto_without_runner_is_skipped_with_prerequisite() -> None:
    backend, reason = resolve_backend("auto", runner=None)
    assert backend == "auto"
    assert "model_runner.py" in reason


def test_bmrt_without_device_is_skipped() -> None:
    backend, reason = resolve_backend("bmrt", runner="runner.py")
    assert backend == "bmrt"
    assert "/dev/bm-sophon" in reason


def test_smoke_without_command_skips_without_running(tmp_path: Path) -> None:
    target = tmp_path / "target.bmodel"
    reference = tmp_path / "reference.bmodel"
    target.write_bytes(b"t")
    reference.write_bytes(b"r")
    result = run_numeric_smoke(target, reference, backend="auto", env={})
    assert result.status == "skipped"
    assert "BMODEL_TOOLS_NUMERIC_COMMAND" in result.reason


def test_smoke_uses_existing_runner_report(tmp_path: Path) -> None:
    target = tmp_path / "target.bmodel"
    reference = tmp_path / "reference.bmodel"
    target.write_bytes(b"t")
    reference.write_bytes(b"r")
    report = {
        "status": "pass",
        "metrics": {"top1_match": 1.0},
        "prompt": "hello",
        "token_ids": [1, 2, 3],
    }

    def runner(command, **kwargs):
        del kwargs
        assert "{target}" not in command
        return SimpleNamespace(returncode=0, stdout=json.dumps(report), stderr="")

    result = run_numeric_smoke(
        target,
        reference,
        backend="sim",
        runner="runner.py --target {target} --reference {reference} --prompt {prompt}",
        run=runner,
    )
    assert result.status == "pass"
    assert result.backend == "sim"
    assert result.metrics == {"top1_match": 1.0}
    assert result.token_ids == [1, 2, 3]
    assert result.prompt == "hello"


def test_smoke_free_form_output_is_an_error_not_a_pass(tmp_path: Path) -> None:
    target = tmp_path / "target.bmodel"
    reference = tmp_path / "reference.bmodel"
    target.write_bytes(b"t")
    reference.write_bytes(b"r")

    def runner(command, **kwargs):
        del command, kwargs
        return SimpleNamespace(returncode=0, stdout="all good!", stderr="")

    result = run_numeric_smoke(
        target, reference, backend="sim", runner="runner.py", run=runner
    )
    assert result.status == "error"
    assert "no machine-readable status" in result.reason


def _structural(status: str = "pass") -> StructuralResult:
    return StructuralResult(
        status=status,
        issues=("missing block_0",) if status == "fail" else (),
        target_lm_head_mode="modern_topk",
        reference_lm_head_mode="modern_topk",
    )


def test_report_schema_and_structural_failure_gate(tmp_path: Path) -> None:
    document = build_comparison_report(
        structural=_structural("fail"),
        numeric=NumericResult(status="skipped", backend="auto", reason="no runner"),
        reference_path="ref.bmodel",
        reference_sha256="sha256:" + "a" * 64,
        reference_bytes=10,
        target_path=tmp_path / "model.bmodel",
        target_sha256="sha256:" + "b" * 64,
    )
    report = ComparisonReport(document=document)
    assert report.structural_status == "fail"
    assert report.numeric_status == "skipped"
    failure = report.failure_reason(require_numeric=False)
    assert failure is not None and "structural comparison failed" in failure
    assert document["reference"]["sha256"].startswith("sha256:")
    assert document["target"]["bmodel"].endswith("model.bmodel")


def test_require_numeric_turns_skipped_into_failure() -> None:
    document = build_comparison_report(
        structural=_structural("pass"),
        numeric=NumericResult(status="skipped", backend="sim", reason="no device"),
        reference_path="ref",
        reference_sha256=None,
        reference_bytes=None,
        target_path="target",
        target_sha256=None,
    )
    report = ComparisonReport(document=document)
    assert report.failure_reason(require_numeric=False) is None
    failure = report.failure_reason(require_numeric=True)
    assert failure is not None
    assert "--require-numeric" in failure


def test_numeric_pass_is_accepted(tmp_path: Path) -> None:
    document = build_comparison_report(
        structural=_structural("pass"),
        numeric=NumericResult(status="pass", backend="bmrt", metrics={"top1_match": 1.0}),
        reference_path="ref",
        reference_sha256=None,
        reference_bytes=None,
        target_path="target",
        target_sha256=None,
    )
    assert ComparisonReport(document=document).failure_reason(require_numeric=True) is None
    written = write_comparison(document, tmp_path / "comparison.json")
    assert written.path is not None and written.path.is_file()
    assert json.loads(written.path.read_text(encoding="utf-8"))["numeric"]["status"] == "pass"
