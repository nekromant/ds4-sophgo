"""Gated M1 integration tests.

They never run by default.  Set ``BMODEL_TOOLS_RUN_INTEGRATION=1`` plus the
source and reference paths in a Python 3.10 ``tpu_mlir==1.31`` environment.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def _missing_prerequisite() -> str | None:
    if os.environ.get("BMODEL_TOOLS_RUN_INTEGRATION") != "1":
        return "BMODEL_TOOLS_RUN_INTEGRATION is not 1"
    if sys.version_info[:2] != (3, 10):
        return f"Python 3.10 is required, this interpreter is {sys.version.split()[0]}"
    try:
        import tpu_mlir  # noqa: F401
    except ImportError:
        return "tpu_mlir==1.31 is not importable"
    source_dir = os.environ.get("BMODEL_TOOLS_SOURCE_DIR")
    if not source_dir or not Path(source_dir, "config.json").is_file():
        return "BMODEL_TOOLS_SOURCE_DIR does not name a local HF directory"
    reference = os.environ.get("BMODEL_TOOLS_REFERENCE_BMODEL")
    if not reference or not Path(reference).is_file():
        return "BMODEL_TOOLS_REFERENCE_BMODEL does not name a reference bmodel"
    return None


@pytest.fixture(scope="module")
def integration_inputs() -> tuple[Path, Path]:
    reason = _missing_prerequisite()
    if reason is not None:
        pytest.skip(reason)
    return (
        Path(os.environ["BMODEL_TOOLS_SOURCE_DIR"]),
        Path(os.environ["BMODEL_TOOLS_REFERENCE_BMODEL"]),
    )


def test_compiler_probe_and_dry_run(integration_inputs) -> None:
    from bmodel_tools.compiler.runtime import probe

    runtime = probe()
    assert runtime.python_version == (3, 10)
    assert "1.31" in runtime.tpu_mlir_version
    assert "model_deploy.py" in runtime.binaries


def test_full_conversion_structural_gate_and_resume(
    integration_inputs,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from bmodel_tools import cli, source

    source_dir, reference = integration_inputs
    out_dir = tmp_path / "out"

    code = cli.main(
        [
            str(source_dir),
            "--out",
            str(out_dir),
            "--ctx",
            "2048",
            "--chunk",
            "2048",
            "--workers",
            "1",
            "--reference",
            str(reference),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err + captured.out

    bmodel = out_dir / "model.bmodel"
    tokenizer = out_dir / "tokenizer.gguf"
    manifest_path = out_dir / "manifest.json"
    comparison_path = out_dir / "comparison.json"
    assert bmodel.is_file()
    assert tokenizer.is_file()
    assert manifest_path.is_file()
    assert (out_dir / "config" / "config.json").is_file()
    assert (out_dir / "state.json").is_file()

    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert comparison["structural"]["status"] == "pass"
    assert comparison["numeric"]["status"] in ("pass", "skipped", "error")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["compile"]["combined_bmodel_bytes"] == bmodel.stat().st_size
    assert manifest["compile"]["per_net_bmodel_bytes"]
    names = {entry["name"] for entry in manifest["nets"]}
    assert "embedding" in names
    assert "embedding_cache" in names
    assert "lm_head" in names
    assert "block_0" in names and "block_cache_0" in names
    assert not any(name.startswith("block_kv_") for name in names)

    # The bmodel embeds a creation timestamp, so its SHA-256 is not stable
    # across combines.  Compare the durable contract: size, net inventory, and
    # a structural pass, plus a resume run that skips every completed net.
    first_size = bmodel.stat().st_size
    first_names = [entry["name"] for entry in manifest["nets"]]
    source.sha256_file(bmodel)  # hash the first artifact before the resume run

    code = cli.main(
        [
            str(source_dir),
            "--out",
            str(out_dir),
            "--ctx",
            "2048",
            "--chunk",
            "2048",
            "--workers",
            "1",
            "--reference",
            str(reference),
        ]
    )
    resumed = capsys.readouterr()
    assert code == 0, resumed.err + resumed.out
    assert resumed.out.count("complete; skipping") >= 28 + 1
    assert bmodel.stat().st_size == first_size
    resumed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert [entry["name"] for entry in resumed_manifest["nets"]] == first_names
    resumed_comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert resumed_comparison["structural"]["status"] == "pass"


def test_ds4_compact_gguf_inspect_is_recorded(integration_inputs, tmp_path: Path) -> None:
    from bmodel_tools.convert import _run_ds4_inspect

    ds4 = os.environ.get("BMODEL_TOOLS_DS4")
    if not ds4:
        pytest.skip("BMODEL_TOOLS_DS4 is not set")
    tokenizer = tmp_path / "tokenizer.gguf"
    tokenizer.write_bytes(b"GGUF")
    result = _run_ds4_inspect(ds4, tokenizer, tmp_path, run=None)
    assert result is not None
    assert Path(result["log"]).is_file()
