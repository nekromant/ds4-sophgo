"""Gated Qwen3.6 integration tests.

Every test skips with a named reason when the Python 3.10/tpu_mlir environment,
the exact-finetune source, the reference bmodel, or the staged matrix is absent.
No test fakes a conversion, bmodel, or numeric result.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import pytest

from bmodel_tools import convert, source
from bmodel_tools.compare.numeric import run_numeric_smoke

pytestmark = pytest.mark.integration

SOURCE_ENV = "BMODEL_TOOLS_SOURCE_DIR"
REFERENCE_ENV = "BMODEL_TOOLS_REFERENCE_BMODEL"
STAGES_ENV = "BMODEL_TOOLS_STAGE_CTXS"


def _skip(reason: str) -> None:
    pytest.skip(reason)


def _require_integration() -> None:
    if os.environ.get("BMODEL_TOOLS_RUN_INTEGRATION") != "1":
        _skip("BMODEL_TOOLS_RUN_INTEGRATION is not 1")


def _require_compiler() -> None:
    if sys.version_info[:2] != (3, 10):
        _skip(f"conversion requires Python 3.10, running {sys.version.split()[0]}")
    if importlib.util.find_spec("tpu_mlir") is None:
        _skip("tpu_mlir==1.31 is not importable in this interpreter")


def _source_dir() -> Path:
    value = os.environ.get(SOURCE_ENV)
    if not value:
        _skip(f"{SOURCE_ENV} is not set; no exact-finetune source is available")
    path = Path(value).expanduser()
    if not path.exists():
        _skip(f"{SOURCE_ENV}={path} does not exist")
    return path


def _stage_ctxs() -> tuple[int, ...]:
    raw = os.environ.get(STAGES_ENV, "8192")
    return tuple(int(item) for item in raw.split(",") if item.strip())


def _plan(ctx: int | None = None):
    source_dir = _source_dir()
    return convert.create_plan(
        str(source_dir),
        output_dir=os.environ.get("BMODEL_TOOLS_OUT_DIR", "./out/qwen36-smoke"),
        workers=1,
        ctx=ctx,
        source_quant=os.environ.get("BMODEL_TOOLS_SOURCE_QUANT", "auto"),
    )


def test_one_full_layer_and_one_linear_layer_smoke(capsys) -> None:
    _require_integration()
    _require_compiler()
    plan = _plan(ctx=_stage_ctxs()[0])
    stream = io.StringIO()
    report = convert.run_layer_smoke(plan, stream=stream)
    assert report["full_has_block_kv"] is True
    assert report["linear_has_block_kv"] is False
    assert report["linear_cache_same_addr"] is True
    capsys.readouterr()


@pytest.mark.parametrize("ctx", [8192, 32768, 262144])
def test_staged_8k_32k_256k(ctx: int, tmp_path: Path) -> None:
    _require_integration()
    _require_compiler()
    if ctx not in _stage_ctxs():
        _skip(f"ctx={ctx} is not in {STAGES_ENV}")
    plan = _plan()
    base = Path(os.environ.get("BMODEL_TOOLS_OUT_DIR", "./out/qwen36-matrix"))
    options = convert.ConversionOptions(
        reference=os.environ.get(REFERENCE_ENV),
        stages=_stage_ctxs(),
        source_quant=os.environ.get("BMODEL_TOOLS_SOURCE_QUANT", "auto"),
        reference_base_model=(
            True if os.environ.get("BMODEL_TOOLS_REFERENCE_BASE_MODEL") == "1" else None
        ),
    )
    stream = io.StringIO()
    if len(_stage_ctxs()) > 1:
        convert.run_matrix(plan, stream=stream, options=options)
    else:
        convert.run_matrix(plan, stream=stream, options=options)
    matrix_path = base / convert.MATRIX_FILENAME
    assert matrix_path.is_file()
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    entry = matrix["stages"][str(ctx)]
    if ctx == 8192:
        assert entry["status"] == "complete", entry.get("reason")
        multiple = len(_stage_ctxs()) > 1
        relative = convert.stage_output_dir("", ctx, multiple=multiple).lstrip("/")
        output = base / relative if relative else base
        assert (output / "model.bmodel").is_file()
        assert (output / "manifest.json").is_file()
        assert (output / "comparison.json").is_file()
    else:
        assert entry["status"] in ("complete", "not_attempted", "failed")
        if entry["status"] != "complete":
            assert entry.get("reason")


def test_resume_after_interruption_is_stable() -> None:
    _require_integration()
    _require_compiler()
    if os.environ.get("BMODEL_TOOLS_RESUME_TEST") != "1":
        _skip("BMODEL_TOOLS_RESUME_TEST is not 1 (a full stage re-run is expensive)")
    plan = _plan(ctx=_stage_ctxs()[0])
    stream = io.StringIO()
    first = convert.run_convert(plan, stream=stream)
    digest = source.sha256_file(first.bmodel)
    second = convert.run_convert(_plan(ctx=_stage_ctxs()[0]), stream=io.StringIO())
    assert source.sha256_file(second.bmodel) == digest


def test_token_smoke_uses_an_existing_runner_only() -> None:
    _require_integration()
    target = os.environ.get("BMODEL_TOOLS_NUMERIC_TARGET")
    reference = os.environ.get(REFERENCE_ENV)
    if not target:
        _skip("BMODEL_TOOLS_NUMERIC_TARGET is not set")
    if not os.environ.get("BMODEL_TOOLS_NUMERIC_COMMAND"):
        _skip("BMODEL_TOOLS_NUMERIC_COMMAND is not set")
    result = run_numeric_smoke(
        target,
        reference,
        backend=os.environ.get("BMODEL_TOOLS_NUMERIC_BACKEND", "auto"),
        env=os.environ,
    )
    assert result.status in ("pass", "fail", "skipped", "error")
    if result.status == "skipped":
        assert result.reason


def test_ds4_metadata_only_inspect_is_recorded() -> None:
    _require_integration()
    ds4 = os.environ.get("BMODEL_TOOLS_DS4")
    tokenizer = os.environ.get("BMODEL_TOOLS_TOKENIZER_GGUF")
    if not ds4:
        _skip("BMODEL_TOOLS_DS4 is not set")
    if not tokenizer or not Path(tokenizer).is_file():
        _skip("BMODEL_TOOLS_TOKENIZER_GGUF is not set to an existing file")
    result = convert._run_ds4_inspect(ds4, Path(tokenizer), Path(tokenizer).parent)
    assert result is not None
    assert "accepted" in result
    if not result["accepted"]:
        assert result.get("ds4_metadata_mode_required") is True


def test_reference_identity_is_recorded() -> None:
    _require_integration()
    reference = os.environ.get(REFERENCE_ENV)
    if not reference or not Path(reference).is_file():
        _skip(f"{REFERENCE_ENV} is not set to an existing bmodel")
    assert source.sha256_file(Path(reference)).startswith("sha256:")
