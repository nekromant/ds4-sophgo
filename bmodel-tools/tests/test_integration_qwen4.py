"""Gated Qwen4 integration tests.

Every test skips with a named reason when Python 3.10/tpu_mlir, the mini
fixture, the 113.6 GB source, the disk/RAM budget, ds4, or a device is absent.
No test fakes a bmodel, hash, or numeric result.
"""

from __future__ import annotations

import importlib.util
import io
import os
import shutil
import sys
from pathlib import Path

import pytest
from qwen4_fixture import write_mini_qwen4_hf

from bmodel_tools import convert

pytestmark = pytest.mark.integration

SOURCE_ENV = "BMODEL_TOOLS_SOURCE_DIR"
MINI_ENV = "BMODEL_TOOLS_QWEN4_MINI_DIR"
STAGES_ENV = "BMODEL_TOOLS_STAGE_CTXS"
GIB = 1024**3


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


def _mini_dir(tmp_path: Path) -> Path:
    configured = os.environ.get(MINI_ENV)
    if configured:
        path = Path(configured).expanduser()
        if path.exists():
            return path
        _skip(f"{MINI_ENV}={path} does not exist")
    return write_mini_qwen4_hf(tmp_path / "mini-qwen4")


def test_mini_qwen4_conversion_is_compiler_gated(tmp_path: Path) -> None:
    _require_integration()
    _require_compiler()
    source_dir = _mini_dir(tmp_path)
    plan = convert.create_plan(
        str(source_dir),
        ctx=128,
        chunk=64,
        workers=1,
        history_kv=True,
        output_dir=str(tmp_path / "out-mini"),
    )
    assert plan.model.is_qwen4
    # mini with history KV on: 2 top + 2 PLE + 4 block + 4 block_cache +
    # 1 block_kv + 1 lm_head = 14 nets.
    assert len(plan.net_plan.nets) == 14
    try:
        result = convert.run_convert(plan, stream=io.StringIO())
    except Exception as exc:  # noqa: BLE001 - name the exact environment gap only
        message = str(exc)
        if "no pinned-wheel MLIR lowering" in message:
            _skip(
                "mini Qwen4 lowering prerequisite missing: the local builder's "
                "pinned-wheel real MLIR path is unavailable"
            )
        if any(
            marker in message for marker in ("cmake: not found", "flatbuffers", "libexpat", "GLIBC")
        ):
            _skip(f"mini Qwen4 compiler prerequisite missing: {message}")
        raise
    assert result.bmodel.is_file()
    assert result.bmodel.stat().st_size > 0
    assert (result.output_dir / "manifest.json").is_file()
    assert (result.output_dir / "comparison.json").is_file()
    self_check = result.comparison.get("self_check")
    assert self_check is not None
    assert self_check["status"] == "pass", self_check.get("issues")
    assert self_check["expected_nets"] == 14
    assert self_check["table_included"] is False
    assert result.comparison["qsa"]["exact"] is False
    assert result.comparison["qsa"]["mode"] == "dense_fallback"


def test_full_8k_qwen4_is_disk_ram_and_source_gated() -> None:
    _require_integration()
    _require_compiler()
    source_value = os.environ.get(SOURCE_ENV)
    if not source_value:
        _skip(f"{SOURCE_ENV} is not set; the 113.6 GB Qwen4 source is unavailable")
    source_dir = Path(source_value).expanduser()
    if not source_dir.exists():
        _skip(f"{SOURCE_ENV}={source_dir} does not exist")
    stage_ctxs = tuple(
        int(value) for value in os.environ.get(STAGES_ENV, "8192").split(",") if value.strip()
    )
    if 8192 not in stage_ctxs:
        _skip(f"ctx=8192 is not in {STAGES_ENV}")
    free = shutil.disk_usage(source_dir).free
    if free < 160 * GIB:
        _skip(
            f"full Qwen4 8K needs the HF source plus per-layer/tree-combine peaks "
            f"(recommended >=160 GiB); measured free {free / GIB:.1f} GiB"
        )
    if os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") < 32 * GIB:
        _skip("full Qwen4 8K recommends >=32 GiB available host RAM")
    plan = convert.create_plan(
        str(source_dir),
        stages=stage_ctxs,
        workers=1,
        output_dir=os.environ.get("BMODEL_TOOLS_OUT_DIR", "./out/qwen4-8k"),
    )
    result = convert.run_matrix(plan, stream=io.StringIO())
    assert result.bmodel.is_file()


def test_ds4_qwen4_metadata_inspect_is_recorded() -> None:
    _require_integration()
    ds4 = os.environ.get("BMODEL_TOOLS_DS4")
    tokenizer = os.environ.get("BMODEL_TOOLS_TOKENIZER_GGUF")
    if not ds4:
        _skip("BMODEL_TOOLS_DS4 is not set")
    if not tokenizer or not Path(tokenizer).is_file():
        _skip("BMODEL_TOOLS_TOKENIZER_GGUF is not set to an existing file")
    result = convert._run_ds4_inspect(ds4, Path(tokenizer), Path(tokenizer).parent)
    assert result is not None
    if not result["accepted"]:
        assert result.get("ds4_metadata_mode_required") is True
