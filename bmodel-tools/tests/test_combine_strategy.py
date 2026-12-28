from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from bmodel_tools import cli, combine
from bmodel_tools.errors import CombineError

FAKE_TOOL = """#!/usr/bin/env python3
import os
import sys
from pathlib import Path

argv = sys.argv[1:]
if argv and argv[0] == "--combine":
    argv = argv[1:]
index = argv.index("-o")
inputs = [Path(item) for item in argv[:index]]
output = Path(argv[index + 1])
if os.environ.get("FAKE_FAIL_ACCUM") == "1" and ".accum" in output.name:
    print("simulated OOM", file=sys.stderr)
    raise SystemExit(137)
if os.environ.get("FAKE_FAIL_ALL") == "1":
    raise SystemExit(1)
prefix = os.environ.get("LD_PRELOAD", "").encode()
output.write_bytes(b"OUT:" + prefix + b":" + b"|".join(path.read_bytes() for path in inputs))
print("fake combine", output)
"""


def _fake_tool(tmp_path: Path, name: str = "fake_model_tool") -> Path:
    path = tmp_path / name
    path.write_text(FAKE_TOOL, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _bmodel(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_auto_selects_tree_when_stock_exceeds_ram() -> None:
    decision = combine.resolve_combine_mode(
        "auto",
        estimated_bytes=22_000_000_000,
        available_ram_bytes=12_000_000_000,
        free_disk_bytes=60_000_000_000,
    )
    assert decision.mode == "tree"
    assert "tree/shim" in decision.reason
    assert decision.to_dict()["estimated_bytes"] == 22_000_000_000


def test_auto_selects_stock_for_a_small_output() -> None:
    decision = combine.resolve_combine_mode(
        "auto",
        estimated_bytes=1_500_000_000,
        available_ram_bytes=16_000_000_000,
        free_disk_bytes=60_000_000_000,
    )
    assert decision.mode == "stock"


@pytest.mark.parametrize("mode", ["stock", "tree"])
def test_explicit_modes_are_honored(mode: str) -> None:
    decision = combine.resolve_combine_mode(
        mode,
        estimated_bytes=22_000_000_000,
        available_ram_bytes=1,
        free_disk_bytes=1,
    )
    assert decision.mode == mode
    assert f"--combine-mode {mode}" in decision.reason


def test_unknown_combine_mode_is_typed() -> None:
    with pytest.raises(CombineError, match="unsupported combine mode"):
        combine.resolve_combine_mode(
            "magic",
            estimated_bytes=1,
            available_ram_bytes=1,
            free_disk_bytes=1,
        )


def test_shim_environment_is_wired(tmp_path: Path) -> None:
    shim = _bmodel(tmp_path / "shim.so", b"shim")
    env = combine.shim_environment(shim, tmp_dir=tmp_path / "tmp", threshold=1234)
    assert env["LD_PRELOAD"] == str(shim.resolve())
    assert env["FILE_BACKED_MALLOC_DIR"] == str((tmp_path / "tmp").resolve())
    assert env["FILE_BACKED_MALLOC_THRESHOLD"] == "1234"
    assert (tmp_path / "tmp").is_dir()


def test_ensure_shim_builds_with_fake_native_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = tmp_path / "native"
    native.mkdir()
    (native / "file_backed_malloc.cpp").write_text("// fake", encoding="utf-8")
    build = native / "build.sh"
    build.write_text(
        "#!/bin/sh\nmkdir -p \"$1\"\necho shim > \"$1/libfile_backed_malloc.so\"\n",
        encoding="utf-8",
    )
    build.chmod(build.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(combine, "native_source_dir", lambda: native)
    monkeypatch.setattr(combine.shutil, "which", lambda name: "/usr/bin/g++")
    shim, reason = combine.ensure_shim(tmp_path / "out")
    assert reason is None
    assert shim is not None and shim.is_file()


def test_ensure_shim_reports_missing_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = tmp_path / "native"
    native.mkdir()
    (native / "file_backed_malloc.cpp").write_text("// fake", encoding="utf-8")
    (native / "build.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(combine, "native_source_dir", lambda: native)
    monkeypatch.setattr(combine.shutil, "which", lambda name: None)
    shim, reason = combine.ensure_shim(tmp_path / "out")
    assert shim is None
    assert "g++" in (reason or "")


def test_run_combine_is_atomic_and_wires_the_env(tmp_path: Path) -> None:
    tool = _fake_tool(tmp_path)
    left = _bmodel(tmp_path / "a.bmodel", b"A")
    right = _bmodel(tmp_path / "b.bmodel", b"B")
    output = tmp_path / "out" / "combined.bmodel"
    env = dict(os.environ)
    env["LD_PRELOAD"] = "/fake/shim.so"
    record = combine.run_combine(tool, [left, right], output, env=env)
    assert output.read_bytes() == b"OUT:/fake/shim.so:A|B"
    assert record["output_bytes"] == output.stat().st_size
    assert record["peak_rss_bytes"] >= 0


def test_run_combine_failure_leaves_no_output(tmp_path: Path) -> None:
    tool = _fake_tool(tmp_path)
    left = _bmodel(tmp_path / "a.bmodel", b"A")
    output = tmp_path / "out" / "combined.bmodel"
    env = dict(os.environ)
    env["FAKE_FAIL_ALL"] = "1"
    with pytest.raises(CombineError, match="failed"):
        combine.run_combine(tool, [left], output, env=env)
    assert not output.exists()


def test_tree_fold_orders_pairs_and_preserves_inputs(tmp_path: Path) -> None:
    tool = _fake_tool(tmp_path)
    accumulator = _bmodel(tmp_path / "top.bmodel", b"TOP")
    layers = [
        _bmodel(tmp_path / "layers" / f"layer_{index}.bmodel", f"L{index}".encode())
        for index in range(4)
    ]
    output = tmp_path / "model.bmodel"
    summary = combine.combine_tree(
        str(tool),
        accumulator=accumulator,
        layers=layers,
        output=output,
        work_dir=tmp_path / "tree",
        preserve_dir=tmp_path / "preserved",
    )
    assert output.is_file()
    assert summary.mode == "tree"
    assert len(summary.levels) == 2
    assert summary.levels[0]["combines"][0]["inputs"] == ["layer_0.bmodel", "layer_1.bmodel"]
    assert summary.levels[0]["combines"][1]["inputs"] == [
        "layer_2.bmodel",
        "layer_3.bmodel",
    ]
    preserved = {path.name for path in (tmp_path / "preserved").iterdir()}
    assert preserved == {
        "top.bmodel",
        "layer_0.bmodel",
        "layer_1.bmodel",
        "layer_2.bmodel",
        "layer_3.bmodel",
    }
    assert summary.bytes == output.stat().st_size


def test_stock_failure_leaves_preserved_inputs_for_tree(tmp_path: Path) -> None:
    tool = _fake_tool(tmp_path)
    accumulator = _bmodel(tmp_path / "top.bmodel", b"TOP")
    layers = [
        _bmodel(tmp_path / "layers" / f"layer_{index}.bmodel", f"L{index}".encode())
        for index in range(2)
    ]
    env = dict(os.environ)
    env["FAKE_FAIL_ACCUM"] = "1"
    preserved = tmp_path / "preserved"
    with pytest.raises(CombineError):
        combine.combine_stock(
            str(tool),
            accumulator=accumulator,
            layers=layers,
            output=tmp_path / "model.bmodel",
            preserve_dir=preserved,
            env=env,
        )
    assert {path.name for path in preserved.iterdir()} == {
        "top.bmodel",
        "layer_0.bmodel",
        "layer_1.bmodel",
    }
    summary = combine.combine_tree(
        str(tool),
        accumulator=preserved / "top.bmodel",
        layers=[preserved / "layer_0.bmodel", preserved / "layer_1.bmodel"],
        output=tmp_path / "recovered.bmodel",
        work_dir=tmp_path / "tree",
        preserve_dir=None,
        env=dict(os.environ),
    )
    assert summary.output.is_file()


def test_public_cli_keeps_three_modes_and_combine_mode_is_convert_only(
    tmp_path: Path,
) -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["--info", str(tmp_path)])
    assert args.info is True and args.download is False and args.convert is False
    assert args.combine_mode == "auto"
    assert cli.main(["--info", str(tmp_path), "--combine-mode", "tree"]) == 2
    assert cli.main(["--download", str(tmp_path), "--combine-mode", "stock"]) == 2
