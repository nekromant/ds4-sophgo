from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "combine_tree.py"

FAKE_TOOL = """#!/usr/bin/env python3
import sys
from pathlib import Path

argv = sys.argv[1:]
assert argv[0] == "--combine"
assert "-o" in argv
index = argv.index("-o")
inputs = [Path(item) for item in argv[1:index]]
output = Path(argv[index + 1])
data = b"|".join(path.read_bytes() for path in inputs)
output.write_bytes(b"COMBINED:" + data)
print("combined", len(inputs), "->", output)
"""


def _fake_tool(tmp_path: Path) -> Path:
    path = tmp_path / "fake_model_tool"
    path.write_text(FAKE_TOOL, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _layers(tmp_path: Path, count: int) -> Path:
    directory = tmp_path / "layers"
    directory.mkdir()
    for index in range(count):
        (directory / f"layer_{index}.bmodel").write_bytes(f"layer{index}".encode())
    return directory


def test_tree_combine_preserves_inputs_and_writes_summary(tmp_path: Path) -> None:
    tool = _fake_tool(tmp_path)
    layers = _layers(tmp_path, 6)
    output = tmp_path / "model.bmodel"
    summary = tmp_path / "summary.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--model-tool",
            str(tool),
            "--layers-dir",
            str(layers),
            "--start-layer",
            "2",
            "--output",
            str(output),
            "--work-dir",
            str(tmp_path / "tree"),
            "--preserve-dir",
            str(tmp_path / "preserved"),
            "--summary",
            str(summary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert output.is_file()
    assert output.read_bytes().startswith(b"COMBINED:")
    preserved = sorted((tmp_path / "preserved").glob("layer_*.bmodel"))
    assert [path.name for path in preserved] == [
        "layer_2.bmodel",
        "layer_3.bmodel",
        "layer_4.bmodel",
        "layer_5.bmodel",
    ]
    document = json.loads(summary.read_text(encoding="utf-8"))
    assert document["layers"] == 4
    assert len(document["levels"]) == 2
    assert document["final"]["output_bytes"] == output.stat().st_size
    # The working copies are consumed; the hard-linked preserved copies remain.
    assert not any(layers.glob("layer_[2-5].bmodel"))
    assert len(preserved) == 4


def test_tree_combine_keeps_existing_accumulator_as_final_input(
    tmp_path: Path,
) -> None:
    tool = _fake_tool(tmp_path)
    layers = _layers(tmp_path, 3)
    accumulator = tmp_path / "accum.bmodel"
    accumulator.write_bytes(b"ACCUM")
    output = tmp_path / "model.bmodel"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--model-tool",
            str(tool),
            "--accum",
            str(accumulator),
            "--layers-dir",
            str(layers),
            "--output",
            str(output),
            "--work-dir",
            str(tmp_path / "tree"),
            "--keep-working",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert output.read_bytes().startswith(b"COMBINED:ACCUM|COMBINED:")
    assert accumulator.is_file()
    assert len(list(layers.glob("layer_*.bmodel"))) == 3


def test_tree_combine_requires_layers(tmp_path: Path) -> None:
    tool = _fake_tool(tmp_path)
    (tmp_path / "layers").mkdir()
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--model-tool",
            str(tool),
            "--layers-dir",
            str(tmp_path / "layers"),
            "--output",
            str(tmp_path / "model.bmodel"),
            "--work-dir",
            str(tmp_path / "tree"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "no layer bmodels" in completed.stderr
