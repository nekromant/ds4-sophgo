from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from distribution_fixture import publish_fixture, write_artifact_fixture

from bmodel_tools import cli
from bmodel_tools.distribution import fetch, publish

ROOT = Path(__file__).resolve().parents[1]


def test_converter_parser_has_exactly_three_modes_and_rejects_distribution_flags() -> None:
    parser = cli.build_parser()
    for mode in ("--info", "--download", "--convert"):
        args = parser.parse_args([mode, "source"])
        assert args is not None
    for rejected in ("--publish", "--fetch", "--upload", "--repo-id"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([rejected, "source"])
        assert exc.value.code == 2


def test_converter_import_does_not_import_distribution_or_compiler() -> None:
    code = (
        "import sys\n"
        "import bmodel_tools.cli\n"
        "assert 'bmodel_tools.distribution' not in sys.modules\n"
        "assert 'tpu_mlir' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_distribution_import_does_not_import_compiler_or_hf_client() -> None:
    code = (
        "import sys\n"
        "from bmodel_tools.distribution import package, model_card, publish, fetch\n"
        "assert 'tpu_mlir' not in sys.modules\n"
        "assert 'huggingface_hub' not in sys.modules\n"
        "assert package.KINDS\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_dry_run_is_network_free_token_free_and_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    assert (fixture.root / "model.bmodel").stat().st_size < 1_000_000

    def no_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("dry-run must not open a network socket")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(
        publish,
        "_resolve_token",
        lambda _args: (_ for _ in ()).throw(AssertionError("dry-run read a token")),
    )
    monkeypatch.setattr(
        publish,
        "_load_hf_api",
        lambda: (_ for _ in ()).throw(AssertionError("dry-run loaded HfApi")),
    )
    staging, _distribution = publish_fixture(fixture, tmp_path / "stage")
    args = fetch.build_parser().parse_args(["--from-dir", str(staging), "--json"])
    assert fetch.run_fetch(args) == 0
    assert "tpu_mlir" not in sys.modules


def test_no_real_upload_path_runs_in_unit_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    monkeypatch.setattr(
        publish,
        "_load_hf_api",
        lambda: (_ for _ in ()).throw(AssertionError("no real upload in unit tests")),
    )
    assert publish.run_publish(
        publish.build_parser().parse_args(
            [
                "--input",
                str(fixture.root),
                "--repo-id",
                "example/repo",
                "--kind",
                "public_analogue_baseline",
                "--staging",
                str(tmp_path / "stage"),
            ]
        )
    ) == 0
