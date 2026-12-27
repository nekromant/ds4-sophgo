from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from bmodel_tools import cli, convert
from bmodel_tools.errors import CompilerEnvironmentError, CompilerIntegrationPending


def _plan(tmp_path: Path, hf_dir: Path) -> convert.ConversionPlan:
    return convert.create_plan(str(hf_dir), output_dir=str(tmp_path / "out"))


def test_host_python_without_tpu_mlir_fails_with_required_interpreter(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)
    with pytest.raises(CompilerEnvironmentError) as exc:
        convert.run_convert(
            plan,
            stream=io.StringIO(),
            python_version=(3, 13),
        )
    message = str(exc.value)
    assert "Python 3.10" in message
    assert "tpu_mlir==1.31" in message
    assert "compiler integration lands in M1" in message
    assert not Path(plan.policy.output_dir).exists()


def test_python_310_without_tpu_mlir_fails_with_wheel_message(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)

    def missing_importer(name: str) -> object:
        raise ModuleNotFoundError(name)

    with pytest.raises(CompilerEnvironmentError) as exc:
        convert.run_convert(
            plan,
            stream=io.StringIO(),
            python_version=(3, 10),
            module_importer=missing_importer,
        )
    message = str(exc.value)
    assert "tpu_mlir==1.31" in message
    assert "wheel" in message
    assert "Python 3.10" in message
    assert not Path(plan.policy.output_dir).exists()


def test_ready_environment_reaches_pending_boundary(tmp_path: Path, hf_dir: Path) -> None:
    plan = _plan(tmp_path, hf_dir)
    stream = io.StringIO()

    with pytest.raises(CompilerIntegrationPending) as exc:
        convert.run_convert(
            plan,
            stream=stream,
            python_version=(3, 10),
            module_importer=lambda name: object(),
        )

    assert "compiler integration lands in M1" in str(exc.value)
    assert "Planned nets" in stream.getvalue()
    assert "output_layout" in stream.getvalue()
    assert not Path(plan.policy.output_dir).exists()


def test_cli_convert_exits_3_and_writes_no_artifacts(
    tmp_path: Path,
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "out"

    code = cli.main([str(hf_dir), "--out", str(output_dir)])
    captured = capsys.readouterr()

    assert code == 3
    assert "compiler integration lands in M1" in captured.err
    assert "Python 3.10" in captured.err
    assert "Planned nets" in captured.out
    assert not output_dir.exists()
    assert list(tmp_path.rglob("*.bmodel")) == []
    assert not (tmp_path / "manifest.json").exists()


def test_info_and_download_never_import_tpu_mlir_or_need_python_310(
    tmp_path: Path,
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delitem(sys.modules, "tpu_mlir", raising=False)

    assert cli.main(["--info", str(hf_dir)]) == 0
    assert "tpu_mlir" not in sys.modules

    assert cli.main(["--download", str(hf_dir)]) == 0
    assert "tpu_mlir" not in sys.modules
    capsys.readouterr()


def test_output_layout_and_resume_noop(tmp_path: Path) -> None:
    layout = convert.output_layout("./out/example")
    assert layout["bmodel"].endswith("/model.bmodel")
    assert layout["tokenizer_gguf"].endswith("/tokenizer.gguf")
    assert layout["manifest"].endswith("/manifest.json")
    assert convert.resume_state_path("./out/example") == Path("out/example/state.json")
    assert convert.load_resume_state("./out/example") == {}


def test_boundary_returns_fake_module_in_ready_environment() -> None:
    marker = object()
    assert (
        convert.check_compiler_boundary(
            python_version=(3, 10),
            module_importer=lambda name: marker,
        )
        is marker
    )
