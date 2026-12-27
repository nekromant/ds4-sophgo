from __future__ import annotations

import sys
from pathlib import Path

import pytest

from bmodel_tools import cli


def test_parser_exposes_exactly_three_modes() -> None:
    parser = cli.build_parser()

    info = parser.parse_args(["--info", "source"])
    download = parser.parse_args(["--download", "source"])
    convert = parser.parse_args(["--convert", "source"])
    default = parser.parse_args(["source"])

    assert info.info is True and info.download is False and info.convert is False
    assert download.download is True and download.info is False
    assert convert.convert is True
    assert default.info is False and default.download is False and default.convert is False
    assert cli._selected_mode(default) == "convert"


def test_conflicting_modes_are_rejected() -> None:
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--info", "--download", "source"])
    assert exc.value.code == 2


def test_unknown_options_are_rejected() -> None:
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--plan", "plan.json", "source"])
    assert exc.value.code == 2


def test_manifest_as_input_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["--info", "manifest.json"])
    captured = capsys.readouterr()
    assert code == 2
    assert "outputs, not CLI inputs" in captured.err
    assert "manifest.json" in captured.err


def test_explicit_json_plan_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["--convert", "some-model.plan.json"])
    captured = capsys.readouterr()
    assert code == 2
    assert "outputs, not CLI inputs" in captured.err


def test_policy_options_parse() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "--info",
            "org/model",
            "--file",
            "model.gguf",
            "--revision",
            "commit",
            "--chip",
            "bm1684x",
            "--quant",
            "w4bf16",
            "--ctx",
            "4096",
            "--chunk",
            "1024",
            "--workers",
            "1",
            "--out",
            "./custom",
            "--no-validation",
            "--no-resume",
        ]
    )
    assert args.file == "model.gguf"
    assert args.revision == "commit"
    assert args.ctx == 4096
    assert args.chunk == 1024
    assert args.workers == 1
    assert args.output_dir == "./custom"
    assert args.no_validation is True
    assert args.no_resume is True


def test_info_local_hf_prints_summary_without_output_or_compiler(
    tmp_path: Path,
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    code = cli.main(["--info", str(hf_dir)])
    captured = capsys.readouterr()

    assert code == 0
    assert "max_position_embeddings: 32768" in captured.out
    assert "ctx: 8192" in captured.out
    assert "prefill_chunk: 2048" in captured.out
    assert "history_kv: True" in captured.out
    assert "block_kv_0" in captured.out
    assert "decode_block" in captured.out
    assert "Memory estimate" in captured.out
    assert not (tmp_path / "out").exists()
    assert "tpu_mlir" not in sys.modules


def test_download_local_hf_is_network_free(
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(hf_dir.parent)
    code = cli.main(["--download", str(hf_dir)])
    captured = capsys.readouterr()

    assert code == 0
    assert "no network access was required" in captured.out
    assert "config.json: sha256:" in captured.out
    assert "tpu_mlir" not in sys.modules
    assert not (hf_dir.parent / "out").exists()


def test_convert_only_options_parse() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "--convert",
            "source",
            "--reference",
            "ref.bmodel",
            "--require-numeric",
            "--validate-nets",
            "--keep-intermediates",
            "--numeric-backend",
            "sim",
            "--ds4",
            "/opt/ds4",
        ]
    )
    assert args.reference == "ref.bmodel"
    assert args.require_numeric is True
    assert args.validate_nets is True
    assert args.keep_intermediates is True
    assert args.numeric_backend == "sim"
    assert args.ds4 == "/opt/ds4"


def test_convert_only_options_are_rejected_in_info_and_download(
    hf_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli.main(["--info", str(hf_dir), "--reference", "ref.bmodel"])
    captured = capsys.readouterr()
    assert code == 2
    assert "--reference only applies to conversion" in captured.err

    code = cli.main(["--download", str(hf_dir), "--require-numeric"])
    captured = capsys.readouterr()
    assert code == 2
    assert "--require-numeric only applies to conversion" in captured.err


def test_info_and_download_do_not_import_compiler_subpackage(
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in list(sys.modules):
        if name == "bmodel_tools.compiler" or name.startswith("bmodel_tools.compiler."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    assert cli.main(["--info", str(hf_dir)]) == 0
    assert "bmodel_tools.compiler" not in sys.modules
    assert cli.main(["--download", str(hf_dir)]) == 0
    assert "bmodel_tools.compiler" not in sys.modules
    capsys.readouterr()


def test_bmodel_compare_is_a_separate_helper_not_a_fourth_mode() -> None:
    from bmodel_tools.compare_cli import build_parser

    compare_parser = build_parser()
    args = compare_parser.parse_args(["--target", "model.bmodel", "--reference", "ref.bmodel"])
    assert args.target == "model.bmodel"
    assert args.reference == "ref.bmodel"

    tools_parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc:
        tools_parser.parse_args(["--target", "model.bmodel", "source"])
    assert exc.value.code == 2


def test_bmodel_compare_requires_a_reference(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from bmodel_tools import compare_cli

    target = tmp_path / "model.bmodel"
    target.write_bytes(b"target")
    code = compare_cli.main(["--target", str(target)])
    captured = capsys.readouterr()
    assert code == 2
    assert "reference bmodel is required" in captured.err
