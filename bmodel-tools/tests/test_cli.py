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
