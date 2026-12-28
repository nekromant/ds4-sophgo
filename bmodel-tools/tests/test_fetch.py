from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from distribution_fixture import publish_fixture, write_artifact_fixture

from bmodel_tools.distribution import fetch, package
from bmodel_tools.distribution.errors import DistributionValidationError


class FakeHuggingFace:
    def __init__(self, metadata_dir: Path, snapshot_dir: Path) -> None:
        self.metadata_dir = metadata_dir
        self.snapshot_dir = snapshot_dir
        self.downloads: list[tuple[str, str, str]] = []
        self.snapshots: list[tuple[str, str, tuple[str, ...]]] = []

    def hf_hub_download(self, repo_id: str, filename: str, revision: str) -> Path:
        self.downloads.append((repo_id, filename, revision))
        return self.metadata_dir / filename

    def snapshot_download(
        self, repo_id: str, revision: str, allow_patterns: tuple[str, ...]
    ) -> Path:
        self.snapshots.append((repo_id, revision, tuple(allow_patterns)))
        return self.snapshot_dir


class ExplodingClient:
    def hf_hub_download(self, *_args: Any, **_kwargs: Any) -> Path:
        raise AssertionError("offline --from-dir must not call hf_hub_download")

    def snapshot_download(self, *_args: Any, **_kwargs: Any) -> Path:
        raise AssertionError("offline --from-dir must not call snapshot_download")


def _staged(tmp_path: Path) -> Path:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging, _distribution = publish_fixture(fixture, tmp_path / "stage")
    return staging


def _json_result(captured: str) -> dict[str, Any]:
    start = captured.rfind("\n{")
    if start < 0:
        start = captured.find("{")
    else:
        start += 1
    assert start >= 0, captured
    return json.loads(captured[start:])


def test_offline_from_dir_verifies_and_prints_ds4_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    staging = _staged(tmp_path)
    args = fetch.build_parser().parse_args(
        ["--from-dir", str(staging), "--json"]
    )
    code = fetch.run_fetch(args, client=ExplodingClient())
    result = _json_result(capsys.readouterr().out)
    assert code == 0
    assert result["status"] == "verified"
    assert result["directory"] == str(staging)
    assert "ds4 -m" in result["ds4_command"]
    assert "--tpu" in result["ds4_command"]
    assert "--inspect" in result["ds4_command"]
    assert result["verified_hashes"]["bmodel"].startswith("sha256:")
    assert any("TPU executor is not implemented" in warning for warning in result["warnings"])
    assert any("config/" in warning for warning in result["warnings"])
    assert any("compatible tokenizer GGUF" in warning for warning in result["warnings"])


def test_network_fetch_uses_metadata_first_then_expected_snapshot_patterns(
    tmp_path: Path,
) -> None:
    staging = _staged(tmp_path)
    fake = FakeHuggingFace(staging, staging)
    args = fetch.build_parser().parse_args(
        ["example/repo", "--revision", "v1", "--json"]
    )
    code = fetch.run_fetch(args, client=fake)
    assert code == 0
    assert [item[1] for item in fake.downloads] == [
        "distribution.json",
        "CHECKSUMS.sha256",
        "README.md",
    ]
    assert all(item[2] == "v1" for item in fake.downloads)
    assert fake.snapshots == [
        ("example/repo", "v1", package.SNAPSHOT_ALLOW_PATTERNS)
    ]


def test_metadata_mislabel_is_rejected_before_snapshot_download(
    tmp_path: Path,
) -> None:
    staging = _staged(tmp_path)
    distribution = json.loads((staging / "distribution.json").read_text(encoding="utf-8"))
    distribution["labels"]["is_target_model"] = True
    distribution["labels"]["is_full_qwen4"] = True
    (staging / "distribution.json").write_text(
        package.stable_json_text(distribution), encoding="utf-8"
    )
    fake = FakeHuggingFace(staging, staging)
    args = fetch.build_parser().parse_args(["example/repo"])
    with pytest.raises(DistributionValidationError, match="is_target_model"):
        fetch.run_fetch(args, client=fake)
    assert fake.snapshots == []


def test_unknown_kind_or_missing_labels_are_rejected_before_large_download(
    tmp_path: Path,
) -> None:
    staging = _staged(tmp_path)
    distribution = json.loads((staging / "distribution.json").read_text(encoding="utf-8"))
    distribution["kind"] = "not_a_kind"
    (staging / "distribution.json").write_text(
        package.stable_json_text(distribution), encoding="utf-8"
    )
    fake = FakeHuggingFace(staging, staging)
    with pytest.raises(DistributionValidationError, match="unknown value"):
        fetch.run_fetch(fetch.build_parser().parse_args(["example/repo"]), client=fake)
    assert fake.snapshots == []


def test_missing_file_fails_without_partial_flag(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    (staging / "tokenizer.gguf").unlink()
    with pytest.raises(DistributionValidationError, match="tokenizer.gguf"):
        fetch.run_fetch(
            fetch.build_parser().parse_args(["--from-dir", str(staging)])
        )


def test_truncated_bmodel_reports_expected_and_actual_bytes(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    (staging / "model.bmodel").write_bytes(b"short")
    with pytest.raises(DistributionValidationError, match=r"expected 17, actual 5"):
        fetch.run_fetch(
            fetch.build_parser().parse_args(["--from-dir", str(staging)])
        )


def test_lfs_pointer_is_rejected(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    (staging / "model.bmodel").write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0000\nsize 17\n",
        encoding="utf-8",
    )
    with pytest.raises(DistributionValidationError, match="Git-LFS pointer"):
        fetch.run_fetch(
            fetch.build_parser().parse_args(["--from-dir", str(staging)])
        )


def test_tampered_distribution_artifact_hash_is_rejected(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    distribution = json.loads((staging / "distribution.json").read_text(encoding="utf-8"))
    distribution["artifact"]["bmodel"]["sha256"] = "sha256:" + "0" * 64
    (staging / "distribution.json").write_text(
        package.stable_json_text(distribution), encoding="utf-8"
    )
    with pytest.raises(DistributionValidationError, match="SHA-256 mismatch"):
        fetch.run_fetch(
            fetch.build_parser().parse_args(["--from-dir", str(staging)])
        )


def test_local_dir_stages_read_only_snapshot_and_uses_it_for_ds4(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    staging = _staged(tmp_path)
    local_dir = tmp_path / "local"
    args = fetch.build_parser().parse_args(
        ["--from-dir", str(staging), "--local-dir", str(local_dir), "--json"]
    )
    assert fetch.run_fetch(args) == 0
    result = _json_result(capsys.readouterr().out)
    assert (local_dir / "model.bmodel").is_file()
    assert (local_dir / "CHECKSUMS.sha256").is_file()
    assert result["directory"] == str(local_dir)
    assert result["ds4_command"].startswith(f"ds4 -m {local_dir}")
    assert (staging / "model.bmodel").is_file()


def test_verify_only_does_not_create_local_dir(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    local_dir = tmp_path / "local"
    code = fetch.run_fetch(
        fetch.build_parser().parse_args(
            ["--from-dir", str(staging), "--local-dir", str(local_dir), "--verify-only"]
        )
    )
    assert code == 0
    assert not local_dir.exists()


def test_ds4_gguf_overrides_printed_tokenizer(tmp_path: Path) -> None:
    staging = _staged(tmp_path)
    external = tmp_path / "authoritative.gguf"
    external.write_bytes(b"GGUF external")
    args = fetch.build_parser().parse_args(
        [
            "--from-dir",
            str(staging),
            "--ds4-gguf",
            str(external),
            "--json",
        ]
    )
    summary = _run_and_capture(args)
    assert summary["ds4_command"].startswith(f"ds4 -m {external}")
    assert str(staging / "tokenizer.gguf") not in summary["ds4_command"]


def _run_and_capture(args: Any) -> dict[str, Any]:
    import io
    from contextlib import redirect_stdout

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = fetch.run_fetch(args)
    assert code == 0
    return _json_result(buffer.getvalue())


def test_allow_partial_metadata_only_exits_two_without_ds4_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    staging = _staged(tmp_path)
    partial = tmp_path / "partial"
    shutil.copytree(staging, partial)
    (partial / "model.bmodel").unlink()
    (partial / "tokenizer.gguf").unlink()
    args = fetch.build_parser().parse_args(
        ["--from-dir", str(partial), "--allow-partial", "--json"]
    )
    code = fetch.run_fetch(args)
    result = _json_result(capsys.readouterr().out)
    assert code == 2
    assert result["status"] == "partial"
    assert result["ds4_command"] is None
    assert "model.bmodel" in result["missing"]
    assert "tokenizer.gguf" in result["missing"]


def test_allow_partial_never_reports_a_complete_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    staging = _staged(tmp_path)
    args = fetch.build_parser().parse_args(
        ["--from-dir", str(staging), "--allow-partial", "--json"]
    )
    code = fetch.run_fetch(args)
    result = _json_result(capsys.readouterr().out)
    assert code == 2
    assert result["status"] == "partial"
    assert result["ds4_command"] is None
