from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from distribution_fixture import BASELINE_REPO, publish_fixture, write_artifact_fixture

from bmodel_tools.distribution import package, publish
from bmodel_tools.distribution.errors import (
    DistributionStagingError,
    DistributionUploadError,
)


class FakeHfApi:
    def __init__(self, *, repo_exists: bool = True) -> None:
        self.repo_exists = repo_exists
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_repo(self, **kwargs: Any) -> None:
        self.calls.append(("create_repo", kwargs))

    def repo_info(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("repo_info", kwargs))
        if not self.repo_exists:
            raise RuntimeError("repository not found")
        return {"id": kwargs.get("repo_id")}

    def upload_folder(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(("upload_folder", kwargs))
        return SimpleNamespace(oid="commit-abc123")


def _args(root: Path, staging: Path, *extra: str) -> Any:
    return publish.build_parser().parse_args(
        [
            "--input",
            str(root),
            "--repo-id",
            BASELINE_REPO,
            "--kind",
            "public_analogue_baseline",
            "--staging",
            str(staging),
            *extra,
        ]
    )


def test_dry_run_makes_no_hf_call_and_reads_no_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    called = False

    def factory() -> FakeHfApi:
        nonlocal called
        called = True
        raise AssertionError("HF API must not be loaded in dry-run")

    monkeypatch.setattr(
        publish,
        "_resolve_token",
        lambda _args: (_ for _ in ()).throw(AssertionError("token read")),
    )
    code = publish.run_publish(
        _args(fixture.root, tmp_path / "stage"), hf_api_factory=factory
    )
    captured = capsys.readouterr()
    assert code == 0
    assert called is False
    assert "No Hugging Face API call was made; no token was read." in captured.out
    assert (tmp_path / "stage" / "distribution.json").is_file()


def test_no_upload_flag_never_calls_fake_api(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    fake = FakeHfApi()
    code = publish.run_publish(
        _args(fixture.root, tmp_path / "stage"), hf_api_factory=lambda: fake
    )
    assert code == 0
    assert fake.calls == []


def test_upload_requires_approval_note(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    fake = FakeHfApi()
    args = _args(
        fixture.root,
        tmp_path / "stage",
        "--upload",
        "--token",
        "secret-token",
    )
    with pytest.raises(DistributionUploadError, match="approve-license"):
        publish.run_publish(args, hf_api_factory=lambda: fake)
    assert fake.calls == []
    assert not (tmp_path / "stage").exists()


def test_upload_requires_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    fake = FakeHfApi()
    args = _args(
        fixture.root,
        tmp_path / "stage",
        "--upload",
        "--approve-license",
        "approved by operator",
    )
    with pytest.raises(DistributionUploadError, match="HF token"):
        publish.run_publish(args, hf_api_factory=lambda: fake)
    assert fake.calls == []


def test_explicit_upload_calls_one_folder_upload_and_never_logs_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    fake = FakeHfApi()
    token = "supersecret-token-value"
    args = _args(
        fixture.root,
        tmp_path / "stage",
        "--upload",
        "--approve-license",
        "approved by operator",
        "--create-repo",
        "--token",
        token,
        "--revision",
        "v1",
    )
    code = publish.run_publish(args, hf_api_factory=lambda: fake)
    captured = capsys.readouterr()
    assert code == 0
    names = [name for name, _kwargs in fake.calls]
    assert names == ["create_repo", "upload_folder"]
    upload = fake.calls[-1][1]
    assert upload["repo_id"] == BASELINE_REPO
    assert upload["revision"] == "v1"
    assert upload["folder_path"] == str(tmp_path / "stage")
    assert upload["repo_type"] == "model"
    assert token not in captured.out
    assert token not in captured.err
    distribution = json.loads(
        (tmp_path / "stage" / "distribution.json").read_text(encoding="utf-8")
    )
    assert distribution["publication"]["license_approval"] == "approved"
    assert distribution["publication"]["approval_note"] == "approved by operator"
    card = (tmp_path / "stage" / "README.md").read_text(encoding="utf-8")
    assert "approved by operator" in card
    package.verify_staged_tree(tmp_path / "stage", distribution, require_complete=True)
    assert "commit-abc123" in captured.out


def test_upload_without_create_repo_fails_closed_when_repo_is_absent(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    fake = FakeHfApi(repo_exists=False)
    args = _args(
        fixture.root,
        tmp_path / "stage",
        "--upload",
        "--approve-license",
        "approved by operator",
        "--token",
        "token",
    )
    with pytest.raises(DistributionUploadError, match="absent or not accessible"):
        publish.run_publish(args, hf_api_factory=lambda: fake)
    assert [name for name, _kwargs in fake.calls] == ["repo_info"]


def test_upload_without_create_repo_uses_existing_repo(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    fake = FakeHfApi(repo_exists=True)
    args = _args(
        fixture.root,
        tmp_path / "stage",
        "--upload",
        "--approve-license",
        "approved by operator",
        "--token",
        "token",
    )
    assert publish.run_publish(args, hf_api_factory=lambda: fake) == 0
    assert [name for name, _kwargs in fake.calls] == ["repo_info", "upload_folder"]


def test_staging_is_idempotent_and_force_replaces_only_the_staging_tree(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging = tmp_path / "stage"
    publish_fixture(fixture, staging)
    first = (staging / "README.md").read_bytes()
    publish_fixture(fixture, staging)
    assert (staging / "README.md").read_bytes() == first

    (staging / "config" / "config.json").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(DistributionStagingError, match="different content"):
        publish.run_publish(_args(fixture.root, staging))
    assert (staging / "config" / "config.json").read_text(encoding="utf-8") == "tampered\n"

    publish.run_publish(_args(fixture.root, staging, "--force"))
    assert (staging / "config" / "config.json").read_text(encoding="utf-8") != "tampered\n"
    assert (fixture.root / "model.bmodel").is_file()
