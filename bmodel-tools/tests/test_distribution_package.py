from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from distribution_fixture import (
    BASELINE_REPO,
    publish_fixture,
    write_artifact_fixture,
)

from bmodel_tools.distribution import package, publish
from bmodel_tools.distribution.errors import DistributionValidationError


def _args(root: Path, staging: Path, *extra: str, kind: str = "public_analogue_baseline"):
    argv = [
        "--input",
        str(root),
        "--repo-id",
        BASELINE_REPO,
        "--kind",
        kind,
        "--staging",
        str(staging),
        *extra,
    ]
    return publish.build_parser().parse_args(argv)


def test_contract_sets_are_explicit() -> None:
    assert package.KINDS == (
        "public_analogue_baseline",
        "converter_proof",
        "target_model",
    )
    assert set(package.REQUIRED_SOURCE_FILES) == {
        "model.bmodel",
        "tokenizer.gguf",
        "manifest.json",
        "comparison.json",
    }
    assert set(package.OPTIONAL_SOURCE_FILES) == {
        "state.json",
        "logs/model_tool_info.txt",
        "logs/ds4_inspect.txt",
    }
    for forbidden in ("layers", "tree", "combine-tmp"):
        assert forbidden in package.FORBIDDEN_DIR_NAMES
    for suffix in (".safetensors", ".mlir", ".npz"):
        assert suffix in package.FORBIDDEN_SUFFIXES


def test_dry_run_stages_required_optional_and_generated_files(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging, distribution = publish_fixture(fixture, tmp_path / "stage")

    expected = {
        "model.bmodel",
        "tokenizer.gguf",
        "manifest.json",
        "comparison.json",
        "README.md",
        "LICENSE",
        "NOTICE",
        "distribution.json",
        "CHECKSUMS.sha256",
        "state.json",
        "config/config.json",
        "config/tokenizer.json",
        "logs/model_tool_info.txt",
        "logs/ds4_inspect.txt",
    }
    present = {
        path.relative_to(staging).as_posix()
        for path in staging.rglob("*")
        if path.is_file()
    }
    assert present == expected
    assert distribution["artifact"]["nets"] == 93
    assert distribution["artifact"]["bmodel"]["sha256"] == fixture.bmodel_sha256
    assert distribution["kind"] == "public_analogue_baseline"
    assert distribution["labels"]["is_target_model"] is False
    assert distribution["labels"]["is_full_qwen4"] is False
    assert distribution["target_gap"]["full_qwen4_8k"]["status"] == "not_available"
    assert distribution["publication"]["license_approval"] == "pending"
    paths = {record["path"] for record in distribution["files"]}
    assert "distribution.json" not in paths
    assert "CHECKSUMS.sha256" not in paths
    assert "model.bmodel" in paths


def test_checkums_are_sha256sum_compatible_and_cover_distribution(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging, _ = publish_fixture(fixture, tmp_path / "stage")
    completed = subprocess.run(
        ["sha256sum", "-c", "CHECKSUMS.sha256"],
        cwd=staging,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    entries = package.parse_checksums((staging / "CHECKSUMS.sha256").read_text(encoding="utf-8"))
    listed = {path for path, _digest in entries}
    assert "distribution.json" in listed
    assert "CHECKSUMS.sha256" not in listed
    assert "model.bmodel" in listed


def test_missing_required_artifact_is_named(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    (fixture.root / "tokenizer.gguf").unlink()
    with pytest.raises(DistributionValidationError, match="tokenizer.gguf"):
        publish.run_publish(_args(fixture.root, tmp_path / "stage"))


def test_forbidden_layers_directory_is_refused(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    (fixture.root / "layers").mkdir()
    (fixture.root / "layers" / "top.bmodel").write_bytes(b"scratch")
    with pytest.raises(DistributionValidationError, match="layers"):
        publish.run_publish(_args(fixture.root, tmp_path / "stage"))


def test_forbidden_safetensors_and_per_net_bmodel_are_refused(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    (fixture.root / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    with pytest.raises(DistributionValidationError, match="safetensors"):
        publish.run_publish(_args(fixture.root, tmp_path / "stage"))

    (fixture.root / "model-00001-of-00001.safetensors").unlink()
    (fixture.root / "block_0").mkdir()
    (fixture.root / "block_0" / "block_0.bmodel").write_bytes(b"per-net")
    with pytest.raises(DistributionValidationError, match="block_0.bmodel"):
        publish.run_publish(_args(fixture.root, tmp_path / "stage"))


def test_hash_mismatch_is_refused_before_complete_staging(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    wrong = "sha256:" + "0" * 64
    with pytest.raises(DistributionValidationError, match="expect-bmodel-sha256"):
        publish.run_publish(
            _args(fixture.root, tmp_path / "stage", "--expect-bmodel-sha256", wrong)
        )
    assert not (tmp_path / "stage" / "distribution.json").exists()


def test_deterministic_distribution_and_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    monkeypatch.setattr(package, "utc_now", lambda: "2026-12-28T00:00:00+00:00")
    staging = tmp_path / "stage"
    publish_fixture(fixture, staging)
    first_distribution = (staging / "distribution.json").read_bytes()
    first_checksums = (staging / "CHECKSUMS.sha256").read_bytes()
    publish_fixture(fixture, staging)
    assert (staging / "distribution.json").read_bytes() == first_distribution
    assert (staging / "CHECKSUMS.sha256").read_bytes() == first_checksums
    text = first_distribution.decode("utf-8")
    assert text == package.stable_json_text(json.loads(text))
    assert not list(staging.rglob("*.tmp"))


def test_atomic_generated_files_leave_no_temp_files(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging, _ = publish_fixture(fixture, tmp_path / "stage")
    assert not list(staging.rglob("*.tmp"))
    assert (staging / "README.md").read_text(encoding="utf-8").startswith("# ")


def test_optional_state_and_logs_may_be_absent(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    (fixture.root / "state.json").unlink()
    shutil.rmtree(fixture.root / "logs")
    staging, distribution = publish_fixture(fixture, tmp_path / "stage")
    paths = {record["path"] for record in distribution["files"]}
    assert "state.json" not in paths
    assert "logs/model_tool_info.txt" not in paths
    assert (staging / "model.bmodel").is_file()


def test_print_plan_writes_no_staging_tree(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging = tmp_path / "stage"
    code = publish.run_publish(_args(fixture.root, staging, "--print-plan"))
    assert code == 0
    assert not staging.exists()


def test_dry_run_does_not_mutate_source_output(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")

    def snapshot() -> dict[str, tuple[int, str]]:
        return {
            path.relative_to(fixture.root).as_posix(): (
                path.stat().st_size,
                package.sha256_file(path),
            )
            for path in fixture.root.rglob("*")
            if path.is_file()
        }

    before = snapshot()
    publish_fixture(fixture, tmp_path / "stage")
    assert snapshot() == before
