from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from distribution_fixture import publish_fixture, write_artifact_fixture

from bmodel_tools.distribution import fetch, package, publish

RUN_LOCAL = os.environ.get("BMODEL_TOOLS_RUN_DISTRIBUTION_INTEGRATION") == "1"
RUN_REAL = os.environ.get("BMODEL_TOOLS_RUN_REAL_PUBLISH") == "1"


class LocalFakeHub:
    def __init__(self, snapshot: Path) -> None:
        self.snapshot = snapshot
        self.calls: list[str] = []

    def hf_hub_download(self, repo_id: str, filename: str, revision: str) -> Path:
        self.calls.append(f"download:{repo_id}:{filename}:{revision}")
        return self.snapshot / filename

    def snapshot_download(
        self, repo_id: str, revision: str, allow_patterns: tuple[str, ...]
    ) -> Path:
        self.calls.append(f"snapshot:{repo_id}:{revision}:{len(allow_patterns)}")
        return self.snapshot


@pytest.mark.integration
def test_local_fake_hf_repo_round_trip(tmp_path: Path) -> None:
    if not RUN_LOCAL:
        pytest.skip(
            "set BMODEL_TOOLS_RUN_DISTRIBUTION_INTEGRATION=1 for the local fake HF "
            "round trip"
        )
    fixture = write_artifact_fixture(tmp_path / "src", kind="converter_proof")
    staging, distribution = publish_fixture(fixture, tmp_path / "stage")
    fake = LocalFakeHub(staging)
    args = fetch.build_parser().parse_args(["example/repo", "--json"])
    code = fetch.run_fetch(args, client=fake)
    assert code == 0
    assert distribution["artifact"]["nets"] == 14
    assert fake.calls[0].startswith("download:example/repo:distribution.json")
    assert fake.calls[-1].startswith("snapshot:example/repo")


@pytest.mark.integration
def test_operator_gated_real_publish_fetch(tmp_path: Path) -> None:
    if not RUN_REAL:
        pytest.skip(
            "set BMODEL_TOOLS_RUN_REAL_PUBLISH=1 with an explicit input/repo/token/approval "
            "for an operator-gated real publish; never part of CI"
        )
    input_dir = os.environ.get("BMODEL_TOOLS_REAL_PUBLISH_INPUT")
    repo_id = os.environ.get("BMODEL_TOOLS_REAL_PUBLISH_REPO")
    approval = os.environ.get("BMODEL_TOOLS_REAL_PUBLISH_APPROVAL")
    if not input_dir or not repo_id or not approval:
        pytest.skip("real publish env is incomplete")
    args: Any = publish.build_parser().parse_args(
        [
            "--input",
            input_dir,
            "--repo-id",
            repo_id,
            "--kind",
            os.environ.get("BMODEL_TOOLS_REAL_PUBLISH_KIND", "public_analogue_baseline"),
            "--staging",
            str(tmp_path / "staging"),
            "--upload",
            "--approve-license",
            approval,
        ]
    )
    assert publish.run_publish(args) == 0
    fetch_args = fetch.build_parser().parse_args([repo_id, "--local-dir", str(tmp_path / "fetch")])
    assert fetch.run_fetch(fetch_args) == 0


@pytest.mark.integration
def test_full_qwen4_target_is_not_faked(tmp_path: Path) -> None:
    if not RUN_LOCAL:
        pytest.skip("local distribution integration opt-in required")
    fixture = write_artifact_fixture(tmp_path / "src")
    distribution = package.build_distribution(
        kind="public_analogue_baseline",
        hf_repo="example/baseline",
        created_at="2026-12-28T00:00:00+00:00",
        facts={
            "bmodel": {"path": "model.bmodel", "bytes": 1, "sha256": "sha256:" + "0" * 64},
            "tokenizer_gguf": {
                "path": "tokenizer.gguf",
                "bytes": 1,
                "sha256": "sha256:" + "1" * 64,
            },
            "manifest": {
                "path": "manifest.json",
                "bytes": 1,
                "sha256": "sha256:" + "2" * 64,
            },
            "comparison": {
                "path": "comparison.json",
                "bytes": 1,
                "sha256": "sha256:" + "3" * 64,
            },
            "nets": 93,
            "roles": {"prefill_block": 40},
            "ctx": 8192,
            "chunk": 2048,
            "chip": "cv84x6",
            "architecture": "qwen3_5_moe",
            "compile": {},
        },
        manifest=fixture.manifest,
        labels={
            "is_target_model": False,
            "is_full_qwen4": False,
            "runtime_execution": "not_implemented",
            "numeric_parity": "skipped",
            "qsa": "not_applicable",
            "mtp": "not_applicable",
            "ple_table": "not_applicable",
            "full_qwen4_8k": "not_available",
        },
        source_repo="local",
        model_name="baseline",
        approval_note=None,
        files=[],
    )
    assert distribution["target_gap"]["full_qwen4_8k"]["status"] == "not_available"
