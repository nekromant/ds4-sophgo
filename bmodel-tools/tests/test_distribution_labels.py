from __future__ import annotations

from pathlib import Path

import pytest
from distribution_fixture import BASELINE_REPO, MINI_REPO, publish_fixture, write_artifact_fixture

from bmodel_tools.distribution import model_card, publish
from bmodel_tools.distribution.errors import DistributionValidationError


def _staged_cards(tmp_path: Path):
    baseline_fixture = write_artifact_fixture(tmp_path / "baseline-src")
    baseline_staging, baseline_distribution = publish_fixture(
        baseline_fixture, tmp_path / "baseline-stage", repo_id=BASELINE_REPO
    )
    mini_fixture = write_artifact_fixture(tmp_path / "mini-src", kind="converter_proof")
    mini_staging, mini_distribution = publish_fixture(
        mini_fixture, tmp_path / "mini-stage", repo_id=MINI_REPO
    )
    return (
        baseline_fixture,
        baseline_staging,
        baseline_distribution,
        mini_fixture,
        mini_staging,
        mini_distribution,
    )


def test_baseline_card_is_honest_and_not_qwen4(tmp_path: Path) -> None:
    (
        fixture,
        staging,
        distribution,
        _mini_fixture,
        _mini_staging,
        _mini_distribution,
    ) = _staged_cards(tmp_path)
    card = (staging / "README.md").read_text(encoding="utf-8")
    assert "public analogue baseline, not Qwen4" in card
    assert "not the target model" in card
    assert "93" in card
    assert "cv84x6" in card
    assert "ctx=8192" in card.lower() or "`8192`" in card
    assert "qwen3_5_moe" in card
    assert "w4bf16" in card
    assert "32K/256K" in card or "32768" in card
    assert "not_available" in card
    assert "61.67 GiB" in card
    assert ">=160 GiB" in card
    assert distribution["labels"]["is_target_model"] is False
    assert distribution["labels"]["is_full_qwen4"] is False


def test_mini_card_is_honest_and_not_35b(tmp_path: Path) -> None:
    (
        _baseline_fixture,
        _baseline_staging,
        _baseline_distribution,
        fixture,
        staging,
        distribution,
    ) = _staged_cards(tmp_path)
    card = (staging / "README.md").read_text(encoding="utf-8")
    assert "converter proof" in card.lower()
    assert "not 35B quality" in card
    assert "not the target model" in card
    assert "14" in card
    assert "ctx=128" in card.lower() or "`128`" in card
    assert "synthetic mini Qwen4 fixture" in card
    assert "not the Swift" in card
    assert "QSA" in card
    assert "MTP" in card
    assert "PLE" in card
    assert "40,960,917,504-byte PLE table is external" in card
    assert "not_available" in card
    assert distribution["labels"]["qsa"] == "dense_fallback"
    assert distribution["labels"]["mtp"] == "deferred"
    assert distribution["labels"]["ple_table"] == "external_not_included"
    assert distribution["labels"]["numeric_parity"] == "skipped"


def test_baseline_cannot_be_labeled_target_or_qwen4(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    args = publish.build_parser().parse_args(
        [
            "--input",
            str(fixture.root),
            "--repo-id",
            BASELINE_REPO,
            "--kind",
            "target_model",
            "--staging",
            str(tmp_path / "stage"),
        ]
    )
    with pytest.raises(DistributionValidationError, match="Qwen4"):
        publish.run_publish(args)

    distribution = {
        "kind": "public_analogue_baseline",
        "artifact": {
            "architecture": "qwen4_moe",
            "model_name": "Qwen4 target",
            "nets": 95,
            "ctx": 8192,
        },
        "labels": {
            "is_target_model": False,
            "is_full_qwen4": False,
            "runtime_execution": "not_implemented",
            "numeric_parity": "skipped",
            "qsa": "dense_fallback",
            "mtp": "deferred",
            "ple_table": "external_not_included",
            "full_qwen4_8k": "not_available",
        },
    }
    with pytest.raises(DistributionValidationError, match="looks like Qwen4"):
        model_card.validate_distribution_labels(distribution)


def test_mini_proof_cannot_be_target_model(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src", kind="converter_proof")
    args = publish.build_parser().parse_args(
        [
            "--input",
            str(fixture.root),
            "--repo-id",
            MINI_REPO,
            "--kind",
            "target_model",
            "--staging",
            str(tmp_path / "stage"),
        ]
    )
    with pytest.raises(DistributionValidationError, match="ctx=8192"):
        publish.run_publish(args)


def test_numeric_parity_cannot_be_claimed_when_comparison_skipped(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging, distribution = publish_fixture(fixture, tmp_path / "stage")
    labels = dict(distribution["labels"])
    labels["numeric_parity"] = "pass"
    with pytest.raises(DistributionValidationError, match="numeric_parity"):
        model_card.validate_labels(
            distribution["kind"], fixture.manifest, fixture.comparison, labels
        )

    card = (staging / "README.md").read_text(encoding="utf-8")
    tampered = card.replace("Numeric parity/KLD: **skipped**", "Numeric parity: **pass**")
    assert tampered != card
    with pytest.raises(DistributionValidationError, match="numeric parity"):
        model_card.validate_card_text(
            tampered,
            kind="public_analogue_baseline",
            labels=distribution["labels"],
            comparison=fixture.comparison,
        )


def test_mini_card_refuses_to_drop_the_not_35b_statement(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src", kind="converter_proof")
    staging, distribution = publish_fixture(fixture, tmp_path / "stage")
    card = (staging / "README.md").read_text(encoding="utf-8")
    tampered = card.replace("not 35B quality", "35B quality")
    with pytest.raises(DistributionValidationError, match="not 35B quality"):
        model_card.validate_card_text(
            tampered,
            kind="converter_proof",
            labels=distribution["labels"],
            comparison=fixture.comparison,
        )


def test_distribution_keeps_full_qwen4_gap_block(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging, distribution = publish_fixture(fixture, tmp_path / "stage")
    gap = distribution["target_gap"]["full_qwen4_8k"]
    assert gap["status"] == "not_available"
    assert "61.67 GiB" in gap["reason"]
    assert ">=32 GiB" in gap["reason"]
    assert "95 nets" in gap["required"]
    assert "full_qwen4_8k" in distribution["target_gap"]
    card = (staging / "README.md").read_text(encoding="utf-8")
    assert "Full Qwen4 8K status" in card
    assert "not_available" in card


def test_notice_records_licenses_and_pending_converter_license(tmp_path: Path) -> None:
    fixture = write_artifact_fixture(tmp_path / "src")
    staging, distribution = publish_fixture(fixture, tmp_path / "stage")
    notice = (staging / "NOTICE").read_text(encoding="utf-8")
    assert "Apache-2.0" in notice
    assert "BSD-2-Clause" in notice
    assert "libsophon" in notice
    assert "license is still pending" in notice
    assert "Redistribution approval is still required" in notice
    license_text = (staging / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text
    assert distribution["publication"]["license_approval"] == "pending"
