"""Model card, NOTICE, license, and honest-label gates."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .errors import DistributionValidationError
from .package import (
    FULL_QWEN4_REASON,
    LICENSE_FILENAME,
    NOTICE_FILENAME,
    artifact_is_qwen4,
    comparison_numeric_status,
    comparison_self_check,
)

QWEN36_FINETUNE = "hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled"
QWEN36_GPTQ = (
    "Sociopacific/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-Int4"
)
QWEN4_BASE = "Qwen/Qwen4-35B-A3B"
QWEN4_FINETUNE = "ukisai/Swift-Qwen4-35B-A3B"
QWEN4_GGUF = "antirez/qwen4-35b-a3b-gguf"

TARGET_ROLE_COUNTS = {
    "prefill_embedding": 1,
    "decode_embedding": 1,
    "prefill_ple": 1,
    "decode_ple": 1,
    "prefill_block": 40,
    "decode_block": 40,
    "prefill_history_block": 10,
    "lm_head": 1,
}

NUMERIC_SKIP_STATES = {"skipped", "error", "failed", "disabled", "not_claimed"}
NUMERIC_PASS_STATES = {"pass", "exact", "parity", "passing"}

_APACHE_LICENSE = Path(__file__).with_name("APACHE-2.0.txt")


def apache_license_text() -> str:
    try:
        return _APACHE_LICENSE.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - packaging defect, not user input
        raise DistributionValidationError(
            f"packaged Apache-2.0 license text is missing: {_APACHE_LICENSE}"
        ) from exc


def _role_counts(manifest: dict[str, Any]) -> dict[str, int]:
    roles: dict[str, int] = {}
    for entry in manifest.get("nets") or []:
        role = str(entry.get("role"))
        roles[role] = roles.get(role, 0) + 1
    return roles


def _check_roles(manifest: dict[str, Any], expected: dict[str, int], *, label: str) -> None:
    actual = _role_counts(manifest)
    for role, count in expected.items():
        if actual.get(role, 0) != count:
            raise DistributionValidationError(
                f"{label} requires {count} {role} nets, found {actual.get(role, 0)}"
            )
    unexpected = sorted(set(actual) - set(expected))
    if unexpected:
        raise DistributionValidationError(
            f"{label} has unexpected net roles: {', '.join(unexpected)}"
        )


def validate_target_artifact(
    manifest: dict[str, Any],
    comparison: dict[str, Any] | None,
) -> None:
    """Gate a Qwen4 target card on the real full inventory and self-check."""

    if not artifact_is_qwen4(manifest):
        raise DistributionValidationError(
            "target_model requires a Qwen4 artifact, not a Qwen3.6/public analogue"
        )
    policy = manifest.get("policy") or {}
    if policy.get("ctx") != 8192:
        raise DistributionValidationError(
            f"target_model requires ctx=8192, got {policy.get('ctx')!r}"
        )
    if policy.get("prefill_chunk") != 2048:
        raise DistributionValidationError(
            f"target_model requires chunk=2048, got {policy.get('prefill_chunk')!r}"
        )
    _check_roles(manifest, TARGET_ROLE_COUNTS, label="target_model")
    self_check = comparison_self_check(comparison, manifest)
    if self_check is None:
        raise DistributionValidationError(
            "target_model requires a passing Qwen4 plan self-check"
        )
    if self_check.get("status") != "pass":
        raise DistributionValidationError(
            "target_model requires plan_self_check.status='pass'"
        )
    expected_nets = self_check.get("expected_nets")
    if isinstance(expected_nets, int) and not isinstance(expected_nets, bool):
        if expected_nets != 95:
            raise DistributionValidationError(
                f"target_model requires expected_nets=95, got {expected_nets}"
            )


def build_labels(
    kind: str,
    manifest: dict[str, Any],
    comparison: dict[str, Any] | None,
) -> dict[str, Any]:
    qwen4 = artifact_is_qwen4(manifest)
    numeric = comparison_numeric_status(comparison, manifest)
    if numeric in NUMERIC_PASS_STATES:
        numeric_label = "pass"
    elif numeric in ("error",):
        numeric_label = "error"
    elif numeric in ("failed", "fail"):
        numeric_label = "failed"
    else:
        numeric_label = "skipped"

    if kind == "public_analogue_baseline":
        if qwen4:
            raise DistributionValidationError(
                "a public_analogue_baseline cannot be a Qwen4 artifact; refusing a "
                "Qwen3.6/public analogue artifact presented as Qwen4"
            )
        labels = {
            "is_target_model": False,
            "is_full_qwen4": False,
            "runtime_execution": "not_implemented",
            "numeric_parity": numeric_label,
            "qsa": "not_applicable",
            "mtp": "not_applicable",
            "ple_table": "not_applicable",
            "full_qwen4_8k": "not_available",
        }
    elif kind == "converter_proof":
        if not qwen4:
            raise DistributionValidationError(
                "converter_proof in M4 is a Qwen4 proof; a Qwen3.6 artifact must use "
                "public_analogue_baseline"
            )
        labels = {
            "is_target_model": False,
            "is_full_qwen4": False,
            "runtime_execution": "not_implemented",
            "numeric_parity": numeric_label,
            "qsa": "dense_fallback",
            "mtp": "deferred",
            "ple_table": "external_not_included",
            "full_qwen4_8k": "not_available",
        }
    elif kind == "target_model":
        validate_target_artifact(manifest, comparison)
        labels = {
            "is_target_model": True,
            "is_full_qwen4": True,
            "runtime_execution": "not_implemented",
            "numeric_parity": numeric_label,
            "qsa": "dense_fallback",
            "mtp": "deferred",
            "ple_table": "external_not_included",
            "full_qwen4_8k": "available",
        }
    else:
        raise DistributionValidationError(
            "kind must be public_analogue_baseline, converter_proof, or target_model"
        )
    return labels


def validate_labels(
    kind: str,
    manifest: dict[str, Any] | None,
    comparison: dict[str, Any] | None,
    labels: dict[str, Any],
) -> None:
    """Validate a card/distribution label block against the artifact identity."""

    if kind not in ("public_analogue_baseline", "converter_proof", "target_model"):
        raise DistributionValidationError(f"distribution kind has unknown value {kind!r}")
    if not isinstance(labels, dict):
        raise DistributionValidationError("labels must be an object")
    for key in (
        "is_target_model",
        "is_full_qwen4",
        "runtime_execution",
        "numeric_parity",
        "qsa",
        "mtp",
        "ple_table",
    ):
        if key not in labels:
            raise DistributionValidationError(f"labels is missing required field {key!r}")
    if labels["is_target_model"] is True and kind != "target_model":
        raise DistributionValidationError(
            f"{kind} cannot be labeled is_target_model=true"
        )
    if labels["is_full_qwen4"] is True and kind != "target_model":
        raise DistributionValidationError(f"{kind} cannot be labeled is_full_qwen4=true")
    if kind == "target_model" and labels["is_target_model"] is not True:
        raise DistributionValidationError("target_model requires is_target_model=true")
    if kind == "target_model" and labels["is_full_qwen4"] is not True:
        raise DistributionValidationError("target_model requires is_full_qwen4=true")
    if labels["runtime_execution"] != "not_implemented":
        raise DistributionValidationError(
            "runtime_execution must be 'not_implemented'; no TPU executor is claimed"
        )

    qwen4 = artifact_is_qwen4(manifest) if isinstance(manifest, dict) else None
    if kind == "public_analogue_baseline":
        if qwen4 is True:
            raise DistributionValidationError(
                "public_analogue_baseline cannot point at a Qwen4 manifest"
            )
        for key in ("qsa", "mtp", "ple_table"):
            if labels[key] != "not_applicable":
                raise DistributionValidationError(
                    f"public_analogue_baseline labels.{key} must be 'not_applicable'"
                )
    else:
        if qwen4 is False and kind == "converter_proof":
            raise DistributionValidationError(
                "converter_proof in M4 must be a Qwen4 artifact"
            )
        if labels["qsa"] != "dense_fallback":
            raise DistributionValidationError(
                "Qwen4 labels.qsa must record the dense_fallback approximation"
            )
        if labels["mtp"] != "deferred":
            raise DistributionValidationError("Qwen4 labels.mtp must record deferred MTP")
        if labels["ple_table"] != "external_not_included":
            raise DistributionValidationError(
                "Qwen4 labels.ple_table must record the external, not-included table"
            )
    if kind == "target_model" and isinstance(manifest, dict):
        validate_target_artifact(manifest, comparison)

    if kind in ("public_analogue_baseline", "converter_proof"):
        if labels.get("full_qwen4_8k") != "not_available":
            raise DistributionValidationError(
                f"{kind} must record full_qwen4_8k as not_available"
            )

    if isinstance(comparison, dict):
        numeric_actual = comparison_numeric_status(comparison, manifest)
        label = str(labels["numeric_parity"])
        if numeric_actual in NUMERIC_SKIP_STATES and label in NUMERIC_PASS_STATES:
            raise DistributionValidationError(
                "numeric_parity cannot claim a pass when comparison numeric status is "
                f"{numeric_actual}"
            )
        if numeric_actual == "error" and label != "error":
            raise DistributionValidationError(
                "numeric_parity must record error when comparison numeric status is error"
            )
        if numeric_actual in ("skipped", "disabled", "not_claimed") and label not in (
            "skipped",
            "error",
            "failed",
        ):
            raise DistributionValidationError(
                "numeric_parity must record skipped when comparison numeric status is "
                f"{numeric_actual}"
            )
        if numeric_actual == "pass" and label != "pass":
            raise DistributionValidationError(
                "numeric_parity must record pass when comparison numeric status is pass"
            )


def validate_distribution_labels(
    distribution: dict[str, Any],
    *,
    readme_text: str | None = None,
) -> None:
    """Label gate available before the large artifact is downloaded."""

    kind = distribution.get("kind")
    labels = distribution.get("labels")
    artifact = distribution.get("artifact") or {}
    if kind not in ("public_analogue_baseline", "converter_proof", "target_model"):
        raise DistributionValidationError(f"distribution kind has unknown value {kind!r}")
    if not isinstance(labels, dict):
        raise DistributionValidationError("distribution.json labels must be an object")
    architecture = str(artifact.get("architecture") or "").lower()
    model_name = str(artifact.get("model_name") or "").lower()
    qwen4_identity = "qwen4" in architecture or "qwen4" in model_name
    if kind == "public_analogue_baseline":
        if qwen4_identity:
            raise DistributionValidationError(
                "distribution kind is public_analogue_baseline but the artifact identity "
                "looks like Qwen4"
            )
        if labels.get("is_target_model") is not False or labels.get("is_full_qwen4") is not False:
            raise DistributionValidationError(
                "public_analogue_baseline labels must set is_target_model=false and "
                "is_full_qwen4=false"
            )
    if kind == "converter_proof":
        if labels.get("is_target_model") is not False:
            raise DistributionValidationError("converter_proof cannot be the target model")
        if labels.get("is_full_qwen4") is not False:
            raise DistributionValidationError("converter_proof cannot claim full Qwen4")
    if kind == "target_model":
        if labels.get("is_target_model") is not True or labels.get("is_full_qwen4") is not True:
            raise DistributionValidationError(
                "target_model labels must set is_target_model=true and is_full_qwen4=true"
            )
        if int(artifact.get("nets") or 0) != 95 or int(artifact.get("ctx") or 0) != 8192:
            raise DistributionValidationError(
                "target_model distribution must record 95 nets and ctx=8192"
            )
    if labels.get("runtime_execution") != "not_implemented":
        raise DistributionValidationError("runtime_execution must be 'not_implemented'")
    if kind in ("public_analogue_baseline", "converter_proof"):
        if labels.get("full_qwen4_8k") != "not_available":
            raise DistributionValidationError(
                f"{kind} must record full_qwen4_8k=not_available"
            )
    if readme_text is not None:
        validate_card_text(
            readme_text,
            kind=kind,
            labels=labels,
            comparison=None,
        )


def _format_bytes(value: int) -> str:
    return f"{value:,} bytes"


def _record_line(label: str, record: dict[str, Any]) -> str:
    return (
        f"| {label} | `{record.get('path')}` | {_format_bytes(int(record.get('bytes') or 0))} | "
        f"`{record.get('sha256')}` |"
    )


def _net_summary(manifest: dict[str, Any]) -> str:
    roles = _role_counts(manifest)
    if not roles:
        return "- No nets are recorded."
    lines = [
        f"- {count} × `{role}`" for role, count in sorted(roles.items())
    ]
    names = [str(entry.get("name")) for entry in manifest.get("nets") or []]
    if len(names) <= 20:
        lines.append("- Names: " + ", ".join(f"`{name}`" for name in names))
    return "\n".join(lines)


def _provenance_lines(distribution: dict[str, Any], manifest: dict[str, Any]) -> list[str]:
    provenance = distribution.get("provenance") or {}
    kind = distribution.get("kind")
    lines = [
        f"- Source identity: `{provenance.get('source_repo')}` "
        f"(revision `{provenance.get('source_revision')}`).",
        f"- Source quantization: `{provenance.get('source_quant')}`.",
        f"- Converter: `{(provenance.get('tool') or {}).get('name')} "
        f"{(provenance.get('tool') or {}).get('version')}`.",
        f"- Python: `{provenance.get('python')}`; tpu_mlir: `{provenance.get('tpu_mlir')}`.",
        f"- Combine mode: `{provenance.get('combine_mode')}`.",
    ]
    if kind == "public_analogue_baseline":
        lines.append(
            f"- Public analogue source identity: `{QWEN36_GPTQ}` (six shards, group 128, "
            "symmetric per its HF metadata). The manifest source.id was a local tree for "
            "this conversion; its shard hashes are authoritative and no HF revision is "
            "invented."
        )
    elif kind == "converter_proof":
        lines.append(
            "- Converter-proof source: the synthetic 4-layer mini Qwen4 fixture recorded by "
            "the M3 integration test, not the Swift 35B checkpoint."
        )
    if provenance.get("source_repo") == "local":
        lines.append(
            "- The manifest recorded a local source tree, not an HF revision; the manifest "
            "weight-shard hashes are authoritative and no HF revision is invented here."
        )
    shards = provenance.get("source_shards") or []
    if shards:
        lines.append(f"- Source weight shards hashed by the manifest: {len(shards)}.")
        for shard in shards[:8]:
            lines.append(
                f"  - `{shard.get('name')}`: {_format_bytes(int(shard.get('bytes') or 0))}, "
                f"`{shard.get('sha256')}`"
            )
        if len(shards) > 8:
            lines.append(f"  - … {len(shards) - 8} more shard hashes remain in `manifest.json`.")
    lines.append(
        f"- Recorded conversion command: `{provenance.get('reproduction_command')}`."
    )
    compile_section = manifest.get("compile") or {}
    if compile_section.get("combine_method"):
        lines.append(f"- Combine method: {compile_section.get('combine_method')}.")
    if compile_section.get("shim_used"):
        lines.append("- The final combine used the file-backed allocator shim.")
    return lines


def _limitations_lines(
    kind: str,
    distribution: dict[str, Any],
    manifest: dict[str, Any],
    comparison: dict[str, Any] | None,
) -> list[str]:
    labels = distribution.get("labels") or {}
    lines = [
        "- ds4 does not implement a TPU executor; this artifact is for download, parsing, "
        "loading, and inspection, not inference.",
        "- Current ds4 `config_validate_model()` is expected to reject the compact metadata "
        "GGUF. `config/` is available for converter/reproduction fallback, but it is not a "
        "ds4 `-m` substitute.",
    ]
    numeric = comparison_numeric_status(comparison, manifest)
    lines.append(
        f"- Numeric parity/KLD: **{numeric}**. No parity or quality claim is made unless a "
        "comparison report records a pass."
    )
    if kind == "public_analogue_baseline":
        stages = manifest.get("stages") or {}
        attempts = []
        for ctx in ("32768", "262144"):
            entry = stages.get(ctx) or {}
            attempts.append(f"{ctx}: {entry.get('status', 'not_attempted')}")
        lines.append("- Staged contexts beyond 8K are " + ", ".join(attempts) + ".")
        lines.append("- This is a public analogue baseline, not Qwen4 and not the target model.")
    if kind in ("converter_proof", "target_model") or labels.get("qsa") == "dense_fallback":
        qsa = (manifest.get("model") or {}).get("qsa") or {}
        budget = qsa.get("budget", 2048)
        lines.extend(
            [
                "- QSA uses the dense gated-GQA fallback; it is exact only to the "
                f"{budget}-token budget and does not implement exact block top-k/per-query "
                "gather.",
                "- MTP is declared/weights-present/deferred; no MTP or verify nets are planned.",
                "- The 40,960,917,504-byte PLE table is external and `included=false`; it is "
                "not present in the bmodel. Host PLE gather and ds4 PLE execution are not "
                "implemented.",
            ]
        )
    if kind == "converter_proof":
        lines.extend(
            [
                "- This is a **14-net converter proof, not 35B quality, not the target model**.",
                "- The source is the synthetic mini Qwen4 fixture recorded by the M3 "
                "integration test, not the Swift 35B checkpoint.",
                "- No numeric/KLD result, full 8K result, or target-model parity is implied.",
            ]
        )
    lines.append(
        "- No TP/PP, vision, SSD streaming, expert streaming, KV payload I/O, or host "
        "PLE gather is implemented."
    )
    return lines


def _gap_lines(distribution: dict[str, Any]) -> list[str]:
    gap = ((distribution.get("target_gap") or {}).get("full_qwen4_8k") or {})
    status = gap.get("status", "not_available")
    lines = [f"- Full Qwen4 8K status: **{status}**."]
    if status == "not_available":
        lines.append(f"- Reason: {gap.get('reason', FULL_QWEN4_REASON)}.")
        lines.append(
            "- Required next step: "
            + ", ".join(str(item) for item in gap.get("required") or [])
            + "."
        )
        if gap.get("next_step"):
            lines.append(f"- Larger-host path: {gap.get('next_step')}.")
        lines.append(
            "- The full 95-net Qwen4 8K bmodel is not represented by this artifact; no "
            "Qwen3.6 bmodel is relabeled as Qwen4."
        )
    else:
        lines.append(
            "- This repository is the separately produced target artifact. The M4 apply "
            "host could not produce it; the historical host limitation is documented in "
            "`distribution.json` and `NOTICE`."
        )
    return lines


def render_model_card(
    kind: str,
    manifest: dict[str, Any],
    comparison: dict[str, Any],
    distribution: dict[str, Any],
) -> str:
    """Render a card from actual artifact metadata; refuse false labels."""

    labels = distribution.get("labels") or {}
    validate_labels(kind, manifest, comparison, labels)
    artifact = distribution.get("artifact") or {}
    provenance = distribution.get("provenance") or {}
    qwen4 = artifact_is_qwen4(manifest)
    model_name = artifact.get("model_name") or "bmodel"
    chip = artifact.get("target_chip") or "unknown"
    ctx = artifact.get("ctx")
    nets = artifact.get("nets")
    bmodel = artifact.get("bmodel") or {}
    tokenizer = artifact.get("tokenizer_gguf") or {}
    manifest_record = artifact.get("manifest") or {}
    comparison_record = artifact.get("comparison") or {}
    ds4_command = (
        "ds4 -m <dir>/tokenizer.gguf --tpu --bmodel <dir>/model.bmodel --inspect"
    )
    fetch_command = (
        f"bmodel-fetch {distribution.get('hf_repo')} --local-dir ./bmodels/"
        f"{str(distribution.get('hf_repo', 'artifact')).split('/')[-1]}"
    )

    if kind == "public_analogue_baseline":
        label_line = (
            "**Label:** `public_analogue_baseline` — public analogue baseline, not Qwen4."
        )
        what = (
            "This repository contains a Sophgo `cv84x6` bmodel converted from a Qwen3.6 "
            "35B-A3B public analogue baseline. It is an 8K artifact from the M2 Qwen3.6 "
            "route, not the Qwen4 target model."
        )
        not_section = [
            "- It is **not Qwen4** and **not the target model**.",
            "- It is **not a full Qwen4 8K artifact**; the full Qwen4 artifact is not "
            "available on this host.",
            "- It is not a numeric-parity, KLD, or runtime-execution claim.",
        ]
    elif kind == "converter_proof":
        label_line = (
            "**Label:** `converter_proof` — 14-net converter proof, not 35B quality, "
            "not the target model."
        )
        what = (
            "This repository contains a real, small Qwen4 converter proof: a 14-net "
            "`cv84x6` bmodel produced from the synthetic mini Qwen4 fixture at "
            f"`ctx={ctx}`, `chunk={provenance.get('chunk')}`. It proves the converter "
            "path, not 35B quality. The inventory includes the two PLE nets `ple_1` and "
            "`ple_cache_1` and one `block_kv` net, `block_kv_3`."
        )
        not_section = [
            "- It is **not 35B quality** and **not the target model**.",
            "- It is **not the Swift Qwen4 35B checkpoint**; the source is a synthetic "
            "mini Qwen4 fixture.",
            "- It is **not a full Qwen4 8K artifact** and has no numeric/KLD parity.",
        ]
    else:
        label_line = "**Label:** `target_model` — the full Qwen4 8K target artifact."
        what = (
            "This repository contains the full 95-net Qwen4 8K target bmodel produced on "
            "a larger host with the recorded source and authoritative tokenizer."
        )
        not_section = [
            "- It is **not** a runtime/inference release; ds4 still does not implement a "
            "TPU executor.",
            "- It is **not** standalone for Qwen4 execution: the external PLE table and "
            "host gather are still required.",
            "- It does not claim numeric parity unless `comparison.json` records a pass.",
        ]

    lines = [
        f"# {model_name}",
        "",
        label_line,
        "",
        "## What this is",
        "",
        what,
        "",
        "## What this is not",
        "",
        *not_section,
        "",
        "## Artifact facts",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Kind | `{kind}` |",
        f"| Model | `{model_name}` |",
        f"| Architecture | `{artifact.get('architecture')}` |",
        f"| Target chip | `{chip}` |",
        f"| Context | `{ctx}` |",
        f"| Prefill chunk | `{provenance.get('chunk')}` |",
        f"| Nets | `{nets}` |",
        f"| Net roles | `{artifact.get('net_roles')}` |",
        f"| Quantization | `{(manifest.get('quant') or {}).get('recipe')}` |",
        "",
        "| Artifact | Path | Bytes | SHA-256 |",
        "|---|---|---:|---|",
        _record_line("bmodel", bmodel),
        _record_line("tokenizer", tokenizer),
        _record_line("manifest", manifest_record),
        _record_line("comparison", comparison_record),
        "",
        "## Net inventory",
        "",
        _net_summary(manifest),
        "",
        "## Provenance and reproduction",
        "",
        *_provenance_lines(distribution, manifest),
        f"- Packaging date: `{distribution.get('created_at')}`.",
        "",
        "## Limitations",
        "",
        *_limitations_lines(kind, distribution, manifest, comparison),
        "",
        "## Full Qwen4 8K status",
        "",
        *_gap_lines(distribution),
        "",
        "## Download, verify, and use",
        "",
        "```bash",
        fetch_command,
        "cp -r <snapshot-dir> ./bmodels/<name>   # or use the printed --local-dir",
        "sha256sum -c CHECKSUMS.sha256",
        ds4_command,
        "```",
        "",
        "The printed ds4 command is an **inspect** command. The compact metadata GGUF is "
        "expected to be rejected by current ds4 (`config_validate_model()` falls through to "
        "DeepSeek validation for `qwen2`/`qwen35moe`, and known Qwen4 shapes require exact "
        "metadata). Until a compatible tokenizer GGUF is supplied (`--ds4-gguf PATH`), ds4 "
        "`-m` still needs an authoritative tokenizer GGUF. `config/` is for converter/"
        "reproduction fallback, not a ds4 `-m` substitute.",
        "",
        "The TPU executor is not implemented. Fetch is download + parse/load/inspect, not "
        "inference. A separate `add-ds4-metadata-inspect` follow-up would add a generic "
        "metadata-only inspect path; this artifact does not modify `ds4.c`.",
        "",
        "## License and NOTICE",
        "",
        "The distributed bmodel is Apache-2.0 under the upstream Qwen model metadata, with "
        "the attribution and gating facts in `NOTICE`. `tpu_mlir` is BSD-2-Clause and the "
        "vendored `libsophon` is Apache-2.0; neither compiler/runtime is redistributed in "
        "this bmodel repository. The converter's own code license is still pending.",
        "",
        "Redistribution/upload remains gated on explicit operator license approval. The "
        "`distribution.json` publication block records the approval state; the M4 dry-run "
        "leaves it `pending`.",
        "",
    ]
    publication = distribution.get("publication") or {}
    if publication.get("approval_note"):
        lines[-3:-1] = [
            "Redistribution/upload is gated on explicit operator license approval. This "
            f"staging run recorded approval: **{publication.get('approval_note')}**.",
            "",
        ]
    elif publication.get("license_approval") == "approved":
        lines[-3:-1] = [
            "Redistribution/upload is gated on explicit operator license approval. This "
            "staging run records an approved license state.",
            "",
        ]
    text = "\n".join(lines)
    validate_card_text(text, kind=kind, labels=labels, comparison=comparison)
    if qwen4 and kind in ("converter_proof", "target_model"):
        for token in ("QSA", "MTP", "PLE"):
            if token not in text:
                raise DistributionValidationError(
                    f"Qwen4 card must name the {token} limitation"
                )
    return text


def validate_card_text(
    text: str,
    *,
    kind: str,
    labels: dict[str, Any],
    comparison: dict[str, Any] | None,
) -> None:
    """Refuse a card whose text contradicts its labels/comparison."""

    if not isinstance(text, str) or not text.strip():
        raise DistributionValidationError("model card is empty")
    if "## What this is" not in text:
        raise DistributionValidationError("model card is missing the 'What this is' section")
    if "## What this is not" not in text:
        raise DistributionValidationError("model card is missing the 'What this is not' section")
    if "## License" not in text:
        raise DistributionValidationError("model card is missing the license section")
    lowered = text.lower()
    if kind == "public_analogue_baseline":
        if "not qwen4" not in lowered:
            raise DistributionValidationError(
                "public analogue baseline card must say 'not Qwen4'"
            )
        if "not the target model" not in lowered:
            raise DistributionValidationError(
                "public analogue baseline card must say 'not the target model'"
            )
    if kind == "converter_proof":
        if "not 35b quality" not in lowered:
            raise DistributionValidationError(
                "converter proof card must say 'not 35B quality'"
            )
        if "not the target model" not in lowered:
            raise DistributionValidationError(
                "converter proof card must say 'not the target model'"
            )
        for token in ("qsa", "mtp", "ple"):
            if token not in lowered:
                raise DistributionValidationError(
                    f"converter proof card must name the {token.upper()} limitation"
                )
    if kind == "target_model":
        if "target model" not in lowered:
            raise DistributionValidationError("target card must identify the target model")
        if "95" not in text:
            raise DistributionValidationError("target card must record the 95-net inventory")
    if labels.get("runtime_execution") != "not_implemented":
        raise DistributionValidationError(
            "card labels must keep runtime_execution='not_implemented'"
        )
    if isinstance(comparison, dict):
        numeric = comparison_numeric_status(comparison)
        if numeric in NUMERIC_SKIP_STATES:
            if re.search(
                r"numeric parity(?:/kld)?\s*:\s*\**\s*(pass|exact|parity)\b",
                lowered,
            ):
                raise DistributionValidationError(
                    "card claims numeric parity while comparison numeric status is "
                    f"{numeric}"
                )
            if re.search(r"kld\s*:\s*\**\s*pass\b", lowered):
                raise DistributionValidationError(
                    "card claims KLD pass while comparison numeric status is "
                    f"{numeric}"
                )
    if labels.get("is_target_model") is False and "is_target_model: true" in lowered:
        raise DistributionValidationError("card contradicts is_target_model=false")
    if labels.get("is_full_qwen4") is False and "is_full_qwen4: true" in lowered:
        raise DistributionValidationError("card contradicts is_full_qwen4=false")


def render_notice(distribution: dict[str, Any], manifest: dict[str, Any]) -> str:
    kind = distribution.get("kind")
    provenance = distribution.get("provenance") or {}
    source_repo = provenance.get("source_repo", "local")
    source_revision = provenance.get("source_revision", "local")
    lines = [
        "NOTICE",
        "======",
        "",
        f"Artifact: {((distribution.get('artifact') or {}).get('model_name'))}",
        f"Kind: {kind}",
        f"Repository: {distribution.get('hf_repo')}",
        f"Source identity: {source_repo} (revision {source_revision})",
        "",
        "Source models and redistribution provenance:",
    ]
    if kind == "public_analogue_baseline":
        lines.extend(
            [
                f"- {QWEN36_FINETUNE}: Apache-2.0 per its Hugging Face metadata.",
                f"- {QWEN36_GPTQ}: Apache-2.0 per its Hugging Face metadata; the "
                "quantized derivative used for the GPTQ-Int4 source (six shards, group "
                "128, symmetric).",
                "- The manifest source.id was a local tree for this conversion; its "
                "per-shard SHA-256 values are authoritative and no HF revision is invented.",
            ]
        )
    elif kind == "converter_proof":
        lines.extend(
            [
                f"- {QWEN4_BASE}: Apache-2.0 base model lineage.",
                f"- {QWEN4_FINETUNE}: Apache-2.0 per HF API metadata; its model card is "
                "gated and is not the source of this mini proof.",
                f"- {QWEN4_GGUF}: Apache-2.0 metadata/tokenizer/table reference; not a "
                "weight source in M4.",
                "- This mini proof was produced from the synthetic 4-layer Qwen4 fixture "
                "recorded by the M3 integration test, not the Swift 35B checkpoint.",
            ]
        )
    else:
        lines.extend(
            [
                f"- {QWEN4_BASE}: Apache-2.0 base model.",
                f"- {QWEN4_FINETUNE}: Apache-2.0 per HF API metadata; the model card is "
                "gated and access is an operator prerequisite.",
                f"- {QWEN4_GGUF}: Apache-2.0 metadata/tokenizer/table reference.",
            ]
        )
    lines.extend(
        [
            "",
            "Compiler and runtime licenses:",
            "- tpu_mlir: BSD-2-Clause. It is used to compile the bmodel and is not "
            "redistributed in this bmodel repository.",
            "- vendored libsophon: Apache-2.0. It is a runtime dependency and is not "
            "redistributed in this bmodel repository.",
            "- The bmodel-tools converter's own code license is still pending.",
            "",
            "The bmodel is a derivative of the source model weights. The operator is "
            "responsible for complying with each source model card and any gating or "
            "acceptable-use terms. Redistribution approval is still required; this "
            "staging tree was generated without uploading anything.",
            "",
            "No numeric parity, KLD, full Qwen4 8K, TPU executor, host PLE gather, TP/PP, "
            "vision, or SSD streaming claim is made.",
            "",
        ]
    )
    return "\n".join(lines)


def write_legal_files(
    staging_dir: Path,
    distribution: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    from .package import atomic_write_text

    atomic_write_text(staging_dir / LICENSE_FILENAME, apache_license_text())
    atomic_write_text(staging_dir / NOTICE_FILENAME, render_notice(distribution, manifest))
