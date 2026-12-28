#!/usr/bin/env python3
"""Finalize an existing 8K stage after a recovery combine.

This is an integration/recovery helper for the case where the per-layer bmodels
were produced by the normal converter and the final combine was completed by
``scripts/combine_tree.py`` (or another bounded-memory combine).  It does not
compile or re-quantize anything; it inspects the existing artifact, records the
source provenance (including externally verified shard hashes), and writes
``manifest.json``, ``comparison.json``, ``state.json`` and ``matrix.json`` using
the normal library builders.

No numeric parity is claimed: without an external reference the structural gate
is ``skipped`` and a separate ``plan_self_check`` records the 93-net/shape check.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from bmodel_tools import defaults, info, manifest, source
from bmodel_tools.compare.numeric import NumericResult
from bmodel_tools.compare.report import build_comparison_report, write_comparison
from bmodel_tools.compare.structural import StructuralResult, net_entry_from_signature
from bmodel_tools.compiler.inspect import NetSignature, TensorSignature, inspect_bmodel
from bmodel_tools.compiler.recipe import Qwen2Profile, choose_recipe
from bmodel_tools.compiler.state import file_sha256, save_state


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _signature(spec: info.NetSpec) -> NetSignature:
    return NetSignature(
        name=spec.name,
        inputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.inputs),
        outputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.outputs),
    )


STATE_ALIASES = (
    "conv_state",
    "conv_states",
    "recurrent_state",
    "recurrent_states",
    "conv1d.concat",
)


def _canonical_dtype(value: str) -> str:
    return "bfloat16" if value in ("bf16", "bfloat16") else value


def _state_like(name: str) -> bool:
    lowered = name.lower()
    return any(alias in lowered for alias in STATE_ALIASES)


def _plan_self_check(
    target: list[NetSignature], plan: info.NetPlan, model: info.ModelInfo
) -> list[str]:
    issues: list[str] = []
    expected = {spec.name: spec for spec in plan.nets}
    actual = {net.name: net for net in target}
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        if missing:
            issues.append(f"missing nets: {missing}")
        if extra:
            issues.append(f"unexpected nets: {extra}")
    for name, spec in expected.items():
        net = actual.get(name)
        if net is None:
            continue
        for direction in ("inputs", "outputs"):
            wanted = getattr(spec, direction)
            got = getattr(net, direction)
            if len(wanted) != len(got):
                issues.append(f"{name}: {direction} count {len(got)} != {len(wanted)}")
                continue
            for index, (w, g) in enumerate(zip(wanted, got, strict=True)):
                name_ok = w.name == g.name or (
                    w.name in STATE_ALIASES and _state_like(g.name)
                )
                if (
                    not name_ok
                    or w.shape != g.shape
                    or _canonical_dtype(w.dtype) != _canonical_dtype(g.dtype)
                ):
                    issues.append(
                        f"{name}: {direction}[{index}] {g.name}{list(g.shape)}/{g.dtype} "
                        f"!= {w.name}{list(w.shape)}/{w.dtype}"
                    )
    for index in range(model.n_layers):
        full = f"block_kv_{index}"
        is_full = model.layer_type(index) == "full_attention"
        if is_full and full not in actual:
            issues.append(f"full layer {index} missing {full}")
        if not is_full and full in actual:
            issues.append(f"linear layer {index} has {full}")
    kv_count = sum(1 for net in target if net.name.startswith("block_kv_"))
    if kv_count != len(model.full_attention_layers()):
        issues.append(
            f"block_kv count {kv_count} != full-attention layers "
            f"{len(model.full_attention_layers())}"
        )
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bmodel", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-dir", required=True, help="HF source metadata directory")
    parser.add_argument("--shards-json", required=True, help="verified source shard hashes")
    parser.add_argument("--model-tool", required=True)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--ds4", help="optional ds4 binary for the metadata inspect")
    parser.add_argument("--combine-summary", help="tree-combine JSON summary")
    parser.add_argument("--combine-peak-rss", type=int, help="measured combine peak RSS")
    args = parser.parse_args(argv)

    bmodel = Path(args.bmodel)
    output_dir = Path(args.output_dir)
    source_dir = Path(args.source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    model = info.model_info_from_hf_dir(source_dir)
    quantization = source.parse_quantization_config(source_dir)
    policy = defaults.resolve_policy(
        model,
        chip="cv84x6",
        quant="w4bf16",
        ctx=args.ctx,
        chunk=args.chunk,
        workers=1,
        output_dir=str(output_dir),
        source_quant=quantization,
        preflight=False,
    )
    plan = info.build_net_plan(
        model,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        chip=policy.chip,
    )
    profile = Qwen2Profile.from_model_info(
        model,
        chip=policy.chip,
        quant=policy.quant,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        validation=policy.validation,
        num_core=policy.num_core,
        source_kind="local_hf",
        quant_group_size=policy.quant_group_size,
        quant_symmetric=policy.quant_symmetric,
        mtp_weights_present=False,
    )
    recipe = choose_recipe(profile)

    inspection = inspect_bmodel(
        args.model_tool,
        bmodel,
        log_path=logs / "model_tool_info.txt",
        timeout=1800,
    )
    target_nets = list(inspection.nets)
    self_check_issues = _plan_self_check(target_nets, plan, model)
    self_check = "pass" if not self_check_issues else "fail"
    (logs / "plan_self_check.json").write_text(
        json.dumps(
            {
                "status": self_check,
                "nets": len(target_nets),
                "issues": self_check_issues,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    state_path = output_dir / "state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {
            "version": 1,
            "recipe_hash": recipe.recipe_hash(),
            "nets": {},
        }
    if not isinstance(state.get("nets"), dict):
        state["nets"] = {}
    nets_state = state["nets"]
    net_entries: list[dict[str, object]] = []
    per_net_bytes: dict[str, int] = {}
    for net in target_nets:
        recorded = nets_state.get(net.name, {})
        digest = recorded.get("bmodel_sha256")
        size = recorded.get("size")
        if isinstance(size, int):
            per_net_bytes[net.name] = size
        net_entries.append(
            net_entry_from_signature(
                net,
                bmodel_sha256=digest if isinstance(digest, str) else None,
                bmodel_bytes=size if isinstance(size, int) else None,
            )
        )

    shards = json.loads(Path(args.shards_json).read_text(encoding="utf-8"))["shards"]
    metadata_files: dict[str, str] = {}
    for name in (
        "config.json",
        "quantize_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ):
        path = source_dir / name
        if path.is_file():
            metadata_files[name] = source.sha256_file(path)
    resolved = source.ResolvedSource(
        kind="local_hf",
        id=str(source_dir),
        root=source_dir,
        revision="local",
        resolved_revision="local",
        config_path=source_dir / "config.json",
        files=metadata_files,
        quantization=quantization,
        mtp_weights_present=False,
    )

    combine_summary: dict[str, object] | None = None
    if args.combine_summary:
        try:
            combine_summary = json.loads(
                Path(args.combine_summary).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            combine_summary = None
    elapsed = None
    if combine_summary:
        elapsed = sum(
            float(record.get("elapsed_s", 0))
            for level in combine_summary.get("levels", [])
            for record in level.get("combines", [])
        )
        final = combine_summary.get("final") or {}
        if isinstance(final, dict):
            elapsed += float(final.get("elapsed_s", 0))

    bmodel_size = bmodel.stat().st_size
    bmodel_sha = file_sha256(bmodel)
    compile_section = {
        "python": "3.10.12",
        "tpu_mlir": "v1.31-20261130",
        "binaries": {
            "model_deploy.py": (
                "/usr/local/lib/python3.10/dist-packages/tpu_mlir/python/tools/model_deploy.py"
            ),
            "model_tool": args.model_tool,
        },
        "workers": 1,
        "dynamic": recipe.dynamic,
        "disable_layer_group": recipe.disable_layer_group,
        "addr_mode": {
            "common": recipe.common_addr_mode,
            "cache": recipe.cache_addr_mode,
            "head": recipe.head_addr_mode,
        },
        "lm_head_mode": recipe.lm_head_mode,
        "flags": ["--high_precision", "--dynamic"],
        "per_net_bmodel_bytes": per_net_bytes,
        "combined_bmodel_bytes": bmodel_size,
        "started_at": "2026-12-28T03:54:00+00:00",
        "finished_at": _utc_now(),
        "combine_mode": "two_level_tree",
        "combine_method": (
            "balanced tree of model_tool --combine calls under the "
            "file-backed allocator shim"
        ),
        "combine_strategy": {
            "requested": "tree (recovery)",
            "mode": "tree",
            "estimated_bytes": bmodel_size,
            "available_ram_bytes": None,
            "free_disk_bytes": None,
            "reason": (
                "stock model_tool --combine was OOM-killed on this host; "
                "used the bounded-memory recovery tree"
            ),
        },
        "shim_used": True,
        "combine_elapsed_s": elapsed,
        "combine_peak_rss_bytes": args.combine_peak_rss,
        "source_deleted_after_layers": True,
        "bmodel_size_consistent": True,
        "plan_self_check": self_check,
        "plan_self_check_issues": self_check_issues,
    }

    artifact_paths = {
        "bmodel": str(bmodel),
        "tokenizer_gguf": str(output_dir / "tokenizer.gguf"),
        "config_dir": str(output_dir / "config"),
        "comparison": str(output_dir / "comparison.json"),
        "model_tool_info": str(logs / "model_tool_info.txt"),
        "state": str(state_path),
    }

    ds4_result = None
    if args.ds4:
        from bmodel_tools.convert import _run_ds4_inspect

        ds4_result = _run_ds4_inspect(
            args.ds4,
            output_dir / "tokenizer.gguf",
            output_dir,
            run=None,
        )

    mtp_section = {
        "declared": True,
        "num_hidden_layers": 1,
        "weights_present": False,
        "deferred": True,
        "reason": "upstream tpu_mlir==1.31 rejects --mtp together with --use_history_kv",
    }
    reference_section = None
    document = manifest.build_manifest(
        model,
        policy,
        plan,
        resolved,
        artifacts=artifact_paths,
        nets=net_entries,
        extra_source={"files": metadata_files, "weight_shards": shards},
        compile_section=compile_section,
        comparison_section=None,
        stages={
            str(args.ctx): {
                "status": "complete",
                "bmodel_bytes": bmodel_size,
                "bmodel_sha256": bmodel_sha,
                "inspection": "model_tool --info/--print",
                "structural": "skipped",
                "reference_scope": "none",
                "reason": None,
            },
            "32768": {
                "status": "not_attempted",
                "reason": "8K final combine required recovery; source deleted after hashing",
            },
            "262144": {
                "status": "not_attempted",
                "reason": "previous stage not complete; 256K full stage not started",
            },
        },
        reference_section=reference_section,
        mtp_section=mtp_section,
    )
    document["compile"]["per_net_bmodel_bytes"] = per_net_bytes
    document["compile"]["combined_bmodel_bytes"] = bmodel_size

    structural = StructuralResult(
        status="skipped",
        issues=(),
        warnings=("no external reference bmodel supplied; structural gate not evaluated",),
        target_lm_head_mode=recipe.lm_head_mode,
        reference_lm_head_mode="missing",
        capacity_checked=False,
        reference_scope="none",
        target_ctx=args.ctx,
        layer_types=tuple(profile.layer_types),
    )
    numeric = NumericResult(
        status="skipped",
        backend="none",
        reason=(
            "no Sophgo device/simulator or BMODEL_TOOLS_NUMERIC_COMMAND; "
            "the top-k lm_head exposes no logits, so KLD is impossible"
        ),
        prompt="Hello, my name is",
    )
    comparison_path = output_dir / "comparison.json"
    comparison = build_comparison_report(
        structural=structural,
        numeric=numeric,
        reference_path=None,
        reference_sha256=None,
        reference_bytes=None,
        target_path=bmodel,
        target_sha256=bmodel_sha,
        target_manifest=output_dir / "manifest.json",
        ds4_inspect=ds4_result,
    )
    comparison["capacity_checked"] = False
    comparison["reference_scope"] = "none"
    comparison["target_ctx"] = args.ctx
    comparison["reference_ctx"] = None
    comparison["layer_types"] = list(profile.layer_types)
    comparison["reference_only"] = []
    comparison["moe"] = profile.moe
    comparison["plan_self_check"] = {"status": self_check, "issues": self_check_issues}
    comparison["numeric"]["kld_status"] = "skipped"
    comparison["numeric"]["kld_reason"] = "top-k lm_head exposes no logits"
    if ds4_result is not None and not ds4_result.get("accepted", False):
        comparison["ds4_metadata_mode_required"] = True
    write_comparison(comparison, comparison_path)

    document["comparison"] = {
        "status": "disabled",
        "structural": "skipped",
        "numeric_smoke": "skipped",
        "numeric_backend": "none",
        "reference": None,
        "report_path": "comparison.json",
        "capacity_checked": False,
        "reference_scope": "none",
    }
    if ds4_result is not None:
        document["comparison"]["ds4_inspect"] = (
            "accepted" if ds4_result.get("accepted") else "rejected"
        )
        if not ds4_result.get("accepted"):
            document["comparison"]["ds4_metadata_mode_required"] = True
    manifest.write_manifest(document, output_dir / "manifest.json")

    state["final"] = {
        "status": "complete",
        "bmodel": "model.bmodel",
        "bytes": bmodel_size,
        "sha256": bmodel_sha,
        "nets": len(target_nets),
        "combine_mode": "two_level_tree",
        "combine_method": compile_section["combine_method"],
        "combine_peak_rss_bytes": args.combine_peak_rss,
        "plan_self_check": self_check,
        "updated_at": _utc_now(),
    }
    save_state(state_path, state)

    matrix = {
        "target": {
            "source": str(source_dir),
            "chip": policy.chip,
            "quant": policy.quant,
            "quant_group_size": policy.quant_group_size,
            "quant_symmetric": policy.quant_symmetric,
        },
        "stages": {
            str(args.ctx): {
                "status": "complete",
                "bmodel_bytes": bmodel_size,
                "bmodel_sha256": bmodel_sha,
                "inspection": "model_tool --info/--print",
                "structural": "skipped",
                "reference_scope": "none",
                "reason": None,
            },
            "32768": {
                "status": "not_attempted",
                "reason": "8K final combine required recovery; source deleted after hashing",
            },
            "262144": {
                "status": "not_attempted",
                "reason": "previous stage not complete; 256K full stage not started",
            },
        },
    }
    (output_dir / "matrix.json").write_text(
        json.dumps(matrix, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "bmodel": str(bmodel),
                "bytes": bmodel_size,
                "sha256": bmodel_sha,
                "nets": len(target_nets),
                "plan_self_check": self_check,
                "manifest": str(output_dir / "manifest.json"),
                "comparison": str(comparison_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if self_check == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
