"""Tiny synthetic artifact fixtures for distribution tests.

Nothing here needs a device, the compiler, a token, the network, or a real
multi-GB model.  ``bmodel_size`` is available for integration-style checks that
need the recorded mini size without reading a real artifact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bmodel_tools.distribution import package, publish

BASELINE_REPO = "example/bmodel-qwen36-35b-a3b-8k-cv84x6"
MINI_REPO = "example/bmodel-qwen4-mini-128-cv84x6"
MINI_BMODEL_BYTES = 8_290_304


@dataclass(frozen=True)
class ArtifactFixture:
    root: Path
    kind: str
    manifest: dict[str, Any]
    comparison: dict[str, Any]
    bmodel_sha256: str
    tokenizer_sha256: str


def _net(
    name: str,
    role: str,
    stage: str,
    seq_len: int,
    *,
    width: int = 8,
) -> dict[str, Any]:
    return {
        "name": name,
        "role": role,
        "stage": stage,
        "seq_len": seq_len,
        "inputs": [
            {"name": "input_states", "shape": [1, seq_len, width], "dtype": "float32"}
        ],
        "outputs": [
            {"name": "output_states", "shape": [1, seq_len, width], "dtype": "float32"}
        ],
    }


def _write_model_file(path: Path, size: int | None, magic: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if size is None:
        path.write_bytes(magic + b"\n")
        return
    if size < len(magic):
        raise ValueError("bmodel_size is smaller than the fixture magic")
    with path.open("wb") as handle:
        handle.write(magic)
        if size > len(magic):
            handle.seek(size - 1)
            handle.write(b"\0")


def _baseline_manifest(
    root: Path,
    *,
    bmodel_bytes: int,
    bmodel_sha: str,
    tokenizer_sha: str,
    config_sha: str,
) -> dict[str, Any]:
    layer_types = [
        "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
    ]
    nets: list[dict[str, Any]] = [
        _net("embedding", "prefill_embedding", "prefill", 2048),
        _net("embedding_cache", "decode_embedding", "decode", 1),
        _net("lm_head", "lm_head", "output", 1),
    ]
    for index in range(40):
        nets.append(_net(f"block_{index}", "prefill_block", "prefill", 2048))
    for index in range(40):
        nets.append(_net(f"block_cache_{index}", "decode_block", "decode", 1))
    for index in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
        nets.append(_net(f"block_kv_{index}", "prefill_history_block", "prefill", 2048))
    full_kv = 10 * 8192 * 1024
    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "tool": {"name": "bmodel-tools", "version": "0.1.0"},
        "source": {
            "kind": "local_hf",
            "id": "/models/synthetic-qwen36-8k",
            "revision": "local",
            "files": {"config.json": config_sha},
            "weight_shards": [
                {
                    "name": "model-00001-of-00002.safetensors",
                    "bytes": 1024,
                    "sha256": "sha256:" + "a" * 64,
                },
                {
                    "name": "model-00002-of-00002.safetensors",
                    "bytes": 2048,
                    "sha256": "sha256:" + "b" * 64,
                },
            ],
            "gguf_sha256": None,
            "quantization": {"method": "gptq", "bits": 4, "group_size": 128, "symmetric": True},
        },
        "model": {
            "architecture": "Qwen3_5MoeForConditionalGeneration",
            "model_type": "qwen3_5_moe",
            "n_layers": 40,
            "hidden_size": 2048,
            "n_heads": 16,
            "n_kv_heads": 2,
            "head_dim": 256,
            "intermediate_size": 512,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "rope_theta": 10000000.0,
            "tie_word_embeddings": False,
            "moe": {
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
            },
            "layer_types": layer_types,
            "linear_attention": {
                "num_key_heads": 16,
                "num_value_heads": 32,
                "key_head_dim": 128,
                "value_head_dim": 128,
                "conv_kernel_dim": 4,
            },
            "mtp": {
                "declared": True,
                "num_hidden_layers": 1,
                "weights_present": False,
                "deferred": True,
                "reason": "upstream history-KV limitation",
            },
        },
        "policy": {
            "chip": "cv84x6",
            "ctx": 8192,
            "prefill_chunk": 2048,
            "history_kv": True,
            "workers": 1,
            "validation": False,
            "resume": True,
            "output_dir": "synthetic-qwen36-8k",
        },
        "quant": {
            "recipe": "w4bf16",
            "weight_bits": 4,
            "group_size": 128,
            "activation": "bf16",
            "symmetric": True,
            "source_method": "gptq",
            "source_bits": 4,
            "source_group_size": 128,
            "source_symmetric": True,
            "dynamic_patterns": ["lm_head"],
            "mixed_precision": True,
        },
        "nets": nets,
        "kv": {
            "layout": "hybrid_full_kv_and_linear_state",
            "dtype": "bf16",
            "n_layers": 10,
            "n_kv_heads": 2,
            "head_dim": 256,
            "ctx": 8192,
            "bytes_per_token_per_layer": 1024,
            "total_bytes": full_kv,
            "full_attention_layers": 10,
            "linear_attention_layers": 30,
            "linear_state_bytes": 1024,
            "full_kv_bytes": full_kv,
            "combined_total_bytes": full_kv + 1024,
        },
        "compile": {
            "python": "3.10.12",
            "tpu_mlir": "v1.31-20261130",
            "binaries": {},
            "workers": 1,
            "dynamic": True,
            "disable_layer_group": False,
            "addr_mode": {"common": "basic", "cache": "io_alone", "head": "basic"},
            "flags": [],
            "per_net_bmodel_bytes": {"embedding": 1},
            "combined_bmodel_bytes": bmodel_bytes,
            "combine_mode": "two_level_tree",
            "combine_method": "balanced tree under the file-backed shim",
            "shim_used": True,
            "started_at": "2026-12-28T00:00:00+00:00",
            "finished_at": "2026-12-28T01:00:00+00:00",
        },
        "comparison": {
            "status": "disabled",
            "structural": "skipped",
            "numeric_smoke": "skipped",
            "reference": None,
            "report_path": "comparison.json",
        },
        "stages": {
            "8192": {
                "status": "complete",
                "bmodel_bytes": bmodel_bytes,
                "bmodel_sha256": bmodel_sha,
            }
        },
        "artifacts": {
            "bmodel": "model.bmodel",
            "tokenizer_gguf": "tokenizer.gguf",
            "config_dir": "config/",
            "comparison": "comparison.json",
            "model_tool_info": "logs/model_tool_info.txt",
            "ds4_inspect_log": "logs/ds4_inspect.txt",
            "state": "state.json",
        },
    }
    return manifest


def _mini_manifest(
    root: Path,
    *,
    bmodel_bytes: int,
    bmodel_sha: str,
    tokenizer_sha: str,
    config_sha: str,
) -> dict[str, Any]:
    nets: list[dict[str, Any]] = [
        _net("embedding", "prefill_embedding", "prefill", 64),
        _net("embedding_cache", "decode_embedding", "decode", 1),
        _net("ple_1", "prefill_ple", "prefill", 64),
        _net("ple_cache_1", "decode_ple", "decode", 1),
    ]
    for index in range(4):
        nets.append(_net(f"block_{index}", "prefill_block", "prefill", 64))
    for index in range(4):
        nets.append(_net(f"block_cache_{index}", "decode_block", "decode", 1))
    nets.append(_net("block_kv_3", "prefill_history_block", "prefill", 64))
    nets.append(_net("lm_head", "lm_head", "output", 1))
    full_kv = 1 * 128 * 64
    ple_state = 9 * 256 * 4
    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "tool": {"name": "bmodel-tools", "version": "0.1.0"},
        "source": {
            "kind": "local_hf",
            "id": "/models/synthetic-mini-qwen4",
            "revision": "local",
            "files": {"config.json": config_sha},
            "weight_shards": [
                {
                    "name": "model.safetensors",
                    "bytes": 4096,
                    "sha256": "sha256:" + "c" * 64,
                }
            ],
            "gguf_sha256": None,
            "quantization": {"method": "bf16", "bits": 16, "group_size": 1, "symmetric": True},
            "weight_identity": "exact_finetune",
            "exact_finetune": True,
        },
        "model": {
            "architecture": "Qwen4ForCausalLM",
            "model_type": "qwen4_moe",
            "n_layers": 4,
            "hidden_size": 64,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 32,
            "intermediate_size": 128,
            "vocab_size": 128,
            "max_position_embeddings": 4096,
            "rope_theta": 10000000.0,
            "tie_word_embeddings": False,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_attention": {
                "num_key_heads": 2,
                "num_value_heads": 4,
                "key_head_dim": 8,
                "value_head_dim": 8,
                "conv_kernel_dim": 4,
            },
            "hyper_connection": {
                "count": 4,
                "low_rank": 8,
                "dim": 256,
                "mixer": "hc",
            },
            "ple": {
                "trunk_index": 1,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "num_heads": 16,
                "head_dim": 8,
                "conv_kernel": 4,
                "eos_token_id": 7,
                "head_offsets": [0, 2, 4],
                "head_vocab_sizes": [16] * 16,
                "layer_multipliers": [1] * 16,
                "runtime_gather_required": True,
                "table": {
                    "shard_count": 1,
                    "rows": 16,
                    "head_dim": 8,
                    "row_bytes": 8,
                    "bytes": 128,
                    "dtype": "bf16",
                    "tensor_pattern": "synthetic_table",
                    "included": False,
                    "present": False,
                },
            },
            "qsa": {
                "budget": 2048,
                "compress_ratio": 4,
                "query_heads": 4,
                "kv_heads": 1,
                "head_dim": 8,
                "mode": "dense_fallback",
                "exact": False,
                "indexer_weights_included": False,
                "reason": "synthetic dense fallback",
            },
            "mtp": {
                "declared": True,
                "num_hidden_layers": 1,
                "weights_present": False,
                "deferred": True,
                "reason": "deferred in M3",
            },
        },
        "policy": {
            "chip": "cv84x6",
            "ctx": 128,
            "prefill_chunk": 64,
            "history_kv": True,
            "workers": 1,
            "validation": False,
            "resume": True,
            "output_dir": "synthetic-qwen4-mini",
        },
        "quant": {
            "recipe": "w4bf16",
            "weight_bits": 4,
            "group_size": 128,
            "activation": "bf16",
            "symmetric": True,
            "source_method": "bf16",
            "source_bits": 16,
            "source_group_size": 1,
            "source_symmetric": True,
            "dynamic_patterns": [],
            "mixed_precision": False,
        },
        "nets": nets,
        "kv": {
            "layout": "hybrid_full_kv_and_linear_state",
            "dtype": "bf16",
            "n_layers": 1,
            "n_kv_heads": 1,
            "head_dim": 32,
            "ctx": 128,
            "bytes_per_token_per_layer": 64,
            "total_bytes": full_kv,
            "full_attention_layers": 1,
            "linear_attention_layers": 3,
            "linear_state_bytes": 1024,
            "full_kv_bytes": full_kv,
            "ple_state_bytes": ple_state,
            "ple_history_shape": [1, 9, 256],
            "combined_total_bytes": full_kv + 1024 + ple_state,
        },
        "compile": {
            "python": "3.10.22",
            "tpu_mlir": "v1.31-20261130",
            "binaries": {},
            "workers": 1,
            "dynamic": True,
            "disable_layer_group": False,
            "addr_mode": {"common": "basic", "cache": "io_alone", "head": "basic"},
            "flags": [],
            "per_net_bmodel_bytes": {"embedding": 1},
            "combined_bmodel_bytes": bmodel_bytes,
            "combine_mode": "two_level",
            "started_at": "2026-12-28T02:00:00+00:00",
            "finished_at": "2026-12-28T02:10:00+00:00",
        },
        "comparison": {
            "status": "pass",
            "structural": "skipped",
            "numeric_smoke": "skipped",
            "reference": None,
            "report_path": "comparison.json",
            "self_check": {"status": "pass", "expected_nets": 14, "issues": []},
        },
        "stages": {
            "128": {
                "status": "complete",
                "bmodel_bytes": bmodel_bytes,
                "bmodel_sha256": bmodel_sha,
            }
        },
        "artifacts": {
            "bmodel": "model.bmodel",
            "tokenizer_gguf": "tokenizer.gguf",
            "config_dir": "config/",
            "comparison": "comparison.json",
            "model_tool_info": "logs/model_tool_info.txt",
            "ds4_inspect_log": "logs/ds4_inspect.txt",
            "state": "state.json",
        },
    }
    return manifest


def _comparison(
    root: Path,
    *,
    kind: str,
    bmodel_bytes: int,
    bmodel_sha: str,
    nets: int,
) -> dict[str, Any]:
    return {
        "comparison_version": 1,
        "created_at": "2026-12-28T03:00:00+00:00",
        "target": {
            "bmodel": str(root / "model.bmodel"),
            "bytes": bmodel_bytes,
            "sha256": bmodel_sha,
        },
        "target_ctx": 8192 if kind == "public_analogue_baseline" else 128,
        "structural": {
            "status": "skipped",
            "issues": [],
            "warnings": ["no external reference bmodel supplied; structural gate not evaluated"],
        },
        "numeric": {
            "status": "skipped",
            "reason": "no device/simulator runner; KLD not attempted",
            "kld_status": "skipped",
        },
        "plan_self_check": {"status": "pass", "expected_nets": nets, "issues": []},
        "ds4_metadata_mode_required": True,
    }


def write_artifact_fixture(
    root: Path,
    *,
    kind: str = "public_analogue_baseline",
    bmodel_size: int | None = None,
) -> ArtifactFixture:
    root.mkdir(parents=True, exist_ok=True)
    config_dir = root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config = {"architectures": ["Synthetic"], "model_type": kind}
    (config_dir / "config.json").write_text(
        json.dumps(config, sort_keys=True) + "\n", encoding="utf-8"
    )
    (config_dir / "tokenizer.json").write_text('{"synthetic": true}\n', encoding="utf-8")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "model_tool_info.txt").write_text("model_tool synthetic info\n", encoding="utf-8")
    (logs / "ds4_inspect.txt").write_text(
        "ds4: required metadata key is missing: deepseek4.block_count\n", encoding="utf-8"
    )

    _write_model_file(root / "model.bmodel", bmodel_size, b"BMODEL-SYNTHETIC")
    (root / "tokenizer.gguf").write_text("GGUF synthetic tokenizer\n", encoding="utf-8")
    bmodel_sha = package.sha256_file(root / "model.bmodel")
    tokenizer_sha = package.sha256_file(root / "tokenizer.gguf")
    config_sha = package.sha256_file(config_dir / "config.json")
    bmodel_bytes = (root / "model.bmodel").stat().st_size

    if kind == "converter_proof":
        manifest = _mini_manifest(
            root,
            bmodel_bytes=bmodel_bytes,
            bmodel_sha=bmodel_sha,
            tokenizer_sha=tokenizer_sha,
            config_sha=config_sha,
        )
        nets = 14
    else:
        manifest = _baseline_manifest(
            root,
            bmodel_bytes=bmodel_bytes,
            bmodel_sha=bmodel_sha,
            tokenizer_sha=tokenizer_sha,
            config_sha=config_sha,
        )
        nets = 93
    package.validate_manifest(manifest)
    comparison = _comparison(
        root,
        kind=kind,
        bmodel_bytes=bmodel_bytes,
        bmodel_sha=bmodel_sha,
        nets=nets,
    )
    package.atomic_write_json(root / "comparison.json", comparison)
    state = {
        "version": 1,
        "final": {
            "bmodel": "model.bmodel",
            "bytes": bmodel_bytes,
            "nets": nets,
            "sha256": bmodel_sha,
            "status": "complete",
        },
        "nets": {},
    }
    package.atomic_write_json(root / "state.json", state)
    package.atomic_write_json(root / "manifest.json", manifest)
    return ArtifactFixture(
        root=root,
        kind=kind,
        manifest=manifest,
        comparison=comparison,
        bmodel_sha256=bmodel_sha,
        tokenizer_sha256=tokenizer_sha,
    )


def publish_fixture(
    fixture: ArtifactFixture,
    staging: Path,
    *,
    repo_id: str | None = None,
    kind: str | None = None,
    extra_args: list[str] | None = None,
) -> tuple[Path, dict[str, Any]]:
    selected_kind = kind or fixture.kind
    repo = repo_id or (MINI_REPO if selected_kind == "converter_proof" else BASELINE_REPO)
    argv = [
        "--input",
        str(fixture.root),
        "--repo-id",
        repo,
        "--kind",
        selected_kind,
        "--staging",
        str(staging),
        *(extra_args or []),
    ]
    args = publish.build_parser().parse_args(argv)
    code = publish.run_publish(args)
    if code != 0:
        raise AssertionError(f"publish fixture failed with exit code {code}")
    return staging, json.loads(
        (staging / package.DISTRIBUTION_FILENAME).read_text(encoding="utf-8")
    )
