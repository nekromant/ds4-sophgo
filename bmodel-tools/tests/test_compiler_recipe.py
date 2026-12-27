from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmodel_tools.compiler.deploy import (
    DeployTask,
    build_layer_tasks,
    build_top_tasks,
    combine_bmodels,
    run_deploy_tasks,
)
from bmodel_tools.compiler.inspect import BmodelInspection, NetSignature, TensorSignature
from bmodel_tools.compiler.recipe import (
    LM_HEAD_LOGITS,
    LM_HEAD_TOPK,
    PINNED_DIMENSIONS,
    Qwen2Profile,
    build_reference_profile,
    choose_recipe,
)
from bmodel_tools.errors import CompileError
from bmodel_tools.info import ModelInfo


def _model() -> ModelInfo:
    return ModelInfo(
        architecture="Qwen2ForCausalLM",
        model_type="qwen2",
        n_layers=2,
        hidden_size=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=100,
        max_position_embeddings=32768,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        name="tiny",
    )


def _profile(**overrides) -> Qwen2Profile:
    base = dict(
        chip="bm1684x",
        quant="w4bf16",
        ctx=2048,
        chunk=2048,
        batch=1,
        num_device=1,
        num_core=64,
        history_kv=False,
        validation=False,
    )
    base.update(overrides)
    return Qwen2Profile.from_model_info(_model(), **base)


def _inspection(*, lm_head_mode: str = LM_HEAD_TOPK, dynamic: bool = False) -> BmodelInspection:
    nets = [
        NetSignature(
            "embedding",
            (TensorSignature("input_ids", (1, 2048), "int32"),),
            (TensorSignature("input_states", (1, 2048, 64), "bfloat16"),),
            dynamic,
        ),
        NetSignature(
            "embedding_cache",
            (TensorSignature("input_ids", (1, 1), "int32"),),
            (TensorSignature("input_states", (1, 1, 64), "bfloat16"),),
            dynamic,
        ),
        NetSignature(
            "lm_head",
            (TensorSignature("hidden_states", (1, 64), "bfloat16"),),
            (
                TensorSignature(
                    "token_ids" if lm_head_mode == LM_HEAD_TOPK else "logits",
                    (1, 1) if lm_head_mode == LM_HEAD_TOPK else (1, 100),
                    "int32" if lm_head_mode == LM_HEAD_TOPK else "float32",
                ),
            ),
            dynamic,
            addr_mode="io_alone" if lm_head_mode == LM_HEAD_LOGITS else "basic",
        ),
    ]
    if lm_head_mode == LM_HEAD_LOGITS:
        nets.append(
            NetSignature(
                "greedy_head",
                (TensorSignature("logits", (1, 100), "float32"),),
                (TensorSignature("token_ids", (1, 1), "int32"),),
                dynamic,
                addr_mode="io_alone",
            )
        )
    for layer in range(2):
        nets.append(
            NetSignature(
                f"block_{layer}",
                (
                    TensorSignature("input_states", (1, 2048, 64), "bfloat16"),
                    TensorSignature("position_ids", (1, 2048), "int32"),
                    TensorSignature("attention_mask", (1, 1, 2048, 2048), "float32"),
                ),
                (
                    TensorSignature("output_states", (1, 2048, 64), "bfloat16"),
                    TensorSignature("key_cache", (1, 2048, 2, 16), "bfloat16"),
                    TensorSignature("value_cache", (1, 2048, 2, 16), "bfloat16"),
                ),
                dynamic,
            )
        )
        nets.append(
            NetSignature(
                f"block_cache_{layer}",
                (
                    TensorSignature("input_states", (1, 1, 64), "bfloat16"),
                    TensorSignature("position_ids", (1, 1), "int32"),
                    TensorSignature("attention_mask", (1, 1, 1, 2049), "float32"),
                    TensorSignature("history_k", (1, 2048, 2, 16), "bfloat16"),
                    TensorSignature("history_v", (1, 2048, 2, 16), "bfloat16"),
                ),
                (
                    TensorSignature("output_states", (1, 1, 64), "bfloat16"),
                    TensorSignature("key_cache", (1, 1, 2, 16), "bfloat16"),
                    TensorSignature("value_cache", (1, 1, 2, 16), "bfloat16"),
                ),
                dynamic,
                addr_mode="io_alone",
            )
        )
    return BmodelInspection(path=Path("ref.bmodel"), nets=tuple(nets), device_mem_bytes=1000)


def test_pinned_target_dimensions_match_design() -> None:
    pinned = ModelInfo(
        architecture="Qwen2ForCausalLM",
        model_type="qwen2",
        n_layers=28,
        hidden_size=1536,
        n_heads=12,
        n_kv_heads=2,
        head_dim=128,
        intermediate_size=8960,
        vocab_size=151936,
        max_position_embeddings=32768,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
    )
    profile = Qwen2Profile.from_model_info(
        pinned,
        chip="bm1684x",
        quant="w4bf16",
        ctx=2048,
        chunk=2048,
        num_core=64,
    )
    assert profile.matches_pinned_target()
    assert PINNED_DIMENSIONS["n_layers"] == 28
    assert PINNED_DIMENSIONS["hidden_size"] == 1536


def test_recipe_defaults_use_modern_topk_and_no_forced_flags() -> None:
    recipe = choose_recipe(_profile())
    assert recipe.lm_head_mode == LM_HEAD_TOPK
    assert recipe.uses_topk_head is True
    assert recipe.dynamic is False
    assert recipe.disable_layer_group is False
    assert recipe.high_precision is True
    assert recipe.cache_addr_mode == "io_alone"
    assert "1.31" in recipe.evidence["high_precision"]


def test_reference_legacy_head_switches_to_full_logits() -> None:
    reference = build_reference_profile(
        _inspection(lm_head_mode=LM_HEAD_LOGITS), vocab_size=100
    )
    recipe = choose_recipe(_profile(), reference=reference)
    assert recipe.lm_head_mode == LM_HEAD_LOGITS
    assert recipe.uses_topk_head is False
    assert recipe.head_addr_mode == "io_alone"
    assert "greedy_head" in recipe.net_names()
    assert "sample_head" in recipe.net_names()


def test_reference_dynamic_evidence_enables_dynamic() -> None:
    reference = build_reference_profile(
        _inspection(dynamic=True), vocab_size=100
    )
    recipe = choose_recipe(_profile(), reference=reference)
    assert recipe.dynamic is True
    assert "dynamic" in recipe.evidence["dynamic"]


def test_reference_cache_addr_mode_is_respected() -> None:
    inspection = _inspection()
    nets = [
        SimpleNamespace(**{**net.__dict__, "addr_mode": "auto"})
        if net.name == "block_cache_0"
        else net
        for net in inspection.nets
    ]
    reference = build_reference_profile(
        BmodelInspection(path=Path("ref"), nets=tuple(nets)), vocab_size=100
    )
    recipe = choose_recipe(_profile(), reference=reference)
    assert recipe.cache_addr_mode == "auto"


def test_top_argv_exact_and_no_gen_test_input(tmp_path: Path) -> None:
    recipe = choose_recipe(_profile())
    tasks = build_top_tasks(
        "/opt/model_deploy.py",
        recipe,
        bmodel_dir=tmp_path / "bmodel",
        log_dir=tmp_path / "logs",
    )
    by_name = {task.net: task for task in tasks}
    assert by_name["embedding"].argv == (
        "/opt/model_deploy.py",
        "--mlir",
        "embedding.mlir",
        "--chip",
        "bm1684x",
        "--model",
        "embedding.bmodel",
        "--addr_mode",
        "basic",
        "--num_core",
        "64",
        "--quantize",
        "bf16",
        "--quant_input",
        "--quant_output",
        "--skip_validation",
        "--high_precision",
        "--disable_gdma_check",
    )
    assert by_name["embedding_cache"].argv[11:] == (
        "--quantize",
        "bf16",
        "--quant_input",
        "--quant_output",
        "--skip_validation",
        "--high_precision",
        "--disable_gdma_check",
    )
    assert by_name["lm_head"].argv[11:14] == (
        "--quantize",
        "bf16",
        "--quant_input",
    )
    for task in tasks:
        assert "--gen_test_input" not in task.argv


def test_block_argv_is_w4bf16_and_cache_uses_io_alone(tmp_path: Path) -> None:
    recipe = choose_recipe(_profile())
    tasks = build_layer_tasks(
        "model_deploy.py",
        recipe,
        0,
        bmodel_dir=tmp_path,
        log_dir=tmp_path / "logs",
        workers=1,
    )
    by_name = {task.net: task for task in tasks}
    block = by_name["block_0"].argv
    assert block[block.index("--quantize") + 1] == "w4bf16"
    assert block[block.index("--q_group_size") + 1] == "64"
    assert "--dynamic" not in block
    assert "--disable_layer_group" not in block
    cache = by_name["block_cache_0"].argv
    assert cache[cache.index("--addr_mode") + 1] == "io_alone"
    assert "--dynamic" not in cache


def test_conditional_dynamic_and_layer_group_flags(tmp_path: Path) -> None:
    from dataclasses import replace

    recipe = replace(choose_recipe(_profile(chunk=1024, ctx=2048)), disable_layer_group=True)
    tasks = build_layer_tasks(
        "model_deploy.py",
        recipe,
        0,
        bmodel_dir=tmp_path,
        log_dir=tmp_path / "logs",
        workers=1,
    )
    block = {task.net: task for task in tasks}["block_0"].argv
    assert "--dynamic" in block
    assert "--disable_layer_group" in block


def test_validate_nets_keeps_small_validation_only(tmp_path: Path) -> None:
    from dataclasses import replace

    recipe = replace(choose_recipe(_profile(validation=True)), skip_validation=False)
    tasks = build_top_tasks(
        "model_deploy.py",
        recipe,
        bmodel_dir=tmp_path,
        log_dir=tmp_path / "logs",
    )
    by_name = {task.net: task for task in tasks}
    assert "--skip_validation" in by_name["embedding"].argv
    assert "--skip_validation" not in by_name["embedding_cache"].argv
    assert "--skip_validation" not in by_name["lm_head"].argv


def test_forbidden_gen_test_input_is_rejected() -> None:
    with pytest.raises(CompileError, match="gen_test_input"):
        DeployTask(
            net="block_0",
            argv=("model_deploy.py", "--gen_test_input"),
            cwd=Path("."),
            log_path=Path("log"),
        )


def test_runner_enforces_worker_cap_and_orders_results(tmp_path: Path) -> None:
    active = {"now": 0, "max": 0}
    lock = threading.Lock()

    def runner(argv, **kwargs):
        del kwargs
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        time.sleep(0.02)
        with lock:
            active["now"] -= 1
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    tasks = [
        DeployTask(f"net_{index}", ("cmd",), tmp_path, tmp_path / f"net_{index}.log")
        for index in range(5)
    ]
    results = run_deploy_tasks(tasks, workers=2, run=runner)
    assert active["max"] <= 2
    assert [result.net for result in results] == [task.net for task in tasks]
    assert all(result.returncode == 0 for result in results)


def test_runner_stops_on_first_failure_and_writes_log(tmp_path: Path) -> None:
    def runner(argv, **kwargs):
        del kwargs
        net = Path(argv[0]).name
        if net == "net_1":
            return SimpleNamespace(returncode=7, stdout="out", stderr="bad net")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    tasks = [
        DeployTask(f"net_{index}", (f"net_{index}",), tmp_path, tmp_path / f"net_{index}.log")
        for index in range(3)
    ]
    with pytest.raises(CompileError, match="net_1") as exc:
        run_deploy_tasks(tasks, workers=1, run=runner)
    assert "bad net" in str(exc.value)
    assert "bad net" in (tmp_path / "net_1.log").read_text(encoding="utf-8")


def test_combine_is_atomic_and_preserves_previous_output(tmp_path: Path) -> None:
    output = tmp_path / "model.bmodel"
    output.write_bytes(b"previous")
    bmodels = []
    for name in ("embedding", "block_0"):
        path = tmp_path / f"{name}.bmodel"
        path.write_bytes(name.encode())
        bmodels.append(path)

    def failing(argv, **kwargs):
        del argv, kwargs
        return SimpleNamespace(returncode=1, stdout="", stderr="combine failed")

    with pytest.raises(CompileError, match="combine failed"):
        combine_bmodels("model_tool", bmodels, output, log_dir=tmp_path / "logs", run=failing)
    assert output.read_bytes() == b"previous"
    assert not output.with_name("model.bmodel.tmp").exists()

    def success(argv, **kwargs):
        del kwargs
        Path(argv[-1]).write_bytes(b"combined")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    result = combine_bmodels(
        "model_tool", bmodels, output, log_dir=tmp_path / "logs", run=success
    )
    assert output.read_bytes() == b"combined"
    assert result.argv[1:3] == ("--combine", str(bmodels[0]))
    assert result.argv[-3] == str(bmodels[1])
    assert result.argv[-2] == "-o"
