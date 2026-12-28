from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmodel_tools import convert, info
from bmodel_tools.compiler.inspect import BmodelInspection, NetSignature, TensorSignature
from bmodel_tools.compiler.recipe import Qwen2Profile, choose_recipe
from bmodel_tools.compiler.runtime import CompilerRuntime
from bmodel_tools.errors import CompileError

LAYER_TYPES = ("linear_attention", "linear_attention", "linear_attention", "full_attention")


def _hybrid_model() -> info.ModelInfo:
    return info.ModelInfo(
        architecture="Qwen3_5MoeForConditionalGeneration",
        model_type="qwen3_5_moe",
        n_layers=4,
        hidden_size=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=32,
        vocab_size=100,
        max_position_embeddings=262144,
        rope_theta=10_000_000.0,
        tie_word_embeddings=False,
        name="tiny-hybrid",
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        layer_types=LAYER_TYPES,
        linear_attention={
            "num_key_heads": 2,
            "num_value_heads": 4,
            "key_head_dim": 16,
            "value_head_dim": 16,
            "conv_kernel_dim": 4,
        },
        mtp_num_hidden_layers=1,
        partial_rotary_factor=0.25,
        mrope_section=(11, 11, 10),
    )


def _plan(tmp_path: Path, ctx: int = 8192) -> convert.ConversionPlan:
    model = _hybrid_model()
    from conftest import write_hf_tokenizer

    from bmodel_tools import defaults, memory

    model_root = write_hf_tokenizer(tmp_path / "model", vocab_size=100)
    (model_root / "config.json").write_text("{}", encoding="utf-8")
    policy = defaults.resolve_policy(
        model,
        ctx=ctx,
        chunk=2048,
        output_dir=str(tmp_path / "out"),
        source_quant={"group_size": 128, "symmetric": True},
    )
    net_plan = info.build_net_plan(
        model, ctx=ctx, chunk=policy.prefill_chunk, history_kv=policy.history_kv, chip=policy.chip
    )
    estimate = memory.estimate_memory(
        model, ctx=ctx, chunk=policy.prefill_chunk, group_size=128
    )
    resolved = SimpleNamespace(
        kind="local_hf",
        id="tiny-hybrid",
        root=model_root,
        revision="local",
        resolved_revision="local",
        config_path=model_root / "config.json",
        gguf_path=None,
        files={},
        gguf_sha256=None,
        allow_patterns=(),
        quantization={
            "method": "gptq",
            "bits": 4,
            "group_size": 128,
            "symmetric": True,
            "dynamic_patterns": [],
        },
        mtp_weights_present=True,
        manifest_source=lambda: {
            "kind": "local_hf",
            "id": "tiny-hybrid",
            "revision": "local",
            "files": {"config.json": "sha256:" + "c" * 64},
            "gguf_sha256": None,
            "quantization": {
                "method": "gptq",
                "bits": 4,
                "group_size": 128,
                "symmetric": True,
                "dynamic_patterns": [],
            },
            "mtp_weights_present": True,
        },
    )
    return convert.ConversionPlan(
        resolved=resolved, model=model, policy=policy, net_plan=net_plan, estimate=estimate
    )


class FakeHybridAdapter:
    def __init__(self, plan: convert.ConversionPlan, tmp_path: Path) -> None:
        self.plan = plan
        self.runtime = CompilerRuntime(
            python_version=(3, 10),
            tpu_mlir_version="1.31",
            binaries={"model_deploy.py": "model_deploy.py", "model_tool": "model_tool"},
        )
        self.bmodel_dir = tmp_path / "bmodel"
        self.config_dir = tmp_path / "config"
        self.generated_layers: list[int] = []
        profile = Qwen2Profile.from_model_info(
            plan.model,
            chip=plan.policy.chip,
            quant=plan.policy.quant,
            ctx=plan.policy.ctx,
            chunk=plan.policy.prefill_chunk,
            history_kv=plan.policy.history_kv,
            num_core=4,
            source_kind="local_hf",
            quant_group_size=128,
            quant_symmetric=True,
        )
        self.recipe = choose_recipe(profile)

    def initialize(self) -> None:
        self.bmodel_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)

    def generate_top(self) -> list[str]:
        nets = ["embedding", "embedding_cache", "lm_head"]
        for net in nets:
            self.mlir_path(net).parent.mkdir(parents=True, exist_ok=True)
            self.mlir_path(net).write_text("mlir", encoding="utf-8")
        return nets

    def layer_nets(self, layer: int) -> list[str]:
        return self.recipe.layer_nets(layer)

    def generate_layer(self, layer: int) -> list[str]:
        self.generated_layers.append(layer)
        nets = self.layer_nets(layer)
        for net in nets:
            self.mlir_path(net).parent.mkdir(parents=True, exist_ok=True)
            self.mlir_path(net).write_text("mlir", encoding="utf-8")
        return nets

    def mlir_path(self, net: str) -> Path:
        return self.bmodel_dir / net / f"{net}.mlir"

    def bmodel_path(self, net: str) -> Path:
        return self.bmodel_dir / net / f"{net}.bmodel"

    def cleanup_npz(self) -> None:
        pass

    def cleanup_net(self, net: str) -> None:
        pass


def fake_deploy_runner(argv, *, cwd, **kwargs):
    del kwargs
    model = Path(argv[argv.index("--model") + 1])
    net = model.stem
    assert "--gen_test_input" not in argv
    (Path(cwd) / model).write_bytes(b"bmodel:" + net.encode())
    return SimpleNamespace(returncode=0, stdout="ok", stderr="")


def fake_combine_runner(argv, *, cwd, **kwargs):
    del kwargs
    output = Path(argv[-1])
    names = [Path(item).stem for item in argv[2:-2]]
    output.write_bytes(b"combined:" + ":".join(names).encode())
    return SimpleNamespace(returncode=0, stdout="combined", stderr="")


def _inspection_for(path: Path, plan: convert.ConversionPlan) -> BmodelInspection:
    name = path.stem
    if name.startswith("layer_"):
        layer = int(name.split("_")[1])
        recipe = Qwen2Profile.from_model_info(
            plan.model,
            chip=plan.policy.chip,
            quant=plan.policy.quant,
            ctx=plan.policy.ctx,
            chunk=plan.policy.prefill_chunk,
            history_kv=plan.policy.history_kv,
            num_core=4,
        )
        wanted = set(choose_recipe(recipe).layer_nets(layer))
    elif name == "top":
        wanted = {"embedding", "embedding_cache", "lm_head"}
    elif any(spec.name == name for spec in plan.net_plan.nets):
        wanted = {name}
    else:
        wanted = {spec.name for spec in plan.net_plan.nets}
    specs = [spec for spec in plan.net_plan.nets if spec.name in wanted]
    return BmodelInspection(
        path=path,
        nets=tuple(
            NetSignature(
                name=spec.name,
                inputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.inputs),
                outputs=tuple(TensorSignature(t.name, t.shape, t.dtype) for t in spec.outputs),
            )
            for spec in specs
        ),
        device_mem_bytes=1000,
        format="info",
    )


def _inspector(model_tool, path, *, log_path=None, **kwargs):
    del model_tool, kwargs
    plan = _inspector.plan
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("captured", encoding="utf-8")
    return _inspection_for(Path(path), plan)


def _run(plan, adapter, *, options=None, stream=None):
    _inspector.plan = plan
    return convert.run_convert(
        plan,
        stream=stream or io.StringIO(),
        options=options or convert.ConversionOptions(),
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        combine_runner=fake_combine_runner,
        inspector=_inspector,
        numeric_smoke=lambda *a, **k: __import__(
            "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
        ).NumericResult(status="skipped", backend="none", reason="no runner"),
    )


def test_two_level_combine_deletes_per_net_and_keeps_layer_bmodels(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    adapter = FakeHybridAdapter(plan, tmp_path)
    result = _run(
        plan,
        adapter,
        options=convert.ConversionOptions(
            two_level_combine=True, combine_mode="tree"
        ),
    )
    assert result.bmodel.is_file()
    layers_dir = result.output_dir / convert.LAYERS_DIR_NAME
    # The tree fold consumes the top and per-layer bmodels into the final.
    assert not (layers_dir / "top.bmodel").is_file()
    for layer in range(4):
        assert not (layers_dir / f"layer_{layer}.bmodel").is_file()
        for net in adapter.layer_nets(layer):
            assert not adapter.bmodel_path(net).is_file()
    manifest_document = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest_document["compile"]["combine_mode"] == "two_level_tree"
    assert manifest_document["stages"]["8192"]["status"] == "complete"
    assert manifest_document["kv"]["layout"] == "hybrid_full_kv_and_linear_state"
    assert manifest_document["kv"]["full_attention_layers"] == 1
    assert manifest_document["kv"]["linear_attention_layers"] == 3
    assert manifest_document["model"]["mtp"]["deferred"] is True


def test_resume_skips_completed_layers_with_combined_bmodels(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    options = convert.ConversionOptions(two_level_combine=False)
    first = FakeHybridAdapter(plan, tmp_path)
    first_result = _run(plan, first, options=options)
    first_bytes = first_result.bmodel.read_bytes()

    second = FakeHybridAdapter(plan, tmp_path)
    second_result = _run(plan, second, options=options)
    assert second.generated_layers == []
    assert second_result.bmodel.read_bytes() == first_bytes


def test_stage_preflight_rejects_when_disk_below_the_configured_minimum(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path)
    result = convert.stage_preflight(
        plan,
        output_dir=tmp_path / "out",
        env={"BMODEL_TOOLS_MIN_FREE_DISK_GB": "100000"},
    )
    assert result["ok"] is False
    assert "BMODEL_TOOLS_MIN_FREE_DISK_GB" in result["reason"]
    assert plan.policy.ctx == 8192


def test_run_matrix_records_256k_not_attempted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(tmp_path)
    options = convert.ConversionOptions(
        stages=(8192, 262144),
        require_stage=262144,
    )
    adapter = FakeHybridAdapter(plan, tmp_path)
    stream = io.StringIO()
    _inspector.plan = plan
    original = convert.stage_preflight

    def capped_preflight(plan_arg, *, output_dir, env=None):
        if plan_arg.policy.ctx == 262144:
            return {
                "ctx": 262144,
                "ok": False,
                "reason": (
                    "available host memory 1 KiB is below the estimated per-worker "
                    "peak 1 PiB"
                ),
            }
        return original(plan_arg, output_dir=output_dir, env=env)

    monkeypatch.setattr(convert, "stage_preflight", capped_preflight)
    with pytest.raises(CompileError, match="require-stage 262144"):
        convert.run_matrix(
            plan,
            stream=stream,
            options=options,
            env={"BMODEL_TOOLS_MIN_FREE_DISK_GB": "0"},
            adapter=adapter,
            deploy_runner=fake_deploy_runner,
            combine_runner=fake_combine_runner,
            inspector=_inspector,
            numeric_smoke=lambda *a, **k: __import__(
                "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
            ).NumericResult(status="skipped", backend="none", reason="no runner"),
        )
    matrix = json.loads((tmp_path / "out" / convert.MATRIX_FILENAME).read_text())
    assert matrix["stages"]["8192"]["status"] == "complete"
    assert matrix["stages"]["262144"]["status"] == "not_attempted"
    assert "host memory" in matrix["stages"]["262144"]["reason"]


def test_run_matrix_starts_32k_only_after_8k(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    options = convert.ConversionOptions(stages=(8192, 32768))
    adapter = FakeHybridAdapter(plan, tmp_path)
    _inspector.plan = plan
    convert.run_matrix(
        plan,
        stream=io.StringIO(),
        options=options,
        env={"BMODEL_TOOLS_MIN_FREE_DISK_GB": "0"},
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        combine_runner=fake_combine_runner,
        inspector=_inspector,
        numeric_smoke=lambda *a, **k: __import__(
            "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
        ).NumericResult(status="skipped", backend="none", reason="no runner"),
    )
    matrix = json.loads((tmp_path / "out" / convert.MATRIX_FILENAME).read_text())
    assert matrix["stages"]["8192"]["status"] == "complete"
    assert matrix["stages"]["32768"]["status"] == "complete"
    assert (tmp_path / "out" / "ctx_8192" / "model.bmodel").is_file()
    assert (tmp_path / "out" / "ctx_32768" / "model.bmodel").is_file()


def test_stage_output_dir_layout() -> None:
    assert convert.stage_output_dir("./out/x", 8192, multiple=False) == "./out/x"
    assert convert.stage_output_dir("./out/x", 8192, multiple=True) == "./out/x/ctx_8192"


def test_stock_combine_failure_falls_back_to_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(tmp_path)
    adapter = FakeHybridAdapter(plan, tmp_path)
    calls: list[str] = []

    def failing_stock(argv, *, cwd, **kwargs):
        del cwd, kwargs
        output = Path(argv[-1])
        calls.append(output.name)
        if ".accum" in output.name:
            return SimpleNamespace(returncode=137, stdout="", stderr="OOM")
        output.write_bytes(b"combined:" + "|".join(Path(item).stem for item in argv[2:-2]).encode())
        return SimpleNamespace(returncode=0, stdout="combined", stderr="")

    _inspector.plan = plan
    result = convert.run_convert(
        plan,
        stream=io.StringIO(),
        options=convert.ConversionOptions(
            two_level_combine=True, combine_mode="stock"
        ),
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        combine_runner=failing_stock,
        inspector=_inspector,
        numeric_smoke=lambda *a, **k: __import__(
            "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
        ).NumericResult(status="skipped", backend="none", reason="no runner"),
    )
    document = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert document["compile"]["combine_mode"] == "two_level_tree"
    assert document["compile"]["shim_used"] is True
    assert result.bmodel.is_file()
    assert any(".accum" in name for name in calls)


def test_one_shot_disk_gate_refuses_before_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(tmp_path)
    preflight = convert.stage_preflight(plan, output_dir=tmp_path / "out")
    assert preflight["one_shot_disk_bytes"] > preflight["required_disk_bytes"]
    free = preflight["required_disk_bytes"] + 1
    adapter = FakeHybridAdapter(plan, tmp_path)
    monkeypatch.setattr(
        convert.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=free, total=free, used=0),
    )
    with pytest.raises(CompileError, match="one-shot combine requires"):
        convert.run_convert(
            plan,
            stream=io.StringIO(),
            options=convert.ConversionOptions(two_level_combine=False),
            adapter=adapter,
            deploy_runner=fake_deploy_runner,
            combine_runner=fake_combine_runner,
            inspector=_inspector,
            numeric_smoke=lambda *a, **k: __import__(
                "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
            ).NumericResult(status="skipped", backend="none", reason="no runner"),
        )
    assert adapter.generated_layers == []


def test_comparison_records_kld_skip_reason(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    adapter = FakeHybridAdapter(plan, tmp_path)
    result = _run(
        plan,
        adapter,
        options=convert.ConversionOptions(two_level_combine=False),
    )
    numeric = result.comparison["numeric"]
    assert numeric["kld_status"] == "skipped"
    assert "top-k" in numeric["kld_reason"]
    assert result.comparison["capacity_checked"] is False
    assert result.comparison["reference_scope"] == "none"
    assert result.comparison["target_ctx"] == 8192
    assert len(result.comparison["layer_types"]) == 4


def test_run_layer_smoke_checks_block_kv_and_same_addr(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    adapter = FakeHybridAdapter(plan, tmp_path)
    _inspector.plan = plan
    report = convert.run_layer_smoke(
        plan,
        stream=io.StringIO(),
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        inspector=_inspector,
    )
    assert report["full_layer"] == 3
    assert report["linear_layer"] == 0
    assert report["full_has_block_kv"] is True
    assert report["linear_has_block_kv"] is False
    assert report["linear_cache_same_addr"] is True
    assert set(report["layers"]["3"]["nets"]) == {
        "block_3",
        "block_kv_3",
        "block_cache_3",
    }
    assert set(report["layers"]["0"]["nets"]) == {"block_0", "block_cache_0"}


def test_run_layer_smoke_records_per_layer_combine(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    adapter = FakeHybridAdapter(plan, tmp_path)
    _inspector.plan = plan
    report = convert.run_layer_smoke(
        plan,
        stream=io.StringIO(),
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        combine_runner=fake_combine_runner,
        inspector=_inspector,
        combine=True,
    )
    full = report["layers"]["3"]["combine"]
    assert full["ok"] is True
    assert full["nets"] == ["layer_3"] or set(full["nets"]) == {
        "block_3",
        "block_kv_3",
        "block_cache_3",
    }
    assert full["bytes"] > 0
    assert full["per_net_total_bytes"] == sum(
        report["layers"]["3"]["per_net_sizes"].values()
    )


def test_probe_256k_compiles_only_the_probe_nets(tmp_path: Path) -> None:
    plan = _plan(tmp_path, ctx=262144)
    adapter = FakeHybridAdapter(plan, tmp_path)
    report = convert.probe_256k(
        plan,
        stream=io.StringIO(),
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
    )
    assert report["ok"] is True
    assert report["probe_nets"] == [
        "block_3",
        "block_kv_3",
        "block_cache_3",
        "block_cache_0",
    ]
    assert report["sizes"]


def test_probe_256k_records_a_time_cap_failure(tmp_path: Path) -> None:
    plan = _plan(tmp_path, ctx=262144)
    adapter = FakeHybridAdapter(plan, tmp_path)
    report = convert.probe_256k(
        plan,
        stream=io.StringIO(),
        env={"BMODEL_TOOLS_STAGE_TIME_LIMIT_S": "0.000001"},
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
    )
    assert report["ok"] is False
    assert "STAGE_TIME_LIMIT_S" in report["reason"]


def test_run_matrix_skips_256k_when_the_probe_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(tmp_path)
    options = convert.ConversionOptions(stages=(8192, 262144))
    adapter = FakeHybridAdapter(plan, tmp_path)
    _inspector.plan = plan
    monkeypatch.setattr(
        convert,
        "probe_256k",
        lambda *a, **k: {
            "ok": False,
            "reason": "the probe took 100s, above the 10s cap",
            "duration_s": 100.0,
        },
    )
    convert.run_matrix(
        plan,
        stream=io.StringIO(),
        options=options,
        env={"BMODEL_TOOLS_MIN_FREE_DISK_GB": "0"},
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        combine_runner=fake_combine_runner,
        inspector=_inspector,
        numeric_smoke=lambda *a, **k: __import__(
            "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
        ).NumericResult(status="skipped", backend="none", reason="no runner"),
    )
    matrix = json.loads((tmp_path / "out" / convert.MATRIX_FILENAME).read_text())
    assert matrix["stages"]["262144"]["status"] == "not_attempted"
    assert "probe" in matrix["stages"]["262144"]["reason"]


def test_auto_combine_uses_tree_when_ram_is_low(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(tmp_path)
    adapter = FakeHybridAdapter(plan, tmp_path)
    values = iter([10**12, 1, 1])
    monkeypatch.setattr(
        convert.defaults, "read_available_memory_bytes", lambda: next(values)
    )
    _inspector.plan = plan
    result = convert.run_convert(
        plan,
        stream=io.StringIO(),
        options=convert.ConversionOptions(two_level_combine=True),
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        combine_runner=fake_combine_runner,
        inspector=_inspector,
        numeric_smoke=lambda *a, **k: __import__(
            "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
        ).NumericResult(status="skipped", backend="none", reason="no runner"),
    )
    document = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert document["compile"]["combine_mode"] == "two_level_tree"
    assert document["compile"]["combine_strategy"]["requested"] == "auto"
    assert document["compile"]["combine_strategy"]["mode"] == "tree"
    assert document["compile"]["shim_used"] is True
