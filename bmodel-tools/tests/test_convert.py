from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmodel_tools import cli, convert, info
from bmodel_tools.compiler.inspect import BmodelInspection, NetSignature, TensorSignature
from bmodel_tools.compiler.recipe import (
    Qwen2Profile,
    choose_recipe,
)
from bmodel_tools.compiler.runtime import CompilerRuntime
from bmodel_tools.errors import CompileError, CompilerEnvironmentError


def _plan(tmp_path: Path, hf_dir: Path) -> convert.ConversionPlan:
    return convert.create_plan(
        str(hf_dir), output_dir=str(tmp_path / "out"), workers=1
    )


class FakeAdapter:
    def __init__(self, plan: convert.ConversionPlan, tmp_path: Path) -> None:
        self.plan = plan
        self.events: list[tuple[str, object]] = []
        self.runtime = CompilerRuntime(
            python_version=(3, 10),
            tpu_mlir_version="1.31",
            binaries={
                "model_deploy.py": "model_deploy.py",
                "model_tool": "model_tool",
                "tpuc-opt": "tpuc-opt",
            },
        )
        profile = Qwen2Profile.from_model_info(
            plan.model,
            chip=plan.policy.chip,
            quant=plan.policy.quant,
            ctx=plan.policy.ctx,
            chunk=plan.policy.prefill_chunk,
            history_kv=plan.policy.history_kv,
        )
        profile = Qwen2Profile(**{**profile.__dict__, "num_core": 64})
        self.recipe = choose_recipe(profile)
        self.bmodel_dir = tmp_path / "bmodel"
        self.config_dir = tmp_path / "config"
        self.generated_layers: list[int] = []

    def initialize(self) -> None:
        self.events.append(("init", None))
        self.bmodel_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)

    def generate_top(self) -> list[str]:
        self.events.append(("generate", "top"))
        nets = ["embedding", "embedding_cache", "lm_head"]
        for net in nets:
            self.mlir_path(net).parent.mkdir(parents=True, exist_ok=True)
            self.mlir_path(net).write_text("mlir", encoding="utf-8")
        return nets

    def generate_layer(self, layer: int) -> list[str]:
        self.events.append(("generate", layer))
        self.generated_layers.append(layer)
        nets = [f"block_{layer}", f"block_cache_{layer}"]
        for net in nets:
            self.mlir_path(net).parent.mkdir(parents=True, exist_ok=True)
            self.mlir_path(net).write_text("mlir", encoding="utf-8")
        return nets

    def mlir_path(self, net: str) -> Path:
        return self.bmodel_dir / net / f"{net}.mlir"

    def bmodel_path(self, net: str) -> Path:
        return self.bmodel_dir / net / f"{net}.bmodel"

    def cleanup_npz(self) -> None:
        self.events.append(("cleanup", None))


def fake_deploy_runner(argv, *, cwd, **kwargs):
    del kwargs
    events = fake_deploy_runner.events  # type: ignore[attr-defined]
    model = Path(argv[argv.index("--model") + 1])
    net = model.stem
    events.append(("compile", net))
    if getattr(fake_deploy_runner, "fail_net", None) == net:
        return SimpleNamespace(returncode=1, stdout="", stderr="boom")
    assert "--gen_test_input" not in argv
    (Path(cwd) / model).write_bytes(b"bmodel:" + net.encode())
    return SimpleNamespace(returncode=0, stdout="ok", stderr="")


def fake_combine_runner(argv, *, cwd, **kwargs):
    del kwargs
    fake_combine_runner.events.append(("combine", tuple(argv)))  # type: ignore[attr-defined]
    output = Path(argv[-1])
    output.write_bytes(b"combined")
    return SimpleNamespace(returncode=0, stdout="combined", stderr="")


def _signature_from_spec(spec: info.NetSpec) -> NetSignature:
    return NetSignature(
        name=spec.name,
        inputs=tuple(
            TensorSignature(t.name, t.shape, t.dtype) for t in spec.inputs
        ),
        outputs=tuple(
            TensorSignature(t.name, t.shape, t.dtype) for t in spec.outputs
        ),
    )


def fake_inspector(model_tool, path, *, log_path=None, **kwargs):
    del model_tool, kwargs
    fake_inspector.paths.append(Path(path))  # type: ignore[attr-defined]
    plan = fake_inspector.plan  # type: ignore[attr-defined]
    net_plan = info.build_net_plan(
        plan.model,
        ctx=plan.policy.ctx,
        chunk=plan.policy.prefill_chunk,
        history_kv=plan.policy.history_kv,
    )
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("captured", encoding="utf-8")
    return BmodelInspection(
        path=Path(path),
        nets=tuple(_signature_from_spec(spec) for spec in net_plan.nets),
        device_mem_bytes=10_000,
        format="info",
    )


def _reset_fakes() -> None:
    fake_deploy_runner.events = []  # type: ignore[attr-defined]
    fake_deploy_runner.fail_net = None  # type: ignore[attr-defined]
    fake_combine_runner.events = []  # type: ignore[attr-defined]
    fake_inspector.paths = []  # type: ignore[attr-defined]


def _run(
    plan: convert.ConversionPlan,
    tmp_path: Path,
    *,
    adapter: FakeAdapter | None = None,
    reference: Path | None = None,
    options: convert.ConversionOptions | None = None,
    stream: io.StringIO | None = None,
    fail_net: str | None = None,
):
    _reset_fakes()
    fake_inspector.plan = plan  # type: ignore[attr-defined]
    adapter = adapter or FakeAdapter(plan, tmp_path)
    fake_deploy_runner.events = adapter.events  # type: ignore[attr-defined]
    fake_combine_runner.events = adapter.events  # type: ignore[attr-defined]
    fake_deploy_runner.fail_net = fail_net  # type: ignore[attr-defined]
    if reference is not None:
        reference.write_bytes(b"reference")
    return convert.run_convert(
        plan,
        stream=stream or io.StringIO(),
        options=options
        or convert.ConversionOptions(reference=str(reference) if reference else None),
        adapter=adapter,
        deploy_runner=fake_deploy_runner,
        combine_runner=fake_combine_runner,
        inspector=fake_inspector,
        numeric_smoke=lambda *a, **k: __import__(
            "bmodel_tools.compare.numeric", fromlist=["NumericResult"]
        ).NumericResult(status="skipped", backend="none", reason="no runner"),
    )


def test_host_python_without_tpu_mlir_fails_before_output(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)
    with pytest.raises(CompilerEnvironmentError) as exc:
        convert.run_convert(
            plan,
            stream=io.StringIO(),
            python_version=(3, 13),
            module_importer=lambda name: object(),
        )
    message = str(exc.value)
    assert "Python 3.10" in message
    assert "tpu_mlir==1.31" in message
    assert not Path(plan.policy.output_dir).exists()


def test_python_310_without_tpu_mlir_fails_with_wheel_message(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)

    def missing_importer(name: str) -> object:
        raise ModuleNotFoundError(name)

    with pytest.raises(CompilerEnvironmentError) as exc:
        convert.run_convert(
            plan,
            stream=io.StringIO(),
            python_version=(3, 10),
            module_importer=missing_importer,
        )
    assert "wheel" in str(exc.value)
    assert not Path(plan.policy.output_dir).exists()


def test_pipeline_produces_artifacts_and_per_layer_barrier(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)
    adapter = FakeAdapter(plan, tmp_path)
    reference = tmp_path / "reference.bmodel"
    stream = io.StringIO()

    result = _run(plan, tmp_path, adapter=adapter, reference=reference, stream=stream)

    assert result.bmodel.is_file()
    assert result.tokenizer_gguf.is_file()
    assert result.manifest_path.is_file()
    assert result.comparison_path.is_file()
    assert result.comparison["structural"]["status"] == "pass"
    assert result.comparison["numeric"]["status"] == "skipped"

    events = adapter.events
    top_compiles = [event for event in events if event[0] == "compile"][:3]
    assert top_compiles == [
        ("compile", "embedding"),
        ("compile", "embedding_cache"),
        ("compile", "lm_head"),
    ]
    for layer in range(plan.model.n_layers):
        assert ("compile", f"block_{layer}") in events
        assert ("compile", f"block_cache_{layer}") in events
        generate_index = events.index(("generate", layer))
        compile_index = events.index(("compile", f"block_cache_{layer}"))
        assert generate_index < compile_index
        next_generate = (
            events.index(("generate", layer + 1)) if layer + 1 < plan.model.n_layers else None
        )
        if next_generate is not None:
            assert compile_index < next_generate
    assert len(adapter.generated_layers) == plan.model.n_layers

    manifest_document = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest_document["manifest_version"] == 1
    assert manifest_document["artifacts"]["bmodel"] == "model.bmodel"
    assert not Path(manifest_document["policy"]["output_dir"]).is_absolute()
    assert "/workspace" not in json.dumps(
        {
            "artifacts": manifest_document["artifacts"],
            "output_dir": manifest_document["policy"]["output_dir"],
        }
    )
    assert manifest_document["compile"]["per_net_bmodel_bytes"]
    assert manifest_document["comparison"]["structural"] == "pass"
    names = {entry["name"] for entry in manifest_document["nets"]}
    assert "block_0" in names and "block_cache_0" in names and "lm_head" in names
    state = json.loads(result.state_path.read_text(encoding="utf-8"))
    assert state["nets"]["embedding"]["status"] == "complete"
    assert "bmodel_sha256" in state["nets"]["embedding"]
    assert list((tmp_path / "bmodel").rglob("*.mlir")) == []
    assert list((tmp_path / "bmodel").rglob("*.npz")) == []


def test_keep_intermediates_preserves_mlir(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)
    reference = tmp_path / "reference.bmodel"
    options = convert.ConversionOptions(
        reference=str(reference),
        keep_intermediates=True,
    )
    _run(
        plan,
        tmp_path,
        adapter=FakeAdapter(plan, tmp_path),
        reference=reference,
        options=options,
    )
    assert (tmp_path / "bmodel" / "block_0" / "block_0.mlir").is_file()


def test_resume_skips_completed_layers(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)
    reference = tmp_path / "reference.bmodel"
    _run(plan, tmp_path, adapter=FakeAdapter(plan, tmp_path), reference=reference)

    second = FakeAdapter(plan, tmp_path)
    result = _run(plan, tmp_path, adapter=second, reference=reference)
    assert second.generated_layers == []
    assert result.comparison["structural"]["status"] == "pass"


def test_no_resume_rebuilds_all_layers(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)
    no_resume_plan = convert.ConversionPlan(
        resolved=plan.resolved,
        model=plan.model,
        policy=__import__("dataclasses").replace(plan.policy, resume=False),
        net_plan=plan.net_plan,
        estimate=plan.estimate,
    )
    reference = tmp_path / "reference.bmodel"
    _run(
        no_resume_plan,
        tmp_path,
        adapter=FakeAdapter(no_resume_plan, tmp_path),
        reference=reference,
    )
    second = FakeAdapter(no_resume_plan, tmp_path)
    _run(no_resume_plan, tmp_path, adapter=second, reference=reference)
    assert second.generated_layers == list(range(plan.model.n_layers))


def test_failed_layer_preserves_previous_combined_bmodel(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    plan = _plan(tmp_path, hf_dir)
    output_dir = Path(plan.policy.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    previous = output_dir / "model.bmodel"
    previous.write_bytes(b"previous-good")

    with pytest.raises(CompileError):
        _run(
            plan,
            tmp_path,
            adapter=FakeAdapter(plan, tmp_path),
            stream=io.StringIO(),
            fail_net="block_0",
        )
    assert previous.read_bytes() == b"previous-good"
    assert (tmp_path / "bmodel" / "block_0" / "block_0.mlir").is_file()


@pytest.mark.skipif(
    sys.version_info[:2] == (3, 10) and importlib.util.find_spec("tpu_mlir") is not None,
    reason="a ready compiler environment correctly proceeds instead of failing",
)
def test_cli_convert_reports_missing_environment(
    tmp_path: Path,
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "out"

    code = cli.main([str(hf_dir), "--out", str(output_dir), "--workers", "1"])
    captured = capsys.readouterr()

    assert code == 3
    assert "Python 3.10" in captured.err
    assert not output_dir.exists()


def test_info_and_download_never_import_tpu_mlir_or_need_python_310(
    tmp_path: Path,
    hf_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    monkeypatch.delitem(sys.modules, "tpu_mlir", raising=False)

    assert cli.main(["--info", str(hf_dir)]) == 0
    assert "tpu_mlir" not in sys.modules

    assert cli.main(["--download", str(hf_dir)]) == 0
    assert "tpu_mlir" not in sys.modules
    capsys.readouterr()


def test_output_layout_and_resume_state(tmp_path: Path) -> None:
    layout = convert.output_layout("./out/example")
    assert layout["bmodel"].endswith("/model.bmodel")
    assert layout["tokenizer_gguf"].endswith("/tokenizer.gguf")
    assert layout["manifest"].endswith("/manifest.json")
    assert layout["comparison"].endswith("/comparison.json")
    assert convert.resume_state_path("./out/example") == Path("out/example/state.json")
    assert convert.load_resume_state("./out/example") == {}
