from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from qwen36_fixture import write_qwen36_config

from bmodel_tools import defaults, info
from bmodel_tools.compiler.adapter import ConverterAdapter, build_args
from bmodel_tools.compiler.deploy import build_layer_tasks, build_top_tasks
from bmodel_tools.compiler.recipe import Qwen2Profile, choose_recipe
from bmodel_tools.errors import CompilerAdapterError

FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
LINEAR_LAYERS = tuple(index for index in range(40) if index not in FULL_LAYERS)


class FakeConverterBase:
    instances: list[FakeConverterBase] = []
    calls: list[str] = []

    def __init__(self, args, config, loader=None):
        self.args = args
        self.config = config
        self.loader = loader
        self.bmodel_dir = Path(args.out_dir) / "bmodel"
        self.config_dir = Path(args.out_dir) / "config"
        self.bmodel_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.num_core = 4
        self.llm_config = SimpleNamespace(
            layer_types=[
                "full_attention" if index % 4 == 3 else "linear_attention"
                for index in range(40)
            ]
        )
        FakeConverterBase.instances.append(self)

    def gen_config(self):
        FakeConverterBase.calls.append("gen_config")

    def gen_embedding_lmhead_mlir(self):
        FakeConverterBase.calls.append("gen_embedding_lmhead_mlir")

    def gen_block_mlir(self, index):
        FakeConverterBase.calls.append(f"gen_block_mlir:{index}")

    def use_small_mask(self):
        return True

    # Forbidden all-layer surfaces that the adapter must never call.
    def gen_all_mlir(self):
        FakeConverterBase.calls.append("FORBIDDEN:gen_all_mlir")

    def compile_all(self):
        FakeConverterBase.calls.append("FORBIDDEN:compile_all")

    def execute_tasks(self):
        FakeConverterBase.calls.append("FORBIDDEN:execute_tasks")

    def run(self):
        FakeConverterBase.calls.append("FORBIDDEN:run")


class FakeLlmConverter(FakeConverterBase):
    def __init__(self, args, config, loader=None):
        super().__init__(args, config, loader=loader)
        self.llm_config = SimpleNamespace()


class FakeQwen35Converter(FakeConverterBase):
    pass


class FakeSafetensorsHandle:
    def __init__(self, path):
        self.path = path


class FakeGGUFHandle:
    def __init__(self, path):
        self.path = path


def _fake_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeConverterBase.instances = []
    FakeConverterBase.calls = []

    tpu_mlir = ModuleType("tpu_mlir")
    llm = ModuleType("llm")
    llm_converter = ModuleType("llm.LlmConverter")
    llm_converter.LlmConverter = FakeLlmConverter
    qwen_converter = ModuleType("llm.Qwen3_5Converter")
    qwen_converter.Qwen3_5Converter = FakeQwen35Converter
    handle = ModuleType("llm.ModelHandle")
    handle.SafetensorsModelHandle = FakeSafetensorsHandle
    handle.GGUFModelHandle = FakeGGUFHandle
    handle.create_gguf_config = lambda reader, **kwargs: SimpleNamespace(**kwargs)
    modules = {
        "tpu_mlir": tpu_mlir,
        "llm": llm,
        "llm.LlmConverter": llm_converter,
        "llm.Qwen3_5Converter": qwen_converter,
        "llm.ModelHandle": handle,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def _profile(model: info.ModelInfo, *, chip: str = "cv84x6", history: bool = True):
    hybrid = bool(getattr(model, "layer_types", ()))
    policy = defaults.resolve_policy(
        model,
        chip=chip,
        ctx=8192,
        chunk=2048,
        source_quant={"group_size": 128, "symmetric": True} if hybrid else None,
    )
    profile = Qwen2Profile.from_model_info(
        model,
        chip=policy.chip,
        quant=policy.quant,
        ctx=policy.ctx,
        chunk=policy.prefill_chunk,
        history_kv=policy.history_kv,
        num_core=policy.num_core or 1,
        quant_group_size=policy.quant_group_size,
        quant_symmetric=policy.quant_symmetric,
    )
    return choose_recipe(profile)


def _runtime():
    from bmodel_tools.compiler.runtime import CompilerRuntime

    return CompilerRuntime(
        python_version=(3, 10),
        tpu_mlir_version="1.31",
        binaries={"model_deploy.py": "model_deploy.py", "model_tool": "model_tool"},
    )


@pytest.fixture(scope="module")
def qwen36_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_qwen36_config(tmp_path_factory.mktemp("qwen36-adapter"))


def test_selects_qwen3_5_converter_for_hybrid(
    qwen36_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_modules(monkeypatch)
    model = info.model_info_from_hf_dir(qwen36_dir)
    recipe = _profile(model)
    adapter = ConverterAdapter(
        runtime=_runtime(),
        source_dir=qwen36_dir,
        output_dir=tmp_path / "out",
        recipe=recipe,
        config_loader=lambda path: SimpleNamespace(),
    )
    adapter.initialize()
    assert isinstance(adapter.converter, FakeQwen35Converter)
    assert adapter.converter_name == "llm.Qwen3_5Converter.Qwen3_5Converter"
    assert "gen_config" in FakeConverterBase.calls


def test_build_args_carries_the_full_qwen35_surface(
    qwen36_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_modules(monkeypatch)
    model = info.model_info_from_hf_dir(qwen36_dir)
    recipe = _profile(model)
    args = build_args(recipe, source_dir=qwen36_dir, output_dir=tmp_path / "out")
    assert args.seq_length == 8192
    assert args.max_input_length == 2048
    assert args.chunk_length == 0
    assert args.q_group_size == 128
    assert args.symmetric is True
    assert args.chip == "cv84x6"
    assert args.num_core == 4
    assert args.num_device == 1
    assert args.batch == 1
    assert args.use_history_kv is True
    assert args.dynamic is True
    assert args.mtp is False
    assert args.mtp_draft_len == 1
    assert args.mtp_vocab_size == 0
    assert args.llm_only is True
    assert args.gen_test_input is False
    assert args.max_pixels % (32 * 32) == 0


def test_per_layer_calls_and_hybrid_net_returns(
    qwen36_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_modules(monkeypatch)
    model = info.model_info_from_hf_dir(qwen36_dir)
    recipe = _profile(model)
    adapter = ConverterAdapter(
        runtime=_runtime(),
        source_dir=qwen36_dir,
        output_dir=tmp_path / "out",
        recipe=recipe,
        config_loader=lambda path: SimpleNamespace(),
    )
    adapter.initialize()
    full_nets = adapter.generate_layer(3)
    linear_nets = adapter.generate_layer(0)
    assert full_nets == ["block_3", "block_kv_3", "block_cache_3"]
    assert linear_nets == ["block_0", "block_cache_0"]
    assert FakeConverterBase.calls.count("gen_block_mlir:3") == 1
    assert FakeConverterBase.calls.count("gen_block_mlir:0") == 1
    assert not any(call.startswith("FORBIDDEN:") for call in FakeConverterBase.calls)


def test_dense_model_keeps_the_m1_converter_and_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_model: info.ModelInfo
) -> None:
    _fake_modules(monkeypatch)
    _write_dense_config(tmp_path)
    recipe = _profile(tiny_model, chip="bm1684x")
    adapter = ConverterAdapter(
        runtime=_runtime(),
        source_dir=tmp_path,
        output_dir=tmp_path / "out",
        recipe=recipe,
        config_loader=lambda path: SimpleNamespace(),
    )
    adapter.initialize()
    assert isinstance(adapter.converter, FakeLlmConverter)
    assert adapter.converter_name == "llm.LlmConverter.LlmConverter"
    args = adapter.converter.args
    assert args.llm_only is False
    assert args.q_group_size == 64
    assert args.symmetric is False


def test_gguf_source_uses_the_gguf_handle(
    qwen36_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_modules(monkeypatch)
    model = info.model_info_from_hf_dir(qwen36_dir)
    recipe = _profile(model)
    fake_gguf = ModuleType("gguf")

    class FakeReader:
        def __init__(self, path):
            self.path = path

    fake_gguf.GGUFReader = FakeReader
    monkeypatch.setitem(sys.modules, "gguf", fake_gguf)
    gguf_path = tmp_path / "model.gguf"
    gguf_path.write_bytes(b"gguf")
    adapter = ConverterAdapter(
        runtime=_runtime(),
        source_dir=tmp_path,
        output_dir=tmp_path / "out",
        recipe=recipe,
        source_kind="local_gguf",
        gguf_path=gguf_path,
    )
    adapter.initialize()
    assert isinstance(adapter.loader, FakeGGUFHandle)
    assert adapter.loader.path == str(gguf_path)


def test_missing_converter_surface_fails_typed(
    qwen36_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_modules(monkeypatch)
    module = sys.modules["llm.Qwen3_5Converter"]

    class Broken:
        def __init__(self, *args, **kwargs):
            pass

        def gen_config(self):
            pass

    module.Qwen3_5Converter = Broken
    model = info.model_info_from_hf_dir(qwen36_dir)
    recipe = _profile(model)
    adapter = ConverterAdapter(
        runtime=_runtime(),
        source_dir=qwen36_dir,
        output_dir=tmp_path / "out",
        recipe=recipe,
        config_loader=lambda path: SimpleNamespace(),
    )
    with pytest.raises(CompilerAdapterError, match="gen_embedding_lmhead_mlir"):
        adapter.initialize()


def test_deploy_argv_is_layer_type_aware(
    qwen36_dir: Path, tmp_path: Path
) -> None:
    model = info.model_info_from_hf_dir(qwen36_dir)
    recipe = _profile(model)
    full_tasks = build_layer_tasks(
        "model_deploy.py",
        recipe,
        3,
        bmodel_dir=tmp_path,
        log_dir=tmp_path,
        workers=1,
    )
    linear_tasks = build_layer_tasks(
        "model_deploy.py",
        recipe,
        0,
        bmodel_dir=tmp_path,
        log_dir=tmp_path,
        workers=1,
    )
    assert [task.net for task in full_tasks] == ["block_3", "block_kv_3", "block_cache_3"]
    assert [task.net for task in linear_tasks] == ["block_0", "block_cache_0"]

    full_cache = next(task for task in full_tasks if task.net == "block_cache_3")
    linear_cache = next(task for task in linear_tasks if task.net == "block_cache_0")
    assert full_cache.metadata["addr_mode"] == "io_alone"
    assert linear_cache.metadata["addr_mode"] == "io_alone"
    assert "0:0,1:1" in linear_cache.argv
    assert "0:0,1:1" not in full_cache.argv

    for task in [*full_tasks, *linear_tasks]:
        assert "--gen_test_input" not in task.argv
        assert task.argv[task.argv.index("--q_group_size") + 1] == "128"
        assert "--q_symmetric" in task.argv
        assert task.argv[task.argv.index("--num_core") + 1] == "4"

    block = next(task for task in full_tasks if task.net == "block_3")
    block_kv = next(task for task in full_tasks if task.net == "block_kv_3")
    assert "--dynamic" in block.argv
    assert "--dynamic" in block_kv.argv
    assert "--dynamic" not in full_cache.argv


def test_top_tasks_stay_minimal(qwen36_dir: Path, tmp_path: Path) -> None:
    model = info.model_info_from_hf_dir(qwen36_dir)
    recipe = _profile(model)
    tasks = build_top_tasks(
        "model_deploy.py",
        recipe,
        bmodel_dir=tmp_path,
        log_dir=tmp_path,
    )
    assert [task.net for task in tasks] == ["embedding", "embedding_cache", "lm_head"]
    for task in tasks:
        assert "--gen_test_input" not in task.argv


def _write_dense_config(directory: Path) -> None:
    import json

    (directory / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "num_hidden_layers": 2,
                "hidden_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "intermediate_size": 128,
                "vocab_size": 100,
                "max_position_embeddings": 32768,
            }
        ),
        encoding="utf-8",
    )
