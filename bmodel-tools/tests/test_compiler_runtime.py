from __future__ import annotations

from types import SimpleNamespace

import pytest

from bmodel_tools.compiler.runtime import (
    CompilerRuntime,
    find_binary,
    probe,
    resolve_binaries,
)
from bmodel_tools.errors import CompilerAdapterError, CompilerEnvironmentError


class FakeLlmConverter:
    def gen_embedding_lmhead_mlir(self) -> None:
        pass

    def gen_block_mlir(self, layer: int) -> None:
        pass

    def gen_config(self) -> None:
        pass

    def load_pretrained(self, config) -> None:
        pass


class FakeLlmLoad:
    def read(self, key: str):
        raise NotImplementedError

    def is_exist(self, key: str) -> bool:
        return False


class FakeSafetensorsModelHandle:
    pass


def _modules(*, converter=FakeLlmConverter, load=FakeLlmLoad):
    return {
        "tpu_mlir": SimpleNamespace(__version__="1.31"),
        "llm.LlmConverter": SimpleNamespace(LlmConverter=converter),
        "llm.LlmLoad": SimpleNamespace(LlmLoad=load),
        "llm.ModelHandle": SimpleNamespace(SafetensorsModelHandle=FakeSafetensorsModelHandle),
    }


def _importer(modules):
    def load(name: str):
        if name not in modules:
            raise ModuleNotFoundError(name)
        return modules[name]

    return load


def _which_all_present(name: str) -> str:
    return f"/opt/tpu/{name}"


def test_probe_rejects_non_python_310() -> None:
    with pytest.raises(CompilerEnvironmentError, match="Python 3.10"):
        probe(python_version=(3, 13))


def test_probe_rejects_missing_wheel() -> None:
    modules = _modules()
    modules.pop("tpu_mlir")
    with pytest.raises(CompilerEnvironmentError, match="tpu_mlir==1.31"):
        probe(
            python_version=(3, 10),
            module_importer=_importer(modules),
            which=_which_all_present,
        )


def test_probe_rejects_missing_converter_class() -> None:
    modules = _modules()
    modules["llm.LlmConverter"] = SimpleNamespace()
    with pytest.raises(CompilerAdapterError, match="LlmConverter"):
        probe(
            python_version=(3, 10),
            module_importer=_importer(modules),
            which=_which_all_present,
        )


def test_probe_rejects_missing_converter_method() -> None:
    class Incomplete:
        def gen_embedding_lmhead_mlir(self) -> None:
            pass

    modules = _modules(converter=Incomplete)
    with pytest.raises(CompilerAdapterError, match="gen_block_mlir"):
        probe(
            python_version=(3, 10),
            module_importer=_importer(modules),
            which=_which_all_present,
        )


def test_probe_rejects_missing_load_method() -> None:
    class IncompleteLoad:
        def read(self, key: str):
            raise NotImplementedError

    modules = _modules(load=IncompleteLoad)
    with pytest.raises(CompilerAdapterError, match="is_exist"):
        probe(
            python_version=(3, 10),
            module_importer=_importer(modules),
            which=_which_all_present,
        )


def test_probe_rejects_missing_binary() -> None:
    with pytest.raises(CompilerEnvironmentError, match="model_deploy.py"):
        probe(
            python_version=(3, 10),
            module_importer=_importer(_modules()),
            which=lambda name: None if name == "model_deploy.py" else f"/opt/{name}",
            executable="/nonexistent/python",
        )


def test_probe_rejects_unpinned_wheel_version() -> None:
    modules = _modules()
    modules["tpu_mlir"] = SimpleNamespace(__version__="1.30.2")
    with pytest.raises(CompilerEnvironmentError, match="1.30.2"):
        probe(
            python_version=(3, 10),
            module_importer=_importer(modules),
            which=_which_all_present,
        )


def test_successful_probe_records_versions_and_binaries() -> None:
    runtime = probe(
        python_version=(3, 10),
        module_importer=_importer(_modules()),
        which=_which_all_present,
    )
    assert isinstance(runtime, CompilerRuntime)
    assert runtime.python_version == (3, 10)
    assert runtime.tpu_mlir_version == "1.31"
    assert set(runtime.binaries) == {"model_deploy.py", "model_tool", "tpuc-opt"}
    payload = runtime.to_dict()
    assert payload["python"] == "3.10"
    assert payload["tpu_mlir"] == "1.31"


def test_probe_can_skip_binaries_for_a_dry_run() -> None:
    runtime = probe(
        python_version=(3, 10),
        module_importer=_importer(_modules()),
        require_binaries=False,
    )
    assert runtime.binaries == {}


def test_find_binary_falls_back_next_to_interpreter(tmp_path) -> None:
    executable = tmp_path / "python"
    executable.write_text("", encoding="utf-8")
    sibling = tmp_path / "model_tool"
    sibling.write_text("#!/bin/sh\n", encoding="utf-8")
    sibling.chmod(0o755)
    assert find_binary("model_tool", which=lambda name: None, executable=str(executable)) == str(
        sibling
    )


def test_probe_prefers_real_tools_under_tpuc_root(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TPUC_ROOT", str(tmp_path))
    real = {
        "model_deploy.py": tmp_path / "python" / "tools" / "model_deploy.py",
        "model_tool": tmp_path / "bin" / "model_tool",
        "tpuc-opt": tmp_path / "bin" / "tpuc-opt",
    }
    for path in real.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        path.chmod(0o755)

    runtime = probe(
        python_version=(3, 10),
        module_importer=_importer(_modules()),
        which=lambda name: f"/usr/local/bin/{name}",
    )
    assert runtime.binaries == {name: str(path) for name, path in real.items()}


def test_resolve_binaries_names_every_missing_binary() -> None:
    with pytest.raises(CompilerEnvironmentError) as exc:
        resolve_binaries(which=lambda name: None, executable="/nonexistent/python")
    message = str(exc.value)
    assert "model_deploy.py" in message
    assert "model_tool" in message
    assert "tpuc-opt" in message
