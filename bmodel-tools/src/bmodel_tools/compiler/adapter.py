"""Thin lifecycle wrapper around the upstream ``tpu_mlir==1.31`` converter.

The adapter only calls individual ``gen_*`` methods.  It never calls
``gen_all_mlir()``, ``compile_all()``, ``execute_tasks()``, or ``run()``.
"""

from __future__ import annotations

import contextlib
import gc
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..errors import CompileError, CompilerAdapterError
from .recipe import DeployRecipe


@contextlib.contextmanager
def pushd(directory: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)


def build_args(recipe: DeployRecipe, *, source_dir: Path, output_dir: Path) -> SimpleNamespace:
    profile = recipe.profile
    return SimpleNamespace(
        model_path=str(source_dir),
        seq_length=profile.ctx,
        max_input_length=profile.chunk,
        chunk_length=0,
        quantize=profile.quant,
        q_group_size=64,
        chip=profile.chip,
        num_device=profile.num_device,
        distribute_strategy=None,
        batch=profile.batch,
        num_core=0,
        lora_max_rank=0,
        symmetric=False,
        embedding_disk=False,
        do_sample=not recipe.uses_topk_head,
        use_history_kv=profile.history_kv,
        dynamic=recipe.dynamic,
        debug=False,
        gen_test_input=False,
        only_mlir=False,
        out_dir=str(output_dir),
        again=False,
        vit_quantize="auto",
        vit_calibration_table=None,
        mtp=False,
        mtp_draft_len=1,
        mtp_vocab_size=0,
        llm_only=False,
        max_pixels=768 * 768,
        max_shape=[768, 768],
        audio_length=0,
        mmproj=None,
        dynamic_vit=False,
        input_length_list=False,
    )


class ConverterAdapter:
    """Own one upstream converter instance and its working directory."""

    def __init__(
        self,
        *,
        runtime: Any,
        source_dir: Path | str,
        output_dir: Path | str,
        recipe: DeployRecipe,
        module_importer: Any | None = None,
        config_loader: Any | None = None,
    ) -> None:
        self.runtime = runtime
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.recipe = recipe
        self._module_importer = module_importer
        self._config_loader = config_loader
        self.converter: Any | None = None
        self.config: Any | None = None
        self.loader: Any | None = None
        self.bmodel_dir: Path | None = None
        self.config_dir: Path | None = None

    def _import(self, name: str) -> Any:
        if self._module_importer is not None:
            return self._module_importer(name)
        import importlib

        return importlib.import_module(name)

    def _load_config(self) -> Any:
        if self._config_loader is not None:
            return self._config_loader(self.source_dir)
        try:
            from transformers import AutoConfig  # type: ignore[import-not-found]

            return AutoConfig.from_pretrained(
                str(self.source_dir),
                local_files_only=True,
                trust_remote_code=False,
            )
        except Exception as exc:
            # Upstream's compat loader handles config layouts that the host
            # transformers version does not know about.
            compat = self._import("llm.transformers_compat")
            loader = getattr(compat, "load_auto_config", None)
            if loader is None:
                raise CompilerAdapterError(
                    "cannot load the HF config: neither transformers.AutoConfig nor "
                    "llm.transformers_compat.load_auto_config is available"
                ) from exc
            return loader(str(self.source_dir), trust_remote_code=True)

    def initialize(self) -> None:
        """Construct the converter, write config, and resolve its directories."""

        try:
            import torch  # type: ignore[import-not-found]

            torch.set_num_threads(1)
        except ImportError:
            pass
        os.environ.setdefault("LLM_GEN_MLIR_WORKERS", "1")

        # Importing tpu_mlir extends sys.path with its ``python/`` directory, so
        # the top-level ``llm`` package is importable only afterwards.
        self._import("tpu_mlir")
        converter_module = self._import("llm.LlmConverter")
        handle_module = self._import("llm.ModelHandle")
        converter_class = getattr(converter_module, "LlmConverter", None)
        handle_class = getattr(handle_module, "SafetensorsModelHandle", None)
        if converter_class is None:
            raise CompilerAdapterError("llm.LlmConverter.LlmConverter is missing")
        if handle_class is None:
            raise CompilerAdapterError("llm.ModelHandle.SafetensorsModelHandle is missing")

        self.config = self._load_config()
        try:
            self.loader = handle_class(str(self.source_dir))
            args = build_args(
                self.recipe,
                source_dir=self.source_dir,
                output_dir=self.output_dir,
            )
            self.converter = converter_class(args, self.config, loader=self.loader)
        except Exception as exc:
            raise CompilerAdapterError(
                f"failed to construct the upstream Qwen2 converter: {exc}"
            ) from exc

        self.bmodel_dir = Path(self.converter.bmodel_dir)
        self.config_dir = Path(self.converter.config_dir)
        self.bmodel_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.converter.gen_config()
        except Exception as exc:
            raise CompilerAdapterError(f"upstream gen_config failed: {exc}") from exc

        # Upstream resolves the chip's max core count when --num_core 0 is given.
        resolved_core = int(getattr(self.converter, "num_core", 0) or 0)
        if resolved_core > 0 and resolved_core != self.recipe.profile.num_core:
            self.recipe = replace(
                self.recipe,
                profile=replace(self.recipe.profile, num_core=resolved_core),
            )

    def _require_converter(self) -> Any:
        if self.converter is None or self.bmodel_dir is None:
            raise CompileError("converter adapter was used before initialize()")
        return self.converter

    def generate_top(self) -> list[str]:
        converter = self._require_converter()
        with pushd(self.bmodel_dir):  # type: ignore[arg-type]
            converter.gen_embedding_lmhead_mlir()
            if not self.recipe.uses_topk_head:
                generator = getattr(converter, "gen_sample_head_mlir", None)
                if generator is None:
                    raise CompilerAdapterError(
                        "legacy full-logits lm_head requires gen_sample_head_mlir, "
                        "which is absent from this tpu_mlir wheel"
                    )
                generator()
        nets = ["embedding", "embedding_cache"]
        if self.recipe.uses_topk_head:
            nets.append("lm_head")
        else:
            nets.extend(["lm_head", "greedy_head", "sample_head"])
        return nets

    def generate_layer(self, layer: int) -> list[str]:
        converter = self._require_converter()
        with pushd(self.bmodel_dir):  # type: ignore[arg-type]
            converter.gen_block_mlir(layer)
        nets = [f"block_{layer}", f"block_cache_{layer}"]
        if self.recipe.profile.history_kv:
            nets.append(f"block_kv_{layer}")
        return nets

    def mlir_path(self, net: str) -> Path:
        if self.bmodel_dir is None:
            raise CompileError("converter adapter was used before initialize()")
        return self.bmodel_dir / net / f"{net}.mlir"

    def bmodel_path(self, net: str) -> Path:
        if self.bmodel_dir is None:
            raise CompileError("converter adapter was used before initialize()")
        return self.bmodel_dir / net / f"{net}.bmodel"

    def cleanup_npz(self) -> None:
        if self.bmodel_dir is None:
            return
        for path in self.bmodel_dir.glob("*.npz"):
            try:
                path.unlink()
            except OSError:
                pass
        gc.collect()

    def close(self) -> None:
        self.converter = None
        self.loader = None
        self.config = None
        gc.collect()


__all__ = ["ConverterAdapter", "build_args", "pushd"]
