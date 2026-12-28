"""Thin lifecycle wrapper around the upstream ``tpu_mlir==1.31`` converter.

The adapter selects the upstream converter by model family
(``llm.LlmConverter.LlmConverter`` for dense Qwen2,
``llm.Qwen3_5Converter.Qwen3_5Converter`` for ``qwen3_5``/``qwen3_5_moe``) and
the source handle independently (safetensors for an HF directory, GGUF for a
local ``.gguf``).  It only calls individual ``gen_*`` methods.  It never calls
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
from ..info import FULL_ATTENTION, HYBRID_MODEL_TYPES, QWEN4_MODEL_TYPES
from .recipe import PLE_LAYER, DeployRecipe

DENSE_MODEL_TYPES = ("qwen2", "qwen3", "llama", "minicpm", "qwen2_moe", "qwen2_5_vl")

# Surfaces the adapter owns; a missing one fails with a typed error naming it.
REQUIRED_CONVERTER_METHODS = (
    "gen_config",
    "gen_embedding_lmhead_mlir",
    "gen_block_mlir",
    "use_small_mask",
)
QWEN4_CONVERTER_MODULE = "bmodel_tools.compiler.qwen4.converter"
QWEN4_CONVERTER_CLASS = "Qwen4Converter"


def is_qwen4_model_type(model_type: str) -> bool:
    return str(model_type).lower() in QWEN4_MODEL_TYPES


@contextlib.contextmanager
def pushd(directory: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)


def is_hybrid_model_type(model_type: str) -> bool:
    return str(model_type).lower() in HYBRID_MODEL_TYPES


def build_args(recipe: DeployRecipe, *, source_dir: Path, output_dir: Path) -> SimpleNamespace:
    profile = recipe.profile
    hybrid = is_hybrid_model_type(profile.model_type) or profile.is_hybrid
    qwen4 = bool(getattr(profile, "is_qwen4", False)) or is_qwen4_model_type(profile.model_type)
    hc = profile.hyper_connection or {}
    ple = profile.ple or {}
    qsa = profile.qsa or {}
    return SimpleNamespace(
        model_path=str(source_dir),
        seq_length=profile.ctx,
        max_input_length=profile.chunk,
        chunk_length=0,
        quantize=profile.quant,
        q_group_size=profile.quant_group_size,
        chip=profile.chip,
        num_device=profile.num_device,
        distribute_strategy=None,
        batch=profile.batch,
        num_core=profile.num_core,
        lora_max_rank=0,
        symmetric=profile.quant_symmetric,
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
        # Upstream v1 rejects --mtp together with --use_history_kv; M2 always
        # records MTP as declared/deferred and never compiles MTP nets.
        mtp=False,
        mtp_draft_len=1,
        mtp_vocab_size=0,
        llm_only=hybrid,
        max_pixels=768 * 768,
        max_shape=[768, 768],
        audio_length=0,
        mmproj=None,
        dynamic_vit=False,
        input_length_list=False,
        # Qwen4 conversion-only fields.  They are ignored by the upstream
        # Qwen2/Qwen3.6 converters, which keep their M1/M2 argument surface.
        hc_count=int(hc.get("count", 0) or 0),
        hc_lowrank=int(hc.get("low_rank", 0) or 0),
        hc_dim=int(hc.get("dim", 0) or 0),
        ple_layer_ids=list(ple.get("hf_layer_ids") or []),
        ple_ngram_size=int(ple.get("ngram_size", 0) or 0),
        ple_heads_per_ngram=int(ple.get("heads_per_ngram", 0) or 0),
        ple_num_heads=int(ple.get("num_heads", 0) or 0),
        ple_head_dim=int(ple.get("head_dim", 0) or 0),
        ple_conv_kernel=int(ple.get("conv_kernel", 0) or 0),
        indexer_n_heads=int(qsa.get("query_heads", 0) or 0),
        indexer_kv_heads=int(qsa.get("kv_heads", 0) or 0),
        indexer_head_dim=int(qsa.get("head_dim", 0) or 0),
        indexer_budget=int(qsa.get("budget", 0) or 0),
        indexer_compress_ratio=int(qsa.get("compress_ratio", 0) or 0),
        qwen4_family=qwen4,
    )


def _probe_converter(converter_class: Any, name: str, *, hybrid: bool) -> None:
    for method in REQUIRED_CONVERTER_METHODS:
        if not callable(getattr(converter_class, method, None)):
            raise CompilerAdapterError(
                f"the installed tpu_mlir wheel is missing {name}.{method}, which the "
                f"{'hybrid Qwen3.5' if hybrid else 'dense Qwen2'} adapter requires"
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
        source_kind: str | None = None,
        gguf_path: Path | str | None = None,
    ) -> None:
        self.runtime = runtime
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.recipe = recipe
        self._module_importer = module_importer
        self._config_loader = config_loader
        self.source_kind = source_kind or recipe.profile.source_kind
        self.gguf_path = Path(gguf_path) if gguf_path is not None else None
        self.converter: Any | None = None
        self.config: Any | None = None
        self.loader: Any | None = None
        self.bmodel_dir: Path | None = None
        self.config_dir: Path | None = None
        self.converter_name = ""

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
            if getattr(self.recipe.profile, "is_qwen4", False) or is_qwen4_model_type(
                self.recipe.profile.model_type
            ):
                from .qwen4 import Qwen4Config

                try:
                    return Qwen4Config.from_directory(self.source_dir)
                except Exception as qwen4_exc:
                    raise CompilerAdapterError(
                        f"cannot build the local Qwen4Config from {self.source_dir}: {qwen4_exc}"
                    ) from qwen4_exc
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

    def _select_converter_class(self) -> tuple[Any, str, bool]:
        qwen4 = bool(getattr(self.recipe.profile, "is_qwen4", False)) or is_qwen4_model_type(
            self.recipe.profile.model_type
        )
        hybrid = is_hybrid_model_type(self.recipe.profile.model_type) or bool(
            self.recipe.profile.layer_types
        )
        if qwen4:
            module_name = QWEN4_CONVERTER_MODULE
            class_name = QWEN4_CONVERTER_CLASS
        else:
            module_name = "llm.Qwen3_5Converter" if hybrid else "llm.LlmConverter"
            class_name = "Qwen3_5Converter" if hybrid else "LlmConverter"
        try:
            module = self._import(module_name)
        except Exception as exc:
            raise CompilerAdapterError(
                f"the installed tpu_mlir wheel does not expose {module_name}: {exc}"
            ) from exc
        converter_class = getattr(module, class_name, None)
        if converter_class is None:
            raise CompilerAdapterError(
                f"{module_name}.{class_name} is missing from the installed tpu_mlir wheel"
            )
        _probe_converter(converter_class, f"{module_name}.{class_name}", hybrid=hybrid)
        if qwen4 and not callable(getattr(converter_class, "gen_ple_mlir", None)):
            raise CompilerAdapterError(
                f"the local Qwen4 converter {module_name}.{class_name} is missing "
                "gen_ple_mlir; the 95-net plan cannot include ple_1/ple_cache_1"
            )
        return converter_class, f"{module_name}.{class_name}", hybrid

    def _make_loader(self, handle_module: Any) -> Any:
        if self.gguf_path is not None:
            handle_class = getattr(handle_module, "GGUFModelHandle", None)
            if handle_class is None:
                raise CompilerAdapterError(
                    "llm.ModelHandle.GGUFModelHandle is missing; the GGUF source "
                    "cannot be converted by this wheel"
                )
            return handle_class(str(self.gguf_path))
        handle_class = getattr(handle_module, "SafetensorsModelHandle", None)
        if handle_class is None:
            raise CompilerAdapterError("llm.ModelHandle.SafetensorsModelHandle is missing")
        return handle_class(str(self.source_dir))

    def _load_gguf_config(self, handle_module: Any) -> Any:
        creator = getattr(handle_module, "create_gguf_config", None)
        if creator is None:
            raise CompilerAdapterError(
                "llm.ModelHandle.create_gguf_config is missing; the installed wheel "
                "cannot build a Qwen3.5 GGUF config"
            )
        try:
            import gguf  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - compiler environment only
            raise CompilerAdapterError(
                f"the gguf reader package is required for a GGUF source: {exc}"
            ) from exc
        reader = gguf.GGUFReader(str(self.gguf_path))
        return creator(
            reader,
            quantize=self.recipe.profile.quant,
            seq_length=self.recipe.profile.ctx,
            group_size=self.recipe.profile.quant_group_size,
        )

    def _probe_runtime_surface(self, converter: Any, *, hybrid: bool) -> None:
        for method in REQUIRED_CONVERTER_METHODS:
            if not callable(getattr(converter, method, None)):
                raise CompilerAdapterError(
                    f"the constructed converter is missing {method}; the adapter "
                    "cannot generate the planned nets"
                )
        qwen4 = bool(getattr(self.recipe.profile, "is_qwen4", False)) or is_qwen4_model_type(
            self.recipe.profile.model_type
        )
        if qwen4 and not callable(getattr(converter, "gen_ple_mlir", None)):
            raise CompilerAdapterError(
                "the local Qwen4 converter does not expose gen_ple_mlir; "
                "the PLE nets cannot be generated"
            )
        if not hybrid:
            return
        llm_config = getattr(converter, "llm_config", None)
        layer_types = getattr(llm_config, "layer_types", None)
        if not layer_types:
            raise CompilerAdapterError(
                "the constructed Qwen3_5Converter exposes no llm_config.layer_types; "
                "the hybrid net set cannot be planned"
            )
        if len(layer_types) != self.recipe.profile.n_layers:
            raise CompilerAdapterError(
                "Qwen3_5Converter llm_config.layer_types has "
                f"{len(layer_types)} entries; the resolved profile has "
                f"{self.recipe.profile.n_layers} layers"
            )
        try:
            small = bool(converter.use_small_mask())
        except Exception as exc:
            raise CompilerAdapterError(f"use_small_mask() failed: {exc}") from exc
        if not small:
            raise CompilerAdapterError(
                "Qwen3_5Converter.use_small_mask() returned false; the M2 plan "
                "assumes the upstream small static prefill mask"
            )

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
        converter_class, converter_name, hybrid = self._select_converter_class()
        handle_module = self._import("llm.ModelHandle")

        if self.gguf_path is not None:
            self.config = self._load_gguf_config(handle_module)
        else:
            self.config = self._load_config()
        self.loader = self._make_loader(handle_module)

        try:
            args = build_args(
                self.recipe,
                source_dir=self.source_dir,
                output_dir=self.output_dir,
            )
            self.converter = converter_class(args, self.config, loader=self.loader)
        except CompilerAdapterError:
            raise
        except Exception as exc:
            raise CompilerAdapterError(
                f"failed to construct the upstream {converter_name}: {exc}"
            ) from exc
        self.converter_name = converter_name
        self._probe_runtime_surface(self.converter, hybrid=hybrid)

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

    def layer_nets(self, layer: int) -> list[str]:
        return self.recipe.layer_nets(layer)

    def generate_layer(self, layer: int) -> list[str]:
        converter = self._require_converter()
        qwen4 = bool(getattr(self.recipe.profile, "is_qwen4", False)) or is_qwen4_model_type(
            self.recipe.profile.model_type
        )
        with pushd(self.bmodel_dir):  # type: ignore[arg-type]
            if qwen4 and layer == PLE_LAYER:
                converter.gen_ple_mlir()
            converter.gen_block_mlir(layer)
        return self.layer_nets(layer)

    def generate_layer_mlir_only(self, layer: int) -> list[str]:
        """Generate one layer's MLIR without compiling (smoke/probe path)."""

        return self.generate_layer(layer)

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
        for path in self.bmodel_dir.rglob("*.npz"):
            try:
                path.unlink()
            except OSError:
                pass
        gc.collect()

    def cleanup_net(self, net: str) -> None:
        """Remove a compiled net's transient MLIR/npz/profile directory."""

        if self.bmodel_dir is None:
            return
        directory = self.bmodel_dir / net
        for pattern in ("*.npz", "*.mlir", "*.profile", "*.txt", "*_test.mlir"):
            for path in directory.rglob(pattern):
                if path.is_file():
                    try:
                        path.unlink()
                    except OSError:
                        pass

    def close(self) -> None:
        self.converter = None
        self.loader = None
        self.config = None
        gc.collect()


def smoke_layer_choice(recipe: DeployRecipe) -> tuple[int, int]:
    """Return one full-attention and one linear-attention layer index."""

    full = recipe.profile.full_attention_layers()
    linear = tuple(
        index
        for index in range(recipe.profile.n_layers)
        if recipe.layer_type(index) != FULL_ATTENTION
    )
    if not full or not linear:
        raise CompilerAdapterError(
            "the one-layer smoke needs at least one full-attention and one linear-attention layer"
        )
    if getattr(recipe.profile, "is_qwen4", False) and PLE_LAYER in linear:
        return full[0], PLE_LAYER
    return full[0], linear[0]


__all__ = [
    "ConverterAdapter",
    "DENSE_MODEL_TYPES",
    "REQUIRED_CONVERTER_METHODS",
    "QWEN4_CONVERTER_CLASS",
    "QWEN4_CONVERTER_MODULE",
    "build_args",
    "is_hybrid_model_type",
    "is_qwen4_model_type",
    "pushd",
    "smoke_layer_choice",
]
