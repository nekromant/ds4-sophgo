"""Local Qwen4 graph builder.

The builder owns the Qwen4 4-stream residual contract, the HC mixers, the PLE
branch, the dense-QSA fallback block set, and the output HC mixer folded into
``lm_head``.  It never calls ``gen_all_mlir()``, ``compile_all()``,
``execute_tasks()``, or ``run()`` and never reads the 40.96 GB PLE table.

There are two deliberately separate modes:

* ``semantic_only=True`` records the graph with :class:`RecordedGraph` for the
  network-free unit tests.  It writes a human-readable trace, not MLIR.
* The adapter constructs the builder with ``semantic_only=False``.  Until a
  pinned wheel lowering is wired, generation fails with a typed
  ``CompilerAdapterError`` instead of emitting a fake MLIR/bmodel.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ...errors import CompilerAdapterError
from ..recipe import PLE_LAYER

LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"
QWEN4_TABLE_NAMES = ("ple_embedding.ngram_embedding", "per_layer_token_embd")


class AttrDict(dict):
    """A dict with attribute access; upstream helpers use both ``in`` and getattr."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _get(source: Any, name: str, default: Any = None) -> Any:
    if isinstance(source, dict):
        return source.get(name, default)
    return getattr(source, name, default)


def _layer_types(config: Any) -> tuple[str, ...]:
    text = _get(config, "text_config", config)
    raw = _get(text, "layer_types")
    layers = int(_get(text, "num_hidden_layers", _get(config, "num_hidden_layers", 0)) or 0)
    if isinstance(raw, (list, tuple)) and raw:
        return tuple(str(value) for value in raw)
    interval = int(_get(text, "full_attention_interval", 4) or 4)
    if layers <= 0:
        return ()
    return tuple(
        FULL_ATTENTION if index % interval == interval - 1 else LINEAR_ATTENTION
        for index in range(layers)
    )


@dataclass(frozen=True)
class Qwen4Config:
    """Fallback config for ``model_type=qwen4_moe`` when transformers is old."""

    text: dict[str, Any] = field(default_factory=dict)
    model_type: str = "qwen4_moe"
    architectures: tuple[str, ...] = ("Qwen4MoeForConditionalGeneration",)
    tie_word_embeddings: bool = False
    text_config: AttrDict = field(default_factory=AttrDict)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> Qwen4Config:
        text_raw = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
        text = dict(text_raw)
        for key in (
            "model_type",
            "architectures",
            "tie_word_embeddings",
            "quantization_config",
        ):
            if key in raw and key not in text:
                text[key] = raw[key]
        return cls(
            text=text,
            model_type=str(raw.get("model_type") or text.get("model_type") or "qwen4_moe"),
            architectures=tuple(raw.get("architectures") or ()),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            text_config=AttrDict(text),
        )

    @classmethod
    def from_directory(cls, directory: Path | str) -> Qwen4Config:
        path = Path(directory) / "config.json"
        if not path.is_file():
            raise CompilerAdapterError(f"missing config.json in {directory}")
        return cls.from_mapping(json.loads(path.read_text(encoding="utf-8")))


class Qwen4Converter:
    """Own the Qwen4 graph construction surface used by the adapter."""

    def __init__(
        self,
        args: Any,
        config: Any,
        loader: Any = None,
        *,
        semantic_only: bool = False,
        graph_factory: Any | None = None,
    ) -> None:
        self.args = args
        self.config = config
        self.loader = loader
        self.semantic_only = bool(semantic_only)
        self._graph_factory = graph_factory
        self.llm_config = _get(config, "text_config", config)
        self.model_type = str(_get(config, "model_type", "qwen4_moe"))
        self.hidden_size = int(_get(self.llm_config, "hidden_size", 2048) or 2048)
        self.n_layers = int(_get(self.llm_config, "num_hidden_layers", 40) or 40)
        self.num_attention_heads = int(_get(self.llm_config, "num_attention_heads", 16) or 16)
        self.num_key_value_heads = int(_get(self.llm_config, "num_key_value_heads", 2) or 2)
        self.head_dim = int(
            _get(self.llm_config, "head_dim", self.hidden_size // self.num_attention_heads) or 0
        )
        self.vocab_size = int(_get(self.llm_config, "vocab_size", 248320) or 248320)
        self.intermediate_size = int(
            _get(
                self.llm_config,
                "intermediate_size",
                _get(self.llm_config, "shared_expert_intermediate_size", 512),
            )
            or 512
        )
        self.num_experts = int(_get(self.llm_config, "num_experts", 256) or 256)
        self.num_experts_per_tok = int(_get(self.llm_config, "num_experts_per_tok", 8) or 8)
        self.moe_intermediate_size = int(_get(self.llm_config, "moe_intermediate_size", 512) or 512)
        self.shared_expert_intermediate_size = int(
            _get(self.llm_config, "shared_expert_intermediate_size", 512) or 512
        )
        self.layer_types = _layer_types(config)
        if not self.layer_types:
            raise CompilerAdapterError(
                "Qwen4Config resolved no layer_types; the 40-layer hybrid plan is unknown"
            )
        self.hc = SimpleNamespace(
            count=int(_get(self.llm_config, "hc_count", 4) or 4),
            low_rank=int(_get(self.llm_config, "hc_lowrank", 256) or 256),
        )
        self.hc_dim = self.hidden_size * self.hc.count
        self.ple_layer = int((_get(self.llm_config, "ple_layer_ids", [2]) or [2])[0]) - 1
        self.ple_heads = int(
            _get(
                self.llm_config,
                "ple_num_heads",
                2 * int(_get(self.llm_config, "heads_per_ngram", 8) or 8),
            )
            or 0
        )
        self.ple_head_dim = int(_get(self.llm_config, "ple_embed_dim", 128) or 128)
        self.ple_conv = int(_get(self.llm_config, "ple_conv_kernel_size", 4) or 4)
        self.linear = SimpleNamespace(
            num_key_heads=int(_get(self.llm_config, "linear_num_key_heads", 16) or 16),
            num_value_heads=int(_get(self.llm_config, "linear_num_value_heads", 32) or 32),
            key_head_dim=int(_get(self.llm_config, "linear_key_head_dim", 128) or 128),
            value_head_dim=int(_get(self.llm_config, "linear_value_head_dim", 128) or 128),
            conv_kernel=int(_get(self.llm_config, "linear_conv_kernel_dim", 4) or 4),
        )
        self.llm_config.layer_types = list(self.layer_types)
        self.num_core = int(_get(args, "num_core", 0) or 0)
        self.max_input_length = int(_get(args, "max_input_length", 0) or 0)
        self.seq_length = int(_get(args, "seq_length", 8192) or 8192)
        self.batch = int(_get(args, "batch", 1) or 1)
        self.use_history_kv = bool(_get(args, "use_history_kv", True))
        self.dynamic = bool(_get(args, "dynamic", True))
        self.out_dir = Path(str(_get(args, "out_dir", "./out")))
        self.bmodel_dir = self.out_dir / "bmodel"
        self.config_dir = self.out_dir / "config"
        self.bmodel_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.graphs: dict[str, Any] = {}
        self._real: Any | None = None
        self._real_error: Exception | None = None
        if not semantic_only and graph_factory is None:
            try:
                from .real import Qwen4RealConverter
            except Exception as exc:  # host-only tests fake tpu_mlir without mlir
                self._real_error = exc
            else:
                self._real = Qwen4RealConverter(args, config, loader=loader)
                self.bmodel_dir = self._real.bmodel_dir
                self.config_dir = self._real.config_dir
                self.num_core = self._real.num_core
                self.llm_config = self._real.llm_config
                self.layer_types = tuple(self._real.layer_types)

    # ------------------------------------------------------------------
    # adapter surface
    # ------------------------------------------------------------------
    def use_small_mask(self) -> bool:
        if self._real is not None:
            return self._real.use_small_mask()
        return True

    def gen_config(self) -> None:
        if self._real is not None:
            self._real.gen_config()
            return
        self.config_dir.mkdir(parents=True, exist_ok=True)
        target = self.config_dir / "config.json"
        if isinstance(self.config, Qwen4Config):
            document: dict[str, Any] = dict(self.config.text)
        elif isinstance(self.config, dict):
            document = dict(self.config)
        else:
            document = {
                key: getattr(self.config, key)
                for key in (
                    "model_type",
                    "architectures",
                    "text_config",
                    "tie_word_embeddings",
                )
                if hasattr(self.config, key)
            }
        target.write_text(json.dumps(document, indent=2), encoding="utf-8")

    def _require_semantic(self, net: str) -> None:
        if self._graph_factory is None and not self.semantic_only:
            detail = f" ({self._real_error})" if self._real_error is not None else ""
            raise CompilerAdapterError(
                "the local Qwen4 converter has no pinned-wheel MLIR lowering available "
                f"for net {net}{detail}; the host-only unit path uses "
                "semantic_only=True and the compiler path must not emit a fake "
                "MLIR/bmodel"
            )

    def _graph(
        self,
        net: str,
        inputs: tuple[tuple[str, tuple[int, ...], str], ...],
        outputs: tuple[tuple[str, tuple[int, ...], str], ...],
    ) -> Any:
        self._require_semantic(net)
        if self._graph_factory is not None:
            graph = self._graph_factory(net, inputs, outputs)
        else:
            from .graph import RecordedGraph

            graph = RecordedGraph(net=net)
        for name, shape, dtype in inputs:
            graph.input(name, shape, dtype)
        for name, shape, dtype in outputs:
            graph.output(name, shape, dtype)
        self.graphs[net] = graph
        return graph

    def _save(self, graph: Any, net: str) -> Path:
        path = self.bmodel_dir / net / f"{net}.mlir"
        graph.save(path)
        return path

    # ------------------------------------------------------------------
    # weight names
    # ------------------------------------------------------------------
    @staticmethod
    def _prefix(layer: int) -> str:
        return f"model.language_model.layers.{layer}."

    @staticmethod
    def _hc_paths(prefix: str, kind: str) -> dict[str, str]:
        base = prefix + f"{kind}_hyper_connection."
        return {
            "norm": base + "hc_norm.weight",
            "down": base + "input_mix_weight_down.weight",
            "up": base + "input_mix_weight_up.weight",
            "inject": base + "block_inject_weight.weight",
        }

    def _block_paths(self, layer: int) -> dict[str, Any]:
        prefix = self._prefix(layer)
        paths: dict[str, Any] = {
            "attn_hc": self._hc_paths(prefix, "attn"),
            "ffn_hc": self._hc_paths(prefix, "mlp"),
            "attn_out": prefix + "self_attn.o_proj.weight",
            "linear_out": prefix + "linear_attn.out_proj.weight",
            "moe_router": prefix + "mlp.gate.weight",
            "moe_experts_gate_up": prefix + "mlp.experts.gate_up_proj",
            "moe_experts_down": prefix + "mlp.experts.down_proj",
            "shared_gate": prefix + "mlp.shared_expert.gate_proj.weight",
            "shared_up": prefix + "mlp.shared_expert.up_proj.weight",
            "shared_down": prefix + "mlp.shared_expert.down_proj.weight",
            "shared_expert_gate": prefix + "mlp.shared_expert_gate.weight",
        }
        if self.layer_type(layer) == FULL_ATTENTION:
            paths.update(
                {
                    "q": prefix + "self_attn.q_proj.weight",
                    "k": prefix + "self_attn.k_proj.weight",
                    "v": prefix + "self_attn.v_proj.weight",
                    "q_norm": prefix + "self_attn.q_norm.weight",
                    "k_norm": prefix + "self_attn.k_norm.weight",
                }
            )
        else:
            paths.update(
                {
                    "in_proj_qkv": prefix + "linear_attn.in_proj_qkv.weight",
                    "in_proj_z": prefix + "linear_attn.in_proj_z.weight",
                    "in_proj_a": prefix + "linear_attn.in_proj_a.weight",
                    "in_proj_b": prefix + "linear_attn.in_proj_b.weight",
                    "conv1d": prefix + "linear_attn.conv1d.weight",
                    "a_log": prefix + "linear_attn.A_log",
                    "dt_bias": prefix + "linear_attn.dt_bias",
                    "linear_norm": prefix + "linear_attn.norm.weight",
                }
            )
        return paths

    @staticmethod
    def _ple_paths(layer: int) -> dict[str, str]:
        base = f"model.language_model.layers.{layer}.ple."
        return {
            "key": base + "key_proj.weight",
            "value": base + "value_proj.weight",
            "norm_key": base + "norm_key.weight",
            "norm_query": base + "norm_query.weight",
            "norm_conv": base + "norm_conv.weight",
            "conv": base + "conv.weight",
        }

    def _read_guard(self, name: str) -> Any:
        if any(marker in name for marker in QWEN4_TABLE_NAMES):
            raise CompilerAdapterError(
                f"the Qwen4 builder must never read the PLE table tensor {name!r}; "
                "the host gathers rows and supplies ple_emb"
            )
        if self.loader is None:
            return None
        return self.loader.read(name)

    def layer_type(self, layer: int) -> str:
        return self.layer_types[layer]

    # ------------------------------------------------------------------
    # graph pieces
    # ------------------------------------------------------------------
    def _hc_mix(
        self, graph: Any, *, prefix: str, tag: str, length: int, with_inject: bool = True
    ) -> tuple[str, str | None]:
        paths = self._hc_paths(
            prefix, "output" if tag == "output" else ("attn" if "attn" in tag else "mlp")
        )
        if tag == "output":
            paths = {
                "norm": prefix + "hc_norm.weight",
                "down": prefix + "input_mix_weight_down.weight",
                "up": prefix + "input_mix_weight_up.weight",
                "inject": "",
            }
        for name in ("norm", "down", "up"):
            graph.weight(paths[name], (self.hc_dim,))
        graph.op(
            "hc_mix.grouped_rms",
            "residual",
            f"xn_{tag}",
            attrs={"streams": self.hc.count, "hidden": self.hidden_size},
        )
        graph.op("hc_mix.down", f"xn_{tag}", f"lo_{tag}", attrs={"rank": self.hc.low_rank})
        graph.op("hc_mix.silu_div_hc", f"lo_{tag}", f"lo_act_{tag}", attrs={"div": self.hc.count})
        graph.op("hc_mix.up", f"lo_act_{tag}", f"gate_{tag}")
        graph.op("hc_mix.sigmoid_gate", f"gate_{tag}", f"gate_sig_{tag}")
        graph.op("hc_mix.stream_mean", f"gate_sig_{tag}", f"mixed_{tag}")
        inj = None
        if with_inject:
            graph.weight(paths["inject"], (self.hc.count,))
            graph.op(
                "hc_mix.inject", f"xn_{tag}", f"inject_raw_{tag}", attrs={"streams": self.hc.count}
            )
            graph.op(
                "hc_mix.inject_gate",
                f"inject_raw_{tag}",
                f"inj_{tag}",
                attrs={"scale": 2.0, "div": self.hc.count},
            )
            inj = f"inj_{tag}"
        return f"mixed_{tag}", inj

    def _hc_combine(self, graph: Any, *, residual: str, core: str, inj: str, tag: str) -> str:
        graph.op("hc_combine", residual, core, inj, f"residual_{tag}")
        return f"residual_{tag}"

    def _moe(self, graph: Any, paths: dict[str, Any], mixed: str, out: str) -> str:
        graph.weight(paths["moe_router"], (self.num_experts, self.hidden_size))
        graph.weight(
            paths["moe_experts_gate_up"],
            (self.num_experts, 2 * self.moe_intermediate_size, self.hidden_size),
        )
        graph.weight(
            paths["moe_experts_down"],
            (self.num_experts, self.hidden_size, self.moe_intermediate_size),
        )
        graph.weight(paths["shared_gate"], (self.shared_expert_intermediate_size, self.hidden_size))
        graph.weight(paths["shared_up"], (self.shared_expert_intermediate_size, self.hidden_size))
        graph.weight(paths["shared_down"], (self.hidden_size, self.shared_expert_intermediate_size))
        graph.weight(paths["shared_expert_gate"], (1, self.hidden_size))
        graph.op(
            "moe.router",
            mixed,
            f"router_{out}",
            attrs={"experts": self.num_experts, "top_k": self.num_experts_per_tok},
        )
        graph.op("moe.experts", f"router_{out}", f"experts_{out}")
        graph.op("moe.shared_expert", mixed, f"shared_{out}")
        graph.op("moe.shared_gate", f"shared_{out}", f"shared_gated_{out}")
        graph.op("moe.add", f"experts_{out}", f"shared_gated_{out}", out)
        return out

    def _attention_core(
        self,
        graph: Any,
        paths: dict[str, Any],
        mixed: str,
        length: int,
        *,
        history: bool,
        decode: bool,
    ) -> tuple[str, str, str]:
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        graph.weight(paths["q"], (2 * q_dim, self.hidden_size))
        graph.weight(paths["k"], (kv_dim, self.hidden_size))
        graph.weight(paths["v"], (kv_dim, self.hidden_size))
        graph.weight(paths["attn_out"], (self.hidden_size, q_dim))
        graph.weight(paths["q_norm"], (self.head_dim,))
        graph.weight(paths["k_norm"], (self.head_dim,))
        graph.op("attention.q_proj_gated", mixed, "q_gate", attrs={"q_dim": q_dim})
        graph.op("attention.q_gate_slice", "q_gate", "q", "gate")
        graph.op("attention.k_proj", mixed, "k")
        graph.op("attention.v_proj", mixed, "v")
        graph.op("attention.q_norm", "q", "q_normed")
        graph.op("attention.k_norm", "k", "k_normed")
        graph.op(
            "attention.rope",
            "q_normed",
            "k_normed",
            "q_rope",
            "k_rope",
            attrs={"mrope_section": [11, 11, 10, 0]},
        )
        if decode:
            graph.op("attention.decode_mask", f"attention_mask_{length}", "mask")
            graph.op("attention.kv_insert", "k_rope", "v", "k_all", "v_all")
        elif history:
            graph.op("attention.history_concat", "k_rope", "v", "k_all", "v_all")
        else:
            graph.op("attention.kv_store", "k_rope", "v", "k_all", "v_all")
        graph.op(
            "attention.fattention_dense",
            "q_rope",
            "k_all",
            "v_all",
            "attn_out",
            attrs={"mode": "dense_fallback", "exact": False},
        )
        graph.op("attention.gate_sigmoid", "gate", "gate_sig")
        graph.op("attention.gate_mul", "attn_out", "gate_sig", "attn_gated")
        graph.op("attention.o_proj", "attn_gated", "attn_core")
        return "attn_core", "k_rope", "v"

    def _linear_core(self, graph: Any, paths: dict[str, Any], mixed: str) -> str:
        key_dim = self.linear.num_key_heads * self.linear.key_head_dim
        value_dim = self.linear.num_value_heads * self.linear.value_head_dim
        conv_dim = 2 * key_dim + value_dim
        graph.weight(paths["in_proj_qkv"], (conv_dim, self.hidden_size))
        graph.weight(paths["in_proj_z"], (value_dim, self.hidden_size))
        graph.weight(paths["in_proj_a"], (self.linear.num_value_heads, self.hidden_size))
        graph.weight(paths["in_proj_b"], (self.linear.num_value_heads, self.hidden_size))
        graph.weight(paths["conv1d"], (conv_dim, self.linear.conv_kernel))
        graph.weight(paths["a_log"], (self.linear.num_value_heads,))
        graph.weight(paths["dt_bias"], (self.linear.num_value_heads,))
        graph.weight(paths["linear_norm"], (self.linear.value_head_dim,))
        graph.weight(paths["linear_out"], (self.hidden_size, value_dim))
        graph.op("linear.in_proj_qkv", mixed, "qkv")
        graph.op("linear.in_proj_z", mixed, "z")
        graph.op("linear.in_proj_a", mixed, "a")
        graph.op("linear.in_proj_b", mixed, "b")
        graph.op("linear.conv1d", "qkv", "conv", attrs={"kernel": self.linear.conv_kernel})
        graph.op("linear.gated_delta_rule", "conv", "z", "a", "b", "linear_core")
        graph.op("linear.norm", "linear_core", "linear_normed")
        graph.op("linear.gate_mul", "linear_normed", "z", "linear_gated")
        graph.op("linear.out_proj", "linear_gated", "linear_out")
        return "linear_out"

    def _ffn_core(self, graph: Any, paths: dict[str, Any], mixed: str) -> str:
        return self._moe(graph, paths, mixed, "ffn_core")

    def _build_block_graph(
        self, graph: Any, layer: int, length: int, *, history: bool, decode: bool
    ) -> None:
        paths = self._block_paths(layer)
        graph.op("block.attention_hc_mix", "input_states", "mixed_attn", "inj_attn")
        if self.layer_type(layer) == FULL_ATTENTION:
            self._attention_core(graph, paths, "mixed_attn", length, history=history, decode=decode)
        else:
            self._linear_core(graph, paths, "mixed_attn")
        graph.op(
            "block.attention_hc_combine", "input_states", "attn_core", "inj_attn", "residual_attn"
        )
        graph.op("block.ffn_hc_mix", "residual_attn", "mixed_ffn", "inj_ffn")
        self._ffn_core(graph, paths, "mixed_ffn")
        graph.op("block.ffn_hc_combine", "residual_attn", "ffn_core", "inj_ffn", "output_states")

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------
    def gen_embedding_lmhead_mlir(self) -> list[str]:
        if self._real is not None:
            self._real.gen_embedding_lmhead_mlir()
            return ["embedding", "embedding_cache", "lm_head"]
        embedding = self._graph(
            "embedding",
            (("input_ids", (1, self.max_input_length), "int32"),),
            (("embedding", (1, self.max_input_length, self.hc_dim), "bf16"),),
        )
        embedding.weight(
            "model.language_model.embed_tokens.weight", (self.vocab_size, self.hidden_size)
        )
        embedding.op("embedding.gather", "input_ids", "token_embedding")
        embedding.op(
            "embedding.reshape_streams",
            "token_embedding",
            "streams",
            attrs={"streams": self.hc.count},
        )
        embedding.op("embedding.replicate_hc", "streams", "embedding")
        self._save(embedding, "embedding")

        cache = self._graph(
            "embedding_cache",
            (("input_ids", (1, 1), "int32"),),
            (("embedding_cache", (1, 1, self.hc_dim), "bf16"),),
        )
        cache.weight(
            "model.language_model.embed_tokens.weight", (self.vocab_size, self.hidden_size)
        )
        cache.op("embedding_cache.gather", "input_ids", "token_embedding")
        cache.op(
            "embedding_cache.reshape_streams",
            "token_embedding",
            "streams",
            attrs={"streams": self.hc.count},
        )
        cache.op("embedding_cache.replicate_hc", "streams", "embedding_cache")
        self._save(cache, "embedding_cache")

        lm_head = self._graph(
            "lm_head",
            (("input_states", (1, 1, self.hc_dim), "bf16"),),
            (("token_id", (1, 1), "int32"),),
        )
        lm_head.weight("hyper_connection_mixer.hc_norm.weight", (self.hc_dim,))
        lm_head.weight(
            "hyper_connection_mixer.input_mix_weight_down.weight", (self.hc.low_rank, self.hc_dim)
        )
        lm_head.weight(
            "hyper_connection_mixer.input_mix_weight_up.weight", (self.hc_dim, self.hc.low_rank)
        )
        lm_head.weight("lm_head.weight", (self.vocab_size, self.hidden_size))
        lm_head.op(
            "output_hc_mix.grouped_rms",
            "input_states",
            "xn_output",
            attrs={"streams": self.hc.count},
        )
        lm_head.op("output_hc_mix.down", "xn_output", "lo_output")
        lm_head.op("output_hc_mix.silu", "lo_output", "lo_act_output")
        lm_head.op("output_hc_mix.up", "lo_act_output", "gate_output")
        lm_head.op("output_hc_mix.sigmoid", "gate_output", "gate_sig_output")
        lm_head.op("output_hc_mix.stream_mean", "gate_sig_output", "mixed_output")
        lm_head.op("lm_head.matmul", "mixed_output", "logits")
        lm_head.op("lm_head.topk", "logits", "token_id")
        self._save(lm_head, "lm_head")
        return ["embedding", "embedding_cache", "lm_head"]

    def gen_ple_mlir(self) -> list[str]:
        if self._real is not None:
            self._real.gen_ple_mlir()
            return [f"ple_{self._real.ple_layer}", f"ple_cache_{self._real.ple_layer}"]
        ple_layer = self.ple_layer if self.ple_layer >= 0 else PLE_LAYER
        paths = self._ple_paths(ple_layer)
        for net, length in (
            (f"ple_{ple_layer}", self.max_input_length),
            (f"ple_cache_{ple_layer}", 1),
        ):
            graph = self._graph(
                net,
                (
                    ("input_states", (1, length, self.hc_dim), "bf16"),
                    ("ple_emb", (1, length, self.ple_heads * self.ple_head_dim), "bf16"),
                    ("ple_history", (1, 9, self.hc_dim), "bf16"),
                ),
                (
                    ("output_states", (1, length, self.hc_dim), "bf16"),
                    ("ple_history", (1, 9, self.hc_dim), "bf16"),
                ),
            )
            graph.weight(paths["key"], (self.hc_dim, self.ple_heads * self.ple_head_dim))
            graph.weight(paths["value"], (self.hidden_size, self.ple_heads * self.ple_head_dim))
            graph.weight(paths["norm_key"], (self.hc_dim,))
            graph.weight(paths["norm_query"], (self.hc_dim,))
            graph.weight(paths["norm_conv"], (self.hc_dim,))
            graph.weight(paths["conv"], (self.hc_dim, self.ple_conv))
            graph.op("ple.key_proj", "ple_emb", "ple_key")
            graph.op("ple.grouped_rms_key", "ple_key", "ple_key_norm")
            graph.op("ple.grouped_rms_query", "input_states", "ple_query")
            graph.op(
                "ple.gate_dot",
                "ple_key_norm",
                "ple_query",
                "ple_gate_dot",
                attrs={"scale": self.ple_head_dim**-0.5},
            )
            graph.op("ple.gate_sqrt_abs", "ple_gate_dot", "ple_gate_mag")
            graph.op("ple.gate_sigmoid", "ple_gate_mag", "ple_gate")
            graph.op("ple.value_proj", "ple_emb", "ple_value")
            graph.op("ple.gate_mul", "ple_gate", "ple_value", "ple_gated")
            graph.op("ple.grouped_rms_conv", "ple_gated", "ple_normed")
            for tap in range(self.ple_conv):
                graph.op(
                    "ple.conv_tap",
                    "ple_normed",
                    "ple_history",
                    f"ple_conv_{tap}",
                    attrs={"tap": tap, "dilation": 3},
                )
            graph.op(
                "ple.conv_silu",
                "ple_conv_0",
                "ple_conv_1",
                "ple_conv_2",
                "ple_conv_3",
                "ple_conv_out",
            )
            graph.op(
                "ple.residual_add", "input_states", "ple_gated", "ple_conv_out", "output_states"
            )
            graph.op("ple.history_shift", "ple_history", "ple_normed", "ple_history_out")
            self._save(graph, net)
        return [f"ple_{ple_layer}", f"ple_cache_{ple_layer}"]

    def gen_block_mlir(self, index: int) -> list[str]:
        if self._real is not None:
            self._real.gen_block_mlir(index)
            nets = [f"block_{index}"]
            if self._real.layer_type(index) == "full_attention" and self._real.use_history_kv:
                nets.append(f"block_kv_{index}")
            nets.append(f"block_cache_{index}")
            return nets
        length = self.max_input_length
        nets: list[str] = []
        full = self.layer_type(index) == FULL_ATTENTION

        graph = self._graph(
            f"block_{index}",
            (
                ("input_states", (1, length, self.hc_dim), "bf16"),
                ("position_ids", (4, length), "int32"),
            ),
            (
                ("output_states", (1, length, self.hc_dim), "bf16"),
                ("k_cache", (1, length, self.num_key_value_heads, self.head_dim), "bf16"),
                ("v_cache", (1, length, self.num_key_value_heads, self.head_dim), "bf16"),
            )
            if full
            else (
                ("output_states", (1, length, self.hc_dim), "bf16"),
                (
                    "conv_state",
                    (
                        1,
                        2 * self.linear.num_key_heads * self.linear.key_head_dim
                        + self.linear.num_value_heads * self.linear.value_head_dim,
                        self.linear.conv_kernel,
                    ),
                    "bf16",
                ),
            ),
        )
        self._build_block_graph(graph, index, length, history=False, decode=False)
        self._save(graph, f"block_{index}")
        nets.append(f"block_{index}")

        if full and self.use_history_kv:
            kv = self._graph(
                f"block_kv_{index}",
                (
                    ("input_states", (1, length, self.hc_dim), "bf16"),
                    ("position_ids", (4, length), "int32"),
                    (
                        "history_k",
                        (1, self.seq_length, self.num_key_value_heads, self.head_dim),
                        "bf16",
                    ),
                    (
                        "history_v",
                        (1, self.seq_length, self.num_key_value_heads, self.head_dim),
                        "bf16",
                    ),
                ),
                (
                    ("output_states", (1, length, self.hc_dim), "bf16"),
                    ("k_cache", (1, length, self.num_key_value_heads, self.head_dim), "bf16"),
                    ("v_cache", (1, length, self.num_key_value_heads, self.head_dim), "bf16"),
                ),
            )
            self._build_block_graph(kv, index, length, history=True, decode=False)
            self._save(kv, f"block_kv_{index}")
            nets.append(f"block_kv_{index}")

        cache = self._graph(
            f"block_cache_{index}",
            (
                ("input_states", (1, 1, self.hc_dim), "bf16"),
                ("position_ids", (4, 1), "int32"),
                ("attention_mask", (1, 1, 1, self.seq_length + 1), "bf16"),
                (
                    "history_k",
                    (1, self.seq_length, self.num_key_value_heads, self.head_dim),
                    "bf16",
                ),
                (
                    "history_v",
                    (1, self.seq_length, self.num_key_value_heads, self.head_dim),
                    "bf16",
                ),
            )
            if full
            else (
                ("input_states", (1, 1, self.hc_dim), "bf16"),
                (
                    "conv_state",
                    (
                        1,
                        2 * self.linear.num_key_heads * self.linear.key_head_dim
                        + self.linear.num_value_heads * self.linear.value_head_dim,
                        self.linear.conv_kernel,
                    ),
                    "bf16",
                ),
                (
                    "recurrent_state",
                    (
                        1,
                        self.linear.num_value_heads,
                        self.linear.value_head_dim,
                        self.linear.value_head_dim,
                    ),
                    "bf16",
                ),
            ),
            (
                ("output_states", (1, 1, self.hc_dim), "bf16"),
                ("k_cache", (1, 1, self.num_key_value_heads, self.head_dim), "bf16"),
                ("v_cache", (1, 1, self.num_key_value_heads, self.head_dim), "bf16"),
            )
            if full
            else (
                ("output_states", (1, 1, self.hc_dim), "bf16"),
                (
                    "conv_state",
                    (
                        1,
                        2 * self.linear.num_key_heads * self.linear.key_head_dim
                        + self.linear.num_value_heads * self.linear.value_head_dim,
                        self.linear.conv_kernel,
                    ),
                    "bf16",
                ),
            ),
        )
        self._build_block_graph(cache, index, 1, history=full, decode=True)
        self._save(cache, f"block_cache_{index}")
        nets.append(f"block_cache_{index}")
        return nets


__all__ = ["Qwen4Config", "Qwen4Converter"]
