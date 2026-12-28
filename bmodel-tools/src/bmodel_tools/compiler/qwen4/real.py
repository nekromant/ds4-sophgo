"""Real pinned-wheel MLIR lowering for the local Qwen4 graph builder.

This module is imported only in the Python 3.10 / ``tpu_mlir==1.31`` compiler
environment.  It subclasses the pinned ``Qwen3_5Converter`` to reuse its
``linear``, ``rms_norm``, ``moe``/``mlp``, MRoPE, small-mask, weight-loading, and
``save_mlir_module`` helpers, and adds the Qwen4 HC/PLE/output-mixer top-op
sequences plus the dense-QSA attention and linear-attention cores.

The 40.96 GB PLE table is never read.  The host supplies ``ple_emb``.
"""

from __future__ import annotations

import os

import mlir.dialects.top as top
import numpy as np
from llm.LlmInfo import ActType, LlmList, ModelConfig, ModelInfo, WeightType
from llm.Qwen3_5Converter import Qwen3_5Converter
from mlir.ir import StringAttr
from transform.MLIRImporter import MLIRImporter

_QWEN4_WEIGHTS = {
    LlmList.LAYERS: "model.language_model.layers",
    LlmList.EMBEDING: "model.language_model.embed_tokens",
    LlmList.INPUT_LN: "input_layernorm",
    LlmList.Q_PROJ: "self_attn.q_proj",
    LlmList.Q_NORM: "self_attn.q_norm",
    LlmList.K_PROJ: "self_attn.k_proj",
    LlmList.K_NORM: "self_attn.k_norm",
    LlmList.V_PROJ: "self_attn.v_proj",
    LlmList.O_PROJ: "self_attn.o_proj",
    LlmList.POST_ATTN_LN: "post_attention_layernorm",
    LlmList.MLP_GATE: "mlp.gate_proj",
    LlmList.MLP_UP: "mlp.up_proj",
    LlmList.MLP_DOWN: "mlp.down_proj",
    LlmList.SHARED_GATE: "mlp.shared_expert_gate",
    LlmList.SHARED_EXPERT_GATE: "mlp.shared_expert.gate_proj",
    LlmList.SHARED_EXPERT_UP: "mlp.shared_expert.up_proj",
    LlmList.SHARED_EXPERT_DOWN: "mlp.shared_expert.down_proj",
    LlmList.GATE: "mlp.gate",
    LlmList.EXPERTS_GATE: "mlp.experts.expert_id.gate_proj",
    LlmList.EXPERTS_UP: "mlp.experts.expert_id.up_proj",
    LlmList.EXPERTS_DOWN: "mlp.experts.expert_id.down_proj",
    LlmList.NORM: "model.language_model.norm",
    LlmList.LMHEAD: "lm_head",
}

HC_TABLE_NAMES = ("ple_embedding.ngram_embedding", "per_layer_token_embd")


def _qwen4_model_info() -> ModelInfo:
    return ModelInfo(ModelConfig(), weights=dict(_QWEN4_WEIGHTS))


class Qwen4RealConverter(Qwen3_5Converter):
    """Pinned-wheel Qwen4 lowering with the 4-stream HC residual contract."""

    def load_pretrained(self, config):
        self.config = config
        if self.loader is None:
            from llm.ModelHandle import SafetensorsModelHandle

            self.loader = SafetensorsModelHandle(self.model_path)
        self.model = self.loader
        self.model_type = getattr(config, "model_type", "qwen4_moe")
        self.llm_config = getattr(config, "text_config", config)
        self.llm_type = getattr(self.llm_config, "model_type", "qwen4_moe_text")
        self.model_info = _qwen4_model_info()
        raw = getattr(self.llm_config, "rope_parameters", None) or {}
        if isinstance(raw, dict):
            self.mrope_section = list(raw.get("mrope_section") or [11, 11, 10])
        else:
            self.mrope_section = list(getattr(raw, "mrope_section", [11, 11, 10]))
        self.ple_layer = int((getattr(self.llm_config, "ple_layer_ids", [2]) or [2])[0]) - 1
        self.hc_count = int(getattr(self.llm_config, "hc_count", 4) or 4)
        self.hc_lowrank = int(getattr(self.llm_config, "hc_lowrank", 256) or 256)
        self.hc_dim = self.hidden_size * self.hc_count if hasattr(self, "hidden_size") else 0

    def __init__(self, args, config, loader=None):
        super().__init__(args, config, loader=loader)
        # Qwen4 passes four MRoPE axes to ds4; the fourth section is zero.
        self.position_shape = [4, self.max_input_length]
        raw_types = getattr(self.llm_config, "layer_types", None)
        if not raw_types:
            interval = int(getattr(self.llm_config, "full_attention_interval", 4) or 4)
            raw_types = [
                "full_attention" if index % interval == interval - 1 else "linear_attention"
                for index in range(self.num_layers)
            ]
        self.layer_types = list(raw_types)
        self.llm_config.layer_types = list(raw_types)
        self.hc_dim = self.hidden_size * self.hc_count
        self.ple_heads = int(
            getattr(
                self.llm_config,
                "ple_num_heads",
                2 * int(getattr(self.llm_config, "heads_per_ngram", 8) or 8),
            )
            or 16
        )
        self.ple_head_dim = int(getattr(self.llm_config, "ple_embed_dim", 128) or 128)
        self.ple_embed_dim = self.ple_heads * self.ple_head_dim
        self.ple_conv = int(getattr(self.llm_config, "ple_conv_kernel_size", 4) or 4)
        self.ple_ngram = int(getattr(self.llm_config, "ngram_size", 3) or 3)
        self.ple_hist_rows = (self.ple_conv - 1) * self.ple_ngram

    def use_small_mask(self):
        return True

    def layer_type(self, index: int) -> str:
        return self.layer_types[index]

    @staticmethod
    def save_mlir_module(mlir_module, name: str):
        """Write the MLIR module without the wheel's broken tpuc-opt sanity run.

        ``model_deploy.py`` performs the real parse/compile and is the proof; the
        bundled ``tpuc-opt`` wrapper in ``bmodel-tpu:m1`` exits nonzero even on
        known-good M2 MLIR.
        """

        mlir_txt = mlir_module.print_module()
        os.makedirs(name, exist_ok=True)
        with open(os.path.join(name, f"{name}.mlir"), "w") as handle:
            handle.write(mlir_txt)

    def rotary_embedding(self):
        return self._compute_mrope_manually()

    # ------------------------------------------------------------------
    # paths and weight helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _layer_prefix(layer: int) -> str:
        return f"model.language_model.layers.{layer}."

    @staticmethod
    def _hc_base(prefix: str, mixer: str) -> dict[str, str]:
        base = prefix + f"{mixer}_hyper_connection."
        return {
            "norm": base + "hc_norm",
            "down": base + "input_mix_weight_down",
            "up": base + "input_mix_weight_up",
            "inject": base + "block_inject_weight",
        }

    def _paths(self, layer: int) -> dict:
        prefix = self._layer_prefix(layer)
        paths = {
            "prefix": prefix,
            "attn_hc": self._hc_base(prefix, "attn"),
            "ffn_hc": self._hc_base(prefix, "mlp"),
            "shared_gate": prefix + "mlp.shared_expert_gate",
            "shared_expert_gate": prefix + "mlp.shared_expert.gate_proj",
            "shared_expert_up": prefix + "mlp.shared_expert.up_proj",
            "shared_expert_down": prefix + "mlp.shared_expert.down_proj",
            "gate": prefix + "mlp.gate",
            "experts_gate": prefix + "mlp.experts.gate_proj",
            "experts_up": prefix + "mlp.experts.up_proj",
            "experts_down": prefix + "mlp.experts.down_proj",
            "experts_gate_up_src": prefix + "mlp.experts.gate_up_proj",
            "experts_down_src": prefix + "mlp.experts.down_proj",
        }
        if self.layer_type(layer) == "full_attention":
            paths.update(
                {
                    "q_proj": prefix + "self_attn.q_proj",
                    "k_proj": prefix + "self_attn.k_proj",
                    "v_proj": prefix + "self_attn.v_proj",
                    "o_proj": prefix + "self_attn.o_proj",
                    "q_norm": prefix + "self_attn.q_norm",
                    "k_norm": prefix + "self_attn.k_norm",
                }
            )
        else:
            paths.update(
                {
                    "in_proj_qkv": prefix + "linear_attn.in_proj_qkv",
                    "in_proj_z": prefix + "linear_attn.in_proj_z",
                    "in_proj_a": prefix + "linear_attn.in_proj_a",
                    "in_proj_b": prefix + "linear_attn.in_proj_b",
                    "out_proj": prefix + "linear_attn.out_proj",
                    "conv1d": prefix + "linear_attn.conv1d",
                    "a_log": prefix + "linear_attn.A_log",
                    "dt_bias": prefix + "linear_attn.dt_bias",
                    "linear_norm": prefix + "linear_attn.norm",
                }
            )
        return paths

    def _ple_paths(self, layer: int) -> dict[str, str]:
        base = f"model.language_model.layers.{layer}.ple."
        return {
            "key": base + "key_proj",
            "value": base + "value_proj",
            "norm_key": base + "norm_key",
            "norm_query": base + "norm_query",
            "norm_conv": base + "norm_conv",
            "conv": base + "conv",
        }

    def _read(self, name: str):
        if any(marker in name for marker in HC_TABLE_NAMES):
            raise RuntimeError(
                f"the Qwen4 builder must never read the PLE table tensor {name!r}; "
                "the host supplies ple_emb"
            )
        return self.model.read(name)

    def _read_any(self, base: str):
        for name in (base + ".weight", base + ".bias", base):
            if self.model.is_exist(name):
                return self._read(name)
        raise RuntimeError(f"cannot find weight {base!r} (.weight/.bias/base)")

    def _save_hc_weights(self, base: dict[str, str], weight_dict: dict) -> None:
        norm = self._read_any(base["norm"])
        if self.rmsnorm_type == WeightType.ZEROCENTERED_RMSNORM:
            norm = norm + 1.0
        weight_dict[base["norm"] + ".weight"] = np.ascontiguousarray(
            np.asarray(norm, dtype=np.float32).reshape(1, 1, self.hc_count, self.hidden_size)
        )
        self.set_linear_weight(base["down"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(base["up"], weight_dict, do_lora=self.do_lora)
        if base.get("inject"):
            inject = self._read_any(base["inject"])
            weight_dict[base["inject"] + ".weight"] = np.ascontiguousarray(
                np.transpose(inject, (1, 0))
            )

    def _save_moe_weights(self, paths: dict, weight_dict: dict) -> None:
        self.set_linear_weight(paths["shared_gate"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["shared_expert_gate"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["shared_expert_up"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["shared_expert_down"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["gate"], weight_dict, do_lora=self.do_lora)
        gate_up = np.asarray(self._read(paths["experts_gate_up_src"] + ".weight"))
        if gate_up.ndim != 3 or gate_up.shape[1] != 2 * self.moe_intermediate_size:
            raise RuntimeError(
                f"{paths['experts_gate_up_src']}.weight has shape {gate_up.shape}; "
                f"expected [experts, {2 * self.moe_intermediate_size}, hidden]"
            )
        gate = gate_up[:, : self.moe_intermediate_size, :]
        up = gate_up[:, self.moe_intermediate_size :, :]
        down = np.asarray(self._read(paths["experts_down_src"] + ".weight"))
        weight_dict[paths["experts_gate"] + ".weight"] = np.ascontiguousarray(
            np.transpose(gate, (0, 2, 1))
        )
        weight_dict[paths["experts_up"] + ".weight"] = np.ascontiguousarray(
            np.transpose(up, (0, 2, 1))
        )
        weight_dict[paths["experts_down"] + ".weight"] = np.ascontiguousarray(
            np.transpose(down, (0, 2, 1))
        )

    # ------------------------------------------------------------------
    # HC mix / combine
    # ------------------------------------------------------------------
    def _hc_mix(self, mlir_gen, residual, base: dict, tag: str, seq_len: int, with_inject: bool):
        T = mlir_gen.get_tensor_type

        def L(name):
            return self.get_loc(name, mlir_gen)

        ip = mlir_gen.insert_point
        batch = 1
        E = self.hidden_size
        hc = self.hc_count
        rank = self.hc_lowrank
        residual_4d = top.ReshapeOp(
            T([batch, seq_len, hc, E]),
            residual,
            shape=[batch, -1, hc, E],
            loc=L(f"hc_{tag}.reshape"),
            ip=ip,
        ).output
        xn = self.rms_norm(mlir_gen, residual_4d, base["norm"] + ".weight", f"hc_{tag}.norm")
        xn_flat = top.ReshapeOp(
            T([batch, seq_len, self.hc_dim]),
            xn,
            shape=[batch, -1, self.hc_dim],
            loc=L(f"hc_{tag}.flatten"),
            ip=ip,
        ).output
        lo = self.linear(
            mlir_gen,
            base["down"],
            xn_flat,
            [self.hc_dim, rank],
            [batch, seq_len, rank],
            do_lora=self.do_lora,
        )
        lo = top.MulConstOp(
            T([batch, seq_len, rank]),
            lo,
            const_val=1.0 / hc,
            loc=L(f"hc_{tag}.div_hc"),
            ip=ip,
        ).output
        lo = self.activate(mlir_gen, lo, ActType.SILU, base["down"])
        gate = self.linear(
            mlir_gen,
            base["up"],
            lo,
            [rank, self.hc_dim],
            [batch, seq_len, self.hc_dim],
            do_lora=self.do_lora,
        )
        gate = top.ReshapeOp(
            T([batch, seq_len, hc, E]),
            gate,
            shape=[batch, -1, hc, E],
            loc=L(f"hc_{tag}.gate_reshape"),
            ip=ip,
        ).output
        gate = top.SigmoidOp(
            T([batch, seq_len, hc, E]),
            gate,
            loc=L(f"hc_{tag}.sigmoid"),
            ip=ip,
        ).output
        gated = top.MulOp(
            T([batch, seq_len, hc, E]),
            [gate, xn],
            loc=L(f"hc_{tag}.gate_mul"),
            ip=ip,
        ).output
        mixed = top.ReduceOp(
            T([batch, seq_len, E]),
            gated,
            axes=[2],
            keepdims=False,
            mode=StringAttr.get("ReduceSum"),
            loc=L(f"hc_{tag}.stream_mean"),
            ip=ip,
        ).output
        mixed = top.MulConstOp(
            T([batch, seq_len, E]),
            mixed,
            const_val=1.0 / hc,
            loc=L(f"hc_{tag}.stream_div"),
            ip=ip,
        ).output
        inj = None
        if with_inject:
            inj = self.linear(
                mlir_gen,
                base["inject"],
                xn_flat,
                [self.hc_dim, hc],
                [batch, seq_len, hc],
                do_lora=self.do_lora,
            )
            inj = top.MulConstOp(
                T([batch, seq_len, hc]),
                inj,
                const_val=1.0 / hc,
                loc=L(f"hc_{tag}.inj_div"),
                ip=ip,
            ).output
            inj = top.SigmoidOp(
                T([batch, seq_len, hc]),
                inj,
                loc=L(f"hc_{tag}.inj_sigmoid"),
                ip=ip,
            ).output
            inj = top.MulConstOp(
                T([batch, seq_len, hc]),
                inj,
                const_val=2.0,
                loc=L(f"hc_{tag}.inj_scale"),
                ip=ip,
            ).output
        return mixed, inj

    def _hc_combine(self, mlir_gen, residual, core, inj, tag: str, seq_len: int):
        T = mlir_gen.get_tensor_type

        def L(name):
            return self.get_loc(name, mlir_gen)

        ip = mlir_gen.insert_point
        batch = 1
        E = self.hidden_size
        hc = self.hc_count
        residual_4d = top.ReshapeOp(
            T([batch, seq_len, hc, E]),
            residual,
            shape=[batch, -1, hc, E],
            loc=L(f"hc_combine_{tag}.reshape"),
            ip=ip,
        ).output
        core_4d = top.ReshapeOp(
            T([batch, seq_len, 1, E]),
            core,
            shape=[batch, -1, 1, E],
            loc=L(f"hc_combine_{tag}.core"),
            ip=ip,
        ).output
        inj_3d = top.ReshapeOp(
            T([batch, seq_len, hc, 1]),
            inj,
            shape=[batch, -1, hc, 1],
            loc=L(f"hc_combine_{tag}.inj"),
            ip=ip,
        ).output
        scaled = top.MulOp(
            T([batch, seq_len, hc, E]),
            [core_4d, inj_3d],
            loc=L(f"hc_combine_{tag}.mul"),
            ip=ip,
        ).output
        out = top.AddOp(
            T([batch, seq_len, hc, E]),
            [residual_4d, scaled],
            loc=L(f"hc_combine_{tag}.add"),
            ip=ip,
        ).output
        return top.ReshapeOp(
            T([batch, seq_len, self.hc_dim]),
            out,
            shape=[batch, -1, self.hc_dim],
            loc=L(f"hc_combine_{tag}.flatten"),
            ip=ip,
        ).output

    # ------------------------------------------------------------------
    # attention / MoE / linear cores
    # ------------------------------------------------------------------
    def _qwen4_attention_core(
        self,
        mlir_gen,
        paths: dict,
        mixed,
        pos_op,
        input_len: int,
        mask_op,
        mask_size: int,
        kv_mode: str,
        kv_len: int = 0,
        hist_k=None,
        hist_v=None,
    ):
        T = mlir_gen.get_tensor_type

        def L(name):
            return self.get_loc(name, mlir_gen)

        ip = mlir_gen.insert_point
        batch = 1
        q_dim = self.num_attention_heads * self.head_dim
        q_shape = [batch, input_len, self.num_attention_heads, self.head_dim]
        kv_shape = [batch, input_len, self.num_key_value_heads, self.head_dim]
        q_gate = self.linear(
            mlir_gen,
            paths["q_proj"],
            mixed,
            [self.hidden_size, 2 * q_dim],
            [batch, input_len, 2 * q_dim],
            do_lora=self.do_lora,
        )
        q_gate = top.ReshapeOp(
            T([batch, input_len, self.num_attention_heads, 2 * self.head_dim]),
            q_gate,
            shape=[batch, -1, self.num_attention_heads, 2 * self.head_dim],
            loc=L(paths["q_proj"] + ".reshape"),
            ip=ip,
        ).output
        q_op = top.SliceOp(
            T(q_shape),
            q_gate,
            mlir_gen.none_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            offset=[0, 0, 0, 0],
            steps=[1, 1, 1, 1],
            ends=[batch, input_len, self.num_attention_heads, self.head_dim],
            loc=L(paths["q_proj"] + ".q"),
            ip=ip,
        ).output
        gate = top.SliceOp(
            T(q_shape),
            q_gate,
            mlir_gen.none_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            offset=[0, 0, 0, self.head_dim],
            steps=[1, 1, 1, 1],
            ends=[batch, input_len, self.num_attention_heads, 2 * self.head_dim],
            loc=L(paths["q_proj"] + ".gate"),
            ip=ip,
        ).output
        gate = top.SigmoidOp(
            T(q_shape), gate, loc=L(paths["q_proj"] + ".gate_sigmoid"), ip=ip
        ).output
        k_op = self.linear(
            mlir_gen,
            paths["k_proj"],
            mixed,
            [self.hidden_size, self.kv_dim],
            [batch, input_len, self.kv_dim],
            do_lora=self.do_lora,
        )
        v_op = self.linear(
            mlir_gen,
            paths["v_proj"],
            mixed,
            [self.hidden_size, self.kv_dim],
            [batch, input_len, self.kv_dim],
            do_lora=self.do_lora,
        )
        k_op = top.ReshapeOp(
            T(kv_shape),
            k_op,
            shape=[batch, -1, self.num_key_value_heads, self.head_dim],
            loc=L(paths["k_proj"] + ".reshape"),
            ip=ip,
        ).output
        v_op = top.ReshapeOp(
            T(kv_shape),
            v_op,
            shape=[batch, -1, self.num_key_value_heads, self.head_dim],
            loc=L("v_cache"),
            ip=ip,
        ).output
        q_op = self.rms_norm(mlir_gen, q_op, paths["q_norm"])
        k_op = self.rms_norm(mlir_gen, k_op, paths["k_norm"])
        q_op, k_op = self.apply_rotary_pos(mlir_gen, pos_op, q_op, k_op, "rotary_cos", "rotary_sin")
        new_k, new_v = k_op, v_op
        if kv_mode == "none":
            mk = input_len
        elif kv_mode == "concat":
            mk = kv_len + input_len
            k_op = top.ConcatOp(
                T([batch, mk, self.num_key_value_heads, self.head_dim]),
                [hist_k, k_op],
                axis=1,
                only_merge=True,
                loc=L(paths["k_proj"] + ".concat"),
                ip=ip,
            ).output
            v_op = top.ConcatOp(
                T([batch, mk, self.num_key_value_heads, self.head_dim]),
                [hist_v, v_op],
                axis=1,
                only_merge=True,
                loc=L(paths["v_proj"] + ".concat"),
                ip=ip,
            ).output
        else:
            raise ValueError(f"unknown kv_mode {kv_mode}")
        fa_op = top.FAttentionOp(
            T([batch, input_len, q_dim]),
            q_op,
            k_op,
            v_op,
            mask_op,
            mlir_gen.none_op,
            scale=self.head_dim**-0.5,
            batch=batch,
            q_head=self.num_attention_heads,
            kv_head=self.num_key_value_heads,
            dim=self.head_dim,
            mq=input_len,
            mk=mk,
            keep_dims=False,
            mask_size=mask_size,
            loc=L(paths["prefix"] + "fattention"),
            ip=ip,
        ).output
        gate = top.ReshapeOp(
            T([batch, input_len, q_dim]),
            gate,
            shape=[batch, -1, q_dim],
            loc=L(paths["q_proj"] + ".gate_reshape"),
            ip=ip,
        ).output
        fa_op = top.MulOp(
            T([batch, input_len, q_dim]),
            [fa_op, gate],
            loc=L(paths["q_proj"] + ".gate_mul"),
            ip=ip,
        ).output
        out = self.linear(
            mlir_gen,
            paths["o_proj"],
            fa_op,
            [q_dim, self.hidden_size],
            [batch, input_len, self.hidden_size],
            do_lora=self.do_lora,
        )
        return out, new_k, new_v

    def _ffn_core(self, mlir_gen, paths: dict, mixed, seq_len: int):
        return self.moe(
            mlir_gen,
            paths["shared_gate"],
            paths["shared_expert_gate"],
            paths["shared_expert_up"],
            paths["shared_expert_down"],
            paths["gate"],
            paths["experts_gate"],
            paths["experts_up"],
            paths["experts_down"],
            mixed,
            seq_len,
            self.hidden_act,
            num_split_fused_moe=1,
            do_lora=self.do_lora,
        )

    def _linear_core(
        self, mlir_gen, paths: dict, mixed, input_len: int, conv_state, recurrent_state
    ):
        T = mlir_gen.get_tensor_type

        def L(name):
            return self.get_loc(name, mlir_gen)

        ip = mlir_gen.insert_point
        batch = 1
        num_v_heads = self.llm_config.linear_num_value_heads
        num_k_heads = self.llm_config.linear_num_key_heads
        head_k_dim = self.llm_config.linear_key_head_dim
        head_v_dim = self.llm_config.linear_value_head_dim
        conv_kernel_size = self.llm_config.linear_conv_kernel_dim
        key_dim = num_k_heads * head_k_dim
        value_dim = num_v_heads * head_v_dim
        conv_dim = key_dim * 2 + value_dim
        chunk_size = 64
        mixed_qkv = self.linear(
            mlir_gen,
            paths["in_proj_qkv"],
            mixed,
            [self.hidden_size, conv_dim],
            [batch, input_len, conv_dim],
            do_lora=self.do_lora,
        )
        z_op = self.linear(
            mlir_gen,
            paths["in_proj_z"],
            mixed,
            [self.hidden_size, value_dim],
            [batch, input_len, value_dim],
            do_lora=self.do_lora,
        )
        z_op = self.activate(mlir_gen, z_op, ActType.SILU, paths["in_proj_z"])
        b_op = self.linear(
            mlir_gen,
            paths["in_proj_b"],
            mixed,
            [self.hidden_size, num_v_heads],
            [batch, input_len, num_v_heads],
            do_lora=self.do_lora,
        )
        a_op = self.linear(
            mlir_gen,
            paths["in_proj_a"],
            mixed,
            [self.hidden_size, num_v_heads],
            [batch, input_len, num_v_heads],
            force_bias=True,
            do_lora=self.do_lora,
        )
        if input_len == 1:
            mixed_qkv = top.ReshapeOp(
                T([batch, conv_dim, 1]),
                mixed_qkv,
                loc=L(paths["in_proj_qkv"] + ".reshape"),
                ip=ip,
            ).output
            mixed_qkv = top.ConcatSliceOp(
                T([batch, conv_dim, conv_kernel_size]),
                conv_state,
                mixed_qkv,
                axis=2,
                loc=L("conv_state"),
                ip=ip,
            ).output
            new_conv = mixed_qkv
            weight_op = mlir_gen.create_weight_op(
                paths["conv1d"] + ".weight", [1, conv_dim, conv_kernel_size]
            )
            conv = top.MulOp(
                T([batch, conv_dim, conv_kernel_size]),
                [mixed_qkv, weight_op],
                loc=L(paths["conv1d"] + ".mul"),
                ip=ip,
            ).output
            conv = top.ReduceOp(
                T([batch, conv_dim]),
                conv,
                axes=[2],
                keepdims=False,
                mode=StringAttr.get("ReduceSum"),
                loc=L(paths["conv1d"] + ".reduce"),
                ip=ip,
            ).output
            beta_op = top.SigmoidOp(
                T([batch, 1, num_v_heads]), b_op, loc=L(paths["in_proj_b"] + ".sigmoid"), ip=ip
            ).output
            a_op = top.SoftplusOp(
                T([batch, 1, num_v_heads]), a_op, loc=L(paths["in_proj_a"] + ".softplus"), ip=ip
            ).output
            weight_op = mlir_gen.create_weight_op(paths["a_log"] + ".weight", [1, 1, num_v_heads])
            g_op = top.MulOp(
                T([batch, 1, num_v_heads]),
                [a_op, weight_op],
                loc=L(paths["in_proj_a"] + ".mul"),
                ip=ip,
            ).output
            conv = self.activate(mlir_gen, conv, ActType.SILU, paths["conv1d"])
            q_op = top.SliceOp(
                T([1, key_dim]),
                conv,
                mlir_gen.none_op,
                mlir_gen.none_op,
                mlir_gen.none_op,
                offset=[0, 0],
                steps=[1, 1],
                ends=[1, key_dim],
                loc=L(paths["in_proj_qkv"] + ".q"),
                ip=ip,
            ).output
            k_op = top.SliceOp(
                T([1, key_dim]),
                conv,
                mlir_gen.none_op,
                mlir_gen.none_op,
                mlir_gen.none_op,
                offset=[0, key_dim],
                steps=[1, 1],
                ends=[1, key_dim * 2],
                loc=L(paths["in_proj_qkv"] + ".k"),
                ip=ip,
            ).output
            v_op = top.SliceOp(
                T([1, value_dim]),
                conv,
                mlir_gen.none_op,
                mlir_gen.none_op,
                mlir_gen.none_op,
                offset=[0, key_dim * 2],
                steps=[1, 1],
                ends=[1, conv_dim],
                loc=L(paths["in_proj_qkv"] + ".v"),
                ip=ip,
            ).output
            q_op = top.ReshapeOp(
                T([batch, 1, num_k_heads, head_k_dim]),
                q_op,
                shape=[1, 1, num_k_heads, head_k_dim],
                loc=L(paths["in_proj_qkv"] + ".q_reshape"),
                ip=ip,
            ).output
            k_op = top.ReshapeOp(
                T([batch, 1, num_k_heads, head_k_dim]),
                k_op,
                shape=[1, 1, num_k_heads, head_k_dim],
                loc=L(paths["in_proj_qkv"] + ".k_reshape"),
                ip=ip,
            ).output
            v_op = top.ReshapeOp(
                T([batch, 1, num_v_heads, head_v_dim]),
                v_op,
                shape=[1, 1, num_v_heads, head_v_dim],
                loc=L(paths["in_proj_qkv"] + ".v_reshape"),
                ip=ip,
            ).output
            core = top.RecurrentGatedDeltaRuleOp(
                T([batch, 1, num_v_heads, head_v_dim]),
                T(None),
                q_op,
                k_op,
                v_op,
                g_op,
                beta_op,
                recurrent_state,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                d=head_v_dim,
                use_qk_l2norm=True,
                scale=1.0 / (head_v_dim**0.5),
                loc=L(paths["prefix"] + "recurrent_gated_delta_rule"),
                ip=ip,
            ).attn_out
            core = self.rms_norm(mlir_gen, core, paths["linear_norm"], eps=self.rms_norm_eps)
            core = top.ReshapeOp(
                T([batch, 1, value_dim]),
                core,
                loc=L(paths["prefix"] + ".core_reshape"),
                ip=ip,
            ).output
            core = top.MulOp(
                T([batch, 1, value_dim]), [core, z_op], loc=L(paths["prefix"] + ".core_mul"), ip=ip
            ).output
            out = self.linear(
                mlir_gen,
                paths["out_proj"],
                core,
                [value_dim, self.hidden_size],
                [batch, 1, self.hidden_size],
                do_lora=self.do_lora,
            )
            return out, new_conv

        mixed_qkv = top.PermuteOp(
            T([batch, conv_dim, input_len]),
            mixed_qkv,
            order=[0, 2, 1],
            loc=L(paths["in_proj_qkv"] + ".permute"),
            ip=ip,
        ).output
        if conv_state is not None:
            qkv_len = conv_kernel_size + input_len
            mixed_qkv = top.ConcatOp(
                T([batch, conv_dim, qkv_len]),
                [conv_state, mixed_qkv],
                axis=2,
                loc=L("concat_conv_states"),
                ip=ip,
            ).output
            new_conv = top.SliceOp(
                T([batch, conv_dim, conv_kernel_size]),
                mixed_qkv,
                mlir_gen.none_op,
                mlir_gen.none_op,
                mlir_gen.none_op,
                offset=[0, 0, -conv_kernel_size],
                steps=[1, 1, 1],
                ends=[batch, conv_dim, qkv_len],
                loc=L("conv_state"),
                ip=ip,
            ).output
        else:
            qkv_len = input_len
            new_conv = None
        conv2d = top.ReshapeOp(
            T([batch, conv_dim, 1, qkv_len]),
            mixed_qkv,
            shape=[batch, conv_dim, 1, -1],
            loc=L(paths["in_proj_qkv"] + ".reshape_conv2d"),
            ip=ip,
        ).output
        weight_op = mlir_gen.create_weight_op(
            paths["conv1d"] + ".weight", [conv_dim, 1, 1, conv_kernel_size]
        )
        conv_op = top.ConvOp(
            T([batch, conv_dim, 1, qkv_len]),
            conv2d,
            weight_op,
            mlir_gen.none_op,
            kernel_shape=[1, conv_kernel_size],
            strides=[1, 1],
            group=conv_dim,
            pads=[0, conv_kernel_size - 1, 0, 0],
            loc=L(paths["conv1d"]),
            ip=ip,
        ).output
        if conv_state is not None:
            conv_op = top.SliceOp(
                T([batch, conv_dim, 1, input_len]),
                conv_op,
                mlir_gen.none_op,
                mlir_gen.none_op,
                mlir_gen.none_op,
                offset=[0, 0, 0, conv_kernel_size],
                steps=[1, 1, 1, 1],
                ends=[batch, conv_dim, 1, qkv_len],
                loc=L("conv_output_slice"),
                ip=ip,
            ).output
        conv_op = self.activate(mlir_gen, conv_op, ActType.SILU, paths["conv1d"])
        conv_op = top.ReshapeOp(
            T([batch, num_k_heads * 2 + num_v_heads, head_v_dim, input_len]),
            conv_op,
            shape=[batch, num_k_heads * 2 + num_v_heads, head_v_dim, -1],
            loc=L(paths["conv1d"] + ".reshape_after_conv"),
            ip=ip,
        ).output
        q_op = top.SliceOp(
            T([batch, num_k_heads, head_k_dim, input_len]),
            conv_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            offset=[0, 0, 0, 0],
            steps=[1, 1, 1, 1],
            ends=[batch, num_k_heads, head_k_dim, input_len],
            loc=L(paths["in_proj_qkv"] + ".q_slice"),
            ip=ip,
        ).output
        k_op = top.SliceOp(
            T([batch, num_k_heads, head_k_dim, input_len]),
            conv_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            offset=[0, num_k_heads, 0, 0],
            steps=[1, 1, 1, 1],
            ends=[batch, num_k_heads * 2, head_k_dim, input_len],
            loc=L(paths["in_proj_qkv"] + ".k_slice"),
            ip=ip,
        ).output
        v_op = top.SliceOp(
            T([batch, num_v_heads, head_v_dim, input_len]),
            conv_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            mlir_gen.none_op,
            offset=[0, num_k_heads * 2, 0, 0],
            steps=[1, 1, 1, 1],
            ends=[batch, num_k_heads * 2 + num_v_heads, head_v_dim, input_len],
            loc=L(paths["in_proj_qkv"] + ".v_slice"),
            ip=ip,
        ).output
        q_op = top.PermuteOp(
            T([batch, input_len, num_k_heads, head_k_dim]),
            q_op,
            order=[0, 3, 1, 2],
            loc=L(paths["in_proj_qkv"] + ".q_permute"),
            ip=ip,
        ).output
        k_op = top.PermuteOp(
            T([batch, input_len, num_k_heads, head_k_dim]),
            k_op,
            order=[0, 3, 1, 2],
            loc=L(paths["in_proj_qkv"] + ".k_permute"),
            ip=ip,
        ).output
        v_op = top.PermuteOp(
            T([batch, input_len, num_v_heads, head_v_dim]),
            v_op,
            order=[0, 3, 1, 2],
            loc=L(paths["in_proj_qkv"] + ".v_permute"),
            ip=ip,
        ).output
        beta_op = top.SigmoidOp(
            T([batch, input_len, num_v_heads]),
            b_op,
            loc=L(paths["in_proj_b"] + ".sigmoid"),
            ip=ip,
        ).output
        a_op = top.SoftplusOp(
            T([batch, input_len, num_v_heads]),
            a_op,
            loc=L(paths["in_proj_a"] + ".softplus"),
            ip=ip,
        ).output
        weight_op = mlir_gen.create_weight_op(paths["a_log"] + ".weight", [1, 1, num_v_heads])
        g_op = top.MulOp(
            T([batch, input_len, num_v_heads]),
            [a_op, weight_op],
            loc=L(paths["in_proj_a"] + ".mul"),
            ip=ip,
        ).output
        triu = mlir_gen.create_weight_op(
            paths["prefix"] + "linear_attn.triu", [chunk_size, chunk_size]
        )
        strict = mlir_gen.create_weight_op(
            paths["prefix"] + "linear_attn.strict_triu", [chunk_size, chunk_size]
        )
        tril = mlir_gen.create_weight_op(
            paths["prefix"] + "linear_attn.tril", [chunk_size, chunk_size]
        )
        eye = mlir_gen.create_weight_op(
            paths["prefix"] + "linear_attn.eye", [chunk_size, chunk_size]
        )
        core = top.ChunkGatedDeltaRuleOp(
            T([batch, input_len, num_v_heads, head_v_dim]),
            q_op,
            k_op,
            v_op,
            g_op,
            beta_op,
            recurrent_state,
            triu,
            strict,
            tril,
            eye,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            d=head_v_dim,
            chunk_size=chunk_size,
            use_qk_l2norm=True,
            scale=1.0 / (head_v_dim**0.5),
            loc=L(paths["prefix"] + "chunk_gated_delta_rule"),
            ip=ip,
        ).attn_out
        core = self.rms_norm(mlir_gen, core, paths["linear_norm"], eps=self.rms_norm_eps)
        core = top.ReshapeOp(
            T([batch, input_len, value_dim]),
            core,
            shape=[batch, -1, value_dim],
            loc=L(paths["in_proj_qkv"] + ".core_reshape"),
            ip=ip,
        ).output
        core = top.MulOp(
            T([batch, input_len, value_dim]),
            [core, z_op],
            loc=L(paths["in_proj_z"] + ".core_mul"),
            ip=ip,
        ).output
        out = self.linear(
            mlir_gen,
            paths["out_proj"],
            core,
            [value_dim, self.hidden_size],
            [batch, input_len, self.hidden_size],
            do_lora=self.do_lora,
        )
        return out, new_conv

    # ------------------------------------------------------------------
    # layer weights
    # ------------------------------------------------------------------
    def _save_full_weights(self, layer: int, paths: dict, weight_dict: dict) -> None:
        self._save_hc_weights(paths["attn_hc"], weight_dict)
        self._save_hc_weights(paths["ffn_hc"], weight_dict)
        self._save_moe_weights(paths, weight_dict)
        self.set_linear_weight(paths["q_proj"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["k_proj"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["v_proj"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["o_proj"], weight_dict, do_lora=self.do_lora)
        self.set_common_weight(paths["q_norm"], weight_dict, self.rmsnorm_type)
        self.set_common_weight(paths["k_norm"], weight_dict, self.rmsnorm_type)
        weight_dict["rotary_cos.weight"] = self.cos
        weight_dict["rotary_sin.weight"] = self.sin
        self.save_small_attn_mask_weight(weight_dict)
        if self.extern_block_weights:
            weight_dict.update(self.extern_block_weights)

    def _save_linear_weights(self, layer: int, paths: dict, weight_dict: dict) -> None:
        self._save_hc_weights(paths["attn_hc"], weight_dict)
        self._save_hc_weights(paths["ffn_hc"], weight_dict)
        self._save_moe_weights(paths, weight_dict)
        self.set_linear_weight(paths["in_proj_qkv"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["in_proj_z"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["in_proj_a"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["in_proj_b"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["out_proj"], weight_dict, do_lora=self.do_lora)
        self.set_common_weight(paths["conv1d"], weight_dict)
        self.set_common_weight(paths["dt_bias"], weight_dict)
        # ``linear(..., force_bias=True)`` expects the dt_bias under this key.
        weight_dict[paths["in_proj_a"] + ".bias"] = self._read_any(paths["dt_bias"])
        self.set_common_weight(paths["linear_norm"], weight_dict, WeightType.RMSNORM)
        a_log = np.asarray(self._read_any(paths["a_log"]))
        weight_dict[paths["a_log"] + ".weight"] = np.ascontiguousarray(-np.exp(a_log))
        chunk = 64
        weight_dict[paths["prefix"] + "linear_attn.eye"] = np.eye(chunk, dtype=np.float32)
        ones = np.ones((chunk, chunk), dtype=np.float32)
        weight_dict[paths["prefix"] + "linear_attn.triu"] = np.triu(ones, k=0)
        weight_dict[paths["prefix"] + "linear_attn.strict_triu"] = np.triu(ones, k=1)
        weight_dict[paths["prefix"] + "linear_attn.tril"] = np.tril(ones, k=0)

    def _save_ple_weights(self, layer: int, weight_dict: dict) -> dict[str, str]:
        paths = self._ple_paths(layer)
        self.set_linear_weight(paths["key"], weight_dict, do_lora=self.do_lora)
        self.set_linear_weight(paths["value"], weight_dict, do_lora=self.do_lora)
        for key in ("norm_key", "norm_query", "norm_conv"):
            data = self._read_any(paths[key])
            if self.rmsnorm_type == WeightType.ZEROCENTERED_RMSNORM:
                data = data + 1.0
            weight_dict[paths[key] + ".weight"] = np.ascontiguousarray(
                np.asarray(data, dtype=np.float32).reshape(1, 1, self.hc_count, self.hidden_size)
            )
        conv = np.asarray(self._read_any(paths["conv"]))
        for tap in range(self.ple_conv):
            weight_dict[f"{paths['conv']}.weight.{tap}"] = np.ascontiguousarray(
                conv[:, tap : tap + 1]
            )
        return paths

    # ------------------------------------------------------------------
    # net generation
    # ------------------------------------------------------------------
    def gen_embedding_lmhead_mlir(self):
        E = self.hidden_size
        hc = self.hc_count
        hc_dim = self.hc_dim
        embedding_name = self.model_info.weights[LlmList.EMBEDING]
        lmhead_name = self.model_info.weights[LlmList.LMHEAD]
        embedding_npz = "embedding_top_weights.npz"
        embedding = self._read(embedding_name + ".weight")
        np.savez(embedding_npz, **{embedding_name + ".weight": embedding})
        lmhead = self._read(lmhead_name + ".weight")
        out_base = {
            "norm": "hyper_connection_mixer.hc_norm",
            "down": "hyper_connection_mixer.input_mix_weight_down",
            "up": "hyper_connection_mixer.input_mix_weight_up",
        }
        lmhead_weights = {lmhead_name + ".weight": lmhead}
        self._save_hc_weights(out_base, lmhead_weights)
        np.savez("lm_head_top_weights.npz", **lmhead_weights)

        def gen_embedding(name, length):
            mlir = MLIRImporter(
                [[1, length]],
                [[1, length, hc_dim]],
                name,
                self.platform,
                input_types=["INT32"],
                weight_file=f"../{embedding_npz}",
            )
            ip = mlir.insert_point
            T = mlir.get_tensor_type

            def L(n):
                return self.get_loc(n, mlir)

            ids = mlir.create_input_op(L("input_ids"), 0)
            weight_op = mlir.create_weight_op(embedding_name + ".weight", [self.vocab_size, E])
            op = top.GatherOp(
                T([1, length, E]), weight_op, ids, axis=0, loc=L("embedding.gather"), ip=ip
            ).output
            op = top.ReshapeOp(
                T([1, length, 1, E]),
                op,
                shape=[1, -1, 1, E],
                loc=L("embedding.reshape_streams"),
                ip=ip,
            ).output
            op = top.ConcatOp(
                T([1, length, hc, E]),
                [op] * hc,
                axis=2,
                loc=L("embedding.replicate_hc"),
                ip=ip,
            ).output
            op = top.ReshapeOp(
                T([1, length, hc_dim]), op, shape=[1, -1, hc_dim], loc=L(name), ip=ip
            ).output
            mlir.create_return_op([op])
            self.save_mlir_module(mlir, name)

        gen_embedding("embedding", self.max_input_length)
        gen_embedding("embedding_cache", 1)

        mlir = MLIRImporter(
            [[1, 1, hc_dim]],
            [[1, 1]],
            "lm_head",
            self.platform,
            weight_file="../lm_head_top_weights.npz",
        )
        ip = mlir.insert_point
        T = mlir.get_tensor_type

        def L(n):
            return self.get_loc(n, mlir)

        in_op = mlir.create_input_op(L("input_states"), 0)
        mixed, _ = self._hc_mix(mlir, in_op, out_base, "output", 1, False)
        weight_op = mlir.create_weight_op(lmhead_name + ".weight", [self.vocab_size, E])
        logits = top.MatMulOp(
            T([self.vocab_size, 1]),
            weight_op,
            top.ReshapeOp(T([1, E]), mixed, shape=[1, -1], loc=L("lm_head.mixed"), ip=ip).output,
            mlir.none_op,
            do_relu=False,
            right_transpose=True,
            loc=L("lm_head"),
            ip=ip,
        ).output
        logits = top.ReshapeOp(
            T([1, self.vocab_size]), logits, loc=L("lm_head.reshape"), ip=ip
        ).output
        topk = top.TopKOp(
            *T([[1, 1], [1, 1]]),
            logits,
            axis=1,
            K=1,
            loc=L(["token_value", "token_id"]),
            ip=ip,
        )
        mlir.create_return_op([topk.indices])
        self.save_mlir_module(mlir, "lm_head")

    def gen_ple_mlir(self):
        layer = self.ple_layer
        paths = self._ple_paths(layer)
        weight_file = f"ple_{layer}_top_weights.npz"
        weight_dict: dict[str, np.ndarray] = {}
        paths = self._save_ple_weights(layer, weight_dict)
        np.savez(weight_file, **weight_dict)
        E = self.hidden_size
        hc = self.hc_count
        hc_dim = self.hc_dim
        ple_dim = self.ple_embed_dim
        conv = self.ple_conv
        ngram = self.ple_ngram
        hist_rows = self.ple_hist_rows

        def gen(name, length):
            input_shapes = [
                [1, length, hc_dim],
                [1, length, ple_dim],
                [1, hist_rows, hc_dim],
            ]
            mlir = MLIRImporter(
                input_shapes,
                [[1, length, hc_dim], [1, hist_rows, hc_dim]],
                name,
                self.platform,
                input_types=["F32", "F32", "F32"],
                weight_file=f"../{weight_file}",
            )
            ip = mlir.insert_point
            T = mlir.get_tensor_type

            def L(n):
                return self.get_loc(n, mlir)

            in_op = mlir.create_input_op(L("input_states"), 0)
            emb = mlir.create_input_op(L("ple_emb"), 1)
            hist = mlir.create_input_op(L("ple_history"), 2)
            key = self.linear(
                mlir,
                paths["key"],
                emb,
                [ple_dim, hc_dim],
                [1, length, hc_dim],
                do_lora=self.do_lora,
            )
            key_4d = top.ReshapeOp(
                T([1, length, hc, E]), key, shape=[1, -1, hc, E], loc=L("ple.key_reshape"), ip=ip
            ).output
            keyn = self.rms_norm(mlir, key_4d, paths["norm_key"] + ".weight")
            query_4d = top.ReshapeOp(
                T([1, length, hc, E]),
                in_op,
                shape=[1, -1, hc, E],
                loc=L("ple.query_reshape"),
                ip=ip,
            ).output
            query = self.rms_norm(mlir, query_4d, paths["norm_query"] + ".weight")
            dot = top.MulOp(
                T([1, length, hc, E]), [keyn, query], loc=L("ple.gate_dot"), ip=ip
            ).output
            dot = top.ReduceOp(
                T([1, length, hc, 1]),
                dot,
                axes=[3],
                keepdims=True,
                mode=StringAttr.get("ReduceSum"),
                loc=L("ple.gate_sum"),
                ip=ip,
            ).output
            dot = top.MulConstOp(
                T([1, length, hc, 1]), dot, const_val=1.0 / (E**0.5), loc=L("ple.gate_scale"), ip=ip
            ).output
            mag = top.AbsOp(T([1, length, hc, 1]), dot, loc=L("ple.gate_abs"), ip=ip).output
            mag = top.AddConstOp(
                T([1, length, hc, 1]), mag, const_val=1e-6, loc=L("ple.gate_eps"), ip=ip
            ).output
            mag = top.SqrtOp(T([1, length, hc, 1]), mag, loc=L("ple.gate_sqrt"), ip=ip).output
            sign = top.SignOp(T([1, length, hc, 1]), dot, loc=L("ple.gate_sign"), ip=ip).output
            gate = top.MulOp(
                T([1, length, hc, 1]), [sign, mag], loc=L("ple.gate_signed"), ip=ip
            ).output
            gate = top.SigmoidOp(
                T([1, length, hc, 1]), gate, loc=L("ple.gate_sigmoid"), ip=ip
            ).output
            value = self.linear(
                mlir, paths["value"], emb, [ple_dim, E], [1, length, E], do_lora=self.do_lora
            )
            value_4d = top.ReshapeOp(
                T([1, length, 1, E]), value, shape=[1, -1, 1, E], loc=L("ple.value_reshape"), ip=ip
            ).output
            gated = top.MulOp(
                T([1, length, hc, E]), [gate, value_4d], loc=L("ple.gate_mul"), ip=ip
            ).output
            gated_flat = top.ReshapeOp(
                T([1, length, hc_dim]),
                gated,
                shape=[1, -1, hc_dim],
                loc=L("ple.gated_reshape"),
                ip=ip,
            ).output
            normed_4d = self.rms_norm(
                mlir,
                top.ReshapeOp(
                    T([1, length, hc, E]),
                    gated_flat,
                    shape=[1, -1, hc, E],
                    loc=L("ple.normed_reshape"),
                    ip=ip,
                ).output,
                paths["norm_conv"] + ".weight",
            )
            normed = top.ReshapeOp(
                T([1, length, hc_dim]), normed_4d, shape=[1, -1, hc_dim], loc=L("ple.normed"), ip=ip
            ).output
            seq = top.ConcatOp(
                T([1, hist_rows + length, hc_dim]),
                [hist, normed],
                axis=1,
                only_merge=True,
                loc=L("ple.history_concat"),
                ip=ip,
            ).output
            conv_sum = None
            for tap in range(conv):
                back = (conv - 1 - tap) * ngram
                start = hist_rows - back
                tap_op = top.SliceOp(
                    T([1, length, hc_dim]),
                    seq,
                    mlir.none_op,
                    mlir.none_op,
                    mlir.none_op,
                    offset=[0, start, 0],
                    steps=[1, 1, 1],
                    ends=[1, start + length, hc_dim],
                    loc=L(f"ple.conv_tap_{tap}"),
                    ip=ip,
                ).output
                weight_op = mlir.create_weight_op(f"{paths['conv']}.weight.{tap}", [1, 1, hc_dim])
                term = top.MulOp(
                    T([1, length, hc_dim]), [tap_op, weight_op], loc=L(f"ple.conv_mul_{tap}"), ip=ip
                ).output
                conv_sum = (
                    term
                    if conv_sum is None
                    else top.AddOp(
                        T([1, length, hc_dim]),
                        [conv_sum, term],
                        loc=L(f"ple.conv_add_{tap}"),
                        ip=ip,
                    ).output
                )
            conv_out = self.activate(mlir, conv_sum, ActType.SILU, paths["conv"])
            out = top.AddOp(
                T([1, length, hc_dim]), [in_op, gated_flat], loc=L("ple.residual_add"), ip=ip
            ).output
            out = top.AddOp(
                T([1, length, hc_dim]), [out, conv_out], loc=L("output_states"), ip=ip
            ).output
            new_hist = top.SliceOp(
                T([1, hist_rows, hc_dim]),
                seq,
                mlir.none_op,
                mlir.none_op,
                mlir.none_op,
                offset=[0, length, 0],
                steps=[1, 1, 1],
                ends=[1, length + hist_rows, hc_dim],
                loc=L("ple_history"),
                ip=ip,
            ).output
            mlir.create_return_op([out, new_hist])
            self.save_mlir_module(mlir, name)

        gen(f"ple_{layer}", self.max_input_length)
        gen(f"ple_cache_{layer}", 1)

    def _gen_block(
        self,
        layer: int,
        length: int,
        history: bool,
        decode: bool,
        name: str,
        weight_file: str,
        paths: dict,
    ):
        hc_dim = self.hc_dim
        full = self.layer_type(layer) == "full_attention"
        if full:
            kv_shape = [1, length, self.num_key_value_heads, self.head_dim]
            outputs = (
                [
                    [1, 1, hc_dim],
                    [1, 1, self.num_key_value_heads, self.head_dim],
                    [1, 1, self.num_key_value_heads, self.head_dim],
                ]
                if decode
                else [[1, length, hc_dim], kv_shape, kv_shape]
            )
            input_shapes = [[1, length, hc_dim], [4, length]]
            input_types = ["F32", "INT32"]
            if history:
                input_shapes += [
                    [1, self.seq_length, self.num_key_value_heads, self.head_dim],
                    [1, self.seq_length, self.num_key_value_heads, self.head_dim],
                ]
                input_types += ["F32", "F32"]
            if decode:
                input_shapes.insert(2, [1, 1, 1, self.seq_length + 1])
                input_types.insert(2, "F32")
            mlir = MLIRImporter(
                input_shapes,
                outputs,
                name,
                self.platform,
                input_types,
                weight_file=f"../{weight_file}",
            )
            T = mlir.get_tensor_type
            ip = mlir.insert_point

            def L(n):
                return self.get_loc(n, mlir)

            in_op = mlir.create_input_op(L("input_states"), 0)
            pos_op = mlir.create_input_op(L("position_ids"), 1)
            hist_k = hist_v = mask_input = None
            if decode:
                mask_input = mlir.create_input_op(L("attention_mask"), 2)
                if history:
                    hist_k = mlir.create_input_op(L("history_k"), 3)
                    hist_v = mlir.create_input_op(L("history_v"), 4)
                self.create_decode_mask_placeholder(mlir)
            elif history:
                hist_k = mlir.create_input_op(L("history_k"), 2)
                hist_v = mlir.create_input_op(L("history_v"), 3)
            mask_op, mask_size = self.get_fattention_mask_op(mlir, mask_input)
            mixed, inj = self._hc_mix(mlir, in_op, paths["attn_hc"], "attn", length, True)
            if history:
                attn_core, k_new, v_new = self._qwen4_attention_core(
                    mlir,
                    paths,
                    mixed,
                    pos_op,
                    length,
                    mask_op,
                    mask_size,
                    "concat",
                    self.seq_length,
                    hist_k,
                    hist_v,
                )
            else:
                attn_core, k_new, v_new = self._qwen4_attention_core(
                    mlir, paths, mixed, pos_op, length, mask_op, mask_size, "none"
                )
            residual = self._hc_combine(mlir, in_op, attn_core, inj, "attn", length)
            mixed2, inj2 = self._hc_mix(mlir, residual, paths["ffn_hc"], "ffn", length, True)
            ffn_core = self._ffn_core(mlir, paths, mixed2, length)
            out = self._hc_combine(mlir, residual, ffn_core, inj2, "ffn", length)
            out = top.ReshapeOp(
                T([1, length, hc_dim]),
                out,
                shape=[1, -1, hc_dim],
                loc=L("output_states"),
                ip=ip,
            ).output
            mlir.create_return_op([out, k_new, v_new])
            self.save_mlir_module(mlir, name)

        else:
            conv_dim = (
                2 * self.llm_config.linear_num_key_heads * self.llm_config.linear_key_head_dim
                + self.llm_config.linear_num_value_heads * self.llm_config.linear_value_head_dim
            )
            conv_shape = [1, conv_dim, self.llm_config.linear_conv_kernel_dim]
            recurrent_shape = [
                1,
                self.llm_config.linear_num_value_heads,
                self.llm_config.linear_value_head_dim,
                self.llm_config.linear_value_head_dim,
            ]
            if decode:
                input_shapes = [[1, 1, hc_dim], conv_shape, recurrent_shape]
                input_types = ["F32", "F32", "F32"]
                outputs = [[1, 1, hc_dim], conv_shape]
            else:
                input_shapes = [[1, length, hc_dim], recurrent_shape]
                input_types = ["F32", "F32"]
                if history:
                    input_shapes.append(conv_shape)
                    input_types.append("F32")
                outputs = [[1, length, hc_dim], conv_shape]
            mlir = MLIRImporter(
                input_shapes,
                outputs,
                name,
                self.platform,
                input_types,
                weight_file=f"../{weight_file}",
            )
            T = mlir.get_tensor_type
            ip = mlir.insert_point

            def L(n):
                return self.get_loc(n, mlir)

            in_op = mlir.create_input_op(L("input_states"), 0)
            if decode:
                conv_state = mlir.create_input_op(L("conv_state"), 1)
                recurrent = mlir.create_input_op(L("recurrent_state"), 2)
            else:
                recurrent = mlir.create_input_op(L("recurrent_states"), 1)
                conv_state = mlir.create_input_op(L("conv_states"), 2) if history else None
            mixed, inj = self._hc_mix(mlir, in_op, paths["attn_hc"], "attn", length, True)
            core, new_conv = self._linear_core(mlir, paths, mixed, length, conv_state, recurrent)
            residual = self._hc_combine(mlir, in_op, core, inj, "attn", length)
            mixed2, inj2 = self._hc_mix(mlir, residual, paths["ffn_hc"], "ffn", length, True)
            ffn_core = self._ffn_core(mlir, paths, mixed2, length)
            out = self._hc_combine(mlir, residual, ffn_core, inj2, "ffn", length)
            out = top.ReshapeOp(
                T([1, length, hc_dim]),
                out,
                shape=[1, -1, hc_dim],
                loc=L("output_states"),
                ip=ip,
            ).output
            mlir.create_return_op([out, new_conv])
            self.save_mlir_module(mlir, name)

    def gen_block_mlir(self, index: int):
        paths = self._paths(index)
        weight_file = f"block_{index}_top_weights.npz"
        weight_dict: dict[str, np.ndarray] = {}
        if self.layer_type(index) == "full_attention":
            self._save_full_weights(index, paths, weight_dict)
        else:
            self._save_linear_weights(index, paths, weight_dict)
        np.savez(weight_file, **weight_dict)
        full = self.layer_type(index) == "full_attention"
        self._gen_block(
            index,
            self.max_input_length,
            (not full) and self.use_history_kv,
            False,
            f"block_{index}",
            weight_file,
            paths,
        )
        if full and self.use_history_kv:
            self._gen_block(
                index, self.max_input_length, True, False, f"block_kv_{index}", weight_file, paths
            )
        self._gen_block(index, 1, full, True, f"block_cache_{index}", weight_file, paths)
