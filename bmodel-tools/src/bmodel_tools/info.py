"""Model metadata, net planning, and human-readable ``--info`` rendering.

HF configs are parsed through ``transformers`` when it is installed and through
the JSON directly otherwise.  GGUF metadata is read from key/value records only;
tensor payloads are never touched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import InfoError

BF16 = "bf16"
INT32 = "int32"


@dataclass(frozen=True)
class ModelInfo:
    architecture: str
    model_type: str
    n_layers: int
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    rope_scaling: dict[str, Any] | None = None
    name: str | None = None
    source_format: str = "hf"

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "model_type": self.model_type,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_theta": self.rope_theta,
            "rope_scaling": self.rope_scaling,
            "tie_word_embeddings": self.tie_word_embeddings,
        }


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}


@dataclass(frozen=True)
class NetSpec:
    name: str
    role: str
    stage: str
    seq_len: int
    inputs: tuple[TensorSpec, ...] = field(default_factory=tuple)
    outputs: tuple[TensorSpec, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "stage": self.stage,
            "seq_len": self.seq_len,
            "inputs": [tensor.to_dict() for tensor in self.inputs],
            "outputs": [tensor.to_dict() for tensor in self.outputs],
        }


@dataclass(frozen=True)
class NetPlan:
    nets: tuple[NetSpec, ...]

    def __post_init__(self) -> None:
        if not self.nets:
            raise InfoError("net plan is empty")
        names = [net.name for net in self.nets]
        if len(names) != len(set(names)):
            raise InfoError("net plan contains duplicate net names")

    def to_manifest_nets(self) -> list[dict[str, Any]]:
        return [net.to_dict() for net in self.nets]

    def by_role(self, role: str) -> tuple[NetSpec, ...]:
        return tuple(net for net in self.nets if net.role == role)


def _positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise InfoError(f"{field_name} must be an integer, got {value!r}")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise InfoError(f"{field_name} must be an integer, got {value!r}") from exc
    if result <= 0:
        raise InfoError(f"{field_name} must be positive, got {result}")
    return result


def _required(data: dict[str, Any], names: tuple[str, ...], label: str) -> Any:
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    raise InfoError(f"missing required model dimension: {label}")


def _positive_from(data: dict[str, Any], names: tuple[str, ...], label: str) -> int:
    return _positive_int(_required(data, names, label), label)


def _normalized_config_mapping(raw: dict[str, Any]) -> dict[str, Any]:
    data = dict(raw)
    for nested_key in ("text_config", "llm_config"):
        nested = data.get(nested_key)
        if isinstance(nested, dict):
            merged = dict(data)
            merged.pop(nested_key, None)
            merged.update(nested)
            data = merged
            break
    return data


def _model_info_from_mapping(
    raw: dict[str, Any],
    *,
    name: str | None = None,
    source_format: str = "hf",
) -> ModelInfo:
    data = _normalized_config_mapping(raw)

    n_layers = _positive_from(
        data, ("num_hidden_layers", "n_layer", "num_layers"), "num_hidden_layers"
    )
    hidden = _positive_from(data, ("hidden_size", "n_embd", "d_model"), "hidden_size")
    n_heads = _positive_from(data, ("num_attention_heads", "n_head"), "num_attention_heads")
    n_kv_heads = _positive_int(
        data.get("num_key_value_heads", data.get("n_head_kv", n_heads)),
        "num_key_value_heads",
    )
    head_dim = _positive_int(
        data.get("head_dim", hidden // n_heads),
        "head_dim",
    )
    intermediate = _positive_from(
        data,
        ("intermediate_size", "n_inner", "ffn_hidden_size"),
        "intermediate_size",
    )
    vocab = _positive_from(data, ("vocab_size",), "vocab_size")
    max_position = _positive_from(
        data,
        ("max_position_embeddings", "n_positions", "max_seq_len"),
        "max_position_embeddings",
    )

    architectures = data.get("architectures")
    if isinstance(architectures, list) and architectures:
        architecture = str(architectures[0])
    elif isinstance(architectures, str) and architectures:
        architecture = architectures
    else:
        architecture = str(data.get("model_type") or "unknown")
    model_type = str(data.get("model_type") or architecture)

    rope_parameters = data.get("rope_parameters")
    if not isinstance(rope_parameters, dict):
        rope_parameters = {}
    rope_theta = data.get("rope_theta", rope_parameters.get("rope_theta", 10000.0))
    try:
        rope_theta_value = float(rope_theta)
    except (TypeError, ValueError) as exc:
        raise InfoError(f"rope_theta must be numeric, got {rope_theta!r}") from exc

    rope_scaling = data.get("rope_scaling")
    if rope_scaling is None:
        rope_scaling = rope_parameters.get("rope_scaling")
    if rope_scaling is not None and not isinstance(rope_scaling, dict):
        raise InfoError("rope_scaling must be an object when present")

    resolved_name = name or data.get("_name_or_path") or None
    return ModelInfo(
        architecture=architecture,
        model_type=model_type,
        n_layers=n_layers,
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate,
        vocab_size=vocab,
        max_position_embeddings=max_position,
        rope_theta=rope_theta_value,
        tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
        rope_scaling=dict(rope_scaling) if rope_scaling is not None else None,
        name=str(resolved_name) if resolved_name else None,
        source_format=source_format,
    )


def _read_json_config(directory: Path) -> dict[str, Any]:
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise InfoError(f"missing config.json in {directory}")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InfoError(f"cannot parse {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InfoError(f"{config_path} must contain a JSON object")
    return data


def _try_transformers_config(directory: Path) -> dict[str, Any] | None:
    try:
        from transformers import AutoConfig  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        config = AutoConfig.from_pretrained(
            str(directory),
            local_files_only=True,
            trust_remote_code=False,
        )
        candidate = config.to_dict() if hasattr(config, "to_dict") else None
    except Exception:
        # A present but unusable transformers install should still allow the
        # straightforward JSON path for configs we understand.
        return None
    return candidate if isinstance(candidate, dict) else None


def model_info_from_hf_dir(directory: Path, *, name: str | None = None) -> ModelInfo:
    """Parse an HF config directory, using transformers when available.

    The on-disk JSON is validated first so defaults injected by transformers
    cannot mask a missing required dimension.  When transformers succeeds, its
    normalized config is used as a base and the explicit on-disk values win.
    """

    directory = Path(directory)
    raw = _read_json_config(directory)
    baseline = _model_info_from_mapping(raw, name=name, source_format="hf")

    candidate = _try_transformers_config(directory)
    if candidate is None:
        return baseline

    raw_mapping = _normalized_config_mapping(raw)
    merged = dict(candidate)
    merged.update(raw_mapping)
    # transformers may inject large defaults for optional fields.  Keep our
    # deterministic fallbacks when the config did not state them.
    if "num_key_value_heads" not in raw_mapping and "n_head_kv" not in raw_mapping:
        merged["num_key_value_heads"] = baseline.n_heads
    if "head_dim" not in raw_mapping:
        merged["head_dim"] = baseline.head_dim
    return _model_info_from_mapping(merged, name=name, source_format="hf")


def _gguf_int(
    metadata: dict[str, Any], key: str, label: str, *, required: bool = True
) -> int | None:
    if key not in metadata or metadata[key] is None:
        if required:
            raise InfoError(f"missing required GGUF metadata key: {key} ({label})")
        return None
    return _positive_int(metadata[key], key)


def model_info_from_gguf_metadata(
    metadata: dict[str, Any],
    *,
    name: str | None = None,
) -> ModelInfo:
    """Build ModelInfo from GGUF key/value metadata only."""

    architecture = metadata.get("general.architecture")
    if not architecture:
        raise InfoError("missing required GGUF metadata key: general.architecture")
    architecture = str(architecture)
    prefix = architecture + "."

    n_layers = _gguf_int(metadata, prefix + "block_count", "n_layers")
    hidden = _gguf_int(metadata, prefix + "embedding_length", "hidden_size")
    n_heads = _gguf_int(metadata, prefix + "attention.head_count", "n_heads")
    n_kv_heads = _gguf_int(
        metadata,
        prefix + "attention.head_count_kv",
        "n_kv_heads",
        required=False,
    )
    if n_kv_heads is None:
        n_kv_heads = n_heads
    head_dim = _gguf_int(
        metadata,
        prefix + "attention.key_length",
        "head_dim",
        required=False,
    )
    if head_dim is None:
        assert hidden is not None and n_heads is not None
        head_dim = _positive_int(hidden // n_heads, "head_dim")
    intermediate = _gguf_int(metadata, prefix + "feed_forward_length", "intermediate_size")
    max_position = _gguf_int(metadata, prefix + "context_length", "max_position_embeddings")

    tokens = metadata.get("tokenizer.ggml.tokens")
    if isinstance(tokens, (list, tuple)) and tokens:
        vocab = len(tokens)
    else:
        vocab_value = _gguf_int(metadata, prefix + "vocab_size", "vocab_size")
        assert vocab_value is not None
        vocab = vocab_value

    rope_theta = metadata.get(prefix + "rope.freq_base", 10000.0)
    try:
        rope_theta_value = float(rope_theta)
    except (TypeError, ValueError) as exc:
        raise InfoError(f"{prefix}rope.freq_base must be numeric") from exc

    assert n_layers is not None
    assert hidden is not None
    assert n_heads is not None
    assert intermediate is not None
    assert max_position is not None

    resolved_name = name or metadata.get("general.name") or None
    return ModelInfo(
        architecture=architecture,
        model_type=architecture,
        n_layers=n_layers,
        hidden_size=hidden,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate,
        vocab_size=vocab,
        max_position_embeddings=max_position,
        rope_theta=rope_theta_value,
        tie_word_embeddings=bool(
            metadata.get(prefix + "tie_word_embeddings", False)
            or metadata.get("tie_word_embeddings", False)
        ),
        rope_scaling=None,
        name=str(resolved_name) if resolved_name else None,
        source_format="gguf",
    )


def model_info_from_gguf_file(path: Path, *, name: str | None = None) -> ModelInfo:
    from .gguf_writer import read_gguf

    document = read_gguf(path, read_tensors=False)
    return model_info_from_gguf_metadata(document.metadata, name=name)


def load_model_info(source: Any) -> ModelInfo:
    """Load metadata from a ResolvedSource-like object."""

    gguf_path = getattr(source, "gguf_path", None)
    config_path = getattr(source, "config_path", None)
    if gguf_path is not None:
        return model_info_from_gguf_file(Path(gguf_path))
    if config_path is not None:
        return model_info_from_hf_dir(Path(config_path).parent)
    raise InfoError("resolved source has neither config.json nor a GGUF file")


def _kv_shape(model: ModelInfo, capacity: int) -> tuple[int, int, int, int]:
    return (1, capacity, model.n_kv_heads, model.head_dim)


def build_net_plan(
    model: ModelInfo,
    *,
    ctx: int,
    chunk: int,
    history_kv: bool,
    include_sample_head: bool = False,
) -> NetPlan:
    """Build the compiler-accurate M1 net set.

    Shapes and tensor names follow the upstream ``tpu_mlir==1.31`` Qwen2
    ``LlmConverter`` graph (``input_ids``, ``position_ids``, ``attention_mask``,
    ``history_k``/``history_v`` and the new ``key_cache``/``value_cache``
    outputs).  The decode attention-mask length is ``ctx + 1`` because upstream
    reserves the current decode position in addition to the cached positions.
    """

    hidden = model.hidden_size
    kv_heads = model.n_kv_heads
    head_dim = model.head_dim
    nets: list[NetSpec] = []

    nets.append(
        NetSpec(
            name="embedding",
            role="prefill_embedding",
            stage="prefill",
            seq_len=chunk,
            inputs=(TensorSpec("input_ids", (1, chunk), INT32),),
            outputs=(TensorSpec("embedding", (1, chunk, hidden), BF16),),
        )
    )
    nets.append(
        NetSpec(
            name="embedding_cache",
            role="decode_embedding",
            stage="decode",
            seq_len=1,
            inputs=(TensorSpec("input_ids", (1, 1), INT32),),
            outputs=(TensorSpec("embedding_cache", (1, 1, hidden), BF16),),
        )
    )

    history = TensorSpec("history_k", _kv_shape(model, ctx), BF16)
    history_v = TensorSpec("history_v", _kv_shape(model, ctx), BF16)
    for layer in range(model.n_layers):
        nets.append(
            NetSpec(
                name=f"block_{layer}",
                role="prefill_block",
                stage="prefill",
                seq_len=chunk,
                inputs=(
                    TensorSpec("input_states", (1, chunk, hidden), BF16),
                    TensorSpec("position_ids", (1, chunk), INT32),
                    TensorSpec("attention_mask", (1, 1, chunk, chunk), BF16),
                ),
                outputs=(
                    TensorSpec("output_states", (1, chunk, hidden), BF16),
                    TensorSpec("k_cache", (1, chunk, kv_heads, head_dim), BF16),
                    TensorSpec("v_cache", (1, chunk, kv_heads, head_dim), BF16),
                ),
            )
        )
        if history_kv:
            history_capacity = ctx + chunk
            nets.append(
                NetSpec(
                    name=f"block_kv_{layer}",
                    role="prefill_history_block",
                    stage="prefill",
                    seq_len=chunk,
                    inputs=(
                        TensorSpec("input_states", (1, chunk, hidden), BF16),
                        TensorSpec("position_ids", (1, chunk), INT32),
                        TensorSpec("attention_mask", (1, 1, chunk, history_capacity), BF16),
                        TensorSpec("history_k", history.shape, history.dtype),
                        TensorSpec("history_v", history_v.shape, history_v.dtype),
                    ),
                    outputs=(
                        TensorSpec("output_states", (1, chunk, hidden), BF16),
                        TensorSpec(
                            "k_cache",
                            (1, history_capacity, kv_heads, head_dim),
                            BF16,
                        ),
                        TensorSpec(
                            "v_cache",
                            (1, history_capacity, kv_heads, head_dim),
                            BF16,
                        ),
                    ),
                )
            )
        nets.append(
            NetSpec(
                name=f"block_cache_{layer}",
                role="decode_block",
                stage="decode",
                seq_len=1,
                inputs=(
                    TensorSpec("input_states", (1, 1, hidden), BF16),
                    TensorSpec("position_ids", (1, 1), INT32),
                    TensorSpec("attention_mask", (1, 1, 1, ctx + 1), BF16),
                    TensorSpec("history_k", history.shape, history.dtype),
                    TensorSpec("history_v", history_v.shape, history_v.dtype),
                ),
                outputs=(
                    TensorSpec("output_states", (1, 1, hidden), BF16),
                    TensorSpec("k_cache", (1, 1, kv_heads, head_dim), BF16),
                    TensorSpec("v_cache", (1, 1, kv_heads, head_dim), BF16),
                ),
            )
        )

    nets.append(
        NetSpec(
            name="lm_head",
            role="lm_head",
            stage="output",
            seq_len=1,
            inputs=(TensorSpec("hidden_states", (1, hidden), BF16),),
            outputs=(
                (TensorSpec("token_id", (1, 1), INT32),)
                if not include_sample_head
                else (TensorSpec("logits", (1, model.vocab_size), BF16),)
            ),
        )
    )
    if include_sample_head:
        nets.append(
            NetSpec(
                name="greedy_head",
                role="sample_head",
                stage="output",
                seq_len=1,
                inputs=(TensorSpec("m_logits", (1, model.vocab_size), BF16),),
                outputs=(TensorSpec("token_id", (1, 1), INT32),),
            )
        )

    return NetPlan(tuple(nets))


def format_model_summary(
    model: ModelInfo,
    policy: Any,
    plan: NetPlan,
    estimate: Any,
) -> str:
    from .memory import format_bytes

    lines: list[str] = []
    display_name = model.name or model.architecture
    lines.append(f"Model: {display_name}")
    lines.append(f"  source_format: {model.source_format}")
    lines.append("")
    lines.append("Dimensions:")
    lines.append(f"  architecture: {model.architecture}")
    lines.append(f"  model_type: {model.model_type}")
    lines.append(f"  n_layers: {model.n_layers}")
    lines.append(f"  hidden_size: {model.hidden_size}")
    lines.append(f"  n_heads: {model.n_heads}")
    lines.append(f"  n_kv_heads: {model.n_kv_heads}")
    lines.append(f"  head_dim: {model.head_dim}")
    lines.append(f"  intermediate_size: {model.intermediate_size}")
    lines.append(f"  vocab_size: {model.vocab_size}")
    lines.append(f"  max_position_embeddings: {model.max_position_embeddings}")
    lines.append(f"  rope_theta: {model.rope_theta}")
    lines.append(f"  rope_scaling: {model.rope_scaling}")
    lines.append(f"  tie_word_embeddings: {model.tie_word_embeddings}")
    lines.append("")
    lines.append("Resolved policy:")
    lines.append(f"  chip: {policy.chip}")
    lines.append(f"  quant: {policy.quant}")
    lines.append(f"  ctx: {policy.ctx}")
    lines.append(f"  prefill_chunk: {policy.prefill_chunk}")
    lines.append(f"  history_kv: {policy.history_kv}")
    lines.append(f"  workers: {policy.workers}")
    lines.append(f"  validation: {policy.validation}")
    lines.append(f"  resume: {policy.resume}")
    lines.append(f"  output_dir: {policy.output_dir}")
    lines.append("")
    lines.append(f"Planned nets ({len(plan.nets)}):")
    for net in plan.nets:
        lines.append(f"  {net.name}: role={net.role} stage={net.stage} seq_len={net.seq_len}")
    lines.append("")
    lm_heads = plan.by_role("lm_head")
    if lm_heads:
        output = lm_heads[0].outputs[0] if lm_heads[0].outputs else None
        if output is not None and output.dtype == INT32:
            lines.append(
                "lm_head output mode: modern top-k token id "
                f"({output.name} {list(output.shape)} {output.dtype})"
            )
        elif output is not None:
            lines.append(
                "lm_head output mode: full logits plus greedy/sample head "
                f"({output.name} {list(output.shape)} {output.dtype})"
            )
        else:
            lines.append("lm_head output mode: unknown (no output declared)")
        lines.append("")
    lines.append("Net signatures (compiler-accurate):")
    for net in plan.nets:
        lines.append(f"  {net.name} ({net.role}, {net.stage}, seq_len={net.seq_len}):")
        for tensor in net.inputs:
            lines.append(
                f"    input  {tensor.name}: shape={list(tensor.shape)} dtype={tensor.dtype}"
            )
        for tensor in net.outputs:
            lines.append(
                f"    output {tensor.name}: shape={list(tensor.shape)} dtype={tensor.dtype}"
            )
    lines.append("")
    lines.append("Memory estimate (planning guidance):")
    lines.append(f"  weights: {format_bytes(estimate.weights_bytes)}")
    lines.append(f"  KV cache at ctx={policy.ctx}: {format_bytes(estimate.kv_cache_bytes)}")
    lines.append(
        f"  prefill activation at chunk={policy.prefill_chunk}: "
        f"{format_bytes(estimate.prefill_activation_bytes)}"
    )
    lines.append(f"  decode workspace: {format_bytes(estimate.decode_workspace_bytes)}")
    lines.append(f"  total: {format_bytes(estimate.total_bytes)}")
    lines.append(
        f"  headroom note: add about {format_bytes(estimate.headroom_bytes)} "
        "(25%) for allocator and runtime overhead"
    )
    lines.append(
        "  uncertainty: the attention score matrix is tiled by the compiler and is "
        "not modeled as resident memory; treat this as guidance, not a guarantee."
    )
    return "\n".join(lines)
