from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import pytest  # noqa: E402

from bmodel_tools.info import ModelInfo  # noqa: E402


@pytest.fixture
def tiny_model() -> ModelInfo:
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
        name="tiny-model",
    )


def write_hf_config(
    directory: Path,
    *,
    max_position_embeddings: int = 32768,
    **overrides: object,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 100,
        "max_position_embeddings": max_position_embeddings,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": False,
    }
    config.update(overrides)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def write_hf_tokenizer(directory: Path, *, vocab_size: int = 100) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    vocab = {f"<tok_{index}>": index for index in range(vocab_size - 4)}
    vocab["<|endoftext|>"] = vocab_size - 4
    vocab["<|im_start|>"] = vocab_size - 3
    vocab["<|im_end|>"] = vocab_size - 2
    vocab["<|pad|>"] = vocab_size - 1
    tokenizer_json = {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["a b", "c d", "e f"],
        },
        "added_tokens": [
            {"id": vocab_size - 3, "content": "<|im_start|>", "special": True},
            {"id": vocab_size - 2, "content": "<|im_end|>", "special": True},
            {"id": vocab_size - 1, "content": "<|pad|>", "special": True},
        ],
    }
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
    tokenizer_config = {
        "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
        "added_tokens_decoder": {
            str(vocab_size - 3): {"content": "<|im_start|>", "special": True},
            str(vocab_size - 2): {"content": "<|im_end|>", "special": True},
            str(vocab_size - 1): {"content": "<|pad|>", "special": True},
        },
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
    }
    (directory / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config), encoding="utf-8"
    )
    (directory / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
            }
        ),
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def hf_dir(tmp_path: Path) -> Path:
    return write_hf_tokenizer(
        write_hf_config(tmp_path / "tiny-hf"),
        vocab_size=100,
    )


@pytest.fixture(scope="session")
def synthetic_gguf(tmp_path_factory: pytest.TempPathFactory):
    from gguf_fixture import build_synthetic_gguf

    path = tmp_path_factory.mktemp("synthetic-gguf") / "synthetic.gguf"
    return build_synthetic_gguf(path)
