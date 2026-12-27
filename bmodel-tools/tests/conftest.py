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


@pytest.fixture
def hf_dir(tmp_path: Path) -> Path:
    return write_hf_config(tmp_path / "tiny-hf")


@pytest.fixture(scope="session")
def synthetic_gguf(tmp_path_factory: pytest.TempPathFactory):
    from gguf_fixture import build_synthetic_gguf

    path = tmp_path_factory.mktemp("synthetic-gguf") / "synthetic.gguf"
    return build_synthetic_gguf(path)
