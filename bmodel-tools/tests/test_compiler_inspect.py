from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmodel_tools.compiler.inspect import (
    inspect_bmodel,
    parse_model_tool_info,
    parse_model_tool_print,
)
from bmodel_tools.compiler.recipe import LM_HEAD_LOGITS, LM_HEAD_TOPK, build_reference_profile
from bmodel_tools.errors import CompileError

INFO_TEXT = """bmodel version: 2.2
chip: BM1684X
create time: 2025-01-01
==========================================
net 0: [embedding]  static
addr mode: basic
------------
stage 0, core num: 64
input: input_ids, [1, 2048], int32, scale: 1, zero_point: 0
output: input_states, [1, 2048, 1536], bfloat16, scale: 1, zero_point: 0
==========================================
net 1: [block_0]  static
------------
stage 0, core num: 64
input: input_states, [1, 2048, 1536], float32, scale: 1, zero_point: 0
input: position_ids, [1, 2048], int32, scale: 1, zero_point: 0
input: attention_mask, [1, 1, 2048, 2048], float32, scale: 1, zero_point: 0
output: output_states, [1, 2048, 1536], float32, scale: 1, zero_point: 0
output: key_cache, [1, 2048, 2, 128], float32, scale: 1, zero_point: 0
output: value_cache, [1, 2048, 2, 128], float32, scale: 1, zero_point: 0
==========================================
net 2: [block_cache_0]  dynamic
addr mode: io_alone
------------
stage 0, core num: 64
input: input_states, [1, 1, 1536], float32, scale: 1, zero_point: 0
input: position_ids, [1, 1], int32, scale: 1, zero_point: 0
input: attention_mask, [1, 1, 1, 2049], float32, scale: 1, zero_point: 0
input: history_k, [1, 2048, 2, 128], float32, scale: 1, zero_point: 0
input: history_v, [1, 2048, 2, 128], float32, scale: 1, zero_point: 0
output: output_states, [1, 1, 1536], float32, scale: 1, zero_point: 0
output: key_cache, [1, 1, 2, 128], float32, scale: 1, zero_point: 0
output: value_cache, [1, 1, 2, 128], float32, scale: 1, zero_point: 0
==========================================
net 3: [lm_head]  static
------------
stage 0, core num: 64
input: hidden_states, [1, 1536], float32, scale: 1, zero_point: 0
output: token_ids, [1, 1], int32, scale: 1, zero_point: 0
device mem size: 12345 (weight: 10000, instruct: 2000, runtime: 345)
host mem size: 100 (weight: 50, runtime: 50)
"""

PRINT_JSON = {
    "net": [
        {
            "name": "lm_head",
            "addr_mode": "basic",
            "parameter": [
                {
                    "is_dynamic": 0,
                    "input_tensor": [
                        {"name": "hidden_states", "shape": {"dim": [1, 1536]}, "dtype": 0}
                    ],
                    "output_tensor": [
                        {"name": "logits", "shape": {"dim": [1, 151936]}, "dtype": 0}
                    ],
                }
            ],
        }
    ]
}


def test_parse_info_inventory_and_memory() -> None:
    inspection = parse_model_tool_info(INFO_TEXT, path="ref.bmodel")
    assert inspection.names == ("embedding", "block_0", "block_cache_0", "lm_head")
    assert inspection.device_mem_bytes == 12345
    assert inspection.weight_mem_bytes == 10000
    by_name = inspection.by_name
    assert by_name["block_0"].input("attention_mask").shape == (1, 1, 2048, 2048)
    assert by_name["block_cache_0"].input("history_k").shape == (1, 2048, 2, 128)
    assert by_name["block_cache_0"].addr_mode == "io_alone"
    assert by_name["block_cache_0"].dynamic is True
    assert by_name["embedding"].input("input_ids").dtype == "int32"


def test_parse_print_json_inventory() -> None:
    inspection = parse_model_tool_print(json.dumps(PRINT_JSON), path="ref.bmodel")
    assert inspection.format == "print"
    assert inspection.names == ("lm_head",)
    assert inspection.by_name["lm_head"].output("logits").shape == (1, 151936)
    assert inspection.by_name["lm_head"].output("logits").dtype == "float32"


def test_parse_print_accepts_flatbuffers_unquoted_keys() -> None:
    text = json.dumps(PRINT_JSON).replace('"net":', "net:").replace('"name":', "name:")
    text = text.replace('"parameter":', "parameter:").replace('"is_dynamic":', "is_dynamic:")
    text = text.replace('"input_tensor":', "input_tensor:").replace(
        '"output_tensor":', "output_tensor:"
    )
    text = text.replace('"shape":', "shape:").replace('"dim":', "dim:")
    text = text.replace('"dtype":', "dtype:")
    inspection = parse_model_tool_print(text, path="ref.bmodel")
    assert inspection.format == "print"
    assert inspection.by_name["lm_head"].output("logits").dtype == "float32"


def test_print_parser_falls_back_to_info_text() -> None:
    inspection = parse_model_tool_print(INFO_TEXT, path="ref.bmodel")
    assert inspection.names[0] == "embedding"


def test_invalid_inventory_is_rejected() -> None:
    with pytest.raises(CompileError, match="no recognizable net"):
        parse_model_tool_info("not a model", path="x")


def test_info_addr_mode_codes_are_normalized() -> None:
    text = INFO_TEXT.replace("addr mode: io_alone", "addr mode: 1")
    inspection = parse_model_tool_info(text)
    assert inspection.by_name["block_cache_0"].addr_mode == "io_alone"


def test_reference_profile_ignores_dynamic_sample_heads_for_prefill_dynamic() -> None:
    legacy = INFO_TEXT.replace(
        "net 2: [block_cache_0]  dynamic",
        "net 2: [block_cache_0]  static",
    )
    legacy = legacy.replace(
        "net 3: [lm_head]  static",
        "net 3: [lm_head]  static\noutput: logits, [1, 151936], float32",
    )
    legacy = legacy.replace(
        "output: token_ids, [1, 1], int32, scale: 1, zero_point: 0",
        "output: logits, [1, 151936], float32, scale: 1, zero_point: 0\n"
        "==========================================\n"
        "net 4: [greedy_head]  dynamic\naddr mode: 0\n------------\n"
        "stage 0, core num: 1\n"
        "input: m_logits, [1, 151936], float32, scale: 1, zero_point: 0\n"
        "output: token_TopK, [1, 1], int32, scale: 1, zero_point: 0",
    )
    inspection = parse_model_tool_info(legacy)
    profile = build_reference_profile(inspection, vocab_size=151936)
    assert profile.has_greedy_head is True
    assert profile.dynamic is False
    assert profile.addr_modes["greedy_head"] == "basic"


def test_reference_profile_detects_modern_topk() -> None:
    inspection = parse_model_tool_info(INFO_TEXT)
    profile = build_reference_profile(inspection, vocab_size=151936, sha256="sha256:" + "a" * 64)
    assert profile.lm_head_mode == LM_HEAD_TOPK
    assert profile.has_greedy_head is False
    assert profile.dynamic is True
    assert profile.addr_modes["block_cache_0"] == "io_alone"


def test_reference_profile_detects_legacy_full_logits() -> None:
    legacy = INFO_TEXT.replace(
        "net 3: [lm_head]  static", "net 3: [lm_head]  static\noutput: logits, [1, 151936], float32"
    )
    legacy = legacy.replace(
        "output: token_ids, [1, 1], int32, scale: 1, zero_point: 0",
        "output: logits, [1, 151936], float32, scale: 1, zero_point: 0\n"
        "==========================================\n"
        "net 4: [greedy_head]  static\naddr mode: io_alone\n------------\n"
        "stage 0, core num: 1\n"
        "input: logits, [1, 151936], float32, scale: 1, zero_point: 0\n"
        "output: token_ids, [1, 1], int32, scale: 1, zero_point: 0",
    )
    inspection = parse_model_tool_info(legacy)
    profile = build_reference_profile(inspection, vocab_size=151936)
    assert profile.lm_head_mode == LM_HEAD_LOGITS
    assert profile.has_greedy_head is True


def test_inspect_bmodel_runs_info_and_print_and_writes_log(tmp_path: Path) -> None:
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if "--info" in argv:
            return SimpleNamespace(returncode=0, stdout=INFO_TEXT, stderr="")
        return SimpleNamespace(returncode=0, stdout=json.dumps(PRINT_JSON), stderr="")

    log = tmp_path / "logs" / "model_tool_info.txt"
    inspection = inspect_bmodel("model_tool", "model.bmodel", run=run, log_path=log)
    assert calls[0][1] == "--info"
    assert calls[1][1] == "--print"
    assert inspection.format == "print"
    assert inspection.device_mem_bytes == 12345
    text = log.read_text(encoding="utf-8")
    assert "model_tool --info" in text
    assert "model_tool --print" in text
