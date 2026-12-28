from __future__ import annotations

import pytest
from qwen4_fixture import write_qwen4_config

from bmodel_tools import defaults, info, memory
from bmodel_tools.errors import PolicyError

GIB = 1024**3


@pytest.fixture(scope="module")
def qwen4_model(tmp_path_factory: pytest.TempPathFactory) -> info.ModelInfo:
    return info.model_info_from_hf_dir(write_qwen4_config(tmp_path_factory.mktemp("qwen4-memory")))


def test_hc_and_ple_weights_are_included(qwen4_model: info.ModelInfo) -> None:
    estimate = memory.estimate_memory(qwen4_model, ctx=8192, chunk=2048, group_size=128)
    hc_params = memory._qwen4_hc_parameters(qwen4_model)
    ple_params = memory._qwen4_ple_parameters(qwen4_model)
    assert hc_params > 0
    assert ple_params > 0
    # The HC and PLE branch weights are BF16 and part of weights_bytes.
    assert estimate.weights_bytes > (hc_params + ple_params) * 2
    assert 19_000_000_000 <= estimate.weights_bytes <= 23_000_000_000


def test_external_table_is_excluded_from_the_device_total(
    qwen4_model: info.ModelInfo,
) -> None:
    estimate = memory.estimate_memory(qwen4_model, ctx=8192, chunk=2048, group_size=128)
    assert estimate.external_ple_table_bytes == 40_960_917_504
    assert estimate.total_bytes < 32 * GIB
    without_table = (
        estimate.weights_bytes
        + estimate.kv_cache_bytes
        + estimate.linear_state_bytes
        + estimate.ple_state_bytes
    )
    assert estimate.total_bytes >= without_table
    # Adding the table would push the device total far past the 32 GiB budget;
    # the estimate deliberately never does that.
    assert estimate.total_bytes + estimate.external_ple_table_bytes > 32 * GIB


def test_ple_state_is_accounted(qwen4_model: info.ModelInfo) -> None:
    estimate = memory.estimate_memory(qwen4_model, ctx=8192, chunk=2048, group_size=128)
    assert estimate.ple_state_bytes == 9 * 8192 * 4
    assert estimate.ple_history_shape == (1, 9, 8192)
    assert estimate.as_dict()["external_ple_table_bytes"] == 40_960_917_504


def test_8k_device_total_fits_cv84x6_and_rejects_bm1684x(
    qwen4_model: info.ModelInfo,
) -> None:
    estimate = memory.estimate_memory(qwen4_model, ctx=8192, chunk=2048, group_size=128)
    cv = memory.preflight_device_budget(qwen4_model, estimate, chip="cv84x6", ctx=8192)
    assert cv["ok"] is True
    assert cv["required_bytes"] < 32 * GIB
    assert cv["table_included_in_required"] is False
    assert cv["external_ple_table_bytes"] == 40_960_917_504
    bm = memory.preflight_device_budget(qwen4_model, estimate, chip="bm1684x", ctx=8192)
    assert bm["ok"] is False
    assert "cv84x6" in bm["reason"]


def test_qwen4_policy_defaults_and_bm1684x_rejection(
    qwen4_model: info.ModelInfo,
) -> None:
    policy = defaults.resolve_policy(qwen4_model, ctx=8192, chunk=2048)
    assert policy.chip == "cv84x6"
    assert policy.num_core == 4
    assert policy.workers == 1
    assert policy.history_kv is True
    assert policy.quant_group_size == 128
    with pytest.raises(PolicyError, match="bm1684x"):
        defaults.resolve_policy(qwen4_model, chip="bm1684x", ctx=8192)
