# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
import pickle
from types import SimpleNamespace

import pytest

from vllm_tt_plugin import config as tt_config


def _vllm_config(
    *,
    data_parallel_size: int = 1,
    max_num_seqs: int = 8,
    lane_count: int | None = None,
    tt_cfg: dict | None = None,
):
    additional_config: dict = {}
    if tt_cfg is not None:
        additional_config["tt"] = dict(tt_cfg)
    if lane_count is not None:
        additional_config[tt_config._RESOLVED_LANE_COUNT_KEY] = lane_count

    return SimpleNamespace(
        additional_config=additional_config,
        parallel_config=SimpleNamespace(data_parallel_size=data_parallel_size),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


def test_get_tt_per_lane_max_num_seqs_derives_lane_capacity_from_global_cap():
    config = _vllm_config(max_num_seqs=32, lane_count=4)

    assert tt_config.get_tt_per_lane_max_num_seqs(config) == 8


def test_get_tt_per_lane_max_num_seqs_requires_divisible_global_cap():
    config = _vllm_config(max_num_seqs=30, lane_count=4)

    with pytest.raises(ValueError, match="max_num_seqs.*divisible"):
        tt_config.get_tt_per_lane_max_num_seqs(config)


def test_get_tt_max_batch_size_uses_global_cap_for_single_process_lanes():
    config = _vllm_config(max_num_seqs=32, lane_count=4)

    assert tt_config.get_tt_max_batch_size(config) == 32


def test_get_tt_data_parallel_size_is_one_for_standard_dp():
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)

    assert tt_config.get_tt_data_parallel_size(config) == 1


def test_legacy_tt_data_parallel_size_is_ignored_for_standard_dp():
    config = _vllm_config(
        data_parallel_size=4,
        max_num_seqs=8,
        tt_cfg={"tt_data_parallel_size": 99},
    )

    assert tt_config.get_tt_data_parallel_size(config) == 1
    assert tt_config.get_tt_max_batch_size(config) == 8
    assert not tt_config.uses_tt_lane_coordinator(config)


def test_get_tt_max_batch_size_keeps_local_cap_for_standard_dp():
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)

    assert tt_config.get_tt_max_batch_size(config) == 8


def test_uses_tt_lane_coordinator_only_for_single_process_lanes():
    assert tt_config.uses_tt_lane_coordinator(
        _vllm_config(data_parallel_size=1, lane_count=4)
    )
    assert not tt_config.uses_tt_lane_coordinator(
        _vllm_config(data_parallel_size=4, lane_count=4)
    )
    assert not tt_config.uses_tt_lane_coordinator(_vllm_config(data_parallel_size=1))


def test_store_tt_lane_count_round_trips_through_get():
    config = _vllm_config(data_parallel_size=1)

    tt_config.store_tt_lane_count(config, 4)

    # Stored as an internal top-level key, not in the user "tt" namespace.
    assert config.additional_config[tt_config._RESOLVED_LANE_COUNT_KEY] == 4
    assert "tt" not in config.additional_config
    assert tt_config.get_tt_data_parallel_size(config) == 4


def test_store_tt_lane_count_creates_additional_config_when_missing():
    config = SimpleNamespace(
        additional_config=None,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )

    tt_config.store_tt_lane_count(config, 2)

    assert config.additional_config[tt_config._RESOLVED_LANE_COUNT_KEY] == 2


def test_store_tt_lane_count_rejects_zero():
    config = _vllm_config(data_parallel_size=1)

    with pytest.raises(ValueError, match="lane count must be >= 1"):
        tt_config.store_tt_lane_count(config, 0)


def test_output_tokens_per_step_defaults_to_ar_and_round_trips():
    config = _vllm_config()

    assert tt_config.get_tt_output_tokens_per_step(config) == 1
    assert not tt_config.is_tt_block_output_model(config)

    tt_config.store_tt_output_tokens_per_step(config, 256)

    assert tt_config.get_tt_output_tokens_per_step(config) == 256
    assert tt_config.require_tt_output_tokens_per_step(config) == 256
    assert tt_config.is_tt_block_output_model(config)


def test_required_output_tokens_per_step_rejects_missing_setup_state():
    with pytest.raises(RuntimeError, match="was not initialized"):
        tt_config.require_tt_output_tokens_per_step(_vllm_config())


@pytest.mark.parametrize("invalid", [True, 0, -1, 1.5, "256"])
def test_output_tokens_per_step_rejects_invalid_values(invalid):
    with pytest.raises(ValueError, match="integer >= 1"):
        tt_config.store_tt_output_tokens_per_step(_vllm_config(), invalid)


def test_supports_device_grammar_defaults_false_and_round_trips():
    config = _vllm_config()

    assert not tt_config.get_tt_supports_device_grammar(config)

    tt_config.store_tt_supports_device_grammar(config, True)

    assert tt_config.get_tt_supports_device_grammar(config)
    assert config.additional_config[tt_config._SUPPORTS_DEVICE_GRAMMAR_KEY] is True
    assert tt_config.get_tt_supports_device_grammar(pickle.loads(pickle.dumps(config)))


def test_supports_stage_inputs_defaults_false_and_round_trips():
    config = _vllm_config()

    assert not tt_config.get_tt_supports_stage_inputs(config)

    tt_config.validate_and_store_tt_supports_stage_inputs(
        config, {"supports_stage_inputs": True}, object, False
    )

    assert tt_config.get_tt_supports_stage_inputs(pickle.loads(pickle.dumps(config)))


@pytest.mark.parametrize(
    ("trace_mode", "enable_model_warmup", "expected"),
    [
        ("all", True, True),
        ("decode_only", False, False),
        ("none", False, True),
    ],
)
def test_device_grammar_runtime_requires_warmup_only_for_tracing(
    trace_mode,
    enable_model_warmup,
    expected,
):
    config = _vllm_config()
    tt_config.store_tt_supports_device_grammar(config, True)

    assert (
        tt_config.is_tt_device_grammar_preload_eligible(
            config,
            trace_mode=trace_mode,
            enable_model_warmup=enable_model_warmup,
        )
        is expected
    )


@pytest.mark.parametrize("invalid", [1, "true", None])
def test_supports_device_grammar_rejects_non_boolean(invalid):
    with pytest.raises(ValueError, match="must be a boolean"):
        tt_config.store_tt_supports_device_grammar(_vllm_config(), invalid)


# A connector the plugin does not refuse by name.
_CONNECTOR = SimpleNamespace(
    kv_connector="ExampleConnector", kv_connector_extra_config={}
)


@pytest.mark.parametrize(
    ("data_parallel_size", "lane_count"),
    [(2, None), (1, 2)],
    ids=["standard_dp", "lane_dp"],
)
def test_kv_transfer_config_is_refused_with_data_parallelism(
    data_parallel_size, lane_count
):
    cfg = _vllm_config(data_parallel_size=data_parallel_size, lane_count=lane_count)
    cfg.kv_transfer_config = _CONNECTOR

    with pytest.raises(ValueError, match="kv-transfer-config"):
        tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=True)

    # The same parallelism is fine when no connector is configured.
    cfg.kv_transfer_config = None
    tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=True)


def test_kv_transfer_config_is_accepted_without_data_parallelism():
    cfg = _vllm_config()
    cfg.kv_transfer_config = _CONNECTOR

    tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=True)


def test_kv_transfer_config_needs_a_model_that_resumes_a_prefill():
    # A request that loads KV from a connector resumes its prefill after that
    # KV, as after a prefix-cache hit. A model without prefix caching would
    # compute on KV or state that never arrived.
    cfg = _vllm_config()
    cfg.kv_transfer_config = _CONNECTOR

    with pytest.raises(ValueError, match="supports_prefix_caching"):
        tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=False)

    cfg.kv_transfer_config = None
    tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=False)


@pytest.mark.parametrize("connector", ["NixlConnector", "NixlPushConnector"])
def test_nixl_connector_needs_the_kv_in_card_dram(connector):
    # NIXL transfers TT KV in card DRAM; nothing stages it through a CPU
    # buffer. vLLM's own check would fail only after the model has loaded, with
    # "tt with cpu kv_buffer is not supported."; the launch check names the
    # reason first.
    cfg = _vllm_config()
    cfg.kv_transfer_config = SimpleNamespace(
        kv_connector=connector,
        kv_buffer_device="cpu",
        kv_connector_extra_config={},
    )

    with pytest.raises(ValueError, match=f"{connector} .*kv_buffer_device='cpu'"):
        tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=True)

    cfg.kv_transfer_config.kv_buffer_device = "tt"
    tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=True)


@pytest.mark.parametrize(
    "parts",
    ["2", 0, -1, True, 2.0],
    ids=["string", "zero", "negative", "bool", "float"],
)
def test_tt_kv_parts_must_be_a_positive_integer(parts):
    # The value is the other server's chip count. Without this check a bad value
    # fails only after the model has loaded, deep in the DRAM layout.
    cfg = _vllm_config()
    cfg.kv_transfer_config = SimpleNamespace(
        kv_connector="NixlConnector",
        kv_buffer_device="tt",
        kv_connector_extra_config={"tt_kv_parts": parts},
    )

    with pytest.raises(ValueError, match="tt_kv_parts"):
        tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=True)

    cfg.kv_transfer_config.kv_connector_extra_config = {"tt_kv_parts": 2}
    tt_config.validate_tt_kv_transfer_config(cfg, supports_prefix_caching=True)


def test_long_prompt_scheduling_keys_default_to_off():
    cfg = _vllm_config()

    assert tt_config.get_tt_max_concurrent_partial_prefills(cfg) == 0
    assert tt_config.get_tt_prefill_chunk_cap_table(cfg) == ()


def test_prefill_chunk_cap_table_is_sorted_by_start_depth():
    cfg = _vllm_config(tt_cfg={"prefill_chunk_cap_table": [[131072, 8192], [0, 16384]]})

    assert tt_config.get_tt_prefill_chunk_cap_table(cfg) == (
        (0, 16384),
        (131072, 8192),
    )


@pytest.mark.parametrize(
    "invalid", [-1, True, 1.0, "1"], ids=["negative", "bool", "float", "string"]
)
def test_max_concurrent_partial_prefills_rejects_invalid_values(invalid):
    cfg = _vllm_config(tt_cfg={"max_concurrent_partial_prefills": invalid})

    with pytest.raises(ValueError, match="max_concurrent_partial_prefills"):
        tt_config.get_tt_max_concurrent_partial_prefills(cfg)


@pytest.mark.parametrize(
    ("table", "match"),
    [
        pytest.param({"0": 16384}, "must be a list", id="not-a-list"),
        pytest.param([[0, 16384, 1]], "integer pairs", id="triple"),
        pytest.param([[0, True]], "integer pairs", id="bool"),
        pytest.param([[0.0, 16384]], "integer pairs", id="float"),
        pytest.param([[-1, 16384]], "start_tokens >= 0", id="negative-start"),
        pytest.param([[0, 0]], "max_chunk_tokens >= 1", id="zero-cap"),
        pytest.param([[0, 4096], [0, 8192]], "two entries", id="repeated-start"),
    ],
)
def test_prefill_chunk_cap_table_rejects_invalid_values(table, match):
    cfg = _vllm_config(tt_cfg={"prefill_chunk_cap_table": table})

    with pytest.raises(ValueError, match=match):
        tt_config.get_tt_prefill_chunk_cap_table(cfg)
