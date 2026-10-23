# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Host tests for the transparent DP -> single-process lane conversion.

Single-execute models are served on one device mesh, so ``--data_parallel_size
N`` is folded into ``N`` in-process TT lanes by
``platform._convert_dp_to_lanes``. A model opts in by declaring
``model_capabilities['supports_tt_lane_dp']``. Until tt-metal declares it, the
Galaxy generators (llama3_70b_galaxy, qwen3_32b_galaxy) and GPT-OSS still fold
through the legacy env-var and class-name fallback, covered at the end.
"""

from types import SimpleNamespace

import pytest

# ``vllm`` must finish importing before any plugin module, otherwise vllm's own
# platform resolution re-enters the plugin against a partially initialized
# ``vllm.platforms``. No other import here pulls ``vllm`` in first.
import vllm  # noqa: F401  isort: skip

from vllm_tt_plugin import config as tt_config
from vllm_tt_plugin import platform as tt_platform


def _vllm_config(*, data_parallel_size, max_num_seqs):
    return SimpleNamespace(
        additional_config={"tt": {}},
        parallel_config=SimpleNamespace(
            data_parallel_size=data_parallel_size,
            data_parallel_size_local=data_parallel_size,
            data_parallel_rank=0,
            data_parallel_rank_local=None,
            data_parallel_index=0,
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


def _model_class(name="TestModel", **model_capabilities):
    """A stand-in TT model class declaring the given capabilities."""
    return type(name, (), {"model_capabilities": model_capabilities})


def _lane_dp_model():
    return _model_class(supports_tt_lane_dp=True)


@pytest.fixture(autouse=True)
def no_galaxy_env(monkeypatch):
    # The legacy Galaxy env vars fold any model into lanes; tests that cover
    # that fallback set them explicitly.
    monkeypatch.delenv("TT_LLAMA_TEXT_VER", raising=False)
    monkeypatch.delenv("TT_QWEN3_TEXT_VER", raising=False)


def test_declaring_model_dp_converted_to_lanes():
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)

    tt_platform._convert_dp_to_lanes(config, _lane_dp_model())

    # Multi-process DP collapsed to a single in-process engine with 4 lanes.
    assert config.parallel_config.data_parallel_size == 1
    assert tt_config.get_tt_data_parallel_size(config) == 4
    assert tt_config.uses_tt_lane_coordinator(config)
    # Global capacity scaled so per-lane capacity stays the requested 8.
    assert config.scheduler_config.max_num_seqs == 32
    assert tt_config.get_tt_per_lane_max_num_seqs(config) == 8


def test_eight_way_dp_across_galaxy_rows():
    # Flash-Next's layout: one lane per Galaxy row.
    config = _vllm_config(data_parallel_size=8, max_num_seqs=4)

    tt_platform._convert_dp_to_lanes(config, _lane_dp_model())

    assert config.parallel_config.data_parallel_size == 1
    assert tt_config.get_tt_data_parallel_size(config) == 8
    assert config.scheduler_config.max_num_seqs == 32


def test_collapse_resets_derived_parallel_fields():
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)
    config.parallel_config.data_parallel_size_local = 4
    config.parallel_config.data_parallel_external_lb = True

    tt_platform._convert_dp_to_lanes(config, _lane_dp_model())

    pc = config.parallel_config
    assert pc.data_parallel_size_local == 1
    assert pc.data_parallel_rank == 0
    # Local rank must collapse to 0, not None: the TT plugin gates mesh open,
    # model load, and KV-cache allocation on ``data_parallel_rank_local == 0``,
    # which is the value a genuine single-process run resolves to.
    assert pc.data_parallel_rank_local == 0
    assert pc.data_parallel_index == 0
    assert pc.data_parallel_external_lb is False
    assert pc.data_parallel_hybrid_lb is False


@pytest.mark.parametrize(
    "model_class",
    [
        _model_class(),
        _model_class(supports_tt_lane_dp=False),
        type("BareModel", (), {}),
        None,
    ],
    ids=["undeclared", "declared-false", "no-model-capabilities", "no-model-class"],
)
def test_no_conversion_without_the_capability(model_class):
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)

    tt_platform._convert_dp_to_lanes(config, model_class)

    # Left as standard multi-process DP, untouched.
    assert config.parallel_config.data_parallel_size == 4
    assert config.scheduler_config.max_num_seqs == 8
    assert tt_config._RESOLVED_LANE_COUNT_KEY not in config.additional_config


def test_conversion_is_noop_without_dp():
    config = _vllm_config(data_parallel_size=1, max_num_seqs=8)

    tt_platform._convert_dp_to_lanes(config, _lane_dp_model())

    assert config.parallel_config.data_parallel_size == 1
    assert config.scheduler_config.max_num_seqs == 8
    assert tt_config._RESOLVED_LANE_COUNT_KEY not in config.additional_config


def test_conversion_is_idempotent():
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)
    model_class = _lane_dp_model()

    tt_platform._convert_dp_to_lanes(config, model_class)
    tt_platform._convert_dp_to_lanes(config, model_class)

    # Second call short-circuits (data_parallel_size already 1); no double scale.
    assert config.parallel_config.data_parallel_size == 1
    assert config.scheduler_config.max_num_seqs == 32
    assert tt_config.get_tt_data_parallel_size(config) == 4


# Legacy fallback: tt-metal's GPT-OSS and Galaxy generator classes do not
# declare the capability yet, so an undeclared class still folds through the
# old class-name and env-var rules.


def test_undeclared_galaxy_llama_falls_back_to_the_env_var(monkeypatch):
    monkeypatch.setenv("TT_LLAMA_TEXT_VER", "llama3_70b_galaxy")
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)

    tt_platform._convert_dp_to_lanes(config, _model_class("LlamaForCausalLM"))

    assert config.parallel_config.data_parallel_size == 1
    assert tt_config.get_tt_data_parallel_size(config) == 4
    assert config.scheduler_config.max_num_seqs == 32


def test_undeclared_galaxy_qwen3_falls_back_to_the_env_var(monkeypatch):
    monkeypatch.setenv("TT_QWEN3_TEXT_VER", "qwen3_32b_galaxy")
    config = _vllm_config(data_parallel_size=2, max_num_seqs=16)

    tt_platform._convert_dp_to_lanes(config)

    assert config.parallel_config.data_parallel_size == 1
    assert tt_config.get_tt_data_parallel_size(config) == 2
    assert config.scheduler_config.max_num_seqs == 32


def test_undeclared_gpt_oss_falls_back_to_the_class_name():
    # GPT-OSS drives DP inside one process, so DP folds into lanes
    # regardless of mesh shape or batch size.
    config = _vllm_config(data_parallel_size=4, max_num_seqs=32)

    tt_platform._convert_dp_to_lanes(config, _model_class("GptOssForCausalLM"))

    assert config.parallel_config.data_parallel_size == 1
    assert tt_config.get_tt_data_parallel_size(config) == 4
    assert tt_config.uses_tt_lane_coordinator(config)
    # Per-lane capacity stays the requested 32; global scaled to 128.
    assert config.scheduler_config.max_num_seqs == 128
    assert tt_config.get_tt_per_lane_max_num_seqs(config) == 32


def test_declared_false_wins_over_the_legacy_rules(monkeypatch):
    monkeypatch.setenv("TT_LLAMA_TEXT_VER", "llama3_70b_galaxy")
    config = _vllm_config(data_parallel_size=4, max_num_seqs=8)

    tt_platform._convert_dp_to_lanes(
        config, _model_class("GptOssForCausalLM", supports_tt_lane_dp=False)
    )

    assert config.parallel_config.data_parallel_size == 4
