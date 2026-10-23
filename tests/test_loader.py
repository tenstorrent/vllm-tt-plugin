# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""``TTModelLoader``: the seam that hands a resolved TT model class its config."""

from types import SimpleNamespace

import pytest

# vLLM's own bootstrap resolves the platform plugin, which imports the plugin.
# Let vLLM finish importing itself first.
import vllm  # noqa: F401  isort: skip

from vllm_tt_plugin import loader as tt_loader
from vllm_tt_plugin.config import store_tt_lane_count


class _RecordingModel:
    """A TT model class that records what ``initialize_vllm_model`` received."""

    calls: list = []

    @classmethod
    def initialize_vllm_model(cls, hf_config, device, max_batch_size, **kwargs):
        cls.calls.append((hf_config, device, max_batch_size, kwargs))
        return cls()


@pytest.fixture
def model_class(monkeypatch):
    model_class = type("RecordingModel", (_RecordingModel,), {"calls": []})
    monkeypatch.setattr(
        tt_loader, "get_model_architecture", lambda _model_config: (model_class, None)
    )
    return model_class


def _configs(*, tt=None, max_num_seqs=32, max_model_len=4096):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen4_exp"),
        max_model_len=max_model_len,
    )
    vllm_config = SimpleNamespace(
        additional_config={"tt": tt or {}},
        device_config=SimpleNamespace(device="mesh-device"),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        model_config=model_config,
    )
    return vllm_config, model_config


def _load(vllm_config, model_config):
    return tt_loader.TTModelLoader(SimpleNamespace()).load_model(
        vllm_config, model_config
    )


def test_initialize_vllm_model_receives_the_resolved_config(model_class):
    vllm_config, model_config = _configs(max_num_seqs=32, max_model_len=4096)

    model = _load(vllm_config, model_config)

    assert isinstance(model, model_class)
    [(hf_config, device, max_batch_size, kwargs)] = model_class.calls
    assert hf_config is model_config.hf_config
    assert device == "mesh-device"
    assert max_batch_size == 32
    assert kwargs == {
        "max_seq_len": 4096,
        "tt_data_parallel": 1,
        "optimizations": None,
    }


def test_lane_count_reaches_the_model_as_tt_data_parallel(model_class):
    vllm_config, model_config = _configs(max_num_seqs=32)
    store_tt_lane_count(vllm_config, 8)

    _load(vllm_config, model_config)

    [(_, _, max_batch_size, kwargs)] = model_class.calls
    # Lane mode keeps the global capacity in max_num_seqs.
    assert max_batch_size == 32
    assert kwargs["tt_data_parallel"] == 8


@pytest.mark.parametrize("optimizations", ["performance", "accuracy"])
def test_optimizations_are_passed_through(model_class, optimizations):
    vllm_config, model_config = _configs(tt={"optimizations": optimizations})

    _load(vllm_config, model_config)

    assert model_class.calls[0][3]["optimizations"] == optimizations


def test_unknown_optimizations_are_rejected(model_class):
    vllm_config, model_config = _configs(tt={"optimizations": "fastest"})

    with pytest.raises(AssertionError, match="Invalid optimizations"):
        _load(vllm_config, model_config)
    assert model_class.calls == []
