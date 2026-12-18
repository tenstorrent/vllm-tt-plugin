# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hybrid prefix caching in vLLM's mamba "align" mode keeps chunked MM input.

vLLM's engine core asserts ``disable_chunked_mm_input`` is False in align mode
(``VllmConfig.validate_block_size``), so forcing it True made such a launch
unstartable. Every other chunked-prefill launch still gets the flag.
"""

import pytest
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)

from tests.test_block_scheduler import (
    LOCAL_MODEL_CONFIG,
    _stub_model_resolution,
    _StubModel,
)

APC = {"supports_prefix_caching": True, "supports_chunked_prefill": True}


def _config(monkeypatch, capabilities, cache_config):
    monkeypatch.setattr(_StubModel, "model_capabilities", capabilities, raising=False)
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    with _stub_model_resolution():
        return VllmConfig(
            model_config=model_config,
            scheduler_config=SchedulerConfig(
                max_model_len=model_config.max_model_len,
                is_encoder_decoder=model_config.is_encoder_decoder,
            ),
            cache_config=cache_config,
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )


def _align():
    return CacheConfig(
        block_size=128,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        mamba_block_size=256,
    )


@pytest.mark.parametrize(
    "cache_config",
    [
        CacheConfig(block_size=128),
        CacheConfig(block_size=128, enable_prefix_caching=True),
    ],
    ids=["no-apc", "apc-attention-only"],
)
def test_outside_align_mode_chunked_mm_input_stays_disabled(monkeypatch, cache_config):
    cfg = _config(monkeypatch, APC, cache_config)
    assert cfg.scheduler_config.enable_chunked_prefill
    assert cfg.scheduler_config.disable_chunked_mm_input is True


def test_align_mode_leaves_chunked_mm_input_to_vllm(monkeypatch):
    cfg = _config(monkeypatch, APC, _align())
    assert cfg.cache_config.mamba_cache_mode == "align"
    assert cfg.scheduler_config.disable_chunked_mm_input is False
    cfg.validate_block_size()  # the engine-core check that used to assert


def test_a_model_owning_its_recurrent_state_keeps_the_flag(monkeypatch):
    cfg = _config(
        monkeypatch, {**APC, "prefix_cache_recurrent_state_in_model": True}, _align()
    )
    assert cfg.cache_config.mamba_cache_mode == "none"
    assert cfg.scheduler_config.disable_chunked_mm_input is True
