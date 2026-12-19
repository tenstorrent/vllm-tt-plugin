# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Builds a real ``VllmConfig`` through ``TTPlatform``'s hook without tt-metal.

``VllmConfig.__post_init__`` runs ``TTPlatform.check_and_update_config``, which
resolves the model's TT class. ``stub_model_resolution`` makes that resolution
return ``StubModel`` for ``LOCAL_MODEL_CONFIG``, a one-layer Qwen2 config.
``build_tt_vllm_config`` builds such a config, installing the platform's
runtime patches as a launch does.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    import pytest
    from vllm.config import CacheConfig, SchedulerConfig, VllmConfig

LOCAL_MODEL_CONFIG = Path(__file__).parent.parent / "model_configs" / "qwen2"


class StubModel:
    """A TT model class without ``model_capabilities``.

    The platform hook resolves ``output_tokens_per_step=1`` for it; a test that
    needs other values injects them after the config exists.
    """


class ResumingStubModel(StubModel):
    """A ``StubModel`` that declares prefix caching.

    A launch with a KV connector needs it: the decode server resumes a prefill
    from the KV that another server sent.
    """

    model_capabilities = {"supports_prefix_caching": True}


@contextmanager
def stub_model_resolution(model: type = StubModel) -> Iterator[None]:
    """Resolve ``model`` in place of tt-metal's ``TTQwen2ForCausalLM``.

    Also hides the platform's process-level config handle, so a config built
    inside the context does not become the admission handle of later tests.

    Parameters
    ----------
    model
        Model class the platform hook resolves; a subclass of ``StubModel``
        that declares ``model_capabilities`` tests a capability-gated path.
    """
    with (
        patch("vllm_tt_plugin.platform.TTPlatform._tt_vllm_config", None),
        patch("vllm_tt_plugin.platform.register_tt_models"),
        patch(
            "vllm_tt_plugin.platform._resolve_standard_dp_visible_device_groups",
            return_value=None,
        ),
        patch(
            "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs",
            return_value=["TTQwen2ForCausalLM"],
        ),
        patch(
            "vllm.model_executor.model_loader.utils.get_model_architecture",
            return_value=(model, None),
        ),
    ):
        yield


def build_tt_vllm_config(
    scheduler_config: "SchedulerConfig | None" = None,
    cache_config: "CacheConfig | None" = None,
    max_model_len: int | None = None,
) -> "VllmConfig":
    """Build a ``VllmConfig`` for ``StubModel`` through ``TTPlatform``'s hook,
    which installs the platform's runtime patches as a launch does; settings
    left ``None`` take vLLM's defaults (128-token blocks)."""
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )

    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG), dtype="float16", skip_tokenizer_init=True
    )
    if max_model_len is not None:
        model_config.max_model_len = max_model_len
    with stub_model_resolution():
        return VllmConfig(
            model_config=model_config,
            scheduler_config=scheduler_config
            or SchedulerConfig(
                max_model_len=model_config.max_model_len,
                is_encoder_decoder=model_config.is_encoder_decoder,
            ),
            cache_config=cache_config or CacheConfig(block_size=128),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )


@contextmanager
def capture_platform_log(caplog: "pytest.LogCaptureFixture") -> Iterator[None]:
    """Route every record of the platform logger to ``caplog`` once, at
    ``DEBUG``: whether ``vllm.tt`` loggers propagate depends on vLLM."""
    from vllm_tt_plugin.platform import logger

    level, propagate = logger.level, logger.propagate
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(caplog.handler)
        logger.setLevel(level)
        logger.propagate = propagate
