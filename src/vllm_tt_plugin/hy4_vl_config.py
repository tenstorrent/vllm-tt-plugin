# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Text-only Hugging Face / vLLM config for ``tencent/Hy4`` (``hy_v4_vl``).

The official ``tencent/Hy4`` checkpoint declares ``model_type: "hy_v4_vl"`` and
``architectures: ["HYV4VLForConditionalGeneration"]`` with its language-model
parameters nested under ``text_config`` (``model_type: "hy_v4"``). Neither
Transformers 5.16 nor vLLM 0.33 registers ``hy_v4_vl`` yet.

This module defines :class:`HYV4VLConfig`, which parses ``text_config`` through
vLLM's :class:`~vllm.transformers_utils.configs.HYV4Config` and mirrors those
text fields onto the top-level config so both ``hf_config`` and
``hf_config.get_text_config()`` expose what vLLM and the TT plugin read.
``vision_config`` is kept as plain metadata only (no vision sub-config class,
no image processor, and no multimodal registration).

Principal entry point: :func:`register_hy4_vl_hf_config`, called from
``vllm_tt_plugin.platform.register_tt_models``.
"""

from __future__ import annotations

import copy
from typing import Any

from transformers.configuration_utils import PreTrainedConfig
from vllm.transformers_utils.configs import HYV4Config

__all__ = ("HYV4VLConfig", "register_hy4_vl_hf_config")

_TEXT_CONFIG_SKIP_KEYS: frozenset[str] = frozenset(
    {
        "model_type",
        "architectures",
        "transformers_version",
        "_name_or_path",
    }
)


class HYV4VLConfig(PreTrainedConfig):
    """Text-only configuration for ``HYV4VLForConditionalGeneration`` checkpoints.

    Wraps the nested ``text_config`` as an :class:`HYV4Config` so vLLM's
    ``get_hf_text_config`` and ``ModelArchConfigConvertorBase`` see the exact
    same language-model fields as ``HYV4ForCausalLM`` (vocab size, hidden size,
    layer/head counts, MLA dims, max positions, RoPE parameters, fp32 head
    dtype, and special token IDs), while exposing the same values on the outer
    config for callers that read ``hf_config`` directly.
    """

    model_type = "hy_v4_vl"
    sub_configs = {"text_config": HYV4Config}
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {
        "num_local_experts": "n_routed_experts",
    }

    def __init__(
        self,
        text_config: HYV4Config | PreTrainedConfig | dict[str, Any] | None = None,
        vision_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        text_cfg = _build_text_config(text_config, kwargs)
        for key, value in text_cfg.to_dict().items():
            if key in _TEXT_CONFIG_SKIP_KEYS or value is None:
                continue
            if key not in kwargs or kwargs[key] is None:
                kwargs[key] = copy.deepcopy(value)

        use_cache = kwargs.pop("use_cache", text_cfg.use_cache)
        self.text_config = text_cfg
        self.vision_config = vision_config
        super().__init__(**kwargs)
        self.use_cache = use_cache


def _build_text_config(
    text_config: HYV4Config | PreTrainedConfig | dict[str, Any] | None,
    outer_kwargs: dict[str, Any],
) -> HYV4Config:
    """Materialize ``text_config`` as an :class:`HYV4Config`."""
    if isinstance(text_config, HYV4Config):
        return text_config
    if isinstance(text_config, PreTrainedConfig):
        return HYV4Config(**text_config.to_dict())

    if isinstance(text_config, dict):
        text_dict = dict(text_config)
    elif text_config is None:
        text_dict = {
            key: value
            for key, value in outer_kwargs.items()
            if key not in _TEXT_CONFIG_SKIP_KEYS
        }
    else:
        raise TypeError(
            "HYV4VLConfig text_config must be a mapping, PreTrainedConfig, or None; "
            f"got {type(text_config).__name__}."
        )

    if "dtype" not in text_dict and "torch_dtype" not in text_dict:
        top_dtype = outer_kwargs.get("dtype", outer_kwargs.get("torch_dtype"))
        if top_dtype is not None:
            text_dict["dtype"] = top_dtype

    return HYV4Config(**text_dict)


def register_hy4_vl_hf_config() -> None:
    """Register ``model_type: hy_v4_vl`` with Transformers and vLLM.

    Idempotent: safe to invoke from every process that runs plugin registration.
    """
    from transformers import AutoConfig
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    AutoConfig.register(HYV4VLConfig.model_type, HYV4VLConfig, exist_ok=True)
    _CONFIG_REGISTRY.setdefault(HYV4VLConfig.model_type, HYV4VLConfig)
