# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks that the worker accepts a model hook written with the layer builders."""

from types import SimpleNamespace
from typing import Any

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_tt_plugin.kv_cache_layers import (
    KVCacheLayer,
    full_attention_layer,
    mamba_layer,
    sliding_window_layer,
)
from vllm_tt_plugin.worker import kv_cache_spec_from_model_class


class HybridModel:
    """Declares one layer of each kind the builders provide."""

    @classmethod
    def get_kv_cache_spec(cls, vllm_config: Any) -> dict[str, KVCacheLayer]:
        """Returns a sliding-window, a full-attention, and a recurrent layer."""
        attention = {
            "block_size": vllm_config.cache_config.block_size,
            "num_kv_heads": 4,
            "head_size": 128,
            "dtype": torch.bfloat16,
        }
        return {
            "model.layers.0.self_attn": sliding_window_layer(
                **attention, sliding_window=513
            ),
            "model.layers.1.self_attn": full_attention_layer(**attention),
            "model.layers.2.linear_attn": mamba_layer(
                block_size=vllm_config.cache_config.block_size,
                shapes=((3, 2560), (12, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
                prefix_caching=True,
            ),
        }


def test_worker_accepts_builder_declarations() -> None:
    """The worker's hook validation returns the builders' layers unchanged."""
    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=32))

    layers = kv_cache_spec_from_model_class(HybridModel, vllm_config)

    assert layers == HybridModel.get_kv_cache_spec(vllm_config)
