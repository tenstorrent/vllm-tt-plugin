# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks that the KV cache layer builders declare what vLLM plans groups from.

A model hook written with the builders must give vLLM the same declarations as
one that constructs vLLM's KV cache classes itself. The attention and
recurrent-state geometries below are the ones TT model hooks declare.
"""

from typing import Any, NamedTuple

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    SlidingWindowSpec,
)

from vllm_tt_plugin.kv_cache_layers import (
    full_attention_layer,
    layer_block_size,
    layer_page_size_bytes,
    mamba_layer,
    sliding_window_layer,
)

BF16_BYTES = 2
"""Bytes of one bfloat16 value."""

GDN_STATE = {
    "shapes": ((3, 2560), (12, 128, 128)),
    "dtypes": (torch.bfloat16, torch.float32),
    "mamba_type": MambaAttentionBackendEnum.GDN_ATTN,
}
"""Per-device state of one gated delta network layer: bf16 convolution history
and fp32 recurrent state."""

GDN_STATE_BYTES = 3 * 2560 * BF16_BYTES + 12 * 128 * 128 * 4
"""Unpadded bytes of ``GDN_STATE`` per block."""


class AttentionCase(NamedTuple):
    """One attention declaration and the page vLLM must charge for it.

    Attributes
    ----------
    arguments : dict[str, Any]
        Keyword arguments shared by the builder and the vLLM class.
    page_size_bytes : int
        Bytes per block and layer that vLLM accounts for the declaration.
    """

    arguments: dict[str, Any]
    page_size_bytes: int


ATTENTION_CASES = {
    # Keys and values of 4 heads x 32 tokens x 128 bf16 values.
    "dense": AttentionCase(
        {
            "block_size": 32,
            "num_kv_heads": 4,
            "head_size": 128,
            "dtype": torch.bfloat16,
        },
        page_size_bytes=2 * 4 * 32 * 128 * BF16_BYTES,
    ),
    # A wider full-attention page charged at the size of the sliding-window
    # page beside it, so vLLM keeps one block size across both groups.
    "padded": AttentionCase(
        {
            "block_size": 32,
            "num_kv_heads": 4,
            "head_size": 128,
            "dtype": torch.bfloat16,
            "page_size_padded": 131072,
        },
        page_size_bytes=131072,
    ),
}


class TestAttentionLayers:
    """Checks the full-attention and sliding-window declarations."""

    @pytest.mark.parametrize("case", ATTENTION_CASES.values(), ids=ATTENTION_CASES)
    def test_full_attention_layer_is_vllm_full_attention(
        self, case: AttentionCase
    ) -> None:
        """A full-attention layer equals vLLM's full-attention declaration."""
        layer = full_attention_layer(**case.arguments)

        assert layer == FullAttentionSpec(**case.arguments)
        assert layer_page_size_bytes(layer) == case.page_size_bytes

    @pytest.mark.parametrize("case", ATTENTION_CASES.values(), ids=ATTENTION_CASES)
    def test_sliding_window_layer_is_vllm_sliding_window(
        self, case: AttentionCase
    ) -> None:
        """A sliding-window layer carries its window into vLLM's declaration."""
        layer = sliding_window_layer(**case.arguments, sliding_window=513)

        assert layer == SlidingWindowSpec(**case.arguments, sliding_window=513)
        assert layer_page_size_bytes(layer) == case.page_size_bytes

    def test_packed_head_slots_set_the_page_size(self) -> None:
        """Head slots and content bytes replace the dense key-value page."""
        arguments = {
            "block_size": 512,
            "num_kv_heads": 4,
            "head_size": 256,
            "dtype": torch.bfloat16,
            "num_head_slots": 1,
            "state_content_bytes": 544,
        }

        layer = full_attention_layer(**arguments)

        assert layer == FullAttentionSpec(**arguments)
        assert layer_page_size_bytes(layer) == 1 * 512 * 544

    def test_same_geometry_keeps_the_layer_kinds_apart(self) -> None:
        """vLLM must not merge a sliding-window layer into a full-attention group."""
        arguments = ATTENTION_CASES["dense"].arguments

        assert full_attention_layer(**arguments) != sliding_window_layer(
            **arguments, sliding_window=513
        )


class TestMambaLayer:
    """Checks the recurrent-state declaration."""

    @pytest.mark.parametrize(
        ("prefix_caching", "mamba_cache_mode"),
        [(False, "none"), (True, "align")],
        ids=["no_prefix_caching", "prefix_caching"],
    )
    def test_prefix_caching_selects_the_cache_mode(
        self, prefix_caching: bool, mamba_cache_mode: str
    ) -> None:
        """Prefix caching declares the mode in which vLLM keeps state blocks."""
        layer = mamba_layer(block_size=1024, prefix_caching=prefix_caching, **GDN_STATE)

        assert layer == MambaSpec(
            block_size=1024, mamba_cache_mode=mamba_cache_mode, **GDN_STATE
        )
        assert layer_page_size_bytes(layer) == GDN_STATE_BYTES

    def test_block_requests_reach_vllm(self) -> None:
        """Padding, speculative blocks, and prefill checkpoints pass through."""
        requests = {
            "page_size_padded": 1048576,
            "num_speculative_blocks": 3,
            "num_prefill_checkpoint_blocks": 1,
            "prefill_checkpoint_alignment": 1024,
        }

        layer = mamba_layer(
            block_size=1024, prefix_caching=True, **GDN_STATE, **requests
        )

        assert layer == MambaSpec(
            block_size=1024, mamba_cache_mode="align", **GDN_STATE, **requests
        )
        assert layer_page_size_bytes(layer) == 1048576


class TestLayerBlockSize:
    """Checks that a model reads back the block size it declared."""

    def test_each_layer_kind_reports_its_block_size(self) -> None:
        """Attention and recurrent declarations report their own block sizes."""
        attention = ATTENTION_CASES["dense"].arguments
        layers = [
            full_attention_layer(**attention),
            sliding_window_layer(**attention, sliding_window=513),
            mamba_layer(block_size=1024, prefix_caching=False, **GDN_STATE),
        ]

        assert [layer_block_size(layer) for layer in layers] == [32, 32, 1024]
