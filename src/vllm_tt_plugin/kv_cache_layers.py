# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""KV cache layer declarations for TT model classes.

A TT model class that needs more than one homogeneous KV cache group defines
the class-callable ``get_kv_cache_spec(vllm_config)`` and returns one
declaration per layer name. :func:`full_attention_layer`,
:func:`sliding_window_layer`, and :func:`mamba_layer` build those
declarations. :func:`layer_block_size` and :func:`layer_page_size_bytes` read
the block size and the page size back from one.

A model treats a declaration as opaque. Its type is the vLLM class that the
pinned vLLM release plans KV cache groups from, and that class differs between
vLLM releases. These functions are where the plugin follows vLLM, so a model
that uses them imports no vLLM KV cache class.

Examples
--------
A hybrid model with one sliding-window layer and one full-attention layer of
4 KV heads of 128 bf16 values, in 32-token blocks. No TT hardware is needed.

>>> import torch
>>> from vllm_tt_plugin.kv_cache_layers import (
...     full_attention_layer,
...     layer_block_size,
...     layer_page_size_bytes,
...     sliding_window_layer,
... )
>>> geometry = dict(block_size=32, num_kv_heads=4, head_size=128, dtype=torch.bfloat16)
>>> layers = {
...     "model.layers.0.self_attn": sliding_window_layer(
...         **geometry, sliding_window=513
...     ),
...     "model.layers.1.self_attn": full_attention_layer(**geometry),
... }
>>> [layer_block_size(layer) for layer in layers.values()]
[32, 32]
>>> [layer_page_size_bytes(layer) for layer in layers.values()]
[65536, 65536]
"""

from typing import TYPE_CHECKING, TypeAlias

import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

KVCacheLayer: TypeAlias = KVCacheSpec
"""One layer's KV cache declaration, as the builders in this module return it."""


def full_attention_layer(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    page_size_padded: int | None = None,
    num_head_slots: int | None = None,
    state_content_bytes: int | None = None,
) -> KVCacheLayer:
    """Declares a layer whose requests keep the keys and values of every token.

    Parameters
    ----------
    block_size : int
        Tokens per KV cache block.
    num_kv_heads : int
        KV heads of the layer.
    head_size : int
        Values per KV head and token, for keys and for values alike.
    dtype : torch.dtype
        Element type of the keys and values.
    page_size_padded : int or None
        Bytes that vLLM accounts per block for this layer, at least the
        unpadded page. ``None`` accounts the unpadded page. vLLM requires one
        page size across the groups of a model, so a model with pages of
        different sizes pads the smaller ones to keep its block sizes.
    num_head_slots : int or None
        Head slots per block when the stored page does not hold one slot per
        KV head. ``None`` means one slot per KV head.
    state_content_bytes : int or None
        Bytes per head slot and token when the stored page is not the dense
        keys and values of ``head_size`` and ``dtype``. ``None`` means dense
        keys and values.

    Returns
    -------
    KVCacheLayer
        The declaration, for the dictionary ``get_kv_cache_spec`` returns.
    """
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        page_size_padded=page_size_padded,
        num_head_slots=num_head_slots,
        state_content_bytes=state_content_bytes,
    )


def sliding_window_layer(
    *,
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    sliding_window: int,
    page_size_padded: int | None = None,
) -> KVCacheLayer:
    """Declares a layer whose requests keep only the newest ``sliding_window`` tokens.

    vLLM frees the blocks of a request that lie wholly below the window, so
    the layer needs fewer blocks per request than a full-attention layer.

    Parameters
    ----------
    block_size : int
        Tokens per KV cache block.
    num_kv_heads : int
        KV heads of the layer.
    head_size : int
        Values per KV head and token, for keys and for values alike.
    dtype : torch.dtype
        Element type of the keys and values.
    sliding_window : int
        Tokens the layer attends to, the current token included.
    page_size_padded : int or None
        Bytes that vLLM accounts per block for this layer, at least the
        unpadded page. ``None`` accounts the unpadded page.

    Returns
    -------
    KVCacheLayer
        The declaration, for the dictionary ``get_kv_cache_spec`` returns.
    """
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        sliding_window=sliding_window,
        page_size_padded=page_size_padded,
    )


def mamba_layer(
    *,
    block_size: int,
    shapes: tuple[tuple[int, ...], ...],
    dtypes: tuple[torch.dtype, ...],
    mamba_type: "MambaAttentionBackendEnum",
    prefix_caching: bool,
    page_size_padded: int | None = None,
    num_speculative_blocks: int = 0,
    num_prefill_checkpoint_blocks: int = 0,
    prefill_checkpoint_alignment: int | None = None,
) -> KVCacheLayer:
    """Declares a recurrent layer whose state vLLM keeps in KV cache blocks.

    Parameters
    ----------
    block_size : int
        Tokens that one state block covers.
    shapes : tuple of tuple of int
        Shape of each state tensor of the layer on one device.
    dtypes : tuple of torch.dtype
        Element type of each state tensor, aligned with ``shapes``.
    mamba_type : MambaAttentionBackendEnum
        vLLM's name for the kind of recurrent layer.
    prefix_caching : bool
        Whether vLLM keeps state blocks at block boundaries for prefix-cache
        hits. ``True`` declares vLLM's ``mamba_cache_mode`` ``"align"`` and
        ``False`` declares ``"none"``, in which a request holds its running
        state only. :func:`vllm_tt_plugin.mamba_state.check_mamba_launch`
        rejects a declaration whose mode differs from the launch's resolved
        ``cache_config.mamba_cache_mode``.
    page_size_padded : int or None
        Bytes that vLLM accounts per block for this layer, at least the bytes
        of the state tensors. ``None`` accounts the state tensors alone.
    num_speculative_blocks : int
        State blocks a request holds past its running one, one per
        speculative token that a step verifies.
    num_prefill_checkpoint_blocks : int
        State blocks a request holds for a prefill checkpoint: 0, or 1 with
        ``prefix_caching``.
    prefill_checkpoint_alignment : int or None
        Token multiple at which the model writes a prefill checkpoint.
        Required with a checkpoint block.

    Returns
    -------
    KVCacheLayer
        The declaration, for the dictionary ``get_kv_cache_spec`` returns.
    """
    return MambaSpec(
        block_size=block_size,
        shapes=shapes,
        dtypes=dtypes,
        mamba_type=mamba_type,
        mamba_cache_mode="align" if prefix_caching else "none",
        page_size_padded=page_size_padded,
        num_speculative_blocks=num_speculative_blocks,
        num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
        prefill_checkpoint_alignment=prefill_checkpoint_alignment,
    )


def layer_block_size(layer: KVCacheLayer) -> int:
    """Returns the tokens that one block of a declared layer covers.

    Parameters
    ----------
    layer : KVCacheLayer
        A declaration from one of the builders in this module.

    Returns
    -------
    int
        The ``block_size`` the declaration was built with.
    """
    return layer.block_size


def layer_page_size_bytes(layer: KVCacheLayer) -> int:
    """Returns the bytes vLLM accounts per block for one declared layer.

    A model with several kinds of layers reads the page of one kind to pad
    the declarations of the others to it.

    Parameters
    ----------
    layer : KVCacheLayer
        A declaration from one of the builders in this module.

    Returns
    -------
    int
        The padded page size when the declaration has one, otherwise the
        unpadded page.
    """
    return layer.page_size_bytes
