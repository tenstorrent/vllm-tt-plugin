# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Chunked KV push: send a prefill's KV while the prefill is still running.

With vLLM's ``NixlPushConnector`` the decode server registers the blocks it
needs filled, and the prefill server writes the whole KV into them in one
transfer when the prefill ends. A chunked prefill computes a prompt over
several engine steps, and the blocks a step fills are final when the step
ends, so they can be sent then and the transfer overlaps the rest of the
prefill.

``chunked_push_obstacle`` tells whether a launch can do that.
"""

from typing import TYPE_CHECKING

from vllm_tt_plugin.config import get_tt_prefill_chunk_alignment

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


def chunked_push_obstacle(
    vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
) -> str | None:
    """Why this launch cannot send KV chunk by chunk, or ``None`` when it can.

    A chunk's blocks are sent once. A chunk that ended inside a block would
    send that block half filled, so every chunk but the last must end on a
    block boundary: the block size has to divide the scheduler's prefill chunk
    alignment. The block lists of a chunk also assume one KV cache group.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> config = SimpleNamespace(
    ...     additional_config={"tt": {"prefill_chunk_alignment": 128}},
    ...     cache_config=SimpleNamespace(block_size=64),
    ... )
    >>> one_group = SimpleNamespace(kv_cache_groups=["attention"])
    >>> chunked_push_obstacle(config, one_group) is None
    True
    >>> config.cache_config.block_size = 96
    >>> chunked_push_obstacle(config, one_group) is None
    False
    """
    if len(kv_cache_config.kv_cache_groups) != 1:
        return f"{len(kv_cache_config.kv_cache_groups)} KV cache groups"
    alignment = get_tt_prefill_chunk_alignment(vllm_config)
    block_size = vllm_config.cache_config.block_size
    if alignment == 0 or alignment % block_size != 0:
        return (
            f"a prefill chunk can end inside a KV block (block size {block_size}, "
            f"prefill_chunk_alignment {alignment})"
        )
    return None
