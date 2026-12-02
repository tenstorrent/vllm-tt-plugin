# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Chunked KV push: send a prefill's KV while the prefill is still running.

With vLLM's ``NixlPushConnector`` the decode server registers the blocks it
needs filled, and the prefill server writes the whole KV into them in one
transfer when the prefill ends. A chunked prefill computes a prompt over
several engine steps, and the blocks a step fills are final when the step
ends, so they can be sent then and the transfer overlaps the rest of the
prefill.

``ChunkedPushScheduler`` lists, with each step, the blocks the step fills.
``platform._install_tt_nixl_chunked_push_patch`` makes ``NixlPushConnector``
build it in place of upstream's scheduler.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)

from vllm_tt_plugin.config import get_tt_prefill_chunk_alignment
from vllm_tt_plugin.logger import init_tt_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_tt_logger(__name__)


@dataclass
class PushChunk:
    """The blocks one engine step fills for one prefilling request.

    Attributes
    ----------
    first
        Index of ``blocks[0]`` among the prompt's blocks. It is 0 again when a
        preempted request prefills from its start, into other blocks.
    blocks
        The prefill server's block IDs, in prompt order.
    total
        How many blocks the whole prompt takes.
    """

    first: int
    blocks: list[int]
    total: int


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


class ChunkedPushScheduler(NixlPushConnectorScheduler):
    """Lists the blocks each engine step fills, for the worker to send.

    Upstream already keeps this list for requests whose KV is staged through a
    host buffer: ``_reqs_need_save`` holds the requests and
    ``_build_save_meta`` reads each step's new blocks from the scheduler
    output. This class puts every request that another server will decode in
    that dict, and adds where each step's blocks are in the prompt.

    Attributes
    ----------
    push_chunks_obstacle
        Why this launch sends no chunks (see ``chunked_push_obstacle``); the
        connector then behaves as upstream's.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self.push_chunks_obstacle = chunked_push_obstacle(vllm_config, kv_cache_config)
        if self.push_chunks_obstacle is not None:
            logger.warning(
                "NixlPushConnector sends each request's KV in one write when "
                "its prefill ends, not chunk by chunk: %s.",
                self.push_chunks_obstacle,
            )
        # Per prefilling request, how many of its blocks earlier steps listed.
        self._blocks_listed: dict[str, int] = {}

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        params = request.kv_transfer_params
        if (
            self.push_chunks_obstacle is None
            and params
            and params.get("do_remote_decode")
        ):
            # Called when the request starts, and again when it starts over
            # after a preemption: its block list begins at the prompt's start.
            self._reqs_need_save[request.request_id] = request
            self._blocks_listed[request.request_id] = 0

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        """Upstream's metadata plus ``push_chunks``, a ``PushChunk`` per request
        this step fills blocks for."""
        meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, NixlConnectorMetadata)
        prefilling = dict(self._reqs_need_save)
        self._build_save_meta(meta, scheduler_output)
        meta.push_chunks = {}
        for request_id, saved in meta.reqs_to_save.items():
            (blocks,) = saved.local_block_ids
            first = self._blocks_listed[request_id]
            self._blocks_listed[request_id] = first + len(blocks)
            prompt_tokens = prefilling[request_id].num_prompt_tokens
            meta.push_chunks[request_id] = PushChunk(
                first, list(blocks), total=-(-prompt_tokens // self.block_size)
            )
        # Upstream drops a request from _reqs_need_save with its last chunk,
        # or when it is aborted.
        self._blocks_listed = {
            request_id: listed
            for request_id, listed in self._blocks_listed.items()
            if request_id in self._reqs_need_save
        }
        return meta
