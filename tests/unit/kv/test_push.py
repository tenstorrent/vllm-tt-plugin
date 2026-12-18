# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Unit tests for frame-aligned chunked KV push in ``vllm_tt_plugin.kv.push``."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MLAAttentionSpec
from vllm.v1.request import RequestStatus

from vllm_tt_plugin.kv.push import (
    ChunkedPushScheduler,
    PushChunk,
    chunked_push_obstacle,
)
from vllm_tt_plugin.platform import (
    _install_tt_nixl_chunked_push_patch,
    _install_tt_nixl_single_rank_patch,
)


def _obstacle_config(
    *, block_size: int, alignment: int, num_groups: int = 1
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build minimal config objects accepted by ``chunked_push_obstacle``."""
    vllm_config = SimpleNamespace(
        additional_config={"tt": {"prefill_chunk_alignment": alignment}},
        cache_config=SimpleNamespace(block_size=block_size),
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[f"group_{i}" for i in range(num_groups)]
    )
    return vllm_config, kv_cache_config


def _make_scheduler(
    *, block_size: int = 8192, alignment: int = 4096
) -> ChunkedPushScheduler:
    """Construct a ``ChunkedPushScheduler`` for the given block and chunk sizes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector

    _install_tt_nixl_chunked_push_patch()
    _install_tt_nixl_single_rank_patch()
    vllm_config = VllmConfig()
    vllm_config.additional_config = {"tt": {"prefill_chunk_alignment": alignment}}
    vllm_config.cache_config.block_size = block_size
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlPushConnector",
        kv_role="kv_producer",
        kv_buffer_device="tt",
    )
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=656,
        dtype=torch.uint8,
        cache_dtype_str="fp8",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["model.hy4.kv_pool"], spec)],
    )
    conn = connector.NixlPushConnector(
        vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    assert isinstance(conn.connector_scheduler, ChunkedPushScheduler)
    return conn.connector_scheduler


def _make_request(
    req_id: str,
    prompt_tokens: int,
    *,
    computed_tokens: int = 0,
    remote_decode: bool = True,
) -> SimpleNamespace:
    """Build a minimal prefilling request namespace for ``ChunkedPushScheduler``."""
    return SimpleNamespace(
        request_id=req_id,
        kv_transfer_params={"do_remote_decode": remote_decode},
        num_prompt_tokens=prompt_tokens,
        num_computed_tokens=computed_tokens,
        status=RequestStatus.RUNNING,
    )


def _step(
    scheduler: ChunkedPushScheduler,
    request: SimpleNamespace,
    tokens: int,
    blocks: list[int] | None,
    *,
    first_step: bool,
    call_alloc: bool | None = None,
):
    """Run one chunked-prefill scheduler step and advance ``num_computed_tokens``."""
    if call_alloc is None:
        call_alloc = first_step
    new_reqs = []
    cached = SimpleNamespace(req_ids=[], new_block_ids=[])
    if first_step:
        if call_alloc:
            scheduler.update_state_after_alloc(request, None, 0)
        assert blocks is not None
        new_reqs = [SimpleNamespace(req_id=request.request_id, block_ids=(blocks,))]
    else:
        cached.req_ids = [request.request_id]
        cached.new_block_ids = [None if blocks is None else (blocks,)]
    meta = scheduler.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=new_reqs,
            scheduled_cached_reqs=cached,
            num_scheduled_tokens={request.request_id: tokens},
        )
    )
    request.num_computed_tokens += tokens
    return meta


class TestChunkedPushObstacle:
    """``chunked_push_obstacle`` accepts aligned block/chunk pairs."""

    @pytest.mark.parametrize(
        ("block_size", "alignment"),
        [
            (64, 128),
            (64, 64),
            (8192, 4096),
            (8192, 1024),
            (8192, 2048),
        ],
    )
    def test_accepts_aligned_block_and_chunk_sizes(
        self, block_size: int, alignment: int
    ) -> None:
        vllm_config, kv_cache_config = _obstacle_config(
            block_size=block_size, alignment=alignment
        )
        assert chunked_push_obstacle(vllm_config, kv_cache_config) is None

    @pytest.mark.parametrize(
        ("block_size", "alignment", "num_groups"),
        [
            (96, 128, 1),
            (8192, 3072, 1),
            (8192, 0, 1),
            (8192, 4096, 2),
        ],
    )
    def test_refuses_misaligned_or_multi_group_launches(
        self, block_size: int, alignment: int, num_groups: int
    ) -> None:
        vllm_config, kv_cache_config = _obstacle_config(
            block_size=block_size, alignment=alignment, num_groups=num_groups
        )
        assert chunked_push_obstacle(vllm_config, kv_cache_config) is not None


class TestFrameAlignedChunkedPushScheduler:
    """``ChunkedPushScheduler`` emits frames when ``block_size > alignment``."""

    def test_multi_frame_unaligned_prompt_pushes_each_completed_frame(self) -> None:
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        req = _make_request("A", prompt_tokens=18_000)

        # Pass 1: [0, 4096) allocates frame 0 (half full) -> no push.
        m1 = _step(scheduler, req, 4096, [10], first_step=True)
        # Pass 2: [4096, 8192) allocates no new block (None) -> frame 0 complete.
        m2 = _step(scheduler, req, 4096, None, first_step=False)
        # Pass 3: [8192, 12288) allocates frame 1 (half full) -> no push.
        m3 = _step(scheduler, req, 4096, [20], first_step=False)
        # Pass 4: [12288, 16384) allocates empty list [] -> frame 1 complete.
        m4 = _step(scheduler, req, 4096, [], first_step=False)
        # Pass 5 (final): [16384, 18000) allocates frame 2 -> left for final write.
        m5 = _step(scheduler, req, 1616, [30], first_step=False)

        assert m1.push_chunks == {}
        assert m2.push_chunks == {"A": PushChunk(0, [10], total=3)}
        assert m3.push_chunks == {}
        assert m4.push_chunks == {"A": PushChunk(1, [20], total=3)}
        assert m5.push_chunks == {}
        assert scheduler._reqs_need_save == {}
        assert scheduler._blocks_listed == {}
        assert scheduler._allocated_blocks == {}

    def test_exact_frame_aligned_prompt_leaves_final_frame_for_final_write(
        self,
    ) -> None:
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        req = _make_request("A", prompt_tokens=16_384)

        m1 = _step(scheduler, req, 4096, [10], first_step=True)
        m2 = _step(scheduler, req, 4096, None, first_step=False)
        m3 = _step(scheduler, req, 4096, [20], first_step=False)
        m4 = _step(scheduler, req, 4096, None, first_step=False)

        assert m1.push_chunks == {}
        assert m2.push_chunks == {"A": PushChunk(0, [10], total=2)}
        assert m3.push_chunks == {}
        assert m4.push_chunks == {}
        assert scheduler._reqs_need_save == {}
        assert scheduler._blocks_listed == {}
        assert scheduler._allocated_blocks == {}

    def test_single_frame_prompt_emits_no_chunk_push(self) -> None:
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        req = _make_request("A", prompt_tokens=8192)

        m1 = _step(scheduler, req, 4096, [10], first_step=True)
        m2 = _step(scheduler, req, 4096, None, first_step=False)

        assert m1.push_chunks == {}
        assert m2.push_chunks == {}
        assert scheduler._reqs_need_save == {}

    def test_four_subchunks_per_frame(self) -> None:
        scheduler = _make_scheduler(block_size=8192, alignment=2048)
        req = _make_request("A", prompt_tokens=10_000)

        m1 = _step(scheduler, req, 2048, [10], first_step=True)
        m2 = _step(scheduler, req, 2048, None, first_step=False)
        m3 = _step(scheduler, req, 2048, None, first_step=False)
        m4 = _step(scheduler, req, 2048, None, first_step=False)
        m5 = _step(scheduler, req, 1808, [20], first_step=False)

        assert m1.push_chunks == {}
        assert m2.push_chunks == {}
        assert m3.push_chunks == {}
        assert m4.push_chunks == {"A": PushChunk(0, [10], total=2)}
        assert m5.push_chunks == {}

    def test_prefix_cache_hit_on_p_pushes_cached_frames_on_first_step(self) -> None:
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        # 1 full 8,192-token frame already cached on P.
        req = _make_request("A", prompt_tokens=18_000, computed_tokens=8192)

        m1 = _step(scheduler, req, 4096, [10, 20], first_step=True)
        m2 = _step(scheduler, req, 4096, None, first_step=False)
        m3 = _step(scheduler, req, 1616, [30], first_step=False)

        assert m1.push_chunks == {"A": PushChunk(0, [10], total=3)}
        assert m2.push_chunks == {"A": PushChunk(1, [20], total=3)}
        assert m3.push_chunks == {}
        assert scheduler._reqs_need_save == {}

    def test_preemption_resets_allocated_blocks_and_progress(self) -> None:
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        req = _make_request("A", prompt_tokens=18_000)

        _step(scheduler, req, 4096, [10], first_step=True)
        m2 = _step(scheduler, req, 4096, None, first_step=False)
        assert m2.push_chunks == {"A": PushChunk(0, [10], total=3)}

        # Preempted and rescheduled into new block IDs [50, 60, 70].
        req.num_computed_tokens = 0
        m3 = _step(scheduler, req, 4096, [50], first_step=True)
        m4 = _step(scheduler, req, 4096, None, first_step=False)

        assert m3.push_chunks == {}
        assert m4.push_chunks == {"A": PushChunk(0, [50], total=3)}

    def test_abort_mid_prefill_clears_scheduler_state(self) -> None:
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        req = _make_request("A", prompt_tokens=18_000)

        _step(scheduler, req, 4096, [10], first_step=True)
        assert "A" in scheduler._allocated_blocks

        req.status = RequestStatus.FINISHED_ABORTED
        scheduler.request_finished(req, ([10],))
        scheduler.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
                num_scheduled_tokens={},
            )
        )
        assert scheduler._reqs_need_save == {}
        assert scheduler._blocks_listed == {}
        assert scheduler._allocated_blocks == {}

    def test_pre_aborted_remote_prefill_with_missing_peer_coords_does_not_crash(
        self,
    ) -> None:
        """vLLM's _with_kv_transfer_rejection_cleanup injects an abort_immediately
        request when admission rejects a malformed do_remote_prefill=True payload.
        ChunkedPushScheduler.request_finished must ignore it instead of queuing an
        incomplete recv that crashes build_connector_meta with KeyError."""
        scheduler = _make_scheduler(block_size=8192, alignment=4096)
        req = SimpleNamespace(
            request_id="rejected-malformed",
            kv_transfer_params={"do_remote_prefill": True},
            status=RequestStatus.FINISHED_ABORTED,
        )
        delay_free, out_params = scheduler.request_finished(req, ())
        assert delay_free is False and out_params is None
        assert req.kv_transfer_params["do_remote_prefill"] is False
        assert scheduler._reqs_need_recv == {}
        meta = scheduler.build_connector_meta(
            SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
                num_scheduled_tokens={},
            )
        )
        assert meta.reqs_to_recv == {}
