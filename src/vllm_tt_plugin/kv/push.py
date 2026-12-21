# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Chunked KV push: send a prefill's KV while the prefill is still running.

With vLLM's ``NixlPushConnector`` the decode server registers the blocks it
needs filled, and the prefill server writes the whole KV into them in one
transfer when the prefill ends. A chunked prefill computes a prompt over
several engine steps, and the blocks a step fills are final when the step
ends. The two classes here send those blocks then, so the transfer overlaps
the rest of the prefill:

* ``ChunkedPushScheduler`` lists, with each step, the blocks the step fills.
* ``ChunkedPushWorker`` writes them to the decode server after the step's
  forward, and cuts upstream's final write down to the blocks still unsent.

The rest is upstream's and unchanged: the registration, the writer thread, the
handshake, the final write and its "done" notification, which is what the
decode server waits for. ``platform._install_tt_nixl_chunked_push_patch`` makes
``NixlPushConnector`` build these two classes.
"""

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, yield_req_data
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    PUSH_REG_NOTIF_PREFIX,
    NixlPushConnectorWorker,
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

_CHUNK_WRITE_TIMEOUT_S = 30.0
"""How long the final write waits for a request's chunk writes to end."""

_FORGET: dict[str, Any] = {"forget": True}
"""What the engine thread puts on the writer's inbox, in place of a decode
server's registration, for a request that gets no final write."""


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

    A chunk's blocks are sent once they are completely filled
    (``computed_after // block_size``). Chunked push is enabled for the
    validated aligned configurations where ``prefill_chunk_alignment`` and
    ``block_size`` divide each other (either ``alignment % block_size == 0``
    so every non-final chunk ends on a block boundary, or
    ``block_size % alignment == 0`` so blocks complete on deterministic
    sub-block boundaries), which also preserves the existing write pattern for
    the ``alignment % block_size == 0`` path. The block lists of a chunk also
    assume one KV cache group.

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
    >>> config.additional_config = {"tt": {"prefill_chunk_alignment": 4096}}
    >>> config.cache_config.block_size = 8192
    >>> chunked_push_obstacle(config, one_group) is None
    True
    >>> config.additional_config = {"tt": {"prefill_chunk_alignment": 128}}
    >>> config.cache_config.block_size = 96
    >>> chunked_push_obstacle(config, one_group) is None
    False
    """
    if len(kv_cache_config.kv_cache_groups) != 1:
        return f"{len(kv_cache_config.kv_cache_groups)} KV cache groups"
    alignment = get_tt_prefill_chunk_alignment(vllm_config)
    block_size = vllm_config.cache_config.block_size
    if alignment == 0 or (alignment % block_size != 0 and block_size % alignment != 0):
        return (
            f"prefill_chunk_alignment ({alignment}) and block_size "
            f"({block_size}) do not evenly divide each other"
        )
    return None


class ChunkedPushScheduler(NixlPushConnectorScheduler):
    """Lists the blocks each engine step completes, for the worker to send.

    Tracks each prefilling request's allocated blocks across engine steps and
    emits a ``PushChunk`` whenever one or more blocks become complete. This
    covers both chunk sizes that are multiples of ``block_size`` (every step
    completes one or more blocks) and sub-block chunks where ``block_size`` is
    a multiple of ``prefill_chunk_alignment`` (for example 4,096-token chunks
    filling an 8,192-token frame across two steps, where the second step
    allocates no new block ID).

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
        self._alignment = get_tt_prefill_chunk_alignment(vllm_config)
        self.push_chunks_obstacle = chunked_push_obstacle(vllm_config, kv_cache_config)
        if self.push_chunks_obstacle is not None:
            logger.warning(
                "NixlPushConnector sends each request's KV in one write when "
                "its prefill ends, not chunk by chunk: %s.",
                self.push_chunks_obstacle,
            )
        # Per prefilling request, how many of its leading blocks earlier steps
        # already emitted, and its ordered allocated block IDs so far.
        self._blocks_listed: dict[str, int] = {}
        self._allocated_blocks: dict[str, list[int]] = {}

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
            self._allocated_blocks[request.request_id] = []

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        """Upstream's metadata plus ``push_chunks``, a ``PushChunk`` per request
        that completes blocks on this step."""
        meta = super().build_connector_meta(scheduler_output)
        if not isinstance(meta, NixlConnectorMetadata):
            raise TypeError(
                "ChunkedPushScheduler expected NixlConnectorMetadata, got "
                f"{type(meta).__name__}."
            )
        meta.push_chunks = {}
        if self.push_chunks_obstacle is None and self._reqs_need_save:
            num_scheduled = scheduler_output.num_scheduled_tokens or {}
            for req_id, block_id_groups, is_full_table in yield_req_data(
                scheduler_output
            ):
                req = self._reqs_need_save.get(req_id)
                if req is None:
                    continue
                if block_id_groups is not None:
                    (new_blocks,) = self.get_exchange_clipped_blocks(
                        block_id_groups, clip_ssm=False
                    )
                    if is_full_table:
                        self._allocated_blocks[req_id] = list(new_blocks)
                        self._blocks_listed[req_id] = 0
                    else:
                        self._allocated_blocks[req_id].extend(new_blocks)
                scheduled_tokens = num_scheduled[req_id]
                computed_after = req.num_computed_tokens + scheduled_tokens
                prompt_tokens = req.num_prompt_tokens
                total = -(-prompt_tokens // self.block_size)
                is_partial = computed_after < prompt_tokens
                if is_partial:
                    completed = computed_after // self.block_size
                elif self.block_size > self._alignment:
                    # Leave the single trailing block for upstream's final
                    # write (which always sends at least one block to carry the
                    # completion notification) so a large frame is not written
                    # twice back-to-back.
                    completed = max(total - 1, 0)
                else:
                    completed = total
                allocated = self._allocated_blocks[req_id]
                completed = min(completed, len(allocated))
                first = self._blocks_listed[req_id]
                if completed > first:
                    meta.push_chunks[req_id] = PushChunk(
                        first, list(allocated[first:completed]), total=total
                    )
                    self._blocks_listed[req_id] = completed
                if not is_partial:
                    self._reqs_need_save.pop(req_id, None)
        # Drop state for requests finished or aborted since the last step.
        self._blocks_listed = {
            request_id: listed
            for request_id, listed in self._blocks_listed.items()
            if request_id in self._reqs_need_save
        }
        self._allocated_blocks = {
            request_id: blocks
            for request_id, blocks in self._allocated_blocks.items()
            if request_id in self._reqs_need_save
        }
        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: "BlockIds",
    ) -> tuple[bool, dict[str, Any] | None]:
        """Ignore pre-aborted remote-prefill requests missing peer coordinates.

        vLLM's ``_with_kv_transfer_rejection_cleanup`` submits an
        ``abort_immediately`` request whenever a request with
        ``do_remote_prefill=True`` is rejected at admission (HTTP 400). If the
        rejected request lacked ``remote_engine_id`` / ``remote_request_id`` /
        ``remote_host`` / ``remote_port``, upstream's ``request_finished``
        still queues an empty recv entry that crashes ``build_connector_meta``
        with ``KeyError``. Drop those incomplete cleanup entries here.
        """
        params = request.kv_transfer_params
        if params and params.get("do_remote_prefill"):
            required = (
                "remote_engine_id",
                "remote_request_id",
                "remote_host",
                "remote_port",
            )
            if not all(params.get(key) for key in required):
                params["do_remote_prefill"] = False
                return False, None
        return super().request_finished(request, block_ids)


@dataclass
class _Push:
    """What the worker has sent of one prefilling request.

    Attributes
    ----------
    blocks
        The request's filled blocks so far, in prompt order.
    sent
        How many of the prompt's leading blocks are settled: written to the
        decode server, or held there already from its prefix cache.
    handles
        NIXL handles of the chunk writes not yet seen to end.
    timed_out
        Whether an earlier wait timed out with handles still in flight; once
        set, no further overlapping writes may start for this request.
    """

    blocks: list[int] = field(default_factory=list)
    sent: int = 0
    handles: list[Any] = field(default_factory=list)
    timed_out: bool = False


class ChunkedPushWorker(NixlPushConnectorWorker):
    """Writes each step's filled blocks to the decode server.

    Notes
    -----
    Every NIXL transfer starts on upstream's ``nixl-push-writer`` thread, and
    ``_pushes`` belongs to that thread. The engine thread hands a step's
    chunks over through upstream's ``_deferred_push_inbox``, whose items the
    writer passes to ``_do_start_push_kv``; a chunk travels as
    ``registration_data == {"chunk": PushChunk}``.

    The final write removes a request from ``_pushes``. A request that gets
    no final write is removed by a ``_FORGET`` item on the same inbox: one
    aborted before its prefill ended, or one whose blocks no decode server
    asked for before their lease ran out.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._pushes: dict[str, _Push] = {}

    def start_load_kv(self, metadata: NixlConnectorMetadata) -> None:
        """Hand this step's chunks to the writer thread.

        vLLM calls this after the step's forward (the prefill server loads no
        KV, so the step has no load to start before it), when the blocks the
        step fills hold their KV.
        """
        super().start_load_kv(metadata)
        chunks: dict[str, PushChunk] = getattr(metadata, "push_chunks", {})
        for request_id, chunk in chunks.items():
            self._deferred_push_inbox.put(
                (request_id, (chunk.blocks,), {"chunk": chunk})
            )
        # Requests aborted before their prefill ended.
        for request_id in metadata.reqs_not_processed:
            self._deferred_push_inbox.put((request_id, ((),), _FORGET))
        if chunks or metadata.reqs_not_processed:
            self._push_writer_wake.set()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Upstream's results; the writer thread forgets every request in
        ``finished_sending``.

        A request whose final write ended is forgotten already. This reaches
        the one whose lease ran out with no final write.
        """
        results = super().get_transfer_results()
        for request_id in results.finished_sending:
            self._deferred_push_inbox.put((request_id, ((),), _FORGET))
        if results.finished_sending:
            self._push_writer_wake.set()
        return results

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        chunk = registration_data.get("chunk")
        if chunk is not None:
            self._write_chunk(request_id, chunk)
        elif registration_data is _FORGET:
            self._forget(request_id)
        else:
            self._write_rest(request_id, local_block_ids, registration_data)

    def _forget(self, request_id: str) -> None:
        """Drop what ``_pushes`` holds of a request that gets no final write.

        Waits for the request's chunk writes, which releases their handles.
        """
        push = self._pushes.pop(request_id, None)
        if push is not None:
            self._drain_chunk_writes(request_id, push)

    def _write_chunk(self, request_id: str, chunk: PushChunk) -> None:
        """Write the request's unsent filled blocks, if the decode server is known.

        Without the decode server's registration, or while the connection to
        it is being set up, the blocks stay unsent and go with a later write.
        The registration may still wait in NIXL: the writer thread reads
        notifications only after the chunks it was woken for, so this reads
        them before it gives up on the registration.
        """
        push = self._pushes.setdefault(request_id, _Push())
        if chunk.first < len(push.blocks):
            # Preempted: drain any in-flight chunk writes before reusing the
            # same decode blocks so stale pre-preemption data cannot race with
            # recomputed KV.
            if self._drain_chunk_writes(request_id, push) == "timed_out":
                push.timed_out = True
            push.sent = 0
        push.blocks[chunk.first :] = chunk.blocks
        if push.timed_out:
            return

        registration = self._pop_matching_registration(request_id)
        if registration is None:
            self._read_notifs()
            registration = self._pop_matching_registration(request_id)
        if registration is None:
            return
        # Upstream's final write looks the registration up again.
        self._pending_d_registrations[registration["request_id"]] = registration
        engine_id = registration["decode_engine_id"]
        connecting = self._ensure_handshake(
            engine_id,
            registration["decode_host"],
            registration["decode_port"],
            registration["decode_tp_size"],
        )
        if connecting is not None:
            return

        # The decode server registered the blocks it lacks, the prompt's end;
        # it holds the first ``held`` blocks from its prefix cache.
        (decode_blocks,) = self._as_grouped_block_ids(registration["local_block_ids"])
        held = chunk.total - len(decode_blocks)
        start = max(push.sent, held)
        local = push.blocks[start:]
        if local:
            remote = decode_blocks[start - held : len(push.blocks) - held]
            push.handles.append(self._write_blocks(engine_id, local, remote))
        push.sent = len(push.blocks)

    def _read_notifs(self) -> None:
        """Route the NIXL notifications that arrived, as upstream's writer
        loop does at the end of each pass: registrations to
        ``_handle_push_reg_notif``, the rest to the engine thread.

        Only the writer thread reads notifications in push mode, and this
        runs on it.
        """
        for notifs in self.nixl_wrapper.get_new_notifs().values():
            for notif in notifs:
                if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                    self._handle_push_reg_notif(notif)
                else:
                    self._pending_completion_notifs.put(notif)

    def _write_rest(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        """Upstream's final write, cut down to the blocks no chunk write sent.

        The final write carries the "done" notification, so it starts only
        when every chunk write has ended, and it is never empty: upstream
        sends no notification for an empty write.
        """
        push = self._pushes.pop(request_id, None)
        if push is None:
            super()._do_start_push_kv(request_id, local_block_ids, registration_data)
            return
        status = self._drain_chunk_writes(request_id, push)
        if push.timed_out or status == "timed_out":
            # Stale chunk writes are still in flight (transferred to
            # _sending_transfers for release and marked failed). Do not start
            # an overlapping fallback write into the same destination blocks.
            return
        if status == "failed" or push.sent == 0:
            # Every chunk handle has ended cleanly: rewrite every block.
            super()._do_start_push_kv(request_id, local_block_ids, registration_data)
            return
        (blocks,) = self._as_grouped_block_ids(local_block_ids)
        (decode_blocks,) = self._as_grouped_block_ids(
            registration_data["local_block_ids"]
        )
        unsent = max(len(blocks) - push.sent, 1)
        # Upstream pairs the decode server's blocks with the end of this
        # server's, so its last ``unsent`` blocks select this server's last.
        rest = dict(registration_data, local_block_ids=(decode_blocks[-unsent:],))
        super()._do_start_push_kv(request_id, local_block_ids, rest)

    def _drain_chunk_writes(self, request_id: str, push: _Push) -> str:
        """Wait for the request's chunk writes to finish and release handles.

        Returns ``"ok"`` when every handle completed without error,
        ``"failed"`` when every handle ended cleanly and at least one failed,
        or ``"timed_out"`` when handles remained in flight past
        ``_CHUNK_WRITE_TIMEOUT_S`` (those handles are handed off to
        ``_sending_transfers`` and recorded in ``_send_failures`` so they are
        polled and released instead of leaked).
        """
        if not push.handles:
            return "ok"
        transfers = {request_id: list(push.handles)}
        push.handles.clear()
        succeeded = True
        deadline = time.perf_counter() + _CHUNK_WRITE_TIMEOUT_S
        while transfers:
            # The engine thread polls its own handles under this lock.
            with self._sending_transfers_lock:
                _, failed = self._pop_done_transfers(transfers)
            succeeded = succeeded and not failed
            if not transfers:
                break
            if time.perf_counter() > deadline:
                remaining = transfers.pop(request_id, [])
                logger.error(
                    "Chunk writes of request %s did not end within %.0f s "
                    "(%d handle(s) still in flight).",
                    request_id,
                    _CHUNK_WRITE_TIMEOUT_S,
                    len(remaining),
                )
                with self._sending_transfers_lock:
                    self._sending_transfers[request_id].extend(remaining)
                    self._send_failures.add(request_id)
                return "timed_out"
            time.sleep(0.0002)
        return "ok" if succeeded else "failed"

    def _write_blocks(self, engine_id: str, local: list[int], remote: list[int]) -> Any:
        """Start one WRITE of this server's blocks ``local`` into the decode
        server's blocks ``remote``, with no notification; returns its handle.

        The descriptors and handles are the ones upstream's ``_xfer_blocks``
        uses for a decode server of tensor-parallel size 1, which is what the
        TT registration accepts.
        """
        if self.transfer_topo is None:
            raise RuntimeError(
                "ChunkedPushWorker cannot write blocks before transfer_topo is "
                "initialized."
            )
        info = self.transfer_topo.get_engine_info(engine_id)
        # Pair k writes local region pairs.local[k] into the decode server's
        # region pairs.remote[k], at the blocks of cache group pairs.group[k].
        pairs = self._dst_pairs[engine_id]
        local_descs = self._compute_desc_ids(
            block_ids=(local,),
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=self.dst_region_num_blocks[self.engine_id],
            pairs=(pairs.local, pairs.group),
        )
        remote_descs = self._compute_desc_ids(
            block_ids=(remote,),
            dst_num_blocks=self.dst_num_blocks[engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=info.remote_physical_blocks_per_logical,
            region_num_blocks=self.dst_region_num_blocks[engine_id],
            pairs=(pairs.remote, pairs.group),
        )
        handle = self.nixl_wrapper.make_prepped_xfer(
            "WRITE",
            self.src_xfer_handles_by_block_size[info.remote_block_size],
            local_descs,
            self.dst_xfer_side_handles[engine_id][0],
            remote_descs,
        )
        self.nixl_wrapper.transfer(handle)
        self._engine_last_active[engine_id] = time.perf_counter()
        return handle
