# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from collections.abc import Callable
from enum import Enum
from typing import cast

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, create_request_queue
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.request import Request

from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.spec_decode import merge_spec_decoding_stats

logger = init_tt_logger(__name__)


class TTSchedulingMode(Enum):
    DEFAULT = "default"
    DECODE_ONLY = "decode_only"
    PREFILL_ONLY = "prefill_only"

    @classmethod
    def from_prefill_intent(cls, prefill_intent: int) -> "TTSchedulingMode":
        if prefill_intent == 0:
            return cls.DECODE_ONLY
        if prefill_intent == 1:
            return cls.PREFILL_ONLY
        raise ValueError(f"Invalid TT scheduling intent: {prefill_intent}")


class TTScheduler(AsyncScheduler):
    """Scheduler for the TT (Tenstorrent) platform.

    TT constraints:
    - No mixed prefill+decode batches: each batch is either all-prefill
      or all-decode.
    - Token-chunked prefill is allowed: a long prefill may be split across
      steps. After a partial chunk the base scheduler keeps the request in
      ``running`` with ``is_prefill_chunk=True``; later prefill steps schedule
      the next chunk until the prompt is fully computed. Those continuations
      count as prefill work here, never as decodes.

    The base scheduler holds temporarily blocked prefill requests (e.g. while
    a structured-output grammar compiles) in ``skipped_waiting`` rather than
    ``waiting``. Its prefill loop revisits that queue and promotes requests
    whose dependency is ready. Decode-only scheduling must hide both queues so
    that the base scheduler cannot admit a prefill into a decode step.

    Inherits from AsyncScheduler to get num_output_placeholders support.
    TT uses this scheduler in both sync and async execution modes:
    - with async_scheduling=False, it behaves as the single TT scheduler
      without execution overlap
    - with async_scheduling=True, placeholders allow decode requests to be
      re-scheduled before update_from_output processes the previous step's
      results, enabling host/device overlap
    - under async scheduling a preempted request keeps the tokens it had
      already scheduled but not yet received, and needs no TT-side handling
      for them. Those tokens are valid: the forward that produced them ran to
      completion before the preempt freed any block, device submits form a
      strict queue, and every async op is forced to complete before the next
      prefill, so no later write can reach the KV they were computed against.
      The base class appends them on arrival and the resumed prefill replays
      them. ``Request.async_tokens_to_discard`` serves the wholesale
      ``reset_prefix_cache`` teardown only; wiring ordinary preemption into it
      drops valid tokens and silently truncates the response.

    Supports ``set_forced_mode`` for lane coordination:
    - ``TTSchedulingMode.DECODE_ONLY`` forces decode-only (even if waiting
      queue is non-empty).
    - ``TTSchedulingMode.PREFILL_ONLY`` forces prefill-only (and may return an
      empty batch when there is no pending prefill work).
    - ``TTSchedulingMode.DEFAULT`` uses the default policy: prefer prefill
      when pending prefill work exists, but fall back to decode-only if
      prefill cannot make progress and running decode requests exist.
    """

    waiting: RequestQueue
    running: list[Request]
    max_num_running_reqs: int

    def __init__(self, *args, report_stats: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self._forced_mode = TTSchedulingMode.DEFAULT
        # The running decode requests a prefill-only pass hides from
        # ``running`` while it runs (see ``rows_held_by``): they still hold
        # their device rows.
        self.hidden_decodes: list[Request] = []
        # Waiting requests the coordinator holds back from prefill steps for
        # now (``TTLaneCoordinator._update_holds``: their prefix is on a row
        # that frees soon). They stay in ``waiting``, in order, but a prefill
        # step does not admit them and they do not make the lane want one.
        self.held: set[str] = set()
        # A lane of ``TTLaneCoordinator`` records stats as usual (request
        # events, prefix-cache hits in its KV cache manager) but does not report
        # them: the coordinator adds up every lane's stats in its own
        # ``make_stats``. A lane reporting too would drain its prefix-cache
        # counters into an output the coordinator overwrites.
        self._report_stats = report_stats
        # A lane's speculative-decoding stats of its last update (draft and
        # accepted tokens per position), which the coordinator collects with
        # ``take_spec_decoding_stats`` since the lane reports no stats itself.
        self._spec_decoding_stats = None

    def make_stats(self, *args, **kwargs) -> SchedulerStats | None:
        if not self._report_stats:
            spec = args[0] if args else kwargs.get("spec_decoding_stats")
            if spec is not None:
                self._spec_decoding_stats = merge_spec_decoding_stats(
                    self._spec_decoding_stats, spec
                )
            return None
        return super().make_stats(*args, **kwargs)

    def take_spec_decoding_stats(self):
        """The speculative-decoding stats this lane recorded since the last
        call (None: no speculative step), for the coordinator's report."""
        spec, self._spec_decoding_stats = self._spec_decoding_stats, None
        return spec

    def set_prefix_hit_limit(self, limit: Callable[[Request], int]) -> None:
        """Cap each request's prefix-cache hit at ``limit(request)`` tokens.

        vLLM's KV cache manager finds a hit in any block the lane has cached,
        but a lane-DP model keeps its KV per device row: a block another row
        computed is not on the row the request lands on. ``limit`` returns how
        many leading tokens of the request the KV of the row it will get
        actually holds (``TTLaneCoordinator`` claims that row), so a hit is
        reported, and ``num_computed_tokens`` skipped, only where the model
        can really reuse the KV.

        vLLM's method takes no limit, so the hook repeats its body (vLLM 0.24)
        with a tighter ``max_cache_hit_length``. ``Scheduler.__init__`` builds
        the manager itself, with no factory to override, so the instance is
        patched rather than subclassed. tests/test_scheduler.py checks the hook
        against vLLM's real ``KVCacheManager`` (the same blocks, hit and stats
        without a tighter limit) and that the scheduler still looks requests up
        through ``get_computed_blocks``, so an upgrade that changes either
        fails there.
        """
        manager = self.kv_cache_manager

        def get_computed_blocks(request: Request) -> tuple[KVCacheBlocks, int]:
            # KVCacheManager.get_computed_blocks with a tighter
            # ``max_cache_hit_length``; ``find_longest_cache_hit`` keeps the
            # hit a whole number of blocks.
            if not manager.enable_caching or request.skip_reading_prefix_cache:
                return manager.empty_kv_cache_blocks, 0
            max_cache_hit_length = min(request.num_tokens - 1, limit(request))
            computed_blocks, num_computed_tokens = (
                manager.coordinator.find_longest_cache_hit(
                    request.block_hashes, max_cache_hit_length
                )
            )
            if manager.log_stats:
                assert manager.prefix_cache_stats is not None
                manager.prefix_cache_stats.record(
                    num_tokens=request.num_tokens,
                    num_hits=num_computed_tokens,
                    preempted=request.num_preemptions > 0,
                )
            return manager.create_kv_cache_blocks(computed_blocks), num_computed_tokens

        manager.get_computed_blocks = get_computed_blocks

    def set_forced_mode(self, mode: TTSchedulingMode) -> None:
        self._forced_mode = mode

    def set_held(self, request_ids: set[str]) -> None:
        self.held = set(request_ids)

    def has_admissible_waiting(self) -> bool:
        """Whether a waiting request (not held) or a ``skipped_waiting`` one
        could be admitted by a prefill step."""
        skipped = bool(getattr(self, "skipped_waiting", False))
        if not self.held:
            return bool(self.waiting) or skipped
        return any(r.request_id not in self.held for r in self.waiting) or skipped

    def _has_pending_prefill(self) -> bool:
        """Whether any request still needs prefill work.

        A request in ``skipped_waiting`` still needs a future prefill pass:
        that is where the base scheduler retries promotion after its dependency
        becomes ready. In decode-only mode this check also ensures both waiting
        queues are hidden from the base scheduler.

        A running ``is_prefill_chunk`` request is a partial prefill whose next
        chunk can only be scheduled by a prefill step.
        """
        return self.has_admissible_waiting() or any(
            request.is_prefill_chunk for request in self.running
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # NOTE: `throttle_prefills` accepted for interface compatibility with the base
        #        scheduler but unused - TT separates prefill/decode explicitly.
        has_pending_prefill = self._has_pending_prefill()
        # Held requests are waiting but not pending: the base scheduler, run
        # with a non-empty ``waiting``, would admit them into a decode step.
        # Any waiting request at all means decode goes through
        # ``_schedule_decode_only``, which hides the queues.
        has_waiting = bool(self.waiting) or bool(
            getattr(self, "skipped_waiting", False)
        )
        # A partial prefill occupies ``running`` but cannot produce a decode
        # token, so it must not make the decode fallback below look viable.
        has_running_decode = any(
            not request.is_prefill_chunk for request in self.running
        )
        mode = self._forced_mode

        if mode == TTSchedulingMode.PREFILL_ONLY:
            # Forced mode is shared by every lane. Return an empty prefill
            # result unchanged so the coordinator can decide whether all lanes
            # should fall back to decode together.
            result = self._schedule_prefill_only()
            return self._finalize_scheduler_output(result)
        if mode == TTSchedulingMode.DECODE_ONLY:
            if has_pending_prefill or has_waiting:
                # Hide the waiting queues and partial prefills so the base
                # scheduler cannot admit prefill work.
                result = self._schedule_decode_only()
                return self._finalize_scheduler_output(result)
            # No pending prefill: base scheduler naturally runs decode-only.
            result = super().schedule()
            return self._finalize_scheduler_output(result)

        # Default mode:
        # Prefer prefill whenever prefill work is pending, so new requests are
        # admitted and partial prefills advance.
        if has_pending_prefill:
            prefill_result = self._schedule_prefill_only()
            # If prefill cannot make progress (e.g. KV pressure), do not stall
            # decode. Fall back to decode-only so running requests can advance
            # and free capacity for a later prefill admission.
            if prefill_result.total_num_scheduled_tokens == 0 and has_running_decode:
                result = self._schedule_decode_only()
                return self._finalize_scheduler_output(result)
            return self._finalize_scheduler_output(prefill_result)

        # No pending prefill work in default mode: run decode-only, hiding the
        # held requests if any wait.
        result = self._schedule_decode_only() if has_waiting else super().schedule()
        return self._finalize_scheduler_output(result)

    def _finalize_scheduler_output(
        self, scheduler_output: SchedulerOutput
    ) -> SchedulerOutput:
        return scheduler_output

    def _schedule_prefill_only(self) -> SchedulerOutput:
        """Schedule prefill work: waiting requests and partial continuations.

        Temporarily hides the running *decode* requests so the base scheduler's
        running loop only advances partial prefills, and its waiting loop
        admits new ones.  Adjusts max_num_running_reqs so the waiting loop
        respects the true capacity with the decodes hidden.  The hidden
        decodes stay visible as ``hidden_decodes`` meanwhile: a prefix-cache
        lookup in the waiting loop must not take the row of a request that is
        still decoding.
        """
        pure_decodes = [r for r in self.running if not r.is_prefill_chunk]
        partial_prefills = [r for r in self.running if r.is_prefill_chunk]
        # Held requests sit this step out: out of ``waiting`` while the base
        # scheduler admits, then back at its front in their order.
        held = (
            [r for r in self.waiting if r.request_id in self.held] if self.held else []
        )
        if held:
            self.waiting.remove_requests(held)

        saved_max = self.max_num_running_reqs
        self.running = cast(list[Request], partial_prefills)
        self.hidden_decodes = pure_decodes
        self.max_num_running_reqs = max(0, saved_max - len(pure_decodes))
        try:
            result = super().schedule()
        finally:
            self.running.extend(pure_decodes)
            self.hidden_decodes = []
            self.max_num_running_reqs = saved_max
            # One by one from the back: an FCFS queue's prepend_requests reverses.
            for request in reversed(held):
                self.waiting.prepend_request(request)
        return result

    def _schedule_decode_only(self) -> SchedulerOutput:
        """Schedule only running decode requests.

        Temporarily hides both the ``waiting`` and ``skipped_waiting`` queues
        so the base scheduler's waiting loop is a no-op and cannot promote a
        grammar-ready structured-output request into this decode step, and
        hides partial prefills so their next chunk is not scheduled into it
        either.  Any requests that get preempted during decode scheduling are
        merged back into the original queues afterwards.
        """
        partial_prefills = [r for r in self.running if r.is_prefill_chunk]

        saved_waiting = self.waiting
        saved_skipped = getattr(self, "skipped_waiting", None)
        self.waiting = create_request_queue(self.policy)
        if saved_skipped is not None:
            self.skipped_waiting = create_request_queue(self.policy)
        if partial_prefills:
            self.running = [r for r in self.running if not r.is_prefill_chunk]
        try:
            result = super().schedule()
        finally:
            if self.waiting:
                saved_waiting.prepend_requests(self.waiting)
            if saved_skipped is not None:
                if self.skipped_waiting:
                    saved_skipped.prepend_requests(self.skipped_waiting)
                self.skipped_waiting = saved_skipped
            self.waiting = saved_waiting
            if partial_prefills:
                self.running.extend(partial_prefills)
        return result
