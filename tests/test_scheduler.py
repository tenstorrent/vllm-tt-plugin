# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import inspect
from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.request import Request

from vllm_tt_plugin.scheduler import TTScheduler, TTSchedulingMode


def _running(is_prefill_chunk=False):
    """A stand-in for a running request, seen only through the fields TT reads."""
    return SimpleNamespace(is_prefill_chunk=is_prefill_chunk)


def _scheduler(*, running=(), waiting=0, skipped_waiting=0, mode):
    scheduler = TTScheduler.__new__(TTScheduler)
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.waiting = create_request_queue(scheduler.policy)
    for _ in range(waiting):
        scheduler.waiting.add_request(object())
    scheduler.skipped_waiting = create_request_queue(scheduler.policy)
    for _ in range(skipped_waiting):
        scheduler.skipped_waiting.add_request(object())
    scheduler.running = list(running)
    scheduler.hidden_decodes = []
    scheduler.held = set()
    scheduler.max_num_running_reqs = 8
    scheduler._forced_mode = mode
    return scheduler


def test_forced_prefill_does_not_fallback_to_decode_per_lane(monkeypatch):
    scheduler = _scheduler(
        running=[_running()], waiting=1, mode=TTSchedulingMode.PREFILL_ONLY
    )

    monkeypatch.setattr(scheduler, "_schedule_prefill_only", SchedulerOutput.make_empty)

    def fail_local_decode_fallback():
        raise AssertionError("forced prefill must remain coordinated across lanes")

    monkeypatch.setattr(scheduler, "_schedule_decode_only", fail_local_decode_fallback)

    output = scheduler.schedule()

    assert output.total_num_scheduled_tokens == 0


def test_forced_decode_hides_and_restores_skipped_waiting(monkeypatch):
    scheduler = _scheduler(
        running=[_running()], skipped_waiting=1, mode=TTSchedulingMode.DECODE_ONLY
    )

    saved_waiting = scheduler.waiting
    saved_skipped_waiting = scheduler.skipped_waiting
    skipped_request = scheduler.skipped_waiting.peek_request()
    visible_queues = []

    def fake_base_schedule(self, throttle_prefills=False):
        visible_queues.append((bool(self.waiting), bool(self.skipped_waiting)))
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert visible_queues == [(False, False)]
    assert scheduler.waiting is saved_waiting
    assert scheduler.skipped_waiting is saved_skipped_waiting
    assert scheduler.skipped_waiting.peek_request() is skipped_request


def test_running_continuation_alone_still_schedules_prefill(monkeypatch):
    # Nothing waiting; the only work is a partial prefill in `running`. Only a
    # prefill step can advance it, so DEFAULT mode must not pick decode.
    scheduler = _scheduler(
        running=[_running(is_prefill_chunk=True)], mode=TTSchedulingMode.DEFAULT
    )

    calls = []
    monkeypatch.setattr(
        scheduler,
        "_schedule_prefill_only",
        lambda: calls.append("prefill") or SchedulerOutput.make_empty(),
    )

    def fail_decode_fallback():
        raise AssertionError("a decode step cannot advance a partial prefill")

    monkeypatch.setattr(scheduler, "_schedule_decode_only", fail_decode_fallback)

    scheduler.schedule()

    assert calls == ["prefill"]


def test_prefill_only_hides_decodes_but_keeps_continuations(monkeypatch):
    continuation = _running(is_prefill_chunk=True)
    decode = _running()
    scheduler = _scheduler(
        running=[decode, continuation], waiting=1, mode=TTSchedulingMode.PREFILL_ONLY
    )
    seen = {}

    def fake_base_schedule(self, throttle_prefills=False):
        seen["running"] = list(self.running)
        seen["hidden_decodes"] = list(self.hidden_decodes)
        seen["max_num_running_reqs"] = self.max_num_running_reqs
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert seen["running"] == [continuation]
    # Visible to the prefix-cache lookup while hidden: they still hold rows.
    assert seen["hidden_decodes"] == [decode]
    assert scheduler.hidden_decodes == []
    # One slot is held by the hidden decode, so the waiting loop sees 8 - 1.
    assert seen["max_num_running_reqs"] == 7
    # Restored: the hidden decodes are appended back after the base pass.
    assert scheduler.running == [continuation, decode]
    assert scheduler.max_num_running_reqs == 8


def test_held_requests_sit_the_prefill_step_out_in_their_order(monkeypatch):
    scheduler = _scheduler(mode=TTSchedulingMode.PREFILL_ONLY)

    class _Waiting:  # hashable, as vLLM's Request (the queue removes by set)
        def __init__(self, request_id):
            self.request_id = request_id

    a, b, c = (_Waiting(x) for x in "abc")
    for request in (a, b, c):
        scheduler.waiting.add_request(request)
    scheduler.set_held({"a", "c"})
    seen = {}

    def fake_base_schedule(self, throttle_prefills=False):
        seen["waiting"] = list(self.waiting)
        self.waiting.pop_request()  # b is admitted
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert seen["waiting"] == [b]
    assert list(scheduler.waiting) == [a, c]


def test_a_lane_with_only_held_requests_has_no_prefill_to_do():
    scheduler = _scheduler(mode=TTSchedulingMode.DEFAULT)
    scheduler.waiting.add_request(SimpleNamespace(request_id="a"))
    assert scheduler.has_admissible_waiting()
    scheduler.set_held({"a"})
    assert not scheduler.has_admissible_waiting()
    assert not scheduler._has_pending_prefill()


@pytest.mark.parametrize(
    "mode", [TTSchedulingMode.DECODE_ONLY, TTSchedulingMode.DEFAULT]
)
def test_a_decode_step_hides_held_requests(monkeypatch, mode):
    """Held requests are waiting but not pending: a decode step with them in
    ``waiting`` must still hide the queue, or the base scheduler admits them
    next to the decodes (a mixed prefill + decode batch the device cannot run;
    the engine died of it on the Galaxy, 2026-11-24)."""
    scheduler = _scheduler(running=[_running()], mode=mode)
    scheduler.waiting.add_request(SimpleNamespace(request_id="held"))
    scheduler.set_held({"held"})
    seen = {}

    def fake_base_schedule(self, throttle_prefills=False):
        seen["waiting"] = list(self.waiting)
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert seen["waiting"] == []
    assert [r.request_id for r in scheduler.waiting] == ["held"]


def test_decode_only_hides_continuations_and_restores_them(monkeypatch):
    continuation = _running(is_prefill_chunk=True)
    decode = _running()
    scheduler = _scheduler(
        running=[decode, continuation], mode=TTSchedulingMode.DECODE_ONLY
    )
    seen = {}

    def fake_base_schedule(self, throttle_prefills=False):
        seen["running"] = list(self.running)
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert seen["running"] == [decode]
    assert scheduler.running == [decode, continuation]


def test_lane_records_stats_but_leaves_reporting_them_to_the_coordinator(monkeypatch):
    # A lane of TTLaneCoordinator (report_stats=False) must not report: the
    # base make_stats would drain its prefix-cache counters into an output the
    # coordinator then overwrites with the sum over all lanes.
    reported = SchedulerStats(num_running_reqs=1)
    monkeypatch.setattr(AsyncScheduler, "make_stats", lambda self, *a, **k: reported)
    lane = _scheduler(mode=TTSchedulingMode.DEFAULT)
    lane._report_stats = False
    standalone = _scheduler(mode=TTSchedulingMode.DEFAULT)
    standalone._report_stats = True

    assert lane.make_stats() is None
    assert standalone.make_stats() is reported


class _FakeKVCacheManager:
    """The parts of vLLM's KVCacheManager the prefix lookup uses. The fake
    cache hits every block up to ``max_cache_hit_length``, in whole blocks."""

    def __init__(self, block_size=64, enable_caching=True):
        self.enable_caching = enable_caching
        self.log_stats = True
        self.prefix_cache_stats = PrefixCacheStats()
        self.empty_kv_cache_blocks = "empty"
        self.searched_up_to: list[int] = []
        manager = self

        class Coordinator:
            def find_longest_cache_hit(self, block_hashes, max_cache_hit_length):
                manager.searched_up_to.append(max_cache_hit_length)
                hit = max_cache_hit_length // block_size * block_size
                return (["block"] * (hit // block_size),), hit

        self.coordinator = Coordinator()

    def get_computed_blocks(self, request):  # replaced by the hook
        raise AssertionError("the uncapped lookup must not run")

    def create_kv_cache_blocks(self, blocks):
        return blocks


def _lookup_request(num_tokens):
    return SimpleNamespace(
        num_tokens=num_tokens,
        block_hashes=[],
        skip_reading_prefix_cache=False,
        num_preemptions=0,
    )


def test_prefix_hit_limit_caps_the_lookup_and_the_reported_hit():
    scheduler = _scheduler(mode=TTSchedulingMode.DEFAULT)
    scheduler.kv_cache_manager = manager = _FakeKVCacheManager(block_size=64)
    scheduler.set_prefix_hit_limit(lambda request: 300)

    blocks, hit = manager.get_computed_blocks(_lookup_request(1000))

    # vLLM's own limit (num_tokens - 1) tightened to what the row holds, and
    # the hit kept to whole blocks.
    assert manager.searched_up_to == [300]
    assert hit == 256 and len(blocks[0]) == 4
    stats = manager.prefix_cache_stats
    assert (stats.requests, stats.queries, stats.hits) == (1, 1000, 256)


def test_prefix_hit_limit_keeps_vllms_last_token_rule():
    scheduler = _scheduler(mode=TTSchedulingMode.DEFAULT)
    scheduler.kv_cache_manager = manager = _FakeKVCacheManager()
    scheduler.set_prefix_hit_limit(lambda request: 10_000)

    manager.get_computed_blocks(_lookup_request(1000))

    assert manager.searched_up_to == [999]


def test_prefix_hit_limit_does_nothing_with_prefix_caching_off():
    scheduler = _scheduler(mode=TTSchedulingMode.DEFAULT)
    scheduler.kv_cache_manager = manager = _FakeKVCacheManager(enable_caching=False)
    asked = []
    scheduler.set_prefix_hit_limit(lambda request: asked.append(request) or 512)

    assert manager.get_computed_blocks(_lookup_request(1000)) == ("empty", 0)
    assert asked == [] and manager.searched_up_to == []


# The hook against vLLM's real KVCacheManager: set_prefix_hit_limit repeats
# KVCacheManager.get_computed_blocks with a tighter limit, so these fail when a
# vLLM upgrade changes that method, the internals it uses, or stops calling it.

_BLOCK = 16


def _real_kv_cache_manager():
    init_none_hash(sha256)
    spec = FullAttentionSpec(
        block_size=_BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    return KVCacheManager(
        config,
        max_model_len=1024,
        scheduler_block_size=_BLOCK,
        hash_block_size=_BLOCK,
        enable_caching=True,
        log_stats=True,
    )


def _real_request(req_id, tokens):
    return Request(
        request_id=req_id,
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(_BLOCK, sha256),
    )


def _cached_manager():
    """A real manager holding the KV blocks of a 100-token prompt (6 full
    blocks), and a request sharing those 100 tokens."""
    manager = _real_kv_cache_manager()
    first = _real_request("first", range(100))
    blocks, hit = manager.get_computed_blocks(first)
    manager.allocate_slots(first, 100, hit, blocks)
    return manager, _real_request("second", [*range(100), *[7] * 20])


def _stats(manager):
    stats = manager.prefix_cache_stats
    return stats.requests, stats.queries, stats.hits


def test_without_a_tighter_limit_the_hook_is_vllms_lookup():
    manager, request = _cached_manager()
    before = _stats(manager)
    vllm_blocks, vllm_hit = KVCacheManager.get_computed_blocks(manager, request)
    vllm_recorded = [b - a for a, b in zip(before, _stats(manager))]
    scheduler = _scheduler(mode=TTSchedulingMode.DEFAULT)
    scheduler.kv_cache_manager = manager
    scheduler.set_prefix_hit_limit(lambda request: 10_000)

    before = _stats(manager)
    blocks, hit = manager.get_computed_blocks(request)
    recorded = [b - a for a, b in zip(before, _stats(manager))]

    assert vllm_hit == 96 and vllm_recorded == [1, 120, 96]
    assert (hit, blocks.get_block_ids()) == (vllm_hit, vllm_blocks.get_block_ids())
    assert recorded == vllm_recorded


def test_the_hook_caps_a_real_hit_at_whole_blocks():
    manager, request = _cached_manager()
    scheduler = _scheduler(mode=TTSchedulingMode.DEFAULT)
    scheduler.kv_cache_manager = manager
    scheduler.set_prefix_hit_limit(lambda request: 50)

    blocks, hit = manager.get_computed_blocks(request)

    assert hit == 48 and len(blocks.get_block_ids()[0]) == 3


def test_vllms_scheduler_looks_requests_up_through_get_computed_blocks():
    """The hook only works while the scheduler calls this method by name."""
    assert "self.kv_cache_manager.get_computed_blocks(" in inspect.getsource(
        Scheduler.schedule
    )
