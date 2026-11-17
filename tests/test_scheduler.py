# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from types import SimpleNamespace

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats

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
