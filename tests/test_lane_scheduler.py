# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Unit tests for the single-process lane-DP coordinator.

The coordinator is exercised over lightweight fake lane schedulers: a real
``TTScheduler`` needs a device KV cache config, but the coordinator only relies
on a small surface of each lane (``waiting`` / ``skipped_waiting`` / ``running``
length, forced-mode scheduling, and ``update_from_output``).
"""

import itertools
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.outputs import ModelRunnerOutput

from vllm_tt_plugin import lane_scheduler
from vllm_tt_plugin.lane_scheduler import (
    GATHER_FRONTEND_IDLE_S,
    GATHER_FRONTEND_MAX_S,
    GATHER_MAX_S,
    GATHER_QUIET_S,
    GATHER_SINGLETON_S,
    TTLaneCoordinator,
    TTStepPlan,
    _LaneStepState,
    _set_tt_step_state,
    common_prefix_length,
    frontend_load_reader,
    gather_frontend_idle_s,
    gather_frontend_max_s,
    get_tt_step_plan,
    is_row_split_prefill,
    mark_row_split_prefill,
    merge_lane_scheduler_outputs,
    sum_prefix_cache_stats,
)
from vllm_tt_plugin.scheduler import TTSchedulingMode

# Fake running requests: unique ids across lanes, OSL 128 (the M0 harness).
_fake_request_ids = itertools.count()
FAKE_MAX_TOKENS = 128
FAKE_PROMPT_TOKENS = 1024


@pytest.fixture(autouse=True)
def _no_gather(monkeypatch):
    """Gather (``TTLaneCoordinator._gather``) off: the tests below add requests
    and schedule them at once, which would gather. The gather tests turn it
    back on with ``uses_gather``."""
    monkeypatch.setattr(lane_scheduler, "GATHER_QUIET_S", 0.0)


@pytest.fixture
def real_gather(monkeypatch):
    monkeypatch.setattr(lane_scheduler, "GATHER_QUIET_S", GATHER_QUIET_S)


uses_gather = pytest.mark.usefixtures("real_gather")


class FakeLane:
    """Minimal stand-in for a per-lane ``TTScheduler``.

    Prefill always schedules zero tokens here (simulating "no full prefill fits"
    under KV pressure); decode schedules one token per running request. Pending
    finished IDs are emitted on the first ``schedule`` call and then drained, so
    tests can assert the coordinator carries them across a prefill->decode
    fallback.
    """

    def __init__(
        self,
        waiting=0,
        running=0,
        skipped_waiting=0,
        partial_prefills=0,
        pending_finished=(),
        remaining=None,
        inflight_prefills=0,
    ):
        """remaining: tokens each running decode has left to its max_tokens
        (one per running request; default: an OSL-128 request right after
        its prefill). partial_prefills: prompts half scheduled. inflight_prefills:
        prompts fully scheduled whose prefill is in flight, still flagged
        is_prefill_chunk (async scheduling's placeholder)."""
        self.waiting = [object()] * waiting
        self.skipped_waiting = [object()] * skipped_waiting
        if remaining is None:
            remaining = [FAKE_MAX_TOKENS - 1] * running
        assert len(remaining) == running
        self.running = [
            SimpleNamespace(
                request_id=f"fake-{next(_fake_request_ids)}",
                is_prefill_chunk=False,
                max_tokens=FAKE_MAX_TOKENS,
                num_output_tokens=FAKE_MAX_TOKENS - left,
                num_prompt_tokens=FAKE_PROMPT_TOKENS,
                num_computed_tokens=FAKE_PROMPT_TOKENS + FAKE_MAX_TOKENS - left,
            )
            for left in remaining
        ]
        self.running += [
            SimpleNamespace(
                request_id=f"fake-{next(_fake_request_ids)}",
                is_prefill_chunk=True,
                max_tokens=FAKE_MAX_TOKENS,
                num_output_tokens=0,
                num_prompt_tokens=FAKE_PROMPT_TOKENS,
                num_computed_tokens=FAKE_PROMPT_TOKENS // 2,
            )
            for _ in range(partial_prefills)
        ]
        self.running += [
            SimpleNamespace(
                request_id=f"fake-{next(_fake_request_ids)}",
                is_prefill_chunk=True,
                max_tokens=FAKE_MAX_TOKENS,
                num_output_tokens=0,
                num_prompt_tokens=FAKE_PROMPT_TOKENS,
                num_computed_tokens=FAKE_PROMPT_TOKENS,
            )
            for _ in range(inflight_prefills)
        ]
        self._pending_finished = set(pending_finished)
        self._mode = TTSchedulingMode.DEFAULT
        self.scheduled_modes: list[TTSchedulingMode] = []
        self.update_calls: list[SchedulerOutput] = []
        self._eco: dict[int, EngineCoreOutputs] = {}

    def set_forced_mode(self, mode):
        self._mode = mode

    held: set = set()

    def set_held(self, request_ids):
        self.held = set(request_ids)

    def has_admissible_waiting(self):
        return any(
            getattr(r, "request_id", None) not in self.held for r in self.waiting
        ) or bool(self.skipped_waiting)

    def schedule(self):
        self.scheduled_modes.append(self._mode)
        finished = self._pending_finished
        self._pending_finished = set()
        out = SchedulerOutput.make_empty()
        out.finished_req_ids = set(finished)
        pure_decodes = [r for r in self.running if not r.is_prefill_chunk]
        if self._mode == TTSchedulingMode.DECODE_ONLY and pure_decodes:
            out.num_scheduled_tokens = {f"dec-{id(self)}": len(pure_decodes)}
            out.total_num_scheduled_tokens = len(pure_decodes)
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        self.update_calls.append(scheduler_output)
        return self._eco

    def get_request_counts(self):
        return len(self.running), len(self.waiting) + len(self.skipped_waiting)


def _make_coordinator(lanes, *, per_lane_max=32, log_stats=False):
    coordinator = TTLaneCoordinator.__new__(TTLaneCoordinator)
    coordinator.lanes = lanes
    coordinator.num_lanes = len(lanes)
    coordinator._per_lane_max = per_lane_max
    coordinator._block_size = 128
    coordinator.log_stats = log_stats
    coordinator.structured_output_manager = None
    coordinator.connector = None
    coordinator._req_to_lane = {}
    coordinator._req_to_row = {}
    coordinator._free_slots_by_lane = [
        list(range(per_lane_max)) for _ in range(len(lanes))
    ]
    # Prefix caching per row is off unless a test turns it on.
    coordinator._row_local_kv_cache = False
    coordinator._row_kv = {}
    coordinator._prefill_step = 0
    coordinator._row_step = {}
    coordinator._claimed_rows = {}
    coordinator._affine_rows = {}
    # Each freed slot refills at once unless a test sets a RefillPolicy.
    coordinator._refill = None
    coordinator._hold_since = {}
    coordinator._hold_expired = set()
    coordinator._now = lambda: 0.0
    coordinator._gather_singleton_s = GATHER_SINGLETON_S
    coordinator._last_busy = None
    coordinator._last_wave_singleton = False
    coordinator._row_used = {}
    coordinator._row_tick = 0
    coordinator._split_rows = set()
    coordinator._arrived = {}
    coordinator._gathering = False
    # The API server's count of requests in flight: none unless a test gives one.
    coordinator._frontend = None
    coordinator._gather_frontend_max_s = GATHER_FRONTEND_MAX_S
    coordinator._gather_frontend_idle_s = GATHER_FRONTEND_IDLE_S
    coordinator._frontend_wait_since = None
    coordinator._arrivals_total = 0
    coordinator._last_arrival = 0.0
    coordinator._frontend_missing = 0
    coordinator._frontend_offset = 0
    return coordinator


def _scheduled_output(req_ids):
    out = SchedulerOutput.make_empty()
    out.num_scheduled_tokens = {req_id: 1 for req_id in req_ids}
    out.total_num_scheduled_tokens = len(req_ids)
    return out


def _preempting_output(preempted, scheduled=()):
    out = _scheduled_output(scheduled)
    out.preempted_req_ids = set(preempted)
    return out


def test_negotiate_prefill_when_any_lane_wants_prefill():
    # Lane 1 has a queued request and nothing running -> wants prefill.
    coordinator = _make_coordinator([FakeLane(running=2), FakeLane(waiting=1)])
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_negotiate_decode_when_no_lane_wants_prefill():
    coordinator = _make_coordinator([FakeLane(running=2), FakeLane(running=1)])
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY


def test_negotiate_prefill_when_lane_has_only_grammar_blocked_request():
    # Lane 1's only pending work is a grammar-blocked structured-output request
    # held in skipped_waiting (waiting is empty). It must still force prefill so
    # the base scheduler can revisit and promote it after the grammar is ready.
    coordinator = _make_coordinator([FakeLane(running=2), FakeLane(skipped_waiting=1)])
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_negotiate_prefill_for_running_continuation_at_lane_capacity():
    # The lane's only work is a partial prefill occupying its one slot: nothing
    # waiting and no spare capacity, yet only a prefill step can advance it.
    coordinator = _make_coordinator([FakeLane(partial_prefills=1)], per_lane_max=1)

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_idle_step_propagates_finished_req_ids():
    # No lane has work, but one lane still has a finished request to report.
    lanes = [FakeLane(pending_finished={"done-0"}), FakeLane()]
    coordinator = _make_coordinator(lanes)

    output = coordinator.schedule()

    assert output.total_num_scheduled_tokens == 0
    assert output.finished_req_ids == {"done-0"}
    # No lane wanted prefill, so the step is decode-only.
    assert get_tt_step_plan(output).is_decode is True
    # Every lane is scheduled (so each drains its own finished set).
    assert lanes[0].scheduled_modes == [TTSchedulingMode.DECODE_ONLY]
    assert lanes[1].scheduled_modes == [TTSchedulingMode.DECODE_ONLY]


def test_decode_fallback_when_forced_prefill_schedules_nothing():
    # Lane 0 has running decodes (and a finished req to report); lane 1 has a
    # queued request that forces prefill. Prefill schedules nothing, so the
    # coordinator must fall back to decode to make progress.
    lane0 = FakeLane(running=2, pending_finished={"done-0"})
    lane1 = FakeLane(waiting=1)
    coordinator = _make_coordinator([lane0, lane1])

    output = coordinator.schedule()

    # Fell back to decode: lane 0's two decodes are scheduled.
    assert output.total_num_scheduled_tokens == 2
    assert get_tt_step_plan(output).is_decode is True
    # Finished IDs drained during the discarded prefill pass are carried over.
    assert output.finished_req_ids == {"done-0"}
    # Lane 0 was scheduled once for prefill, then again for the decode fallback.
    assert lane0.scheduled_modes == [
        TTSchedulingMode.PREFILL_ONLY,
        TTSchedulingMode.DECODE_ONLY,
    ]


def test_no_fallback_when_no_running_requests():
    # Forced prefill schedules nothing and there are no running decodes
    # anywhere: nothing to fall back to, so the step stays prefill (empty).
    lane0 = FakeLane(waiting=1)
    lane1 = FakeLane(waiting=1)
    coordinator = _make_coordinator([lane0, lane1])

    output = coordinator.schedule()

    assert output.total_num_scheduled_tokens == 0
    assert get_tt_step_plan(output).is_decode is False
    # Only the prefill pass ran (no decode fallback).
    assert lane0.scheduled_modes == [TTSchedulingMode.PREFILL_ONLY]


def test_no_decode_fallback_when_only_continuations_are_running():
    # The only running request is a partial prefill. A decode step cannot
    # advance it, so falling back to decode would just burn a step.
    lane = FakeLane(partial_prefills=1)
    coordinator = _make_coordinator([lane])

    output = coordinator.schedule()

    assert output.total_num_scheduled_tokens == 0
    assert get_tt_step_plan(output).is_decode is False
    assert lane.scheduled_modes == [TTSchedulingMode.PREFILL_ONLY]


def test_preemption_in_a_discarded_prefill_pass_is_carried_to_the_decode_step():
    # A prefill pass keeps partial prefills in ``running``, so its running loop
    # can preempt one -- and that preemption stands even when the pass's
    # schedule is thrown away for the decode fallback, because
    # ``_preempt_request`` already freed the KV. Dropping the report would
    # leave the row claimed by a request the lane has put back in its queue.
    lane = FakeLane(running=1, partial_prefills=1)
    coordinator = _make_coordinator([lane], per_lane_max=2)
    coordinator._req_to_lane = {"p": 0}
    coordinator._assign_slot("p", 0)
    lane_schedule = lane.schedule

    def _schedule():
        out = lane_schedule()
        if lane.scheduled_modes[-1] == TTSchedulingMode.PREFILL_ONLY:
            out.preempted_req_ids = {"p"}
        return out

    lane.schedule = _schedule

    output = coordinator.schedule()

    assert lane.scheduled_modes == [
        TTSchedulingMode.PREFILL_ONLY,
        TTSchedulingMode.DECODE_ONLY,
    ]
    assert output.preempted_req_ids == {"p"}
    assert "p" not in coordinator._req_to_row
    assert "p" not in get_tt_step_plan(output).req_id_to_row


def test_update_from_output_routes_and_merges_per_lane():
    lane0 = FakeLane()
    lane1 = FakeLane()
    lane0._eco = {0: EngineCoreOutputs(outputs=["a"])}
    lane1._eco = {0: EngineCoreOutputs(outputs=["b"], finished_requests={"x"})}
    coordinator = _make_coordinator([lane0, lane1])
    scheduler_output = coordinator.schedule()

    merged = coordinator.update_from_output(scheduler_output, model_runner_output=None)

    # Each lane received its own SchedulerOutput.
    assert lane0.update_calls == [scheduler_output._tt_step_state.lane_outputs[0]]
    assert lane1.update_calls == [scheduler_output._tt_step_state.lane_outputs[1]]
    # Per-client outputs concatenated and finished sets unioned.
    assert merged[0].outputs == ["a", "b"]
    assert merged[0].finished_requests == {"x"}
    # Stats disabled -> none attached.
    assert merged[0].scheduler_stats is None


class FakeKVCacheManager:
    """A lane's KV cache manager as ``make_stats`` reads it: usage, and the
    prefix-cache stats since the last report (drained on each read, as vLLM's)."""

    def __init__(self, usage=0.0, prefix_cache_stats=None):
        self.usage = usage
        self._pending = prefix_cache_stats

    def make_prefix_cache_stats(self):
        stats, self._pending = self._pending, PrefixCacheStats()
        return stats


def _prefix_stats(requests, queries, hits, **kwargs):
    stats = PrefixCacheStats(**kwargs)
    stats.requests, stats.queries, stats.hits = requests, queries, hits
    return stats


def test_make_stats_adds_up_the_lanes_prefix_cache_stats():
    lanes = [FakeLane(running=1), FakeLane(waiting=2), FakeLane()]
    lanes[0].kv_cache_manager = FakeKVCacheManager(0.5, _prefix_stats(1, 1000, 896))
    lanes[1].kv_cache_manager = FakeKVCacheManager(
        0.25, _prefix_stats(2, 3000, 0, preempted_requests=1, preempted_queries=500)
    )
    lanes[2].kv_cache_manager = FakeKVCacheManager(0.0, None)  # stats off
    coordinator = _make_coordinator(lanes, log_stats=True)

    stats = coordinator.make_stats()

    prefix = stats.prefix_cache_stats
    assert (prefix.requests, prefix.queries, prefix.hits) == (3, 4000, 896)
    assert (prefix.preempted_requests, prefix.preempted_queries) == (1, 500)
    assert prefix.reset is False
    assert stats.kv_cache_usage == 0.25
    # Each report covers only what the lanes counted since the previous one.
    again = coordinator.make_stats().prefix_cache_stats
    assert (again.requests, again.queries, again.hits) == (0, 0, 0)


def test_prefix_cache_reset_in_any_lane_is_reported():
    stats = sum_prefix_cache_stats(
        [PrefixCacheStats(), PrefixCacheStats(reset=True), None]
    )
    assert stats.reset is True


def test_update_from_output_attaches_the_summed_prefix_cache_stats():
    lanes = [FakeLane(), FakeLane()]
    lanes[0].kv_cache_manager = FakeKVCacheManager(0.0, _prefix_stats(1, 640, 512))
    lanes[1].kv_cache_manager = FakeKVCacheManager(0.0, _prefix_stats(1, 640, 0))
    coordinator = _make_coordinator(lanes, log_stats=True)

    merged = coordinator.update_from_output(coordinator.schedule(), None)

    prefix = merged[0].scheduler_stats.prefix_cache_stats
    assert (prefix.requests, prefix.queries, prefix.hits) == (2, 1280, 512)


def test_update_from_output_no_metadata_returns_empty():
    coordinator = _make_coordinator([FakeLane(), FakeLane()])
    assert coordinator.update_from_output(SchedulerOutput.make_empty(), None) == {}


# --------------------------------------------------------------------------
# merge_lane_scheduler_outputs (per-field stitching of non-empty lane outputs)
# --------------------------------------------------------------------------


def test_merge_combines_nonempty_lane_outputs():
    # Two lanes each scheduling a cached (decode) request, plus new requests,
    # preemption/invalid-spec reported by only one lane, and per-lane common
    # prefix block counts.
    lane0 = SchedulerOutput.make_empty()
    lane0.scheduled_new_reqs = ["new-a"]
    lane0.scheduled_cached_reqs = CachedRequestData(
        req_ids=["a"],
        resumed_req_ids={"a"},
        new_token_ids=[[11]],
        all_token_ids={"a": [1, 11]},
        new_block_ids=[([0],)],
        num_computed_tokens=[1],
        num_output_tokens=[1],
    )
    lane0.num_scheduled_tokens = {"a": 1}
    lane0.total_num_scheduled_tokens = 1
    lane0.num_common_prefix_blocks = [2, 1]
    lane0.finished_req_ids = {"fin-0"}
    lane0.free_encoder_mm_hashes = ["h0"]
    lane0.preempted_req_ids = {"pre-0"}
    lane0.num_invalid_spec_tokens = {"a": 3}

    lane1 = SchedulerOutput.make_empty()
    lane1.scheduled_new_reqs = ["new-b", "new-c"]
    lane1.scheduled_cached_reqs = CachedRequestData(
        req_ids=["b"],
        resumed_req_ids=set(),
        new_token_ids=[[22]],
        all_token_ids={"b": [2, 22]},
        new_block_ids=[([0],)],
        num_computed_tokens=[5],
        num_output_tokens=[2],
    )
    lane1.num_scheduled_tokens = {"b": 1}
    lane1.total_num_scheduled_tokens = 1
    lane1.num_common_prefix_blocks = [1, 3]
    lane1.finished_req_ids = {"fin-1"}
    lane1.free_encoder_mm_hashes = ["h1"]
    # lane1 reports no preemption and no invalid spec tokens.

    merged = merge_lane_scheduler_outputs([lane0, lane1])

    # New requests concatenated in lane order.
    assert merged.scheduled_new_reqs == ["new-a", "new-b", "new-c"]
    # Cached struct-of-arrays concatenated field-by-field in lane order.
    c = merged.scheduled_cached_reqs
    assert c.req_ids == ["a", "b"]
    assert c.new_token_ids == [[11], [22]]
    assert c.new_block_ids == [([0],), ([0],)]
    assert c.num_computed_tokens == [1, 5]
    assert c.num_output_tokens == [1, 2]
    assert c.all_token_ids == {"a": [1, 11], "b": [2, 22]}
    assert c.resumed_req_ids == {"a"}
    # Scheduled-token dicts merged; total recomputed from the merged dict.
    assert merged.num_scheduled_tokens == {"a": 1, "b": 1}
    assert merged.total_num_scheduled_tokens == 2
    # Elementwise max across the (equal-length) per-lane prefix-block lists.
    assert merged.num_common_prefix_blocks == [2, 3]
    # Finished unioned, free-encoder hashes extended.
    assert merged.finished_req_ids == {"fin-0", "fin-1"}
    assert merged.free_encoder_mm_hashes == ["h0", "h1"]
    # Optional fields reported by exactly one lane survive the merge.
    assert merged.preempted_req_ids == {"pre-0"}
    assert merged.num_invalid_spec_tokens == {"a": 3}


def test_merge_preserves_none_for_absent_optional_fields():
    # No lane reports preemption or invalid spec tokens: the merged output keeps
    # None (the base output's "absent" representation), not an empty set/dict.
    lane0 = SchedulerOutput.make_empty()
    lane0.num_scheduled_tokens = {"a": 1}
    lane0.total_num_scheduled_tokens = 1
    lane1 = SchedulerOutput.make_empty()

    merged = merge_lane_scheduler_outputs([lane0, lane1])

    assert merged.preempted_req_ids is None
    assert merged.num_invalid_spec_tokens is None


def test_merge_raises_on_mismatched_common_prefix_block_counts():
    # Lanes share one kv_cache_config, so their num_common_prefix_blocks lists
    # must be equal length (one entry per KV cache group). A mismatch is an
    # upstream bug; the merge must raise, not silently drop the extra groups.
    lane0 = SchedulerOutput.make_empty()
    lane0.num_common_prefix_blocks = [2, 1]
    lane1 = SchedulerOutput.make_empty()
    lane1.num_common_prefix_blocks = [1, 3, 5]

    try:
        merge_lane_scheduler_outputs([lane0, lane1])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on mismatched group counts")


def test_schedule_attaches_runner_step_plan_with_stable_rows():
    lane0 = FakeLane()
    lane1 = FakeLane()
    coordinator = _make_coordinator([lane0, lane1], per_lane_max=4)
    lane0.schedule = lambda: _scheduled_output(["a", "b"])
    lane1.schedule = lambda: _scheduled_output(["c"])
    coordinator._req_to_lane = {"a": 0, "b": 0, "c": 1}
    coordinator._assign_slot("a", 0)
    coordinator._assign_slot("b", 0)
    coordinator._assign_slot("c", 1)

    output = coordinator.schedule()
    plan = get_tt_step_plan(output)

    assert isinstance(plan, TTStepPlan)
    assert plan.is_decode is True
    assert plan.scheduled_rows == (0, 1, 4)
    assert plan.scheduled_req_ids == ("a", "b", "c")
    assert plan.input_rows == tuple(range(8))
    assert plan.batch_size_per_dp == (4, 4)
    assert plan.prefill_empty_slots is None
    assert plan.prefill_occupied_slots is None


def test_prefill_step_plan_exposes_empty_slots_without_lane_metadata():
    lane0 = FakeLane()
    lane1 = FakeLane(waiting=1)
    coordinator = _make_coordinator([lane0, lane1], per_lane_max=4)
    lane0.schedule = SchedulerOutput.make_empty
    lane1.schedule = lambda: _scheduled_output(["a"])
    coordinator._req_to_lane = {"a": 1}

    output = coordinator.schedule()
    plan = get_tt_step_plan(output)

    assert isinstance(plan, TTStepPlan)
    assert plan.is_decode is False
    assert plan.scheduled_rows == (4,)
    assert plan.scheduled_req_ids == ("a",)
    assert plan.input_rows == (4,)
    assert plan.batch_size_per_dp == (0, 1)
    assert plan.prefill_empty_slots == (4,)
    assert plan.prefill_occupied_slots == ()


def test_prefill_step_plan_lists_the_rows_other_live_requests_hold():
    # "b" decodes in lane 0 but is not scheduled in this prefill step; "a" is
    # prefilled in lane 1. Only b's row is occupied: a's own row is not.
    lane0 = FakeLane()
    lane1 = FakeLane(waiting=1)
    coordinator = _make_coordinator([lane0, lane1], per_lane_max=4)
    lane0.schedule = SchedulerOutput.make_empty
    lane1.schedule = lambda: _scheduled_output(["a"])
    coordinator._req_to_lane = {"a": 1, "b": 0}
    coordinator._assign_slot("b", 0)

    plan = get_tt_step_plan(coordinator.schedule())

    assert plan.is_decode is False
    assert plan.prefill_empty_slots == (4,)
    assert plan.prefill_occupied_slots == (0,)


def test_preempted_request_releases_its_row_to_its_lane():
    # Lane 0 is full (capacity 2) with "a" and "b", then preempts "a" under KV
    # pressure while decoding "b". The preempted request is neither finished nor
    # resumed, so without an explicit release it would hold row 0 until it
    # resumes -- yet its running slot is already back, so the lane can admit a
    # replacement. Under --scheduling-policy priority a higher-priority arrival
    # is admitted ahead of the preempted request and hits the empty free list.
    lane0 = FakeLane(running=2)
    coordinator = _make_coordinator([lane0, FakeLane()], per_lane_max=2)
    coordinator._req_to_lane = {"a": 0, "b": 0}
    assert coordinator._assign_slot("a", 0) == 0
    assert coordinator._assign_slot("b", 0) == 1

    lane0.schedule = lambda: _preempting_output(["a"], scheduled=["b"])
    coordinator.schedule()

    assert "a" not in coordinator._req_to_row
    assert coordinator._free_slots_by_lane[0] == [0]
    # The lane binding survives: the request resumes in the lane whose KV cache
    # manager and queues still hold it.
    assert coordinator._req_to_lane["a"] == 0

    # The freed row is handed to the newcomer instead of raising "no free slot".
    lane0.schedule = lambda: _scheduled_output(["c"])
    coordinator._req_to_lane["c"] = 0
    plan = get_tt_step_plan(coordinator.schedule())

    assert plan.req_id_to_row["c"] == 0
    assert "a" not in plan.req_id_to_row


def test_preempted_and_finished_in_one_step_frees_the_row_once():
    # A preempted request aborted in the same step is in both sets. The row must
    # come back exactly once, or the lane's free list would hand it out twice.
    lane0 = FakeLane(running=1)
    coordinator = _make_coordinator([lane0, FakeLane()], per_lane_max=2)
    coordinator._req_to_lane = {"a": 0}
    coordinator._assign_slot("a", 0)

    def _schedule():
        out = _preempting_output(["a"])
        out.finished_req_ids = {"a"}
        return out

    lane0.schedule = _schedule
    coordinator.schedule()

    assert coordinator._free_slots_by_lane[0] == [0, 1]
    assert coordinator._req_to_lane == {}


def test_per_lane_vllm_config_uses_per_lane_max_num_seqs():
    # Lanes must be constructed from a config whose max_num_seqs is the
    # *per-lane* cap, so the base scheduler derives max_num_running_reqs ==
    # per_lane at __init__ (Scheduler.__init__:
    # self.max_num_running_reqs = scheduler_config.max_num_seqs). Without this,
    # four lanes built from the global cap (32) would each believe they may run
    # the whole global batch, letting their combined running set reach 128 and
    # overflow the runner's merged persistent batch (req_index >= max_num_reqs).
    coordinator = TTLaneCoordinator.__new__(TTLaneCoordinator)
    coordinator._per_lane_max = 8
    global_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=32))

    per_lane_config = coordinator._build_per_lane_vllm_config(global_config)

    # The lanes' config carries the per-lane cap...
    assert per_lane_config.scheduler_config.max_num_seqs == 8
    # ...while the shared global config the coordinator/runner read for KV and
    # model sizing is left untouched (copied, not aliased/mutated).
    assert global_config.scheduler_config.max_num_seqs == 32
    assert per_lane_config.scheduler_config is not global_config.scheduler_config


# --------------------------------------------------------------------------
# Prefix caching for a model whose KV is per row (has_row_local_kv_cache)
# --------------------------------------------------------------------------


def _request(req_id, tokens, num_computed=0, prompt=None):
    prompt = list(tokens) if prompt is None else prompt
    return SimpleNamespace(
        request_id=req_id,
        all_token_ids=list(tokens),
        prompt_token_ids=prompt,
        num_prompt_tokens=len(prompt),
        num_computed_tokens=num_computed,
    )


def _row_local_coordinator(lanes, per_lane_max):
    coordinator = _make_coordinator(lanes, per_lane_max=per_lane_max)
    coordinator._row_local_kv_cache = True
    return coordinator


PREFIX = list(range(1000, 1512))


def test_common_prefix_length():
    long = list(range(5000))
    assert common_prefix_length(long, long, 5000) == 5000
    assert common_prefix_length(long, long, 3000) == 3000  # the limit
    assert common_prefix_length(long, long[:2500], 5000) == 2500  # the shorter
    differs = long[:4100] + [-1] + long[4101:]  # past the first 1024-slice
    assert common_prefix_length(long, differs, 5000) == 4100
    assert common_prefix_length([1, 2], [3, 2], 2) == 0


def test_hit_is_capped_at_what_the_best_free_row_holds():
    lane = FakeLane()
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator._row_kv = {
        0: (PREFIX + [1, 2, 3], 515),  # all of the prefix
        1: (PREFIX[:256] + [7] * 100, 356),  # half of it
        2: (PREFIX + [9] * 64, 300),  # the prefix, but only 300 computed
    }
    request = _request("r", PREFIX + [5, 6])

    assert coordinator._prefix_hit_limit(0, request) == 512
    assert coordinator._claimed_rows == {"r": (0, 512)}


def test_rows_held_or_claimed_are_not_offered_again():
    lane = FakeLane()
    holder = _request("running", [0])
    lane.running = [holder]
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator._req_to_row = {"running": 0}
    coordinator._row_kv = {r: (PREFIX, 512) for r in range(4)}

    # Row 0 is held by a running request; rows 1 and 2 go to the first two
    # lookups of the step; row 3 is left.
    hits = [
        coordinator._prefix_hit_limit(0, _request(f"r{i}", PREFIX + [i]))
        for i in range(3)
    ]
    assert hits == [512, 512, 512]
    assert [coordinator._claimed_rows[f"r{i}"][0] for i in range(3)] == [1, 2, 3]
    # The lane is full: nothing to hit.
    assert coordinator._prefix_hit_limit(0, _request("r3", PREFIX)) == 0


def test_a_decode_hidden_by_the_prefill_pass_keeps_its_row():
    # The lookup runs inside a prefill-only pass, which hides the lane's
    # running decodes from ``running``. The decode on row 0 holds the prefix,
    # but its row is not free: the new request must not claim it (the claim
    # would hit, and assigning the taken row then kills the engine core).
    lane = FakeLane()
    decoding = _request("decoding", PREFIX + [1])
    lane.running = []
    lane.hidden_decodes = [decoding]
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator._req_to_row = {"decoding": 0}
    coordinator._row_kv = {0: (decoding.prompt_token_ids, 513)}

    assert coordinator._prefix_hit_limit(0, _request("new", PREFIX + [2])) == 0
    assert coordinator._claimed_rows["new"][0] != 0


def test_a_new_row_gives_no_hit_even_if_the_lane_cached_the_blocks():
    # Wave 1: the lane's first request is prefilling the prefix on row 0. A
    # second request in the same lane finds those blocks in vLLM's lane cache,
    # but its own row has no KV yet, so it must miss.
    lane = FakeLane()
    first = _request("first", PREFIX + [1])
    lane.running = [first]
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator._req_to_row = {"first": 0}
    coordinator._row_kv = {0: (first.prompt_token_ids, 513)}

    assert coordinator._prefix_hit_limit(0, _request("second", PREFIX + [2])) == 0
    assert coordinator._claimed_rows["second"] == (1, 0)


def test_assign_slot_gives_the_request_its_claimed_row():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._claimed_rows = {"r": (2, 512)}

    assert coordinator._assign_slot("r", 0) == 2
    assert coordinator._free_slots_by_lane[0] == [0, 1, 3]
    # A request without a claim takes the lowest free row, as before.
    assert coordinator._assign_slot("other", 0) == 0


def test_assign_slot_refuses_a_hit_on_a_row_that_is_not_free():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._free_slots_by_lane[0] = [0, 1]
    coordinator._claimed_rows = {"hit": (3, 512), "miss": (2, 0)}

    with pytest.raises(RuntimeError, match="not free"):
        coordinator._assign_slot("hit", 0)
    # Without a hit any row will do.
    assert coordinator._assign_slot("miss", 0) == 0


def test_prefill_steps_record_the_prompt_each_row_holds():
    """While the step runs a row holds the tokens before it; what the step
    writes is returned, for update_from_output to commit."""
    lane = FakeLane()
    partial = _request("partial", PREFIX + [1], num_computed=256)
    done = _request("done", PREFIX + [2, 3, 4], num_computed=515)
    resumed = _request("resumed", PREFIX + [5], num_computed=600, prompt=PREFIX)
    lane.requests = {r.request_id: r for r in (partial, done, resumed)}
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator._req_to_row = {"partial": 0, "done": 1, "resumed": 2}
    out = _scheduled_output(["partial", "done", "resumed"])
    out.num_scheduled_tokens = {"partial": 128, "done": 3, "resumed": 88}

    after = coordinator._record_row_kv([out])

    assert coordinator._row_kv[0] == (partial.prompt_token_ids, 128)
    assert coordinator._row_kv[1] == (done.prompt_token_ids, 512)
    assert after[0] == (partial.prompt_token_ids, 256)
    assert after[1] == (done.prompt_token_ids, 515)
    # Output tokens are not recorded: at most the prompt.
    assert coordinator._row_kv[2] == (PREFIX, 512) and after[2] == (PREFIX, 512)


def test_schedule_drops_last_steps_claims():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._claimed_rows = {"stale": (1, 512)}

    coordinator.schedule()

    assert coordinator._claimed_rows == {}


def test_reset_prefix_cache_forgets_the_rows_kv():
    lane = FakeLane()
    lane.reset_prefix_cache = lambda *args: True
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}

    assert coordinator.reset_prefix_cache() is True
    assert coordinator._row_kv == {}


def test_a_request_without_a_claim_leaves_claimed_rows_alone():
    # "logprobs" asked for prompt logprobs, so vLLM skipped its prefix lookup
    # and it holds no claim; it must not take row 0, which "hit" needs.
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._claimed_rows = {"hit": (0, 512)}

    assert coordinator._assign_slot("logprobs", 0) == 1
    assert coordinator._assign_slot("hit", 0) == 0


# Prefix affinity of the lane choice


def test_without_row_local_kv_the_lane_is_the_least_loaded():
    coordinator = _make_coordinator([FakeLane(running=2), FakeLane(running=1)])
    coordinator._row_kv = {0: (PREFIX, 512)}  # ignored: prefix caching per row is off

    assert coordinator._pick_lane(_request("r", PREFIX + [1])) == 1


def test_a_request_goes_to_the_lane_whose_row_holds_its_prefix():
    lanes = [FakeLane(), FakeLane(running=1), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {
        1: (PREFIX[:256] + [7] * 300, 556),  # lane 0: 256 tokens
        5: (PREFIX + [3], 513),  # lane 1 (a request runs on another row): all 512
    }

    assert coordinator._pick_lane(_request("r", PREFIX + [9])) == 1


def test_a_match_shorter_than_a_block_does_not_count():
    lanes = [FakeLane(running=1), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX[:127] + [7], 128)}

    assert coordinator._pick_lane(_request("r", PREFIX)) == 1


def test_affinity_gives_way_to_a_much_less_loaded_lane():
    busy = FakeLane(waiting=1, running=1)  # load 5
    coordinator = _row_local_coordinator([busy, FakeLane(running=1)], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}

    # Lane 1 has load 1: lane 0 (5) is within LANE_AFFINITY_SLACK of it.
    assert coordinator._pick_lane(_request("r", PREFIX + [1])) == 0
    busy.waiting.append(object())  # load 9: too far above
    assert coordinator._pick_lane(_request("r", PREFIX + [1])) == 1


def test_affinity_names_why_the_best_row_was_passed_over():
    # The routing log's reason: the row holding the longest prefix, and why it
    # was not taken (its lane too loaded, busy, reserved) or what it holds.
    busy = FakeLane(waiting=2, running=1)  # load 9
    coordinator = _row_local_coordinator([busy, FakeLane(running=1)], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}
    request = _request("r", PREFIX + [1])
    assert coordinator._affinity(request) == (
        None,
        None,
        "row 0 holds 512 tokens of its prompt but is lane 0 load 9 > limit 5",
    )
    busy.waiting.clear()  # load 1
    coordinator._affine_rows = {"other": 0}
    assert coordinator._affinity(request)[2].endswith("reserved for another request")
    coordinator._affine_rows = {}
    assert coordinator._affinity(request) == (
        (0, 0),
        None,
        "holds 512 tokens of its prompt",
    )
    assert coordinator._affinity(_request("x", [1] * 600))[2] == (
        "no row holds a block of its prompt"
    )


def test_routing_and_lookup_are_logged(monkeypatch):
    # vLLM's logger tree does not propagate to pytest's capture: record the calls.
    lines = []
    monkeypatch.setattr(
        lane_scheduler.logger, "debug", lambda msg, *args: lines.append(msg % args)
    )
    lanes = [FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {4: (PREFIX, 512)}
    lane = coordinator._pick_lane(_request("r", PREFIX + [1]))
    coordinator._prefix_hit_limit(lane, _request("r", PREFIX + [1]))
    text = "\n".join(lines)
    assert "Prefix route r (513 prompt tokens): lane 1, row 4" in text
    assert "Prefix lookup r: lane 1, row 4, hit 512" in text


def test_affinity_prefers_the_longer_match_then_the_less_loaded_lane():
    lanes = [FakeLane(running=1), FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512), 4: (PREFIX, 512), 8: (PREFIX[:384], 384)}

    assert coordinator._pick_lane(_request("r", PREFIX + [1])) == 1


def test_add_request_binds_the_affine_lane():
    lanes = [FakeLane(), FakeLane()]
    for lane in lanes:
        lane.add_request = lambda request, lane=lane: lane.waiting.append(request)
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {6: (PREFIX, 512)}

    coordinator.add_request(_request("r", PREFIX + [1]))

    assert coordinator._req_to_lane["r"] == 1
    assert coordinator._affine_rows == {"r": 6}


def test_a_second_request_for_the_same_row_goes_to_the_least_loaded_lane():
    """One row serves one request at a time: the row the first request was
    routed for is reserved for it, so a second request with the same prefix is
    not routed to it, nor queued behind it: it prefills a copy elsewhere."""
    coordinator = _row_local_coordinator([FakeLane(), FakeLane()], per_lane_max=4)
    coordinator._row_kv = {5: (PREFIX, 512)}  # lane 1

    assert coordinator._pick_lane(_request("first", PREFIX + [1])) == 1
    assert coordinator._pick_lane(_request("second", PREFIX + [2])) == 0
    assert coordinator._affine_rows == {"first": 5}


def test_a_prefix_every_request_shares_spreads_over_the_lanes():
    """One busy row holds the prefix 31 arrivals share (the first request of a
    load ran alone): one waits for that row, the others spread over the
    least-loaded lanes instead of piling onto the row's lane."""
    lanes = [FakeLane() for _ in range(8)]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    _running_on(lanes[0], "first")
    coordinator._req_to_row = {"first": 2}
    coordinator._row_kv = {2: (PREFIX, 512)}  # lane 0, busy
    picked = []
    for i in range(31):
        lane = coordinator._pick_lane(_request(f"r{i}", PREFIX + [i]))
        lanes[lane].waiting.append(_request(f"r{i}", PREFIX + [i]))
        picked.append(lane)

    assert picked.count(0) <= 4  # one waiter, plus least-loaded picks of lane 0
    assert [r for r, row in coordinator._affine_rows.items() if row == 2] == ["r0"]
    assert set(picked) == set(range(8))


def test_a_second_row_with_the_prefix_serves_the_second_request():
    coordinator = _row_local_coordinator([FakeLane(), FakeLane()], per_lane_max=4)
    coordinator._row_kv = {5: (PREFIX, 512), 6: (PREFIX, 512)}

    coordinator._pick_lane(_request("first", PREFIX + [1]))
    coordinator._pick_lane(_request("second", PREFIX + [2]))

    assert coordinator._affine_rows == {"first": 5, "second": 6}


def test_a_lookup_without_a_hit_leaves_a_reserved_row_alone():
    """A request ahead in the lane's queue with no hit would take the lowest free
    row, which may be the one another request was routed for; it takes another."""
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}
    coordinator._affine_rows = {"affine": 0}

    assert coordinator._prefix_hit_limit(0, _request("other", [7] * 600)) == 0
    assert coordinator._claimed_rows["other"][0] == 1
    assert coordinator._prefix_hit_limit(0, _request("affine", PREFIX + [1])) == 512
    assert coordinator._claimed_rows["affine"] == (0, 512)


def test_a_reserved_row_is_taken_when_no_other_row_is_free():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=1)
    coordinator._row_kv = {0: (PREFIX, 512)}
    coordinator._affine_rows = {"affine": 0}

    assert coordinator._prefix_hit_limit(0, _request("other", PREFIX + [2])) == 512
    assert coordinator._claimed_rows["other"] == (0, 512)


def test_the_reservation_ends_when_the_request_gets_a_row_or_finishes():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._affine_rows = {"placed": 0, "aborted": 1}

    coordinator._assign_slot("placed", 0)
    assert coordinator._affine_rows == {"aborted": 1}

    finished = SchedulerOutput.make_empty()
    finished.finished_req_ids = {"aborted"}
    coordinator._build_step_plan([finished], finished, is_decode=False)
    assert coordinator._affine_rows == {}


def test_reset_prefix_cache_drops_the_reservations():
    lanes = [FakeLane()]
    lanes[0].reset_prefix_cache = lambda *args: True
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}
    coordinator._affine_rows = {"r": 0}

    assert coordinator.reset_prefix_cache()
    assert coordinator._affine_rows == {}


def test_assign_slot_refuses_a_row_another_requests_hit_depends_on():
    """Every free row claimed by another request this step: the rows and the
    lane's running set disagree, so it fails rather than take a hit's row."""
    coordinator = _make_coordinator([FakeLane()], per_lane_max=2)
    coordinator._claimed_rows = {"a": (0, 512), "b": (1, 0)}

    with pytest.raises(RuntimeError, match="no unclaimed free row"):
        coordinator._assign_slot("c", 0)
    assert coordinator._free_slots_by_lane[0] == [0, 1]


def test_a_claim_of_a_request_not_scheduled_frees_its_row():
    """A request whose KV blocks did not fit after its lookup is not scheduled:
    its claim does not keep its row from a request that was."""
    coordinator = _make_coordinator([FakeLane()], per_lane_max=2)
    coordinator._req_to_lane = {"hit": 0, "unfit": 0, "plain": 0}
    coordinator._claimed_rows = {"hit": (0, 512), "unfit": (1, 0)}

    out = _scheduled_output(["hit", "plain"])
    coordinator._build_step_plan([out], out, is_decode=False)

    assert coordinator._req_to_row == {"hit": 0, "plain": 1}
    assert "unfit" not in coordinator._claimed_rows


def test_the_recorded_prompt_is_a_copy():
    """vLLM extends a streaming session's prompt in place; the row's record must
    keep the tokens its KV holds."""
    lane = FakeLane()
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    request = _request("r", PREFIX, num_computed=512)
    lane.requests = {"r": request}
    coordinator._req_to_row = {"r": 0}

    coordinator._commit_row_kv(coordinator._record_row_kv([_scheduled_output(["r"])]))
    request.prompt_token_ids.extend([7, 8, 9])

    assert coordinator._row_kv[0] == (PREFIX, 512)


# A row's KV is advertised only once the step that wrote it came back.


def _prefill_over_a_cached_row():
    """Row 0 holds PREFIX; a step prefills a different prompt there, from 0."""
    lane = FakeLane()
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}
    other = [7] * 512
    lane.requests = {"new": _request("new", other, num_computed=512)}
    coordinator._req_to_row = {"new": 0}
    out = _scheduled_output(["new"])
    out.num_scheduled_tokens = {"new": 512}
    return coordinator, other, out


def test_a_prefill_that_never_comes_back_advertises_nothing():
    """The step is being written over row 0: neither the old prefix nor the new
    prompt may be hit there until its output is back, and a failed step's never."""
    coordinator, other, out = _prefill_over_a_cached_row()

    after = coordinator._record_row_kv([out])

    assert coordinator._prefix_hit_limit(0, _request("old", PREFIX + [1])) == 0
    assert coordinator._prefix_hit_limit(0, _request("same", other + [1])) == 0
    assert after == {0: (other, 512)}


def test_a_prefill_that_ran_is_advertised():
    coordinator, other, out = _prefill_over_a_cached_row()

    coordinator._commit_row_kv(coordinator._record_row_kv([out]))

    assert coordinator._row_kv[0] == (other, 512)
    assert coordinator._prefix_hit_limit(0, _request("same", other + [1])) == 512


def test_update_from_output_commits_the_steps_rows():
    coordinator, other, out = _prefill_over_a_cached_row()
    merged = SchedulerOutput.make_empty()
    _set_tt_step_state(
        merged,
        _LaneStepState(
            lane_outputs=[out],
            plan=None,
            row_kv_after=coordinator._record_row_kv([out]),
        ),
    )
    coordinator.make_stats = lambda: None

    coordinator.update_from_output(merged, model_runner_output=None)

    assert coordinator._row_kv[0] == (other, 512)


def test_a_late_commit_leaves_a_row_a_later_step_prefilled():
    """Async scheduling: the next step put another prefill on the row before
    this step's output came back; that row keeps the later step's record."""
    coordinator, other, out = _prefill_over_a_cached_row()
    after = coordinator._record_row_kv([out])
    later = [9] * 300
    coordinator._row_kv[0] = (later, 0)

    coordinator._commit_row_kv(after)

    assert coordinator._row_kv[0] == (later, 0)


def test_a_commit_after_reset_prefix_cache_advertises_nothing():
    coordinator, other, out = _prefill_over_a_cached_row()
    after = coordinator._record_row_kv([out])
    coordinator._row_kv.clear()

    coordinator._commit_row_kv(after)

    assert coordinator._row_kv == {}


def _running_on(lane, req_id):
    lane.running.append(SimpleNamespace(request_id=req_id, is_prefill_chunk=False))


def test_affinity_skips_a_row_a_running_request_holds():
    """The longest match is on a row a running request holds, which the lookup
    would refuse: the request goes to the shorter match it can reuse."""
    lanes = [FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    _running_on(lanes[0], "busy")
    coordinator._req_to_row = {"busy": 1}
    coordinator._row_kv = {
        1: (PREFIX, 512),  # lane 0, held by "busy": all 512
        5: (PREFIX[:256], 256),  # lane 1, free: 256
    }

    assert coordinator._pick_lane(_request("r", PREFIX + [9])) == 1
    assert coordinator._affine_rows == {"r": 5}


def test_a_request_whose_prefix_row_is_busy_waits_in_that_rows_lane():
    lanes = [FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    _running_on(lanes[1], "busy")
    coordinator._req_to_row = {"busy": 4}
    coordinator._row_kv = {4: (PREFIX, 512)}  # lane 1, held

    assert coordinator._pick_lane(_request("r", PREFIX + [9])) == 1
    assert coordinator._affine_rows == {"r": 4}  # the row, once free, is its


def test_a_request_waits_for_its_busy_row_however_loaded_the_lane():
    """Waiting there costs a queue behind resumes; anywhere else it recomputes
    the prefix, a miss that lengthens every prefill step it joins."""
    lanes = [FakeLane(), FakeLane(waiting=2)]  # lane 1: load 9, far past the slack
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    _running_on(lanes[1], "busy")
    coordinator._req_to_row = {"busy": 4}
    coordinator._row_kv = {4: (PREFIX, 512)}

    assert coordinator._pick_lane(_request("r", PREFIX + [9])) == 1
    assert coordinator._affine_rows == {"r": 4}


def test_without_any_row_holding_its_prefix_the_lane_is_the_least_loaded():
    lanes = [FakeLane(), FakeLane(waiting=2)]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    _running_on(lanes[1], "busy")
    coordinator._req_to_row = {"busy": 4}
    coordinator._row_kv = {4: (list(range(5000, 5512)), 512)}  # another prompt

    assert coordinator._pick_lane(_request("r", PREFIX + [9])) == 0
    assert coordinator._affine_rows == {}


def test_a_finished_requests_row_counts_as_free():
    """A request that finished has left running; its row is given back in
    _build_step_plan, before the routed request is placed."""
    lanes = [FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._req_to_row = {"finished": 5}  # not running any more
    coordinator._row_kv = {5: (PREFIX, 512)}

    assert coordinator._pick_lane(_request("r", PREFIX + [9])) == 1


# --------------------------------------------------------------------------
# The real schedulers: vLLM's admission against the rows prefix hits claim
# --------------------------------------------------------------------------

_REAL_BLOCK = 16


def _real_row_local_coordinator(tmp_path, per_lane_max, lanes=1):
    """A TTLaneCoordinator built as the engine builds it (``lanes`` lanes of
    real TTSchedulers, vLLM 0.24's KV cache manager, prefix caching on, KV per
    row), for a tiny model config on disk."""
    import json

    import torch
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.structured_output import StructuredOutputManager

    from vllm_tt_plugin import config as tt_config

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 1,
                "vocab_size": 4096,
                "max_position_embeddings": 4096,
                "torch_dtype": "float16",
            }
        )
    )
    init_none_hash(sha256)
    cache_config = CacheConfig(block_size=_REAL_BLOCK, enable_prefix_caching=True)
    cache_config.num_gpu_blocks = 512
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="float16",
            max_model_len=2048,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=per_lane_max,
            max_num_batched_tokens=2048 * per_lane_max,
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
        cache_config=cache_config,
        additional_config={
            tt_config._ROW_LOCAL_KV_CACHE_KEY: True,
            tt_config._RESOLVED_LANE_COUNT_KEY: lanes,
        },
    )
    spec = FullAttentionSpec(
        block_size=_REAL_BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=512,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    return TTLaneCoordinator(
        vllm_config,
        kv_cache_config,
        StructuredOutputManager(vllm_config),
        _REAL_BLOCK,
        log_stats=True,
    )


def _real_request(req_id, tokens, max_tokens=4):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    return Request(
        request_id=req_id,
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
        block_hasher=get_request_block_hasher(_REAL_BLOCK, sha256),
    )


def _run(coordinator, scheduler_output):
    """The runner's reply to a step: one sampled token per scheduled request."""
    from vllm.v1.outputs import ModelRunnerOutput

    req_ids = list(scheduler_output.num_scheduled_tokens)
    coordinator.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=[[7] for _ in req_ids],
            prompt_logprobs_dict={},
        ),
    )


def test_more_prefix_hits_than_free_rows_admits_one_per_row(tmp_path):
    """Reproducer for _assign_slot's "no unclaimed free row": a lane of 2 rows,
    both holding the prefix, and 4 requests that all hit it, in one prefill
    step. vLLM checks its running cap before each request's lookup, so the lane
    admits 2 requests, each on the row its hit is on; the other 2 are never
    looked up, claim no row and stay waiting. No request needs a row that a hit
    depends on, so the step raises nothing."""
    coordinator = _real_row_local_coordinator(tmp_path, per_lane_max=2)
    for i in range(2):  # fill both rows with the prefix, then finish
        coordinator.add_request(_real_request(f"seed{i}", PREFIX + [i], max_tokens=1))
    _run(coordinator, coordinator.schedule())
    _run(coordinator, coordinator.schedule())
    assert {row: kv[1] for row, kv in coordinator._row_kv.items()} == {0: 513, 1: 513}
    assert not coordinator.lanes[0].running

    hits = [_real_request(f"hit{i}", PREFIX + [100 + i] * 20) for i in range(4)]
    for request in hits:
        coordinator.add_request(request)
    out = coordinator.schedule()

    assert out.num_scheduled_tokens == {"hit0": 20, "hit1": 20}
    assert coordinator._req_to_row == {"hit0": 0, "hit1": 1}
    assert coordinator._claimed_rows == {"hit0": (0, 512), "hit1": (1, 512)}
    assert [r.num_computed_tokens for r in hits[2:]] == [0, 0]
    assert len(coordinator.lanes[0].waiting) == 2


# A row-split prefill overwrites every row's KV.


def _row_split_step(split_after_another_step=False):
    """Rows 0 and 2 hold prompts; a step prefills ``lone`` on row 1 alone (a
    request the model may run as a row split)."""
    lane = FakeLane()
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator.make_stats = lambda: None
    coordinator._row_kv = {0: (PREFIX, 512), 2: ([5] * 300, 256)}
    lone = [7] * 4096
    lane.requests = {"lone": _request("lone", lone, num_computed=4096)}
    coordinator._req_to_row = {"lone": 1}
    out = _scheduled_output(["lone"])
    out.num_scheduled_tokens = {"lone": 4096}
    merged = SchedulerOutput.make_empty()
    _set_tt_step_state(
        merged,
        _LaneStepState(
            lane_outputs=[out],
            plan=None,
            row_kv_after=coordinator._record_row_kv([out]),
            prefill_step=coordinator._prefill_step,
        ),
    )
    return coordinator, lone, merged


def _runner_output(row_split):
    output = ModelRunnerOutput(req_ids=["lone"], req_id_to_index={"lone": 0})
    return mark_row_split_prefill(output) if row_split else output


def test_a_row_split_leaves_only_the_split_requests_row():
    coordinator, lone, merged = _row_split_step()
    coordinator._affine_rows = {"waiting": 0}

    coordinator.update_from_output(merged, _runner_output(row_split=True))

    assert coordinator._row_kv == {1: (lone, 4096)}
    assert coordinator._affine_rows == {}
    assert coordinator._prefix_hit_limit(0, _request("old", PREFIX + [1])) == 0


def test_a_claim_made_while_a_row_split_runs_does_not_outlive_it():
    """Async scheduling: a request looked up while the split is still on the
    device claims row 0's pre-split hit (the record is only forgotten when the
    split's output comes back). Claims last one step, so once the split is
    back the next step drops it, and a new lookup finds no hit on row 0. (The
    model checks a hit against its own record of the chip's KV, which it
    clears before the split runs, so a prefill scheduled in that window
    recomputes rather than trusting the claim.)"""
    coordinator, lone, merged = _row_split_step()
    assert coordinator._prefix_hit_limit(0, _request("early", PREFIX + [1])) == 512

    coordinator.update_from_output(merged, _runner_output(row_split=True))
    coordinator.schedule()

    assert coordinator._claimed_rows == {}
    assert coordinator._prefix_hit_limit(0, _request("late", PREFIX + [1])) == 0


def test_a_slot_prefill_keeps_the_other_rows():
    coordinator, lone, merged = _row_split_step()

    coordinator.update_from_output(merged, _runner_output(row_split=False))

    assert coordinator._row_kv == {
        0: (PREFIX, 512),
        1: (lone, 4096),
        2: ([5] * 300, 256),
    }


def test_a_row_split_keeps_a_row_a_later_step_prefilled():
    """Async scheduling: a later step recorded row 2 before the split's output
    came back; that prefill runs after the split, so its record stays."""
    coordinator, lone, merged = _row_split_step()
    later = ([9] * 300, 0)
    coordinator._row_kv[2] = later
    coordinator._row_step[2] = coordinator._prefill_step + 1  # scheduled after

    coordinator.update_from_output(merged, _runner_output(row_split=True))

    assert coordinator._row_kv == {1: (lone, 4096), 2: later}


def test_a_row_split_forgets_a_row_an_earlier_step_committed_since():
    """Async scheduling: a step scheduled before the split prefilled row 0 and
    its output came back (committing a new record for row 0) before the
    split's did. That prefill ran before the split, which overwrote it: the
    row is forgotten although its record changed since the split was
    scheduled."""
    coordinator, lone, merged = _row_split_step()
    coordinator._row_step[0] = coordinator._prefill_step - 1  # scheduled before
    coordinator._row_kv[0] = (PREFIX, 1024)  # its commit, after the split's

    coordinator.update_from_output(merged, _runner_output(row_split=True))

    assert coordinator._row_kv == {1: (lone, 4096)}


def test_a_row_split_of_an_intermediate_chunk_keeps_its_row():
    """A row split that prefilled only a chunk of ``lone`` (1024 of its 4096
    tokens): every other row is still forgotten, and ``lone``'s row keeps the
    chunk it wrote, for the next chunk to continue from."""
    lane = FakeLane()
    coordinator = _row_local_coordinator([lane], per_lane_max=4)
    coordinator.make_stats = lambda: None
    coordinator._row_kv = {0: (PREFIX, 512), 2: ([5] * 300, 256)}
    lone = [7] * 4096
    lane.requests = {"lone": _request("lone", lone, num_computed=1024)}
    coordinator._req_to_row = {"lone": 1}
    out = _scheduled_output(["lone"])
    out.num_scheduled_tokens = {"lone": 1024}
    merged = SchedulerOutput.make_empty()
    _set_tt_step_state(
        merged,
        _LaneStepState(
            lane_outputs=[out],
            plan=None,
            row_kv_after=coordinator._record_row_kv([out]),
            prefill_step=coordinator._prefill_step,
        ),
    )

    coordinator.update_from_output(merged, _runner_output(row_split=True))

    assert coordinator._row_kv == {1: (lone, 1024)}


def test_the_row_split_mark_is_on_a_copy():
    output = ModelRunnerOutput(req_ids=[], req_id_to_index={})

    marked = mark_row_split_prefill(output)

    assert is_row_split_prefill(marked) and not is_row_split_prefill(output)
    assert not is_row_split_prefill(None)


# Prefix holds: a miss that would lengthen the prefill step waits for its row


def _waiting(lane, *requests):
    lane.waiting = list(requests)


def _holds_coordinator():
    lanes = [FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    _running_on(lanes[1], "busy")
    coordinator._req_to_row = {"busy": 4}
    coordinator._row_kv = {4: (PREFIX, 512)}  # lane 1, busy
    return coordinator, lanes


def test_a_miss_that_would_lengthen_the_step_waits_for_its_busy_row():
    coordinator, lanes = _holds_coordinator()
    _waiting(lanes[1], _request("r", PREFIX + [1]))  # avoidable: row 4 frees later

    coordinator._update_holds()

    assert lanes[1].held == {"r"}
    # Its lane does not ask for a prefill step: decodes go on, the row frees.
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY


def test_a_miss_rides_along_with_a_longer_unavoidable_miss():
    coordinator, lanes = _holds_coordinator()
    _waiting(lanes[1], _request("r", PREFIX + [1]))
    _waiting(lanes[0], _request("cold", list(range(9000, 9600))))  # 600 > 513

    coordinator._update_holds()

    assert lanes[1].held == set() and lanes[0].held == set()


def test_a_free_row_serves_one_predicted_hit():
    """Two requests with the prefix of one free row: the first hits it, the
    second would miss behind it and waits for the row instead."""
    lanes = [FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {1: (PREFIX, 512)}
    _waiting(lanes[0], _request("a", PREFIX + [1]), _request("b", PREFIX + [2]))

    coordinator._update_holds()

    assert lanes[0].held == {"b"}


def test_a_hold_times_out_and_is_not_held_again():
    coordinator, lanes = _holds_coordinator()
    _waiting(lanes[1], _request("r", PREFIX + [1]))
    coordinator._now = lambda: 100.0
    coordinator._update_holds()
    assert lanes[1].held == {"r"}

    coordinator._now = lambda: 100.0 + lane_scheduler.PREFIX_HOLD_MAX_S
    coordinator._update_holds()
    assert lanes[1].held == set()
    coordinator._now = lambda: 200.0
    coordinator._update_holds()
    assert lanes[1].held == set()


def test_a_held_request_goes_once_its_row_is_free():
    coordinator, lanes = _holds_coordinator()
    _waiting(lanes[1], _request("r", PREFIX + [1]))
    coordinator._update_holds()
    assert lanes[1].held == {"r"}

    lanes[1].running = []  # the busy request finished: row 4 is free
    coordinator._req_to_row = {}
    coordinator._update_holds()

    assert lanes[1].held == set() and coordinator._hold_since == {}


def test_a_held_request_stays_out_of_the_decode_step_scheduled_ahead(tmp_path):
    """Async scheduling schedules the next step before the last one's output
    is back. A request held behind a busy row must not enter that step next to
    the decodes (the Galaxy engine died of the mixed batch, 2026-11-24); it
    prefills once a longer miss arrives, in a prefill step of its own."""
    coordinator = _real_row_local_coordinator(tmp_path, per_lane_max=4)
    coordinator.add_request(_real_request("seed", PREFIX + [1], max_tokens=1))
    _run(coordinator, coordinator.schedule())
    _run(coordinator, coordinator.schedule())
    coordinator.add_request(_real_request("hit", PREFIX + [2], max_tokens=3))
    coordinator.add_request(_real_request("wait", PREFIX + [3], max_tokens=3))

    first = coordinator.schedule()  # hit resumes on row 0, wait is held
    ahead = coordinator.schedule()  # scheduled before first's output

    assert first.num_scheduled_tokens == {"hit": 1}
    assert ahead.num_scheduled_tokens == {"hit": 1}  # its decode only
    assert coordinator.lanes[0].held == {"wait"}

    _run(coordinator, first)
    other = list(range(3000, 3512))
    coordinator.add_request(_real_request("cold", other + [4], max_tokens=3))
    _run(coordinator, ahead)
    step = coordinator.schedule()

    assert step.num_scheduled_tokens == {"wait": 513, "cold": 513}



def test_a_held_request_sits_out_a_prefill_step_another_lane_forces(tmp_path):
    """The prefill step is global: a lane with an admissible request forces it
    on every lane, including one whose only waiting request is held for its
    row. The held request must not be admitted into that step (it would do the
    full prefix miss the hold exists to avoid); it stays waiting, at its place
    in the queue, for its row."""
    coordinator = _real_row_local_coordinator(tmp_path, per_lane_max=4, lanes=2)
    coordinator.add_request(_real_request("seed", PREFIX + [1], max_tokens=1))
    _run(coordinator, coordinator.schedule())
    _run(coordinator, coordinator.schedule())
    coordinator.add_request(_real_request("hit", PREFIX + [2], max_tokens=3))
    _run(coordinator, coordinator.schedule())  # hit resumes on seed's row
    lane = coordinator._lane_for_req("hit")
    # wait shares the prefix, on hit's lane (bound there, as routing does when
    # the lane is not much busier): its row is busy, so it is held.
    coordinator._req_to_lane["wait"] = lane
    coordinator.add_request(_real_request("wait", PREFIX + [3], max_tokens=3))
    # A short miss (shorter than wait's prompt, so wait does not ride along
    # with it) on the other lane forces a prefill step on both.
    coordinator._req_to_lane["cold"] = 1 - lane
    coordinator.add_request(_real_request("cold", list(range(3000, 3200)), max_tokens=3))
    step = coordinator.schedule()

    assert coordinator.lanes[lane].held == {"wait"}
    assert step.num_scheduled_tokens == {"cold": 200}
    assert [r.request_id for r in coordinator.lanes[lane].waiting] == ["wait"]


@uses_gather
def test_gathering_lets_a_held_request_resume_on_its_freed_row(tmp_path):
    """As above with gather on: cold's prefill waits GATHER_QUIET_S, hit finishes
    meanwhile and frees row 0, so wait resumes its prefix there (1 token to
    compute instead of 513) in the same prefill step as cold."""
    coordinator = _real_row_local_coordinator(tmp_path, per_lane_max=4)
    clock = [0.0]
    coordinator._now = lambda: clock[0]
    coordinator.add_request(_real_request("seed", PREFIX + [1], max_tokens=1))
    clock[0] += GATHER_QUIET_S
    _run(coordinator, coordinator.schedule())
    _run(coordinator, coordinator.schedule())
    coordinator.add_request(_real_request("hit", PREFIX + [2], max_tokens=3))
    coordinator.add_request(_real_request("wait", PREFIX + [3], max_tokens=3))
    clock[0] += GATHER_QUIET_S

    first = coordinator.schedule()  # hit resumes on row 0, wait is held
    assert first.num_scheduled_tokens == {"hit": 1}
    _run(coordinator, first)
    coordinator.add_request(_real_request("cold", list(range(3000, 3512)) + [4], max_tokens=3))

    step = coordinator.schedule()  # cold just arrived: gather, hit decodes
    for _ in range(8):
        if "wait" in step.num_scheduled_tokens:
            break
        assert not step.num_scheduled_tokens.keys() & {"wait", "cold"}
        _run(coordinator, step)
        clock[0] += GATHER_QUIET_S / 2
        step = coordinator.schedule()

    assert step.num_scheduled_tokens == {"wait": 1, "cold": 513}


# Placement: a request without a hit does not overwrite a cached prefix


def test_a_miss_takes_an_empty_row_over_one_holding_a_prefix():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512), 1: ([5] * 300, 300)}
    other = list(range(7000, 7600))

    coordinator._prefix_hit_limit(0, _request("miss", other))

    assert coordinator._claimed_rows["miss"] == (
        2,
        0,
    )  # rows 0 and 1 keep their prompts


def test_a_miss_overwrites_the_least_recently_used_row_when_all_hold_prompts():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=2)
    coordinator._row_kv = {0: (PREFIX, 512), 1: ([5] * 300, 300)}
    coordinator._row_used = {0: 7, 1: 3}  # row 1 used longest ago

    coordinator._prefix_hit_limit(0, _request("miss", list(range(7000, 7600))))

    assert coordinator._claimed_rows["miss"][0] == 1


def test_a_hit_still_takes_the_row_holding_its_prefix():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._row_kv = {2: (PREFIX, 512)}

    assert coordinator._prefix_hit_limit(0, _request("hit", PREFIX + [1])) == 512
    assert coordinator._claimed_rows["hit"][0] == 2


def test_a_request_without_a_lookup_also_spares_the_cached_prefixes():
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}

    assert coordinator._assign_slot("nolookup", 0) == 1


def test_one_request_waits_per_row_the_next_one_prefills_a_second_copy():
    """Two requests behind one busy row: the first waits for it; the second
    would wait a whole turn of the row more, so it prefills now."""
    coordinator, lanes = _holds_coordinator()  # row 4 (lane 1) busy with PREFIX
    _waiting(
        lanes[1], _request("first", PREFIX + [1]), _request("second", PREFIX + [2])
    )

    coordinator._update_holds()

    assert lanes[1].held == {"first"}


def test_the_queued_request_is_released_when_another_takes_the_wait():
    coordinator, lanes = _holds_coordinator()
    lines = []
    lane_scheduler.logger.debug, saved = (
        lambda msg, *args: lines.append(msg % args),
        lane_scheduler.logger.debug,
    )
    try:
        _waiting(lanes[1], _request("second", PREFIX + [2]))
        coordinator._update_holds()  # alone: it waits
        assert lanes[1].held == {"second"}
        _waiting(
            lanes[1], _request("first", PREFIX + [1]), _request("second", PREFIX + [2])
        )
        coordinator._update_holds()  # an earlier request queued ahead of it
    finally:
        lane_scheduler.logger.debug = saved
    assert lanes[1].held == {"first"}
    assert any(
        "second: released, another request already waits for row 4" in x for x in lines
    )


# A hold pays only if the row frees soon


def _busy_with(lane, req_id, max_tokens, out):
    lane.running.append(
        SimpleNamespace(
            request_id=req_id,
            is_prefill_chunk=False,
            max_tokens=max_tokens,
            num_output_tokens=out,
        )
    )


@pytest.mark.parametrize(
    "max_tokens, out, held",
    [
        (16, 14, True),  # 2 steps left: 2 x 128 < the 512-token prefix
        (500, 498, True),
        (500, 100, False),  # 400 steps left: recomputing the prefix is faster
        (16, 11, False),  # 5 x 128 >= 512
    ],
)
def test_a_request_waits_only_for_a_row_that_frees_soon(max_tokens, out, held):
    lanes = [FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    _busy_with(lanes[1], "busy", max_tokens, out)
    coordinator._req_to_row = {"busy": 4}
    coordinator._row_kv = {4: (PREFIX, 512)}
    _waiting(lanes[1], _request("r", PREFIX + [1]))

    coordinator._update_holds()

    assert lanes[1].held == ({"r"} if held else set())


def test_a_row_reserved_for_a_long_answer_is_not_waited_for():
    """The row is reserved for a request about to resume there: it frees only
    after that request's whole answer."""
    lanes = [FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=1)
    coordinator._row_kv = {0: (PREFIX, 512)}
    first = _request("first", PREFIX + [1])
    first.max_tokens = 500
    second = _request("second", PREFIX + [2])
    coordinator._affine_rows = {"first": 0}
    _waiting(lanes[0], first, second)

    coordinator._update_holds()

    assert lanes[0].held == set()  # first hits row 0; second prefills a copy


# Rows a row split filled hold no prefix snapshot: equal prefixes prefer others


def test_a_hit_prefers_a_row_with_snapshots_over_the_row_split_row():
    """Every row holds the shared prefix; row 0's came from the row split of the
    load's first request (no snapshot): the lookup takes row 1, which resumes."""
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._row_kv = {row: (PREFIX, 512) for row in range(4)}
    coordinator._split_rows = {0}

    assert coordinator._prefix_hit_limit(0, _request("r", PREFIX + [1])) == 512
    assert coordinator._claimed_rows["r"][0] == 1


def test_routing_prefers_a_lane_whose_row_has_the_snapshots():
    lanes = [FakeLane(), FakeLane()]
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512), 4: (PREFIX, 512)}
    coordinator._split_rows = {0}

    assert coordinator._pick_lane(_request("r", PREFIX + [1])) == 1
    assert coordinator._affine_rows == {"r": 4}


def test_the_split_row_is_used_when_it_alone_holds_the_prefix():
    """A conversation alone on the mesh: its last turn split, the next turn's
    prefix is only on that row."""
    coordinator = _row_local_coordinator([FakeLane()], per_lane_max=4)
    coordinator._row_kv = {0: (PREFIX, 512)}
    coordinator._split_rows = {0}

    assert coordinator._prefix_hit_limit(0, _request("r", PREFIX + [1])) == 512
    assert coordinator._claimed_rows["r"][0] == 0


def test_a_row_split_marks_its_row_and_a_later_prefill_unmarks_it():
    coordinator, _, merged = _row_split_step()
    coordinator.update_from_output(merged, _runner_output(row_split=True))
    assert coordinator._split_rows == {1}  # the split request's row

    out = _scheduled_output(["lone"])  # a slot prefill writes row 1 again
    out.num_scheduled_tokens = {"lone": 4096}
    coordinator._record_row_kv([out])
    assert coordinator._split_rows == set()


def test_a_slot_prefill_marks_no_row():
    coordinator, _, merged = _row_split_step()
    coordinator.update_from_output(merged, _runner_output(row_split=False))
    assert coordinator._split_rows == set()


# ---------------------------------------------------------------------------
# Gather: a prefill waits until arrivals have been quiet for GATHER_QUIET_S
# ---------------------------------------------------------------------------


def _gather_coordinator(arrivals, running=0, clock=None):
    """Lane 0 waits for requests that arrived at ``arrivals`` (seconds)."""
    lane = FakeLane(running=running)
    lane.waiting = [SimpleNamespace(request_id=f"r{i}") for i in range(len(arrivals))]
    coordinator = _make_coordinator([lane, FakeLane()])
    coordinator._arrived = {f"r{i}": t for i, t in enumerate(arrivals)}
    clock = clock if clock is not None else [0.0]
    coordinator._now = lambda: clock[0]
    return coordinator, lane, clock


@uses_gather
def test_a_prefill_waits_while_requests_keep_arriving():
    """A burst whose last request came 10 ms ago: more are likely on the way,
    so the prefill waits for them instead of taking the first few alone."""
    coordinator, _, _ = _gather_coordinator([0.0, 0.03], clock=[0.04])
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_the_prefill_runs_once_arrivals_have_been_quiet():
    coordinator, _, clock = _gather_coordinator([0.0, 0.03], clock=[0.04])
    coordinator._gather(TTSchedulingMode.PREFILL_ONLY)
    clock[0] = 0.03 + GATHER_QUIET_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_waiting_request_is_held_at_most_gather_max():
    """Arrivals that never pause (a steady stream) do not hold the oldest back
    longer than GATHER_MAX_S."""
    t = GATHER_MAX_S
    coordinator, _, _ = _gather_coordinator([0.0, t - 0.01], clock=[t])
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


class FakeFrontend:
    """Stands in for FrontendLoadReader: the API server accepted ``started``
    generation requests, finished ``ended`` and refused ``rejected``."""

    def __init__(self, started, ended=0, rejected=0):
        self.started, self.ended, self.rejected = started, ended, rejected

    def counts(self):
        if self.started is None:
            return None
        return self.started, self.ended, self.rejected


def _frontend_coordinator(arrivals, in_flight, clock_at, running=0, per_lane_max=4):
    """Lane 0 of two holds the requests that arrived at ``arrivals`` (and
    ``running`` decodes); the API server counts ``in_flight`` requests."""
    coordinator, lane, clock = _gather_coordinator(arrivals, running=running, clock=[clock_at])
    coordinator._per_lane_max = per_lane_max
    coordinator._frontend = FakeFrontend(in_flight)
    # The waiting and the running requests all reached the coordinator; the
    # rest of the API server's were missing when the last of them arrived.
    coordinator._arrivals_total = len(arrivals) + running
    coordinator._last_arrival = max(arrivals)
    coordinator._frontend_missing = max(0, (in_flight or 0) - coordinator._arrivals_total)
    return coordinator, lane, clock


def _arrive(coordinator, lane, req_id, at):
    """``req_id`` reaches the coordinator at ``at`` and waits on ``lane``."""
    lane.waiting.append(SimpleNamespace(request_id=req_id))
    coordinator._note_arrival(req_id, at)


@uses_gather
def test_a_prefill_waits_for_requests_the_api_server_still_holds():
    """The first of a burst of long prompts arrived 2 s ago, long past the quiet
    window and GATHER_MAX_S, but the API server holds 3 more: it waits."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=4, clock_at=2.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    # They arrive one by one. With the last one nothing more is coming, and the
    # oldest has waited longer than GATHER_MAX_S: the prefill runs at once.
    for i, (at, want) in enumerate(
        [
            (2.5, TTSchedulingMode.DECODE_ONLY),
            (5.0, TTSchedulingMode.DECODE_ONLY),
            (7.5, TTSchedulingMode.PREFILL_ONLY),
        ],
        start=1,
    ):
        clock[0] = at
        _arrive(coordinator, lane, f"r{i}", at)
        assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == want


@uses_gather
def test_a_released_refill_still_waits_for_the_api_servers_requests():
    """A refill gather let the first successors of a drained wave go after its
    short window; the rest are still being tokenized: the prefill waits."""
    coordinator, _, _ = _frontend_coordinator([0.0, 0.1], in_flight=4, clock_at=1.0)
    coordinator._refill_gather_released = True
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    coordinator._arrivals_total = 4  # the other two arrived (on another lane)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_slow_client_of_a_finished_request_is_not_waited_for():
    """An earlier request reached the engine and finished there; its client is
    still reading the response, so the API server still holds it. The new
    request is the only one that can prefill: it does not wait."""
    coordinator, _, _ = _frontend_coordinator([0.0], in_flight=2, clock_at=GATHER_QUIET_S)
    coordinator._arrivals_total = 2  # the finished one and the waiting one
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_refused_request_is_not_waited_for():
    """The API server answered one of its two requests with an error: it will
    never reach the engine."""
    coordinator, _, _ = _frontend_coordinator([0.0], in_flight=2, clock_at=GATHER_QUIET_S)
    coordinator._frontend.rejected = coordinator._frontend.ended = 1
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_drifted_count_is_corrected_when_the_api_server_is_idle():
    """A request that never arrived and was not counted as refused would be
    waited for. Once the API server holds no request the count starts afresh:
    the next lone request does not wait."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=2, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    # Both HTTP requests end; nothing is open.
    coordinator._frontend.ended = 2
    lane.waiting = []
    coordinator._gather(TTSchedulingMode.PREFILL_ONLY)
    assert coordinator._frontend_offset == 1
    # A new lone request: accepted, arrived, and not held back by the old one.
    coordinator._frontend.started = 3
    _arrive(coordinator, lane, "next", 5.0)
    clock[0] = 5.0 + GATHER_QUIET_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_more_arrivals_than_accepted_requests_do_not_hide_later_ones():
    """One HTTP request made two engine requests (n=2): the surplus is
    absorbed, and a later burst is still waited for."""
    coordinator, lane, clock = _frontend_coordinator([0.0, 0.0], in_flight=1, clock_at=GATHER_QUIET_S)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == -1
    coordinator._frontend.started = 3  # two more accepted, not here yet
    clock[0] = 2.0
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_a_lone_request_does_not_wait_for_the_api_server():
    """The API server counts only the request the engine already has."""
    coordinator, _, _ = _frontend_coordinator([0.0], in_flight=1, clock_at=GATHER_QUIET_S)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_requests_the_engine_already_runs_are_not_awaited():
    """Two decode and one waits: the API server's three are all in the engine."""
    coordinator, _, _ = _frontend_coordinator([0.0], in_flight=3, clock_at=GATHER_QUIET_S, running=2)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_no_wait_when_the_waiting_requests_fill_every_free_slot():
    """8 slots (2 lanes of 4), 8 waiting: the ninth could not join anyway."""
    coordinator, _, _ = _frontend_coordinator([0.0] * 8, in_flight=9, clock_at=GATHER_QUIET_S)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_the_wait_for_the_api_server_is_bounded():
    """Requests keep arriving (on a full lane) but two never do: the prefill
    waits no longer than GATHER_FRONTEND_MAX_S from the oldest waiting request,
    and then stops counting the two."""
    coordinator, _, clock = _frontend_coordinator([0.0], in_flight=3, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    coordinator._last_arrival = GATHER_FRONTEND_MAX_S - 1
    clock[0] = GATHER_FRONTEND_MAX_S - 0.5
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = GATHER_FRONTEND_MAX_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == 2


@uses_gather
def test_the_wait_for_the_api_server_ends_when_arrivals_stop():
    """The count says one more is on its way, but nothing has reached the
    engine for GATHER_FRONTEND_IDLE_S while other requests stay open: the
    prefill runs instead of waiting for the bound."""
    coordinator, _, clock = _frontend_coordinator([0.0], in_flight=2, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = GATHER_FRONTEND_IDLE_S - 0.01
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = GATHER_FRONTEND_IDLE_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_wait_since is None


@uses_gather
def test_the_idle_window_comes_from_the_coordinator():
    coordinator, _, clock = _frontend_coordinator([0.0], in_flight=2, clock_at=1.0)
    coordinator._gather_frontend_idle_s = 30.0
    clock[0] = 29.0
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = 30.0
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_request_the_wait_gave_up_on_is_not_waited_for_again():
    """A count that runs one ahead under steady load, where the API server is
    never idle: the first prefill pays the idle window, then the request is
    written off and the next lone request does not wait."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=2, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = GATHER_FRONTEND_IDLE_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == 1
    # The next request: accepted and arrived, the old one still open.
    coordinator._frontend.started = 3
    lane.waiting = []
    _arrive(coordinator, lane, "next", 20.0)
    clock[0] = 21.0  # past the quiet window, far inside the idle window
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_burst_accepted_before_the_wait_gives_up_stays_counted():
    """The wait gives up on a request that made no progress. A burst the API
    server accepted just before that is not written off with it: its first
    arrival waits for the rest."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=2, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    coordinator._frontend.started = 10  # 8 long prompts posted at 9.5 s
    clock[0] = GATHER_FRONTEND_IDLE_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == 1
    lane.waiting = []
    _arrive(coordinator, lane, "b0", 12.0)
    clock[0] = 12.5
    assert coordinator._frontend_coming(1) == 7
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_a_written_off_request_that_arrives_is_counted_back():
    """The wait gave up on a slow request that then arrives after all: the
    count is not left one short, and the next burst is waited for in full."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=2, clock_at=1.0)
    coordinator._gather(TTSchedulingMode.PREFILL_ONLY)
    clock[0] = GATHER_FRONTEND_IDLE_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    # The slow one arrives: nothing more is on its way.
    _arrive(coordinator, lane, "slow", 15.0)
    clock[0] = 15.0 + GATHER_QUIET_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == 0
    # Two more accepted, one here: the prefill waits for the other.
    coordinator._frontend.started = 4
    lane.waiting = []
    _arrive(coordinator, lane, "b0", 30.0)
    clock[0] = 31.0
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_a_wait_that_ends_with_full_slots_writes_nothing_off():
    """The waiting requests filled every free slot before the rest arrived:
    not a timeout, the ones still on their way stay counted."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=10, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    for i in range(1, 8):
        _arrive(coordinator, lane, f"r{i}", 2.0)
    clock[0] = 2.0 + GATHER_QUIET_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == 0


@uses_gather
def test_a_wait_that_was_dropped_writes_nothing_off_later():
    """The step stops wanting a prefill while a wait runs (the waiting request
    was aborted): the wait is over, and a later prefill that does not wait
    writes nothing off."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=2, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    assert coordinator._gather(TTSchedulingMode.DECODE_ONLY) == TTSchedulingMode.DECODE_ONLY
    assert coordinator._frontend_wait_since is None
    clock[0] = 50.0
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == 0


@uses_gather
def test_a_burst_of_32_prompts_of_1m_tokens_shares_one_prefill():
    """32 prompts tokenized in turn reach the engine 2.6 s apart (~81 s for the
    last): the prefill waits for every one of them and runs with the 32nd."""
    gap = 2.6
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=32, clock_at=0.0, per_lane_max=16)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    for i in range(1, 32):
        clock[0] = i * gap - 0.01  # just before the next one: still waiting
        assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
        clock[0] = i * gap
        _arrive(coordinator, lane, f"r{i}", clock[0])
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._frontend_offset == 0


@uses_gather
def test_an_arrival_restarts_the_api_server_idle_window():
    """A burst tokenized slowly keeps the wait alive past GATHER_FRONTEND_IDLE_S
    as long as each request comes within it of the previous one."""
    coordinator, lane, clock = _frontend_coordinator([0.0], in_flight=3, clock_at=1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    at = GATHER_FRONTEND_IDLE_S - 1
    _arrive(coordinator, lane, "r1", at)
    clock[0] = at + GATHER_FRONTEND_IDLE_S - 1
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


def test_add_request_notes_the_arrival_and_what_the_api_server_still_misses():
    lanes = [FakeLane(), FakeLane()]
    for lane in lanes:
        lane.add_request = lambda request, lane=lane: lane.waiting.append(request)
    coordinator = _row_local_coordinator(lanes, per_lane_max=4)
    coordinator._now = lambda: 7.0
    coordinator._frontend = FakeFrontend(3)

    coordinator.add_request(_request("r", PREFIX + [1]))

    assert coordinator._arrived == {"r": 7.0}
    assert (coordinator._arrivals_total, coordinator._last_arrival) == (1, 7.0)
    assert coordinator._frontend_missing == 2


@uses_gather
@pytest.mark.parametrize("in_flight", [None, 0])
def test_without_the_api_servers_count_the_gather_is_unchanged(in_flight):
    """No middleware (None) or nothing counted: only the quiet window."""
    coordinator, _, _ = _frontend_coordinator([0.0], in_flight=in_flight, clock_at=GATHER_QUIET_S)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_the_wait_for_the_api_server_can_be_turned_off():
    coordinator, _, _ = _frontend_coordinator([0.0], in_flight=4, clock_at=GATHER_QUIET_S)
    coordinator._gather_frontend_max_s = 0.0
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@pytest.mark.parametrize("api_servers, counted", [(1, True), (2, False)])
def test_several_api_servers_turn_the_api_server_wait_off(tmp_path, monkeypatch, api_servers, counted):
    """With --api-server-count above 1 every API server process writes the
    same counters, so the coordinator does not read them."""
    from vllm_tt_plugin.frontend_load import FRONTEND_LOAD_FILE_ENV

    monkeypatch.setenv(FRONTEND_LOAD_FILE_ENV, str(tmp_path / "load.bin"))
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(_api_process_count=api_servers),
        additional_config={"tt": {}},
    )
    assert (frontend_load_reader(config) is not None) == counted


@pytest.mark.parametrize(
    "reader, key, default",
    [
        (gather_frontend_max_s, "gather_frontend_max_ms", GATHER_FRONTEND_MAX_S),
        (gather_frontend_idle_s, "gather_frontend_idle_ms", GATHER_FRONTEND_IDLE_S),
    ],
)
def test_the_api_server_wait_comes_from_the_tt_config(reader, key, default):
    assert reader(SimpleNamespace(additional_config={"tt": {}})) == default
    assert reader(SimpleNamespace(additional_config={"tt": {key: 1500}})) == 1.5


@pytest.mark.parametrize("key", ["gather_frontend_max_ms", "gather_frontend_idle_ms"])
@pytest.mark.parametrize("value", [-1, 3_600_001, "5", True])
def test_a_bad_api_server_wait_is_refused(key, value):
    config = SimpleNamespace(additional_config={"tt": {key: value}})
    reader = gather_frontend_max_s if key.endswith("max_ms") else gather_frontend_idle_s
    with pytest.raises(ValueError, match=key):
        reader(config)



def _successor(arrived_at, last_busy, clock_at, last_wave_singleton=True):
    """One request on an idle mesh: arrived at ``arrived_at``, the mesh last
    busy at ``last_busy``, the previous prefill wave of one or not."""
    coordinator, _, clock = _gather_coordinator([arrived_at], clock=[clock_at])
    coordinator._last_busy = last_busy
    coordinator._last_wave_singleton = last_wave_singleton
    return coordinator, clock


@uses_gather
def test_a_concurrency_1_successor_waits_only_the_short_window():
    """Its predecessor finished 5 ms before it came: it prefills after
    GATHER_SINGLETON_S, not the full quiet window."""
    coordinator, clock = _successor(arrived_at=0.0, last_busy=-0.005, clock_at=0.01)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = GATHER_SINGLETON_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_burst_after_an_idle_gap_keeps_the_full_window():
    """A new benchmark point's first request (the mesh idle for seconds after
    a run of single waves) waits the full window, so the rest of its burst
    joins it instead of it prefilling alone."""
    coordinator, clock = _successor(arrived_at=0.0, last_busy=-5.0, clock_at=GATHER_SINGLETON_S)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = GATHER_QUIET_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_the_first_request_keeps_the_full_window():
    """No wave yet (and never busy): the full window, whatever came before."""
    coordinator, _ = _successor(
        arrived_at=0.0, last_busy=None, clock_at=GATHER_SINGLETON_S, last_wave_singleton=False
    )
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_after_a_wave_of_several_the_next_lone_request_keeps_the_full_window():
    """A wave of two ends the single-request run: the next lone request may be
    the first of another burst."""
    coordinator, lane, clock = _gather_coordinator([0.0, 0.01], clock=[0.01 + GATHER_QUIET_S])
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._last_wave_singleton is False
    lane.waiting = [SimpleNamespace(request_id="next")]
    coordinator._arrived = {"next": 1.0}
    coordinator._last_busy = 0.99
    clock[0] = 1.0 + GATHER_SINGLETON_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_a_lone_wave_makes_the_next_lone_request_a_successor():
    coordinator, lane, clock = _gather_coordinator([0.0], clock=[GATHER_QUIET_S])
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._last_wave_singleton is True


@uses_gather
def test_a_running_request_marks_the_mesh_busy_even_on_a_decode_step():
    coordinator, _, clock = _gather_coordinator([], running=1, clock=[3.0])
    coordinator._gather(TTSchedulingMode.DECODE_ONLY)
    assert coordinator._last_busy == 3.0


@pytest.mark.parametrize(
    "tt, want",
    [({}, GATHER_SINGLETON_S), ({"gather_singleton_ms": 0}, 0.0), ({"gather_singleton_ms": 50}, 0.05)],
)
def test_the_successor_window_comes_from_the_tt_config(tt, want):
    config = SimpleNamespace(additional_config={"tt": tt})
    assert lane_scheduler.gather_singleton_s(config) == pytest.approx(want)


@pytest.mark.parametrize("value", [-1, 201, "20", True])
def test_a_bad_successor_window_is_refused(value):
    config = SimpleNamespace(additional_config={"tt": {"gather_singleton_ms": value}})
    with pytest.raises(ValueError, match="gather_singleton_ms"):
        lane_scheduler.gather_singleton_s(config)


@uses_gather
def test_a_lone_request_waits_only_the_quiet_window():
    """Concurrency 1: the only cost is GATHER_QUIET_S of extra TTFT."""
    coordinator, _, clock = _gather_coordinator([0.0], clock=[0.0])
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY
    clock[0] = GATHER_QUIET_S
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_held_request_does_not_count():
    """A request held for its row (``_update_holds``) is not admissible: it
    neither starts nor extends a gather."""
    coordinator, lane, _ = _gather_coordinator([0.0], clock=[0.01])
    lane.held = {"r0"}
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_partial_prefill_never_waits():
    coordinator, lane, _ = _gather_coordinator([0.0], clock=[0.01])
    lane.running.append(SimpleNamespace(is_prefill_chunk=True))
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_prefill_in_flight_is_not_a_partial_prefill():
    """Async scheduling: a request whose whole prompt is in the step in flight
    is still is_prefill_chunk (a placeholder for its pending output token); it
    decodes next, so it does not cut the gather short."""
    coordinator, lane, _ = _gather_coordinator([0.0], clock=[0.01])
    lane.running.append(
        SimpleNamespace(is_prefill_chunk=True, num_computed_tokens=17408, num_tokens=17408)
    )
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_a_prompt_not_fully_scheduled_is_still_a_partial_prefill():
    coordinator, lane, _ = _gather_coordinator([0.0], clock=[0.01])
    lane.running.append(
        SimpleNamespace(is_prefill_chunk=True, num_computed_tokens=4096, num_tokens=17408)
    )
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_preempted_request_recomputing_its_outputs_is_still_a_partial_prefill():
    """Its prompt is recomputed but the tokens it generated before preemption
    are not: that continuation never waits for a gather."""
    coordinator, lane, _ = _gather_coordinator([0.0], clock=[0.01])
    lane.running.append(
        SimpleNamespace(
            is_prefill_chunk=True, num_computed_tokens=17408, num_prompt_tokens=17408, num_tokens=17408 + 300
        )
    )
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_decode_step_is_left_alone():
    coordinator, _, _ = _gather_coordinator([0.0], running=2, clock=[0.01])
    assert coordinator._gather(TTSchedulingMode.DECODE_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_add_request_records_the_arrival():
    coordinator = _make_coordinator([FakeLane()])
    coordinator._now = lambda: 12.5
    coordinator.lanes[0].add_request = lambda request: None
    coordinator._pick_lane = lambda request=None: 0
    coordinator.add_request(SimpleNamespace(request_id="a"))
    assert coordinator._arrived == {"a": 12.5}


@uses_gather
def test_schedule_runs_a_decode_step_while_gathering():
    """End to end through schedule(): the lanes are scheduled in decode mode."""
    coordinator, lane, _ = _gather_coordinator([0.0], running=2, clock=[0.01])
    coordinator.schedule()
    assert lane.scheduled_modes[-1] == TTSchedulingMode.DECODE_ONLY


def _two_lane_gather(old_at, fresh_at, clock_at, full_lane=True, per_lane_max=4):
    """Lane 0 holds an old waiter (arrived at old_at), full or not; lane 1 a fresh one (fresh_at)."""
    lane0 = FakeLane(running=per_lane_max if full_lane else 0)
    lane0.waiting = [SimpleNamespace(request_id="old")]
    lane1 = FakeLane()
    lane1.waiting = [SimpleNamespace(request_id="fresh")]
    coordinator = _make_coordinator([lane0, lane1], per_lane_max=per_lane_max)
    coordinator._arrived = {"old": old_at, "fresh": fresh_at}
    clock = [clock_at]
    coordinator._now = lambda: clock[0]
    return coordinator, lane0, clock


@uses_gather
def test_an_old_waiter_on_a_full_lane_does_not_cut_a_fresh_gather_short():
    """Djordje's review: a request waiting on a lane with no free slot cannot prefill with a fresh one on another
    lane, so its old arrival (past GATHER_MAX_S) must not end the fresh request's gather; it still waits."""
    coordinator, _, _ = _two_lane_gather(old_at=0.0, fresh_at=GATHER_MAX_S + 0.99, clock_at=GATHER_MAX_S + 1.0)
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.DECODE_ONLY


@uses_gather
def test_the_blocked_waiter_keeps_its_arrival_time_until_its_lane_frees():
    """Its arrival is kept while it is blocked: once its lane has a free slot it counts from when it arrived (long
    past GATHER_MAX_S), so the prefill runs at once instead of gathering for it again."""
    coordinator, lane0, _ = _two_lane_gather(old_at=0.0, fresh_at=GATHER_MAX_S + 0.99, clock_at=GATHER_MAX_S + 1.0)
    coordinator._gather(TTSchedulingMode.PREFILL_ONLY)
    assert coordinator._arrived["old"] == 0.0
    lane0.running = lane0.running[:-1]  # a slot frees on its lane
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_held_request_keeps_its_arrival_time_until_released():
    """A request held for its row (TEN-129) does not count while held, but keeps its arrival: released after
    GATHER_MAX_S, it prefills at once."""
    coordinator, lane, clock = _gather_coordinator([0.0], clock=[0.01])
    lane.held = {"r0"}
    coordinator._gather(TTSchedulingMode.PREFILL_ONLY)
    assert coordinator._arrived == {"r0": 0.0}
    lane.held = set()
    clock[0] = GATHER_MAX_S + 0.1
    assert coordinator._gather(TTSchedulingMode.PREFILL_ONLY) == TTSchedulingMode.PREFILL_ONLY


@uses_gather
def test_a_released_refill_does_not_gather_twice():
    coordinator, _, _ = _gather_coordinator(
        [0.0, 0.01],
        clock=[0.02],
    )

    coordinator._refill_gather_released = True

    assert (
        coordinator._gather(TTSchedulingMode.PREFILL_ONLY)
        == TTSchedulingMode.PREFILL_ONLY
    )

    # Ordinary arrivals still use the TEN-140/TEN-161 gather.
    coordinator._refill_gather_released = False

    assert (
        coordinator._gather(TTSchedulingMode.PREFILL_ONLY)
        == TTSchedulingMode.DECODE_ONLY
    )
