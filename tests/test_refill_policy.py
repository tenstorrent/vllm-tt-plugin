# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Batched slot refills (refill_policy.py) and the lane coordinator's use of them."""

from types import SimpleNamespace

import pytest

from tests.test_lane_scheduler import FAKE_MAX_TOKENS, FakeLane, _make_coordinator
from vllm_tt_plugin.refill_policy import (
    DEFAULT_DRAIN_TOKENS,
    DEFAULT_GATHER_MS,
    DEFAULT_MAX_WAIT_MS,
    RefillPolicy,
)
from vllm_tt_plugin.scheduler import TTSchedulingMode
from vllm_tt_plugin.spec_decode import MODEL_OWNED_PROPOSER


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _policy(
    min_batch=8,
    max_wait_s=2.0,
    drain_tokens=DEFAULT_DRAIN_TOKENS,
    gather_s=DEFAULT_GATHER_MS / 1000.0,
):
    clock = Clock()
    policy = RefillPolicy(
        min_batch=min_batch,
        max_wait_s=max_wait_s,
        drain_tokens=drain_tokens,
        gather_s=gather_s,
        clock=clock,
    )
    return policy, clock


def _live(*remaining, prefix="r"):
    """Running decodes: request id -> tokens left to max_tokens."""
    return {f"{prefix}{i}": left for i, left in enumerate(remaining)}


def _vllm_config(spec=True, tt=None):
    speculative_config = (
        SimpleNamespace(
            method="custom_class", model=MODEL_OWNED_PROPOSER, num_speculative_tokens=3
        )
        if spec
        else None
    )
    additional = {"tt": tt} if tt is not None else {}
    return SimpleNamespace(
        speculative_config=speculative_config, additional_config=additional
    )


# --- configuration --------------------------------------------------------------------


def test_on_by_default_with_speculative_decoding_drain_every_slot():
    policy = RefillPolicy.from_config(_vllm_config(spec=True), total_slots=32)
    assert policy is not None
    assert policy.min_batch == 32
    assert policy.max_wait_s == DEFAULT_MAX_WAIT_MS / 1000
    assert policy.drain_tokens == DEFAULT_DRAIN_TOKENS == 128


def test_off_by_default_without_speculative_decoding():
    assert RefillPolicy.from_config(_vllm_config(spec=False), total_slots=32) is None


def test_config_overrides_and_min_batch_one_turns_it_off():
    policy = RefillPolicy.from_config(
        _vllm_config(
            tt={
                "spec_refill_min_batch": 8,
                "spec_refill_max_wait_ms": 500,
                "spec_refill_drain_tokens": 0,
            }
        ),
        total_slots=32,
    )
    assert (policy.min_batch, policy.max_wait_s, policy.drain_tokens) == (8, 0.5, 0)
    assert (
        RefillPolicy.from_config(
            _vllm_config(tt={"spec_refill_min_batch": 1}), total_slots=32
        )
        is None
    )
    # min_batch 1 turns batching off whatever the drain says.
    assert (
        RefillPolicy.from_config(
            _vllm_config(
                tt={"spec_refill_min_batch": 1, "spec_refill_drain_tokens": 512}
            ),
            total_slots=32,
        )
        is None
    )
    # Plain decoding can opt in.
    plain = RefillPolicy.from_config(
        _vllm_config(spec=False, tt={"spec_refill_min_batch": 4}), 32
    )
    assert (plain.min_batch, plain.drain_tokens) == (4, DEFAULT_DRAIN_TOKENS)


def test_gather_window_default_and_override():
    default = RefillPolicy.from_config(_vllm_config(), total_slots=32)
    assert default.gather_s == DEFAULT_GATHER_MS / 1000.0 == 0.2
    longer = RefillPolicy.from_config(
        _vllm_config(tt={"spec_refill_gather_ms": 750}), total_slots=32
    )
    assert longer.gather_s == 0.75
    off = RefillPolicy.from_config(
        _vllm_config(tt={"spec_refill_gather_ms": 0}), total_slots=32
    )
    assert off.gather_s == 0


def test_drain_tokens_override():
    policy = RefillPolicy.from_config(
        _vllm_config(tt={"spec_refill_drain_tokens": 512}), total_slots=32
    )
    assert (policy.min_batch, policy.drain_tokens) == (32, 512)


def test_min_batch_is_capped_at_the_slots():
    assert (
        RefillPolicy.from_config(
            _vllm_config(tt={"spec_refill_min_batch": 64}), total_slots=32
        ).min_batch
        == 32
    )


@pytest.mark.parametrize(
    "tt",
    [
        {"spec_refill_min_batch": 0},
        {"spec_refill_min_batch": "8"},
        {"spec_refill_min_batch": True},
        {"spec_refill_max_wait_ms": -1},
        {"spec_refill_max_wait_ms": "2000"},
        {"spec_refill_drain_tokens": -1},
        {"spec_refill_drain_tokens": 1.5},
        {"spec_refill_drain_tokens": "128"},
        {"spec_refill_drain_tokens": False},
        {"spec_refill_gather_ms": -1},
        {"spec_refill_gather_ms": "200"},
        {"spec_refill_gather_ms": True},
    ],
)
def test_bad_config_raises(tt):
    with pytest.raises(ValueError):
        RefillPolicy.from_config(_vllm_config(tt=tt), total_slots=32)


# --- the drain ------------------------------------------------------------------------


def test_drains_a_wave_past_the_wall_clock_cap():
    # One wave's finishers spread over ~2.5 s, longer than the 2 s cap: the
    # drain holds until the last near-done request finishes, however long.
    policy, clock = _policy(min_batch=32, max_wait_s=2.0)
    live = _live(*[40] * 31)  # 1 finished, 31 within 128 tokens of done
    assert policy.hold(free=1, admissible=1, remaining=live, continuation=False)
    for finished in range(1, 31):
        clock.now += 0.5
        live.pop(f"r{finished}")
        assert policy.hold(1 + finished, 1 + finished, live, False)
    assert clock.now - 100.0 > 2.0
    # The last one finishes: nothing decodes, all 32 slots refill together.
    live.clear()
    assert not policy.hold(32, 32, live, False)


def test_a_long_request_is_not_waited_for():
    # A request with max_tokens 4096, 4000 tokens from done, and a wave of
    # finishers: drain the finishers, then refill without the long one.
    policy, clock = _policy(min_batch=32, max_wait_s=2.0)
    live = {"long": 4000, **_live(*[30] * 30)}
    assert policy.hold(1, 1, live, False)
    clock.now += 1.0
    assert policy.hold(16, 16, {"long": 3990, **_live(*[5] * 15)}, False)
    clock.now += 1.5  # the wave drained, 2.5 s after the hold started
    assert not policy.hold(31, 31, {"long": 3980}, False)


def test_long_requests_alone_get_the_short_settle():
    # Only long requests decode: no drain, the min_batch / max_wait settle.
    policy, clock = _policy(min_batch=32, max_wait_s=2.0)
    long = {"long0": 4000, "long1": 4000}
    assert policy.hold(2, 2, long, False)
    clock.now += 1.9
    assert policy.hold(2, 2, long, False)
    clock.now += 0.1
    assert not policy.hold(2, 2, long, False)


def test_a_burst_beside_one_decoding_request_is_not_held():
    # 32 requests at once on an idle mesh: the first is prefilled alone and
    # decodes; the other 31 (all near done with OSL 128) must not wait for its
    # whole output (Galaxy 2026-11-30: mean TTFT 11.0 s against 5.4 s plain).
    policy, _ = _policy(min_batch=32, max_wait_s=2.0, drain_tokens=128)
    assert not policy.hold(31, 31, {"first": 127}, False)
    # Beside a long request too (the settle).
    assert not policy.hold(31, 31, {"long": 4000}, False)


def test_a_hold_starts_when_it_waits_for_as_many_as_it_delays():
    policy, _ = _policy(min_batch=32, max_wait_s=2.0, drain_tokens=128)
    assert policy.hold(2, 2, _live(10, 10, 500), False)  # 2 near done, 2 waiting
    policy, _ = _policy(min_batch=32, max_wait_s=2.0, drain_tokens=128)
    assert not policy.hold(3, 3, _live(10, 10, 500), False)  # 3 waiting
    policy, _ = _policy(min_batch=32, max_wait_s=2.0, drain_tokens=128)
    assert not policy.hold(2, 2, _live(500), False)  # the settle: 1 decoding


def test_requests_coming_near_done_during_a_hold_do_not_extend_it():
    # Long requests that cross the drain bound after the hold started are not
    # waited for: the hold is bounded by the requests near done at its start.
    policy, clock = _policy(min_batch=32, max_wait_s=2.0, drain_tokens=128)
    assert policy.hold(1, 1, {"near": 10, "far": 130}, False)
    clock.now += 3.0
    assert policy.hold(1, 1, {"near": 1, "far": 100}, False)
    # "near" finished; "far" is now within 128 tokens, but joined late.
    assert not policy.hold(2, 2, {"far": 99}, False)


def test_drain_bound_is_inclusive():
    policy, clock = _policy(min_batch=32, max_wait_s=0.0, drain_tokens=128)
    assert policy.hold(1, 1, {"a": 128}, False)
    policy, clock = _policy(min_batch=32, max_wait_s=0.0, drain_tokens=128)
    assert not policy.hold(1, 1, {"a": 129}, False)


def test_drain_tokens_zero_is_the_wall_clock_cap():
    # drain_tokens 0: the PR #7 policy (min_batch, at most max_wait).
    policy, clock = _policy(min_batch=32, max_wait_s=2.0, drain_tokens=0)
    live = _live(*[1] * 31)
    assert policy.hold(1, 1, live, False)
    clock.now += 2.0
    assert not policy.hold(1, 1, live, False)


def test_min_batch_free_slots_end_a_drain():
    policy, _ = _policy(min_batch=8)
    live = _live(*[10] * 31)
    assert policy.hold(1, 1, live, False)
    assert not policy.hold(8, 8, _live(*[5] * 24), False)


def test_a_refill_starts_a_new_episode():
    policy, clock = _policy(min_batch=32, max_wait_s=2.0)
    assert policy.hold(1, 1, _live(10), False)
    assert not policy.hold(32, 32, {}, False)  # drained: refill, episode ends
    # A new episode records its own near-done set and timer.
    clock.now += 10.0
    assert policy.hold(1, 1, _live(20, prefix="w2-"), False)
    clock.now += 5.0
    assert policy.hold(1, 1, _live(1, prefix="w2-"), False)


# --- the settle (no near-done request) ------------------------------------------------


def test_counts_free_slots_not_waiting_requests():
    # A client with a fixed number of requests in flight sends one request per
    # finished one: one waiting request per free slot, never a batch. Still held
    # until min_batch slots are free.
    policy, _ = _policy(min_batch=8, drain_tokens=0)
    assert policy.hold(
        free=3, admissible=3, remaining=_live(*[99] * 29), continuation=False
    )
    assert not policy.hold(8, 8, _live(*[99] * 24), False)


def test_the_settle_is_bounded_from_the_first_held_step():
    policy, clock = _policy(min_batch=8, max_wait_s=2.0, drain_tokens=0)
    live = _live(*[500] * 31)
    assert policy.hold(1, 1, live, False)
    clock.now += 1.9
    assert policy.hold(1, 1, live, False)
    clock.now += 0.1
    assert not policy.hold(1, 1, live, False)  # 2 s held: refill what fits
    # The next hold starts its own timer.
    clock.now += 5.0
    assert policy.hold(1, 1, live, False)


def test_the_settle_counts_the_drain_time():
    # A drain longer than max_wait refills as soon as it ends: no extra settle.
    policy, clock = _policy(min_batch=32, max_wait_s=2.0)
    assert policy.hold(1, 1, {"near": 5, "long": 4000}, False)
    clock.now += 3.0
    assert not policy.hold(2, 2, {"long": 3990}, False)


@pytest.mark.parametrize(
    "free, admissible, remaining, continuation",
    [
        (1, 1, {}, False),  # nothing decodes: holding makes no progress
        (1, 1, {"a": 10}, True),  # a partial prefill waits for its next chunk
        (4, 0, {"a": 10}, False),  # nothing waiting fits a free slot
    ],
)
def test_never_holds_when_the_step_must_prefill(
    free, admissible, remaining, continuation
):
    policy, _ = _policy(min_batch=8)
    assert not policy.hold(free, admissible, remaining, continuation)


def test_a_partial_prefill_mid_drain_is_not_held():
    policy, _ = _policy(min_batch=32)
    assert policy.hold(1, 1, _live(*[10] * 31), False)
    assert not policy.hold(1, 1, _live(*[9] * 30), True)


# --- the lane coordinator -------------------------------------------------------------


def test_coordinator_decodes_while_a_wave_drains():
    # 8 lanes x 4 slots; one lane has a free slot and its one replacement
    # request waiting (a client with 32 requests in flight), the rest decode,
    # all near done.
    lanes = [FakeLane(running=3, waiting=1, remaining=[20, 30, 40])] + [
        FakeLane(running=4, remaining=[50] * 4) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, clock = _policy(min_batch=32, max_wait_s=2.0)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY
    clock.now += 10.0  # past any wall-clock cap: still draining
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY


def test_coordinator_reads_remaining_tokens_from_the_requests():
    lanes = [FakeLane(running=1, waiting=1, remaining=[7])]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    seen = []

    class Spy:
        def hold(self, free, admissible, remaining, continuation):
            seen.append((free, admissible, dict(remaining), continuation))
            return False

    coordinator._refill = Spy()
    coordinator._negotiate_forced_mode()
    request_id = lanes[0].running[0].request_id
    assert seen == [(3, 1, {request_id: 7}, False)]


def test_coordinator_an_inflight_prefill_is_no_partial_prefill():
    # A wave drains (near-done decodes); lane 0 also runs a request whose whole
    # prompt was scheduled and whose prefill is in flight, still flagged
    # is_prefill_chunk (async scheduling), and one request waits. The in-flight
    # prefill needs no prefill step: the hold stands, and it counts as a fresh
    # decode (never near done).
    lanes = [
        FakeLane(running=2, waiting=1, remaining=[20, 30], inflight_prefills=1)
    ] + [FakeLane(running=4, remaining=[50] * 4) for _ in range(7)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    seen = []

    class Spy:
        def hold(self, free, admissible, remaining, continuation):
            seen.append((free, admissible, dict(remaining), continuation))
            return False

    coordinator._refill = Spy()
    coordinator._negotiate_forced_mode()
    inflight = lanes[0].running[2]
    ((free, admissible, remaining, continuation),) = seen
    assert not continuation, "an in-flight prefill is not a partial prefill"
    assert remaining[inflight.request_id] == FAKE_MAX_TOKENS, (
        "it counts as a fresh decode"
    )
    coordinator._refill, _ = _policy(min_batch=32, max_wait_s=2.0)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY


def test_coordinator_a_half_scheduled_prompt_is_a_partial_prefill():
    lanes = [FakeLane(running=2, waiting=1, remaining=[20, 30], partial_prefills=1)] + [
        FakeLane(running=4, remaining=[50] * 4) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, _ = _policy(min_batch=32, max_wait_s=2.0)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY, (
        "its next chunk goes on"
    )


def test_coordinator_refills_beside_a_long_request():
    # Lane 0 runs a request 4000 tokens from done; the other lanes' requests
    # finished and 31 requests wait: refill now, do not wait for the long one.
    lanes = [FakeLane(running=1, waiting=3, remaining=[4000])] + [
        FakeLane(running=0, waiting=4) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, clock = _policy(min_batch=32, max_wait_s=2.0)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_coordinator_refills_when_the_drain_ends():
    # Lane 0: a long request and 3 waiting; lanes 1..7: 28 requests near done.
    lanes = [FakeLane(running=1, waiting=3, remaining=[4000])] + [
        FakeLane(running=4, remaining=[5] * 4) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, clock = _policy(min_batch=32, max_wait_s=2.0)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY
    clock.now += 2.5
    # The near-done requests finished; the long one keeps decoding.
    for i in range(1, 8):
        coordinator.lanes[i] = FakeLane(running=0, waiting=4)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_coordinator_refills_when_min_batch_slots_are_free():
    # 8 slots free across the lanes, one replacement request waiting for
    # each.
    lanes = [FakeLane(running=3, waiting=1) for _ in range(8)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, _ = _policy(min_batch=8)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_coordinator_no_prefill_when_nothing_waiting_fits_a_free_slot():
    # Lane 0 has 4 free slots but nothing waiting; lane 1 waits with no free
    # slot (requests never move between lanes): no prefill.
    lanes = [FakeLane(running=0), FakeLane(running=4, waiting=5)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, _ = _policy(min_batch=8)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY
    # A slot frees in lane 1: 5 slots free, below min_batch, the rest near
    # done: held.
    coordinator.lanes[1] = FakeLane(running=3, waiting=5)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY


def test_coordinator_prefills_when_nothing_decodes():
    lanes = [FakeLane(running=0, waiting=4) for _ in range(8)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, _ = _policy(min_batch=32)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_coordinator_continues_a_partial_prefill_at_once():
    lanes = [FakeLane(running=2, partial_prefills=1, waiting=8)] + [
        FakeLane(running=4) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, _ = _policy(min_batch=32)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_coordinator_counts_grammar_blocked_requests_as_waiting():
    lanes = [FakeLane(running=0, skipped_waiting=4), FakeLane(running=4)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, _ = _policy(min_batch=4)
    # 4 slots free, 4 waiting (all grammar-blocked) can take them: refill.
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_coordinator_without_a_policy_refills_each_slot_at_once():
    lanes = [FakeLane(running=3, waiting=8)] + [
        FakeLane(running=4, waiting=8) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


@pytest.mark.parametrize("missing", [1, 2])
def test_drained_wave_waits_for_its_last_successors(missing):
    """Free slots do not imply that their successors have arrived."""
    policy, clock = _policy(min_batch=32)

    assert policy.hold(1, 1, _live(*[40] * 31), False)

    clock.now += 1.5
    assert policy.hold(
        32 - missing,
        32 - missing,
        _live(*[1] * missing),
        False,
    )

    # The last predecessors finished, but their successors are in transit.
    clock.now += 0.1
    assert policy.hold(32, 32 - missing, {}, False)

    # Their successors arrive: prefill the whole wave immediately.
    clock.now += 0.02
    assert not policy.hold(32, 32, {}, False)


def test_final_refill_gather_has_a_bounded_wait():
    policy, clock = _policy(min_batch=32)

    assert policy.hold(1, 1, _live(*[40] * 31), False)

    # The drain can outlast the original settle timeout.
    clock.now += 3.0
    assert policy.hold(32, 30, {}, False)

    clock.now += 0.1
    assert policy.hold(32, 30, {}, False)

    # No more successors arrive: release the available batch.
    clock.now += 0.11
    assert not policy.hold(32, 30, {}, False)


def test_final_refill_gather_does_not_delay_a_full_batch():
    policy, clock = _policy(min_batch=32)

    assert policy.hold(1, 1, _live(*[40] * 31), False)

    clock.now += 3.0
    assert not policy.hold(32, 32, {}, False)


def test_final_refill_gather_does_not_delay_a_fresh_burst():
    policy, _ = _policy(min_batch=32)

    # No preceding refill episode.
    assert not policy.hold(32, 30, {}, False)


def test_final_refill_gather_does_not_delay_continuation():
    policy, clock = _policy(min_batch=32)

    assert policy.hold(1, 1, _live(*[40] * 31), False)

    clock.now += 1.0
    assert policy.hold(32, 30, {}, False)

    assert not policy.hold(31, 30, {}, True)


def test_final_refill_gather_resets_between_waves():
    policy, clock = _policy(min_batch=32)

    for wave in range(2):
        live = _live(*[40] * 31, prefix=f"w{wave}-")
        assert policy.hold(1, 1, live, False)

        clock.now += 3.0
        assert policy.hold(32, 31, {}, False)

        clock.now += 0.02
        assert not policy.hold(32, 32, {}, False)

        clock.now += 5.0


@pytest.mark.parametrize("missing", [1, 2])
def test_coordinator_gathers_late_refill_successors(missing):
    """A drained 32-user wave must not prefill its first 30/31 alone."""
    lanes = [FakeLane(running=3, waiting=1, remaining=[20] * 3)] + [
        FakeLane(running=4, remaining=[20] * 4) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, clock = _policy(min_batch=32)

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY

    clock.now += 3.0

    # All predecessors finished; the last successors have not arrived.
    for i in range(8):
        coordinator.lanes[i] = FakeLane(
            running=0,
            waiting=4 if i < 7 else 4 - missing,
        )

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY

    # The final successors arrive during the bounded gather.
    clock.now += 0.02
    coordinator.lanes[7] = FakeLane(running=0, waiting=4)

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._refill_gather_released


def test_coordinator_releases_incomplete_refill_at_timeout():
    lanes = [FakeLane(running=3, waiting=1, remaining=[20] * 3)] + [
        FakeLane(running=4, remaining=[20] * 4) for _ in range(7)
    ]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, clock = _policy(min_batch=32)

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY

    clock.now += 3.0

    for i in range(8):
        coordinator.lanes[i] = FakeLane(
            running=0,
            waiting=4 if i < 7 else 2,
        )

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY

    clock.now += 0.21

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY
    assert coordinator._refill_gather_released


def test_coordinator_discards_an_abandoned_refill_episode():
    lanes = [FakeLane(running=3, waiting=1, remaining=[20] * 3)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, clock = _policy(min_batch=4)

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY

    # The waiting request is cancelled and the old wave disappears.
    coordinator.lanes[0] = FakeLane()

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY

    # A later unrelated arrival is not part of the abandoned refill.
    clock.now += 5.0
    coordinator.lanes[0] = FakeLane(running=0, waiting=1)

    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.PREFILL_ONLY


def test_final_refill_gather_follows_the_configured_window():
    """spec_refill_gather_ms sets the final gather's window; 0 releases a drained
    wave's partial batch at once."""
    policy, clock = _policy(min_batch=32, gather_s=0.5)
    assert policy.hold(1, 1, _live(*[40] * 31), False)
    clock.now += 3.0
    assert policy.hold(32, 30, {}, False)
    clock.now += 0.4
    assert policy.hold(32, 30, {}, False), "still inside the 500 ms window"
    clock.now += 0.11
    assert not policy.hold(32, 30, {}, False)

    off, clock = _policy(min_batch=32, gather_s=0.0)
    assert off.hold(1, 1, _live(*[40] * 31), False)
    clock.now += 3.0
    assert not off.hold(32, 30, {}, False), "no gather: the partial batch goes now"


def test_a_released_hold_logs_the_slots_it_refills(monkeypatch):
    from vllm_tt_plugin import refill_policy

    lines = []
    monkeypatch.setattr(
        refill_policy.logger, "debug", lambda msg, *args: lines.append(msg % args)
    )
    policy, clock = _policy(min_batch=32)
    assert policy.hold(1, 1, _live(*[40] * 31), False)
    clock.now += 3.0
    assert not policy.hold(32, 32, {}, False)
    assert any("batch ready" in s and "refilling 32 slot(s)" in s for s in lines)
