# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Batched slot refills (refill_policy.py) and the lane coordinator's use of them."""

from types import SimpleNamespace

import pytest

from tests.test_lane_scheduler import FakeLane, _make_coordinator
from vllm_tt_plugin.refill_policy import DEFAULT_MAX_WAIT_MS, RefillPolicy
from vllm_tt_plugin.scheduler import TTSchedulingMode
from vllm_tt_plugin.spec_decode import MODEL_OWNED_PROPOSER


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _policy(min_batch=8, max_wait_s=2.0):
    clock = Clock()
    return RefillPolicy(min_batch=min_batch, max_wait_s=max_wait_s, clock=clock), clock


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


def test_on_by_default_with_speculative_decoding_for_every_slot():
    policy = RefillPolicy.from_config(_vllm_config(spec=True), total_slots=32)
    assert policy is not None
    assert policy.min_batch == 32
    assert policy.max_wait_s == DEFAULT_MAX_WAIT_MS / 1000


def test_off_by_default_without_speculative_decoding():
    assert RefillPolicy.from_config(_vllm_config(spec=False), total_slots=32) is None


def test_config_overrides_and_min_batch_one_turns_it_off():
    policy = RefillPolicy.from_config(
        _vllm_config(tt={"spec_refill_min_batch": 8, "spec_refill_max_wait_ms": 500}),
        total_slots=32,
    )
    assert (policy.min_batch, policy.max_wait_s) == (8, 0.5)
    assert (
        RefillPolicy.from_config(
            _vllm_config(tt={"spec_refill_min_batch": 1}), total_slots=32
        )
        is None
    )
    # Plain decoding can opt in.
    assert (
        RefillPolicy.from_config(
            _vllm_config(spec=False, tt={"spec_refill_min_batch": 4}), 32
        ).min_batch
        == 4
    )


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
    ],
)
def test_bad_config_raises(tt):
    with pytest.raises(ValueError):
        RefillPolicy.from_config(_vllm_config(tt=tt), total_slots=32)


# --- the policy -----------------------------------------------------------------------


def test_holds_until_min_batch_slots_are_free():
    policy, _ = _policy(min_batch=8)
    assert policy.hold(free=1, admissible=1, decoding=31, continuation=False)
    assert policy.hold(free=7, admissible=7, decoding=25, continuation=False)
    assert not policy.hold(free=8, admissible=8, decoding=24, continuation=False)


def test_counts_free_slots_not_waiting_requests():
    # A client with a fixed number of requests in flight sends one request per
    # finished one: one waiting request per free slot, never a batch. Still held
    # until min_batch slots are free.
    policy, _ = _policy(min_batch=8)
    assert policy.hold(free=3, admissible=3, decoding=29, continuation=False)
    assert not policy.hold(free=8, admissible=8, decoding=24, continuation=False)


def test_the_wait_is_bounded_from_the_first_held_step():
    policy, clock = _policy(min_batch=8, max_wait_s=2.0)
    assert policy.hold(1, 1, 31, False)
    clock.now += 1.9
    assert policy.hold(1, 1, 31, False)
    clock.now += 0.1
    assert not policy.hold(1, 1, 31, False)  # 2 s held: refill what fits
    # The next hold starts its own timer.
    clock.now += 5.0
    assert policy.hold(1, 1, 31, False)


def test_a_refill_resets_the_timer():
    policy, clock = _policy(min_batch=8, max_wait_s=2.0)
    assert policy.hold(1, 1, 31, False)
    clock.now += 1.5
    assert not policy.hold(8, 8, 24, False)  # enough free slots: refill, reset
    clock.now += 1.0
    # A new hold, 1 s after the last one started: not timed out.
    assert policy.hold(1, 1, 31, False)


@pytest.mark.parametrize(
    "free, admissible, decoding, continuation",
    [
        (1, 1, 0, False),  # nothing decodes: holding makes no progress
        (1, 1, 31, True),  # a partial prefill waits for its next chunk
        (4, 0, 28, False),  # nothing waiting fits a free slot: nothing to hold
    ],
)
def test_never_holds_when_the_step_must_prefill(
    free, admissible, decoding, continuation
):
    policy, _ = _policy(min_batch=8)
    assert not policy.hold(free, admissible, decoding, continuation)


# --- the lane coordinator -------------------------------------------------------------


def test_coordinator_decodes_while_a_refill_is_held():
    # 8 lanes x 4 slots; one lane has a free slot and its one replacement
    # request waiting (a client with 32 requests in flight), the rest decode.
    lanes = [FakeLane(running=3, waiting=1)] + [FakeLane(running=4) for _ in range(7)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, _ = _policy(min_batch=32)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY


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
    # A slot frees in lane 1: 5 slots free, below min_batch: held.
    coordinator.lanes[1] = FakeLane(running=3, waiting=5)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY


def test_coordinator_refills_after_the_wait():
    lanes = [FakeLane(running=3, waiting=1)] + [FakeLane(running=4) for _ in range(7)]
    coordinator = _make_coordinator(lanes, per_lane_max=4)
    coordinator._refill, clock = _policy(min_batch=32, max_wait_s=2.0)
    assert coordinator._negotiate_forced_mode() == TTSchedulingMode.DECODE_ONLY
    clock.now += 2.0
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
