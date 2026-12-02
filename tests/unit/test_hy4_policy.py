# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The Hy4-preview serving loop's pure rules.

The prefill queue's order, the cap on consecutive prefill passes, and the
longest stretch a parked answer is without a row.
"""

from dataclasses import dataclass

import pytest

from vllm_tt_plugin.hy4 import policy as pol

MAX_WAIT_S = 7.0
NOW = 100.0


@dataclass
class Queued:
    """What ``pick_prefill`` reads of a request of the prefill queue."""

    admit_seq: int
    waited: float  # seconds since its admission
    passes_left: int
    max_new: int

    @property
    def t_admit(self) -> float:
        return NOW - self.waited


class TestPickPrefill:
    LONG = Queued(admit_seq=1, waited=6.9, passes_left=120, max_new=4000)
    SHORT = Queued(admit_seq=2, waited=3.0, passes_left=1, max_new=100)
    MIDDLE = Queued(admit_seq=3, waited=1.0, passes_left=2, max_new=20)

    def queue(self, **waited: float) -> list[Queued]:
        out = []
        for name in ("LONG", "SHORT", "MIDDLE"):
            item = getattr(self, name)
            seconds = waited.get(name.lower(), item.waited)
            out.append(Queued(item.admit_seq, seconds, item.passes_left, item.max_new))
        return out

    @pytest.mark.parametrize(
        ("order", "first"), [("fifo", 0), ("srpt", 1), ("sjf", 2)], ids=str
    )
    def test_nobody_aged_the_order_decides(self, order, first):
        queue = self.queue()

        assert pol.pick_prefill(queue, order, NOW, MAX_WAIT_S) is queue[first]
        assert pol.pick_prefill(queue, order) is queue[first]

    @pytest.mark.parametrize("order", ["fifo", "srpt", "sjf"])
    def test_an_aged_request_goes_before_every_younger_one(self, order):
        queue = self.queue(long=MAX_WAIT_S)

        assert pol.pick_prefill(queue, order, NOW, MAX_WAIT_S) is queue[0]

    def test_the_oldest_of_the_aged_goes_first(self):
        queue = self.queue(long=30.0, short=20.0, middle=8.0)

        assert pol.pick_prefill(queue, "sjf", NOW, MAX_WAIT_S) is queue[0]
        assert pol.pick_prefill(queue[1:], "sjf", NOW, MAX_WAIT_S) is queue[1]

    def test_no_clock_or_no_wait_is_the_order_alone(self):
        queue = self.queue(long=30.0)

        assert pol.pick_prefill(queue, "sjf") is queue[2]
        assert pol.pick_prefill(queue, "sjf", NOW, 0.0) is queue[2]

    def test_an_unknown_order_is_refused(self):
        with pytest.raises(ValueError, match="unknown queue order 'lifo'"):
            pol.pick_prefill(self.queue(), "lifo", NOW, MAX_WAIT_S)


def view(**fields) -> pol.View:
    base = dict(
        prefill_waiting=1,
        oldest_wait_s=0.0,
        rows_active=0,
        rows_free=8,
        ready=0,
        decode_since_prefill=0,
    )
    return pol.View(**{**base, **fields})


class TestCapped:
    """Guard 256 / 7 s under the cap of 8, as the serving form runs it."""

    POLICY = pol.make("guard", 256, MAX_WAIT_S, cap=8)
    LONG_ANSWER = ((4000, 10),)

    def test_the_cap_holds_while_a_row_can_decode(self):
        decoding = dict(rows_active=1, rows_free=7, decoding=self.LONG_ANSWER)

        assert self.POLICY.choose(view(prefill_since_decode=7, **decoding)) == "prefill"
        assert self.POLICY.choose(view(prefill_since_decode=8, **decoding)) == "decode"
        # One decode pass later the count starts again.
        assert self.POLICY.choose(view(prefill_since_decode=0, **decoding)) == "prefill"

    def test_a_request_that_waits_for_a_row_counts_as_one_that_can_decode(self):
        waiting = dict(rows_active=8, rows_free=0, ready=1)

        assert self.POLICY.choose(view(prefill_since_decode=8, **waiting)) == "decode"

    def test_no_cap_while_nothing_can_decode(self):
        assert self.POLICY.choose(view(prefill_since_decode=124)) == "prefill"

    def test_a_prefilled_request_with_a_free_row_is_bound_first(self):
        ready = dict(rows_active=1, rows_free=7, unbound=1)

        assert self.POLICY.choose(view(**ready)) == "decode"

    def test_the_guard_holds_prefill_for_a_short_answer_until_max_wait_s(self):
        short = dict(rows_active=1, rows_free=7, decoding=((256, 10),))

        assert self.POLICY.choose(view(oldest_wait_s=6.99, **short)) == "decode"
        assert self.POLICY.choose(view(oldest_wait_s=7.0, **short)) == "prefill"


class TestParkRows:
    """K 5, short answers up to 256 tokens, at most 2 s without a row."""

    K, SHORT, MAX_S = 5, 256, 2.0

    def users(self, parked_since=None, hold=None) -> list[tuple]:
        """Six long answers and a short one; the longest limit is first."""
        longest = (5000, True, parked_since, hold)
        return (
            [longest]
            + [(3000 + k, True, None, None) for k in range(5)]
            + [(100, True, None, None)]
        )

    def state(self, now: float, **first) -> tuple:
        return pol.park_rows(self.users(**first), self.K, self.SHORT, self.MAX_S, now)[
            0
        ]

    def test_a_stretch_without_a_row_ends_park_max_s_after_it_began(self):
        parked, since, hold = self.state(now=10.0)
        assert (parked, since, hold) == (True, 10.0, None)

        assert self.state(now=11.99, parked_since=since) == (True, 10.0, None)
        assert self.state(now=12.0, parked_since=since) == (False, None, 14.0)

    def test_it_then_keeps_its_row_for_as_long(self):
        assert self.state(now=13.99, hold=14.0) == (False, None, 14.0)
        assert self.state(now=14.0, hold=14.0) == (True, 14.0, None)

    def test_the_next_longest_takes_its_place(self):
        out = pol.park_rows(
            self.users(hold=14.0), self.K, self.SHORT, self.MAX_S, now=12.5
        )

        assert [parked for parked, _, _ in out] == [False] + [False] * 3 + [
            True
        ] * 2 + [False]
