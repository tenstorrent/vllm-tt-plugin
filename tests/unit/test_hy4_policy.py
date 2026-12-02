# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The Hy4-preview serving loop's pure rules: the prefill queue's order."""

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
