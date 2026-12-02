# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The Hy4-preview serving loop's admission under load.

Held on the emulated engine with a clock the test moves: which waiting request
gets room in the store when a large request and small ones compete.
"""

import time as real_time

import numpy as np
import pytest

from vllm_tt_plugin.hy4 import scheduler as sched_mod
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.scheduler import Request, Scheduler

FRAME = 8192
MAX_WAIT_S = 7.0


class Clock:
    """The scheduler's ``time``: it moves only when the test moves it."""

    def __init__(self):
        self.t = 100.0

    def perf_counter(self) -> float:
        return self.t

    def __getattr__(self, name):
        return getattr(real_time, name)


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(sched_mod, "time", clock)
    return clock


def scheduler(frames: int, **fields) -> Scheduler:
    """A loop the test turns by hand on an emulated engine without latencies."""
    cfg = ServeConfig.load(
        time_scale=0.0,
        kv_tokens=frames * FRAME,
        max_context=16 * FRAME,
        policy="guard",
        policy_k=256,
        max_wait_s=MAX_WAIT_S,
        queue="sjf",
        **fields,
    )
    return Scheduler(cfg, EmulatedEngine(cfg, filler_ids=(11, 12, 13)))


def request(prompt: int, limit: int, ends: dict | None = None) -> Request:
    """A request of ``prompt`` tokens that may take ``limit`` more."""
    ids = np.arange(1000, 1000 + prompt, dtype=np.int32) + Request._seq * 7919

    def emit(token, finish):
        if token is None and ends is not None:
            ends[id(req)] = finish

    req = Request(ids, limit, emit, ignore_eos=True)
    return req


def frames_for(req: Request) -> int:
    return -(-(req.n + req.max_new) // FRAME)


class TestAdmissionPastARequestThatWaitsForRoom:
    """Two long answers hold six of seven frames; a third needs three."""

    @pytest.fixture
    def loop(self, clock):
        sched = scheduler(frames=7)
        holders = [request(100, 3 * FRAME - 100) for _ in range(2)]
        for req in holders:
            sched.submit(req)
        sched.turn()
        assert all(r.t_admit is not None for r in holders)
        large = request(100, 3 * FRAME - 100)
        sched.submit(large)
        sched.turn()
        assert large.state == "kv" and sched.store.pool.free == 1
        return sched, holders, large

    def test_a_request_that_fits_is_admitted_past_it(self, loop, clock):
        sched, _, large = loop
        small = request(100, 50)
        clock.t += MAX_WAIT_S - 0.5

        sched.submit(small)
        sched.turn()

        assert frames_for(small) == 1
        assert small.state != "kv" and small.t_admit is not None
        assert large.state == "kv" and list(sched.wait_kv) == [large]
        assert sched.stats()["kv_passed"] == 1

    def test_nothing_is_admitted_past_it_once_it_has_waited_max_wait_s(
        self, loop, clock
    ):
        sched, holders, large = loop
        small = request(100, 50)
        clock.t += MAX_WAIT_S

        sched.submit(small)
        sched.turn()

        assert small.state == "kv" and list(sched.wait_kv) == [large, small]
        assert sched.store.pool.free == 1  # the frame the small one fits in
        # Room for the large one: it goes first, the small one behind it.
        sched.cancel(holders[0])
        sched.turn()
        assert large.t_admit is not None and small.t_admit is not None
        assert large.admit_seq < small.admit_seq
        assert sched.stats()["kv_passed"] == 0

    def test_requests_that_fit_are_admitted_in_the_order_they_arrived(self, clock):
        sched = scheduler(frames=16)
        reqs = [request(100 + 10 * k, 50) for k in range(6)]

        for req in reqs:
            sched.submit(req)
        sched.turn()

        assert [r.admit_seq for r in reqs] == [1, 2, 3, 4, 5, 6]
        assert sched.stats()["kv_waits"] == 0 and sched.stats()["kv_passed"] == 0

    def test_a_request_no_pool_can_hold_is_refused_and_holds_nobody_up(self, clock):
        ends: dict = {}
        sched = scheduler(frames=4)
        never = request(100, 5 * FRAME, ends)
        small = request(100, 50)

        sched.submit(never)
        sched.submit(small)
        sched.turn()

        assert ends[id(never)].startswith("error: ") and "frames" in ends[id(never)]
        assert small.t_admit is not None and not sched.wait_kv
