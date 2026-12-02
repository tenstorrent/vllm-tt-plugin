# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The Hy4-preview serving loop's admission and prefill queue under load.

Held on the emulated engine with a clock the test moves: which waiting request
gets room in the store, and which queued request gets the next prefill pass,
when a large request and a stream of small ones compete.
"""

import time as real_time

import numpy as np
import pytest

from vllm_tt_plugin.hy4 import policy as pol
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
    form = dict(policy="guard", policy_k=256, max_wait_s=MAX_WAIT_S, queue="sjf")
    cfg = ServeConfig.load(
        time_scale=0.0,
        kv_tokens=frames * FRAME,
        max_context=16 * FRAME,
        **{**form, **fields},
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


class TestAgingInThePrefillQueue:
    """One prompt of twelve passes under a steady stream of one-pass prompts."""

    PASS_S, DECODE_S = 0.9, 0.03
    LONG_PASSES = 12

    def serve(self, clock, queue: str, rounds: int = 60) -> Request:
        """A short request arrives before every prefill pass, ``rounds`` times.

        Their answers are two tokens, so nothing decodes for long and every
        turn that can be is a prefill pass. Returns the long request.
        """
        sched = scheduler(frames=64, queue=queue, prefill_cap=8)
        long = request(self.LONG_PASSES * 4096, 2000)
        sched.submit(long)
        for _ in range(rounds):
            sched.submit(request(600, 2))
            for _ in range(8):  # (the decode passes of what is ready, then a pass)
                what = sched.turn()
                clock.t += self.PASS_S if what == pol.PREFILL else self.DECODE_S
                if what == pol.PREFILL:
                    break
        return long

    @pytest.mark.parametrize("queue", ["sjf", "srpt"])
    def test_without_aging_a_long_prompt_gets_no_pass(self, clock, monkeypatch, queue):
        monkeypatch.setattr(
            Scheduler,
            "_pick_prefill",
            lambda self, now: pol.pick_prefill(self.pfq, self.queue),
        )

        long = self.serve(clock, queue)

        assert long.passes == 0 and long.t_pf_start is None
        assert clock.t - long.t_admit > 7 * MAX_WAIT_S

    @pytest.mark.parametrize("queue", ["sjf", "srpt"])
    def test_with_aging_it_gets_its_first_pass_within_the_bound(self, clock, queue):
        long = self.serve(clock, queue)

        # docs/hy4-preview.md, the oldest request of the prefill queue: the
        # policy's wait, the pass that runs when it comes of age, and one
        # decode pass (for a request that pass made ready).
        waited = long.t_pf_start - long.t_admit
        assert MAX_WAIT_S <= waited <= MAX_WAIT_S + self.PASS_S + self.DECODE_S
        # From then on it is the oldest of the queue: its passes are its own.
        assert long.passes == self.LONG_PASSES and long.swaps == 0

    def test_a_request_without_its_own_limit_is_not_the_longest_job(self, clock):
        sched = scheduler(frames=64, queue="sjf", policy="prefill_first")
        named = request(2 * 4096, 4000)
        unnamed = request(4096, 65536)  # (the served limit, not what is left)
        whole_context = request(4096, 16 * FRAME - 4096)
        for req in (named, unnamed, whole_context):
            sched.submit(req)

        sched.turn()

        # One pass and 65,536 tokens is more work than two passes and 4,000,
        # and less than one pass and the rest of the context.
        assert named.passes == 1 and unnamed.passes == 0
        assert pol.pick_prefill([unnamed, whole_context], "sjf") is unnamed
