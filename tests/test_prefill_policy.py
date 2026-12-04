# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The one-P-slot switching policy (``vllm_tt_plugin.prefill_policy``; user 12-04: optimize and parameterize rr switching): the pure ``choose`` and the
scheduler's step pick under its knobs (TT_PREFILL_STEP_PICK=srpt, TT_PREFILL_RR_FINISH_CHUNKS, TT_PREFILL_RR_SHORT_MAX, TT_PREFILL_RR_QUANTUM_MS,
TT_PREFILL_RR_AGE_S). Defaults (none set) = today's rr / fifo code path."""

import pytest

from vllm_tt_plugin.prefill_policy import Cand, Holder, PolicyKnobs, choose

from .test_prefill_step_unit import UNIT, _req, _sched, _step

U = 5120


def K(**kw):
    kw.setdefault("unit", U)
    return PolicyKnobs(**kw)


def C(rid, rem, stamp=0, order=0, waited=0.0, partial=False):
    return Cand(rid=rid, remaining=rem, stamp=stamp, order=order, waited_s=waited, partial=partial)


# ---- pure choose -----------------------------------------------------------------------------------------------------------------------------------------------


def test_defaults_are_today():
    assert PolicyKnobs.from_env(pick="rr", quantum=1, env={}).default()
    assert PolicyKnobs.from_env(pick="fifo", quantum=16, env={}).default()
    assert not PolicyKnobs.from_env(env={"TT_PREFILL_STEP_PICK": "srpt"}).default()
    assert not PolicyKnobs.from_env(env={"TT_PREFILL_RR_FINISH_CHUNKS": "2"}).default()
    assert PolicyKnobs.from_env(env={"TT_PREFILL_RR_QUANTUM": "4"}).quantum == 4


def test_srpt_picks_the_shortest_and_preempts_a_long_holder():
    long_h, short = C("L", 50 * U, stamp=9, order=0, partial=True), C("S", 2000, stamp=10, order=1)
    assert choose([long_h, short], Holder("L", 3, 0.0), 1.0, K(pick="srpt")).rid == "S"
    assert choose([long_h, short], Holder("L", 3, 0.0), 1.0, K(pick="fifo")).rid == "L"  # (fifo keeps the holder)


def test_finish_chunks_keeps_a_nearly_done_holder():
    h, s = C("L", 2 * U - 10, partial=True), C("S", 100, order=1)
    assert choose([h, s], Holder("L", 5, 0.0), 1.0, K(pick="srpt", finish_chunks=2)).rid == "L"
    h.remaining = 3 * U
    assert choose([h, s], Holder("L", 5, 0.0), 1.0, K(pick="srpt", finish_chunks=2)).rid == "S"


def test_short_max_switches_only_to_short_candidates():
    h, mid, short = C("H", 40 * U, stamp=5, partial=True), C("M", 30000, stamp=1, order=1), C("S", 4000, stamp=2, order=2)
    k = K(pick="rr", short_max=10240)
    assert choose([h, mid], Holder("H", 1, 0.0), 1.0, k).rid == "H"  # (long vs long: the holder keeps it)
    assert choose([h, mid, short], Holder("H", 1, 0.0), 1.0, k).rid == "S"


def test_time_quantum_and_unit_quantum():
    h, o = C("H", 40 * U, stamp=5, partial=True), C("O", 40 * U, stamp=1, order=1)
    assert choose([h, o], Holder("H", 1, 10.0), 10.5, K(pick="rr", quantum_ms=1000)).rid == "H"
    assert choose([h, o], Holder("H", 1, 10.0), 11.5, K(pick="rr", quantum_ms=1000)).rid == "O"
    assert choose([h, o], Holder("H", 3, 0.0), 1.0, K(pick="rr", quantum=4)).rid == "H"
    assert choose([h, o], Holder("H", 4, 0.0), 1.0, K(pick="rr", quantum=4)).rid == "O"


def test_srpt_aging_cap_serves_an_old_long_request_first():
    old, new = C("OLD", 30 * U, order=0, waited=40.0), C("NEW", 1000, order=1, waited=1.0)
    assert choose([old, new], Holder(), 50.0, K(pick="srpt")).rid == "NEW"
    assert choose([old, new], Holder(), 50.0, K(pick="srpt", age_s=30)).rid == "OLD"


def test_a_pinned_holder_is_kept():
    h, s = C("I", 40 * U, partial=True), C("S", 10, order=1)
    assert choose([h, s], Holder("I", -(1 << 40), 0.0), 1.0, K(pick="srpt", quantum_ms=10)).rid == "I"


# ---- the scheduler under the knobs -----------------------------------------------------------------------------------------------------------------------------


def _prefill_rids(s, steps=80):
    order = []
    for _ in range(steps):
        phase, sched = _step(s)
        if phase == "P":
            order += [r for r in sched if s.requests.get(r) is not None or True]
        if not s.waiting and not any(r.is_prefill_chunk for r in s.running):
            break
    return order


def test_default_knobs_keep_the_old_path(monkeypatch):
    for k in ("TT_PREFILL_STEP_PICK", "TT_PREFILL_RR_FINISH_CHUNKS", "TT_PREFILL_RR_SHORT_MAX", "TT_PREFILL_RR_QUANTUM_MS", "TT_PREFILL_RR_AGE_S"):
        monkeypatch.delenv(k, raising=False)
    s = _sched(prefill_step_tokens=UNIT)
    assert s._policy is None


def test_srpt_serves_a_short_prompt_before_a_long_holder_finishes(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "srpt")
    s = _sched(prefill_step_tokens=UNIT, max_model_len=131072, budget=8192)
    assert s._policy is not None and s._policy.pick == "srpt"
    s.add_request(_req("L", 12 * UNIT))
    _step(s)
    _step(s)
    s.add_request(_req("S", 700))
    seen = []
    for _ in range(10):
        _, sched = _step(s)
        seen += list(sched)
        if "S" in sched:
            break
    assert "S" in seen and seen.count("L") <= 1  # (S at the next prefill step: srpt preempts the long holder)


def test_finish_chunks_lets_the_holder_finish(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "srpt")
    monkeypatch.setenv("TT_PREFILL_RR_FINISH_CHUNKS", "2")
    s = _sched(prefill_step_tokens=UNIT, max_model_len=131072, budget=8192)
    s.add_request(_req("L", 3 * UNIT))
    _step(s)  # (L's first unit: 2 left)
    s.add_request(_req("S", 700))
    order = []
    for _ in range(12):
        phase, sched = _step(s)
        if phase == "P":
            order += list(sched)
        if "S" in sched:
            break
    assert order.index("S") > order.index("L") and order[: order.index("S")].count("L") >= 2  # (L's last 2 units first)


def test_srpt_moves_the_shortest_waiting_request_to_the_head(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "srpt")
    s = _sched(prefill_step_tokens=UNIT, max_model_len=131072, budget=8192)
    s.add_request(_req("BIG", 10 * UNIT))
    s.add_request(_req("TINY", 600))
    _, sched = _step(s)
    assert list(sched) == ["TINY"] and s._policy_stats["waiting_moved"] == 1


def test_min_gain_rule_and_the_aged_exemption():
    h = C("H", 3 * U, stamp=5, partial=True)
    c = C("C", 2 * U, stamp=1, order=1)
    k = K(pick="srpt", min_gain_ms=250, unit_ms=250)
    assert choose([h, c], Holder("H", 1, 0.0), 1.0, k).rid == "H"  # (1 unit saved x 250 ms is not > 250 ms)
    c.remaining = 500
    assert choose([h, c], Holder("H", 1, 0.0), 1.0, k).rid == "C"  # (2 units saved)
    old = C("OLD", 9 * U, order=0, waited=40.0)
    assert choose([h, old], Holder("H", 1, 0.0), 1.0, K(pick="srpt", min_gain_ms=250, age_s=30)).rid == "OLD"  # (aged: no gain rule)
