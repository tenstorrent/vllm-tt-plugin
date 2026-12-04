# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Pre-bind (pone wire 12-04, store lever 4 / PONE_WIRE_DEFER_REBUILD; TT_PREFILL_PREBIND=1, default off): on a decode step taken while prefill is pending, with P idle
and the waiting head a resume whose home row has a free user, the scheduler plans the head's hit one step early and puts ``[(rid, -1, hit, total)]`` on that step;
the head's admission reuses the plan (one ``plan_hit``). Real vLLM scheduler, stub model, no device."""

from types import SimpleNamespace

import pytest

from vllm.v1.request import RequestStatus

from vllm_tt_plugin import prefix_hooks
from vllm_tt_plugin.model_runner import hand_prebinds
from vllm_tt_plugin.scheduler import get_tt_pone_prebind

from .test_prefill_step_unit import UNIT, _Hook, _req, _run_until_decoding, _sched, _step


class _PeekHook(_Hook):
    """``_Hook`` + ``peek_home`` (resident hit, home row 0, free users per row) and a count of ``plan_hit`` calls per request"""

    def __init__(self):
        super().__init__()
        self.free = [1, 1]
        self.plans = {}

    def peek_home(self, rid, tokens, n, **kw):
        return min(self.published.get(rid, 0), int(n) - 128) // self.grid * self.grid, 0, list(self.free)

    def plan_hit(self, rid, tokens, n, max_hit=None, **kw):
        self.plans[rid] = self.plans.get(rid, 0) + 1
        return super().plan_hit(rid, tokens, n, max_hit=max_hit if max_hit is not None else 1 << 30, **kw)


@pytest.fixture
def peek():
    h = _PeekHook()
    prefix_hooks.set_prefix_hook(h)
    yield h
    prefix_hooks.set_prefix_hook(None)


def _scene(monkeypatch, on=True):
    """D decodes; A (2 units) prefills; R (5000 tokens, its first 4096 published) waits behind A (fifo). Under 2 prefill : 1 decode the step after A's two units is a
    decode step with prefill pending (R) and no partial prefill: the pre-bind step."""
    if on:
        monkeypatch.setenv("TT_PREFILL_PREBIND", "1")
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "fifo")  # (pone Phase B: fifo, one request in prefill; under rr R would take A's second step)
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("R0", 5000, tok=53))  # (R's prompt computed once: vLLM's own blocks back R's hit)
    _run_until_decoding(s, "R0")
    s.finish_requests(["R0"], RequestStatus.FINISHED_ABORTED)
    s.add_request(_req("D", 200, max_tokens=10_000))
    _run_until_decoding(s, "D")
    return s


def _scene_steps(hook):
    """the scene without pytest's monkeypatch (env set by the caller): -> the SchedulerOutput of the step that carries R's pre-bind"""
    from .test_prefill_step_unit import _commit

    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("R0", 5000, tok=53))
    _run_until_decoding(s, "R0")
    s.finish_requests(["R0"], RequestStatus.FINISHED_ABORTED)
    s.add_request(_req("D", 200, max_tokens=10_000))
    _run_until_decoding(s, "D")
    hook.published["R"] = 4096
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    for _ in range(20):
        out = s.schedule()
        if get_tt_pone_prebind(out):
            return out
        _commit(s, out)
    raise AssertionError("no pre-bind step")


def _steps_until(s, rid, limit=20):
    """step until ``rid`` is scheduled; -> [(phase, sched, prebind)] of every step"""
    log = []
    for _ in range(limit):
        out = s.schedule()
        pb = get_tt_pone_prebind(out)
        sched = dict(out.num_scheduled_tokens)
        from .test_prefill_step_unit import _commit

        _commit(s, out)
        log.append((sched, pb))
        if rid in sched:
            return log
    raise AssertionError(f"{rid} never scheduled: {log}")


def test_off_by_default(monkeypatch, peek):
    s = _scene(monkeypatch, on=False)
    peek.published["R"] = 4096
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    log = _steps_until(s, "R")
    assert not any(pb for _, pb in log) and not s._prebind_on
    assert log[-1][0]["R"] == 5000 - 4096 and peek.plans["R"] == 1


def test_prebind_on_the_decode_step_before_the_first_piece_and_one_plan(monkeypatch, peek):
    s = _scene(monkeypatch)
    peek.published["R"] = 4096
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    log = _steps_until(s, "R")
    pbs = [(i, pb) for i, (_, pb) in enumerate(log) if pb]
    assert len(pbs) == 1, log
    i, pb = pbs[0]
    assert pb == [("R", -1, 4096, 5000)]
    assert "R" not in log[i][0] and all(n == 1 for n in log[i][0].values())  # (a decode step: D and A decode one token each)
    assert log[-1][0] == {"R": 5000 - 4096}  # (admitted on the pre-bind's hit, its last piece)
    assert peek.plans["R"] == 1  # (the admission reused the pre-bind's plan: one plan_hit, same user, same hit)
    assert s._prebind_stats.get("emitted") == 1 and s._prebind_stats.get("used") == 1 and not s._prebound


def test_no_prebind_when_the_home_row_has_no_free_user(monkeypatch, peek):
    s = _scene(monkeypatch)
    peek.published["R"] = 4096
    peek.free = [0, 1]
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    log = _steps_until(s, "R")
    assert not any(pb for _, pb in log) and s._prebind_stats.get("skip_home_busy", 0) >= 1
    assert log[-1][0]["R"] == 5000 - 4096 and peek.plans["R"] == 1  # (planned at its admission as today)


def test_no_prebind_for_a_cold_request(monkeypatch, peek):
    s = _scene(monkeypatch)
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("C", 3000, tok=61))
    log = _steps_until(s, "C")
    assert not any(pb for _, pb in log) and s._prebind_stats.get("skip_cold", 0) >= 1 and "C" not in peek.plans


def test_no_prebind_while_a_partial_prefill_holds_p(monkeypatch, peek):
    s = _scene(monkeypatch)
    peek.published["R"] = 4096
    s.add_request(_req("A", 6 * UNIT, tok=59))  # (A is part-way through several decode steps)
    s.add_request(_req("R", 5000, tok=53))
    for _ in range(3):
        sched, pb = _steps_until(s, "A")[-1]
        assert not pb
    assert s._prebind_stats.get("skip_partial", 0) >= 1 or s._prebind_stats.get("emitted", 0) == 0


def test_abort_of_a_prebound_request_cancels_it(monkeypatch, peek):
    s = _scene(monkeypatch)
    peek.published["R"] = 4096
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    for _ in range(12):
        out = s.schedule()
        from .test_prefill_step_unit import _commit

        _commit(s, out)
        if get_tt_pone_prebind(out):
            break
    assert "R" in s._prebound and "R" in peek.planned
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    assert "R" in peek.cancels and "R" not in s._prebound and "R" not in peek.planned


def test_a_prebind_not_admitted_within_the_ttl_is_cancelled(monkeypatch, peek):
    s = _scene(monkeypatch)
    peek.published["R"] = 4096
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    for _ in range(12):
        out = s.schedule()
        from .test_prefill_step_unit import _commit

        _commit(s, out)
        if get_tt_pone_prebind(out):
            break
    assert "R" in s._prebound
    s._sched_calls += s._prebind_ttl + 1  # (R not admitted for longer than the TTL)
    s._maybe_prebind(SimpleNamespace())
    assert "R" in peek.cancels and s._prebind_stats.get("expired") == 1
    # (the same call may pre-bind R again at once: it is still the waiting head with a free home row)


def test_vllm_hit_below_the_prebind_hit_replans(monkeypatch, peek):
    s = _scene(monkeypatch)
    peek.published["R"] = 4096
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    for _ in range(12):
        out = s.schedule()
        from .test_prefill_step_unit import _commit

        _commit(s, out)
        if get_tt_pone_prebind(out):
            break
    s._prebound["R"] = (1 << 20, s._prebound["R"][1])  # (a pre-bind hit vLLM's own blocks cannot back)
    log = _steps_until(s, "R")
    assert log[-1][0]["R"] == 5000 - 4096 and peek.plans["R"] == 2 and s._prebind_stats.get("replanned") == 1


def test_runner_hands_prebinds_to_the_model():
    calls = []
    model = SimpleNamespace(pone_prebind=lambda *a: calls.append(a))
    out = SimpleNamespace(_tt_pone_prebind=[("R", -1, 4096, 5000)])
    assert hand_prebinds(model, out) == 1 and calls == [("R", -1, 4096, 5000)]
    assert hand_prebinds(SimpleNamespace(), out) == 0  # (a model without pone_prebind: nothing)
    assert hand_prebinds(model, SimpleNamespace()) == 0 and len(calls) == 1  # (a step without pre-binds)

    def boom(*a):
        raise RuntimeError("model refused")

    assert hand_prebinds(SimpleNamespace(pone_prebind=boom), out) == 0  # (a failing model hook does not stop the runner)
