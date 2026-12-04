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
from vllm_tt_plugin.scheduler import get_tt_pone_prebind, get_tt_pone_prebind_cancel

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
    _scene_steps.last = s
    for _ in range(20):
        out = s.schedule()
        if get_tt_pone_prebind(out):
            _commit(s, out)
            return out
        _commit(s, out)
    raise AssertionError("no pre-bind step")


def _scene_cancel_step(hook):
    """the scene's pre-bound R aborted: -> the SchedulerOutput that carries its cancel"""
    s_out = _scene_steps(hook)
    s = _scene_steps.last
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    return s.schedule()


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


def _until_prebind(s):
    from .test_prefill_step_unit import _commit

    for _ in range(12):
        out = s.schedule()
        _commit(s, out)
        if get_tt_pone_prebind(out):
            return out
    raise AssertionError("no pre-bind step")


def _next(s):
    """one schedule + commit -> (sched, prebind, cancels, plan_hit calls for R so far)"""
    from .test_prefill_step_unit import _commit

    out = s.schedule()
    sched = dict(out.num_scheduled_tokens)
    pb, pc = get_tt_pone_prebind(out), get_tt_pone_prebind_cancel(out)
    _commit(s, out)
    return sched, pb, pc


def _prebound_scene(monkeypatch, peek):
    s = _scene(monkeypatch)
    peek.published["R"] = 4096
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("R", 5000, tok=53))
    _until_prebind(s)
    assert "R" in s._prebound and peek.plans["R"] == 1
    return s


def test_abort_of_a_prebound_request_cancels_it_through_the_runner(monkeypatch, peek):
    s = _prebound_scene(monkeypatch, peek)
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    assert "R" not in peek.cancels  # (never the scheduler-thread hook for a pre-bound request: its cancel drops planned reservations only)
    assert "R" not in s._prebound
    _, _, pc = _next(s)
    assert pc == [("R", "abort")]  # (the runner calls model.pone_prebind_cancel before the step's forward)
    assert s._prebind_stats.get("cancel_abort") == 1


def test_a_prebind_not_admitted_within_the_ttl_is_cancelled_through_the_runner(monkeypatch, peek):
    s = _prebound_scene(monkeypatch, peek)
    s._sched_calls += s._prebind_ttl + 1  # (R not admitted for longer than the TTL)
    out = SimpleNamespace()
    s._maybe_prebind(out)
    assert "R" not in peek.cancels and s._prebind_stats.get("expired") == 1
    assert not get_tt_pone_prebind(out) and peek.plans["R"] == 1  # (not pre-bound / planned again in the call that cancels it)
    assert s._prebind_cancels == [("R", "ttl")]
    s._finalize_scheduler_output(out, is_decode=False)
    assert get_tt_pone_prebind_cancel(out) == [("R", "ttl")] and not s._prebind_cancels


def test_hit_vanished_at_admission_cancels_through_the_runner_and_computes_from_zero(monkeypatch, peek):
    s = _prebound_scene(monkeypatch, peek)
    kvm = s.kv_cache_manager
    orig = kvm.get_computed_blocks
    monkeypatch.setattr(kvm, "get_computed_blocks", lambda req: (kvm.empty_kv_cache_blocks, 0, 0) if req.request_id == "R" else orig(req))
    for _ in range(4):
        sched, _, pc = _next(s)
        if "R" in sched:
            break
    assert pc == [("R", "hit_vanished")] and sched["R"] == UNIT  # (the cancel rides on the step that admits R from 0: the runner drops the pre-bind first)
    assert "R" not in peek.cancels and peek.plans["R"] == 1  # (no hook cancel, no plan_hit for the pre-bound request)


def test_replan_holds_the_request_one_step_and_plans_at_the_next_schedule(monkeypatch, peek):
    s = _prebound_scene(monkeypatch, peek)
    monkeypatch.setattr(s, "_prebind_vllm_hit", lambda req: 2048 if req.request_id == "R" else None)  # (vLLM's hit fell below the pre-bind's 4096)
    for _ in range(4):
        sched, _, pc = _next(s)
        if pc:
            break
    assert pc == [("R", "replan")] and "R" not in sched  # (held out of this prefill pass: no plan_hit while the model still holds the pre-bind)
    assert peek.plans["R"] == 1 and "R" not in peek.cancels
    monkeypatch.setattr(s, "_prebind_vllm_hit", lambda req: None)
    for _ in range(4):
        sched, _, _ = _next(s)
        if "R" in sched:
            break
    assert sched["R"] == 5000 - 4096 and peek.plans["R"] == 2  # (planned again at a later schedule(): the hook's plan, then admitted on it)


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
    order = []
    m2 = SimpleNamespace(pone_prebind=lambda *a: order.append(("bind",) + a), pone_prebind_cancel=lambda *a: order.append(("cancel",) + a))
    both = SimpleNamespace(_tt_pone_prebind=[("S", -1, 2048, 3000)], _tt_pone_prebind_cancel=[("R", "abort")])
    assert hand_prebinds(m2, both) == 1 and order == [("cancel", "R", "abort"), ("bind", "S", -1, 2048, 3000)]  # (cancels first)
    assert hand_prebinds(SimpleNamespace(pone_prebind=lambda *a: None), both) == 1  # (no pone_prebind_cancel: warned, the step goes on)


def test_preunpark_on_the_decode_step_before_a_switch_to_a_parked_partial(monkeypatch, peek):
    """TT_PREFILL_PREUNPARK=1 (default off) under the policy path: the decode step before the prefill step that switches to a parked partial carries
    [(rid, -1, its position, its prompt)] (wire c6 PPrefill.preunpark); the next prefill step serves that request"""
    from .test_prefill_step_unit import _commit

    monkeypatch.setenv("TT_PREFILL_PREUNPARK", "1")
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "rr")
    monkeypatch.setenv("TT_PREFILL_STEP_QUANTUM", "1")  # (rr switches every unit: the 2:1 cadence puts a decode step before every other switch)
    monkeypatch.setenv("TT_PREFILL_RR_FINISH_CHUNKS", "1")  # (a knob: the policy path)
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model", max_model_len=131072, budget=8192)
    assert s._preunpark_on and s._policy is not None
    s.add_request(_req("D", 200, max_tokens=10_000))
    _run_until_decoding(s, "D")
    s.add_request(_req("A", 8 * UNIT, tok=71))
    s.add_request(_req("B", 8 * UNIT, tok=73))
    emitted, served_next = [], []
    pending = None
    for _ in range(60):
        out = s.schedule()
        sched = dict(out.num_scheduled_tokens)
        pre = [r for r, n in sched.items() if n > 1]
        if pending is not None and pre:
            served_next.append((pending, pre[0]))
            pending = None
        pb = get_tt_pone_prebind(out)
        if pb:
            (rid, user, pos, total), = pb
            assert user == -1 and pos > 0 and total == 8 * UNIT
            emitted.append(rid)
            pending = rid
        _commit(s, out)
        if all(s.requests.get(x) is None or s.requests[x].num_computed_tokens >= 8 * UNIT for x in ("A", "B")):
            break
    assert emitted, "no pre-unpark"
    assert all(a == b for a, b in served_next) and s._prebind_stats.get("preunpark_emitted", 0) == len(emitted)


def test_prebind_follows_the_policy_pick_under_srpt(monkeypatch, peek):
    """coordinator 12-04 ~07:50Z: under srpt the request pre-bind targets the policy's waiting pick (the shortest remaining prefill), not the queue head; the
    next prefill step admits that request on the pre-bind's plan (one plan_hit)"""
    monkeypatch.setenv("TT_PREFILL_PREBIND", "1")
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "srpt")
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    assert s._policy is not None and s._policy.pick == "srpt" and s._prebind_on
    s.add_request(_req("R0", 5000, tok=53))
    _run_until_decoding(s, "R0")
    s.finish_requests(["R0"], RequestStatus.FINISHED_ABORTED)
    s.add_request(_req("D", 200, max_tokens=10_000))
    _run_until_decoding(s, "D")
    peek.published.update({"RLONG": 4096, "RSHORT": 4096})
    s.add_request(_req("A", 2 * UNIT, tok=59))
    s.add_request(_req("RLONG", 20000, tok=53))
    s.add_request(_req("RSHORT", 5000, tok=53))
    from .test_prefill_step_unit import _commit

    got, admitted = None, None
    for _ in range(20):
        out = s.schedule()
        pb = get_tt_pone_prebind(out)
        sched = dict(out.num_scheduled_tokens)
        _commit(s, out)
        if pb and got is None:
            got = pb
        if got and any(r in sched for r in ("RLONG", "RSHORT")):
            admitted = [r for r in ("RLONG", "RSHORT") if r in sched][0]
            break
    assert got is not None and got[0][0] == "RSHORT", got  # (srpt's pick, not the head RLONG)
    assert admitted == "RSHORT" and peek.plans["RSHORT"] == 1 and s._prebind_stats.get("used") == 1
