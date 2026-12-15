# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""DSV41_ADMIT_* (default off): admission work moved under a decode round's device time.

* DSV41_ADMIT_PREHASH: the scheduler hands the model the first waiting requests'
  plan inputs (``prepare_model_hit``). A hint: every scheduler output is identical
  with the flag on and off.
* DSV41_ADMIT_LEAD (with TT_PREFILL_PREBIND): a prefill step that would admit a
  pre-bindable waiting request with P idle becomes a decode step that carries the
  request's pre-bind; the request's first piece follows at the next step. Each
  request is admitted with the same plan (same hit, one plan_hit, same arguments),
  in the same order, as without the flag; only the decode step in front is new.

Real vLLM scheduler, stub model, no device."""

import random

import pytest
from vllm.v1.request import RequestStatus

from vllm_tt_plugin import prefix_hooks
from vllm_tt_plugin.scheduler import get_tt_pone_prebind

from .test_prefill_step_unit import (
    UNIT,
    _commit,
    _Hook,
    _req,
    _run_until_decoding,
    _sched,
    _step,
)


class _AdmitHook(_Hook):
    """``_Hook`` + ``peek_home`` (resident hit, home row 0, free users per row),
    the arguments of every ``plan_hit``, and ``prepare``"""

    def __init__(self):
        super().__init__()
        self.free = [1, 1]
        self.plan_calls = []
        self.prepared = []

    def peek_home(self, rid, tokens, n, **kw):
        return (
            min(self.published.get(rid, 0), int(n) - 128) // self.grid * self.grid,
            0,
            list(self.free),
        )

    def plan_hit(self, rid, tokens, n, max_hit=None, **kw):
        self.plan_calls.append((rid, int(n), len(tokens)))
        return super().plan_hit(
            rid, tokens, n, max_hit=max_hit if max_hit is not None else 1 << 30, **kw
        )

    def prepare(self, rid, tokens, n, **kw):
        self.prepared.append((rid, int(n)))
        return True


@pytest.fixture
def hook():
    h = _AdmitHook()
    prefix_hooks.set_prefix_hook(h)
    yield h
    prefix_hooks.set_prefix_hook(None)


def _env(monkeypatch, lead=False, prehash=False, prebind=True):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "fifo")
    for k, v in (
        ("TT_PREFILL_PREBIND", prebind),
        ("DSV41_ADMIT_LEAD", lead),
        ("DSV41_ADMIT_PREHASH", prehash),
    ):
        monkeypatch.setenv(k, "1" if v else "0")


def _base(hook, decoders=("D",)):
    """R0 computed once (vLLM's blocks back the later hits), then the decoders run"""
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("R0", 5000, tok=53))
    _run_until_decoding(s, "R0")
    s.finish_requests(["R0"], RequestStatus.FINISHED_ABORTED)
    for d in decoders:
        s.add_request(_req(d, 200, max_tokens=10_000))
        _run_until_decoding(s, d)
    for _ in range(
        2
    ):  # (decode-only steps: the decode interleave's run of prefill steps starts over)
        _step(s)
    return s


def _log_until(s, rid, limit=30):
    log = []
    for _ in range(limit):
        out = s.schedule()
        pb = get_tt_pone_prebind(out)
        sched = _commit(s, out)
        log.append((sched, pb))
        if rid in sched:
            return log
    raise AssertionError(f"{rid} never scheduled: {log}")


def test_off_by_default(monkeypatch, hook):
    _env(monkeypatch)
    monkeypatch.delenv("DSV41_ADMIT_LEAD", raising=False)
    monkeypatch.delenv("DSV41_ADMIT_PREHASH", raising=False)
    s = _base(hook)
    assert not s._admit_lead and not s._admit_prehash


def test_lead_puts_one_decode_step_with_the_prebind_in_front_of_the_admission(
    monkeypatch, hook
):
    logs, plans = {}, {}
    for lead in (False, True):
        _env(monkeypatch, lead=lead)
        h = _AdmitHook()
        prefix_hooks.set_prefix_hook(h)
        s = _base(h)
        h.published["R"] = 4096
        s.add_request(_req("R", 5000, tok=53))
        logs[lead] = _log_until(s, "R")
        plans[lead] = (list(h.plan_calls), dict(h.planned), set(h.bound))
        if lead:
            assert (
                s._admit_stats.get("lead_emitted") == 1
                and s._prebind_stats.get("used") == 1
                and not s._prebound
            )
    off, on = logs[False], logs[True]
    assert len(off) == 1 and off[0][0] == {"R": 5000 - 4096} and not off[0][1]
    assert len(on) == 2
    assert on[0][0] == {"D": 1} and on[0][1] == [
        ("R", -1, 4096, 5000)
    ]  # (a decode step that carries R's pre-bind)
    assert on[1][0] == off[0][0]  # (then R's first piece, from the same hit)
    assert [c for c in plans[True][0] if c[0] == "R"] == [
        c for c in plans[False][0] if c[0] == "R"
    ]  # (one plan_hit, same arguments)


def test_no_lead_for_a_cold_request_or_a_busy_home_row(monkeypatch, hook):
    _env(monkeypatch, lead=True)
    s = _base(hook)
    s.add_request(
        _req("C", 3000, tok=61)
    )  # (nothing resident: the model places it at its first step)
    log = _log_until(s, "C")
    assert len(log) == 1 and not log[0][1] and not s._admit_stats.get("lead_emitted")
    _run_until_decoding(s, "C")
    for _ in range(2):
        _step(s)
    hook.published["R"] = 4096
    hook.free = [0, 1]
    s.add_request(_req("R", 5000, tok=53))
    log = _log_until(s, "R")
    assert len(log) == 1 and not log[0][1] and not s._admit_stats.get("lead_emitted")


def test_lead_min_hit(monkeypatch, hook):
    _env(monkeypatch, lead=True)
    monkeypatch.setenv("DSV41_ADMIT_LEAD_MIN_HIT", "8192")
    s = _base(hook)
    hook.published["R"] = 4096
    s.add_request(_req("R", 5000, tok=53))
    log = _log_until(s, "R")
    assert len(log) == 1 and not s._admit_stats.get("lead_emitted")


def test_lead_needs_the_prebind_switch(monkeypatch, hook):
    _env(monkeypatch, lead=True, prebind=False)
    s = _base(hook)
    assert not s._admit_lead


def _trace(seed, n=12):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        L = rng.choice([1500, 3000, 5000, 7000, 9000])
        pub = rng.choice([0, 0, 1024, 2048, 4096])
        out.append((f"q{i}", L, min(pub, L - 600) // 512 * 512, rng.randrange(1, 4)))
    return out


def _replay(monkeypatch, seed, lead):
    """requests arrive one at a time, each once the previous one decodes (the
    inserted decode step never meets an arrival). -> per request: (first piece,
    plan_hit calls), the admission order, the step counts and the counters"""
    _env(monkeypatch, lead=lead)
    h = _AdmitHook()
    prefix_hooks.set_prefix_hook(h)
    s = _base(h, decoders=("D1", "D2"))
    first, order, steps = {}, [], {"P": 0, "D": 0}
    for rid, L, pub, mt in _trace(seed):
        h.published[rid] = pub
        s.add_request(
            _req(rid, L, max_tokens=mt, tok=53)
        )  # (R0's tokens: vLLM's own blocks back the model's hit, as in service)
        for _ in range(60):
            out = s.schedule()
            sched = _commit(s, out)
            steps["P" if any(n > 1 for n in sched.values()) else "D"] += 1
            for r, n in sched.items():
                if r not in first and r not in ("D1", "D2"):
                    first[r] = n
                    order.append(r)
            req = s.requests.get(rid)
            if req is None or req.num_computed_tokens >= req.num_prompt_tokens:
                break
    calls = {}
    for rid, n, lt in h.plan_calls:
        calls.setdefault(rid, []).append((n, lt))
    prefix_hooks.set_prefix_hook(None)
    return (
        first,
        order,
        calls,
        steps,
        dict(
            s._admit_stats, **{"prebind_" + k: v for k, v in s._prebind_stats.items()}
        ),
    )


@pytest.mark.parametrize("seed", [11, 12, 13, 14])
def test_lead_admits_every_request_with_the_same_plan_and_order(monkeypatch, seed):
    f0, o0, c0, st0, _ = _replay(monkeypatch, seed, False)
    f1, o1, c1, st1, ad1 = _replay(monkeypatch, seed, True)
    assert o0 == o1 and f0 == f1 and c0 == c1
    hits = sum(1 for _rid, _L, pub, _mt in _trace(seed) if pub >= 512)
    # (every request with a resident hit is bound under a decode step: by a lead
    # step, or by the decode interleave's own pre-bind)
    assert ad1.get("lead_emitted", 0) >= 1 and ad1.get("prebind_used", 0) == hits
    assert st1["D"] >= st0["D"] and st1["P"] == st0["P"]


def test_prehash_hands_waiting_requests_once_and_changes_no_output(monkeypatch):
    outs = {}
    for prehash in (False, True):
        _env(monkeypatch, prehash=prehash)
        h = _AdmitHook()
        prefix_hooks.set_prefix_hook(h)
        s = _base(h)
        h.published["R"] = 4096
        for rid, n in (("A", 2 * UNIT), ("R", 5000), ("B", 3000)):
            s.add_request(_req(rid, n, tok=53 if rid == "R" else None))
        log = []
        for _ in range(25):
            out = s.schedule()
            log.append((dict(out.num_scheduled_tokens), get_tt_pone_prebind(out)))
            _commit(s, out)
        outs[prehash] = (log, list(h.plan_calls))
        if prehash:
            # (A is admitted by the step that sees it first; R and B wait behind it
            # and are handed over, each once)
            assert (
                {("R", 5000), ("B", 3000)}
                <= set(h.prepared)
                <= {("A", 2 * UNIT), ("R", 5000), ("B", 3000)}
            )
            assert len(h.prepared) == len(set(h.prepared))
        else:
            assert h.prepared == []
        prefix_hooks.set_prefix_hook(None)
    assert outs[False] == outs[True]


def test_prepare_hook_failure_is_contained(monkeypatch):
    class Bad(_AdmitHook):
        def prepare(self, *a, **k):
            raise RuntimeError("x")

    prefix_hooks.set_prefix_hook(Bad())
    try:
        assert prefix_hooks.prepare_model_hit("r", [1] * 10, 10) is False
    finally:
        prefix_hooks.set_prefix_hook(None)
    assert prefix_hooks.prepare_model_hit("r", [1] * 10, 10) is False  # (no hook)
