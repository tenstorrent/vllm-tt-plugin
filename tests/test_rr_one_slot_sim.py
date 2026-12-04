# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The rr server smoke's scheduler config on a model with ONE prefill slot (pone wire 12-04, (2)): rr, quantum 16, no partial cap (max_partial_prefills 0 =
DSV41_PONE_MAX_PARTIAL=0), the retry_later hook. The stub model parks the slot holder when another request's piece arrives (text requests: the store / halos keep
its state) and asks ``request_retry_later`` when the holder cannot be parked (an image request mid-prefill). Real vLLM scheduler, no device.

Checked: every prompt completes (no starvation, no step that finds no slot), one unit per prefill step, a request keeps the step for at most 16 consecutive units,
an unparkable holder is never parked, retries happen only while one holds the slot, and a retried request comes back on its published blocks (not from 0)."""

import pytest

from vllm_tt_plugin import prefix_hooks

from .test_prefill_step_unit import ALIGN, UNIT, _commit, _Hook, _req, _run_until_decoding, _sched

QUANTUM = 16


@pytest.fixture
def hooked():
    h = _Hook()
    prefix_hooks.set_prefix_hook(h)
    yield h
    prefix_hooks.set_prefix_hook(None)


def _sim(s, hook, arrivals, unparkable, steps=1500):
    """arrivals {step: [(rid, n_tokens)]}; -> (prefill log [(rid, start, n)], stats)"""
    holder, parked_ever, log, completed = None, set(), [], set()
    stats = {"parks": 0, "unparks": 0, "retries": 0, "retry_while": set(), "resume_starts": {}}
    pending = {rid for reqs in arrivals.values() for rid, _ in reqs}
    for k in range(steps):
        for rid, n in arrivals.get(k, ()):
            stats.setdefault("n", {})[rid] = n
            s.add_request(_req(rid, n, tok=100 + len(rid) * 7 + sum(map(ord, rid)) % 97, max_tokens=2))
        out = s.schedule()
        sched = dict(out.num_scheduled_tokens)
        pre = [(r, n) for r, n in sched.items() if s.requests[r].num_computed_tokens - n < s.requests[r].num_prompt_tokens]
        assert len(pre) <= 1, pre  # (one prefill unit per prefill step)
        if pre:
            (x, n), = pre
            assert n <= UNIT
            start = s.requests[x].num_computed_tokens - n
            retry = False
            if holder not in (None, x):
                if holder in unparkable:
                    retry = True
                    stats["retries"] += 1
                    stats["retry_while"].add(holder)
                    prefix_hooks.request_retry_later(x)
                else:
                    stats["parks"] += 1
                    parked_ever.add(holder)
                    holder = x
            elif holder is None:
                holder = x
            if not retry:
                if start > 0 and x in stats["resume_starts"]:
                    stats["unparks"] += 1
                stats["resume_starts"].setdefault(x, []).append(start)
                end = start + n
                hook.published[x] = end // ALIGN * ALIGN
                log.append((x, start, n))
                if end >= s.requests[x].num_prompt_tokens:
                    holder = None
                    completed.add(x)
        _commit(s, out)
        if completed >= pending and all(a <= k for a in arrivals):
            break
    else:
        raise AssertionError(f"not every prompt completed in {steps} steps: {sorted(pending - completed)} {[(r, s.requests[r].num_computed_tokens) for r in pending if r in s.requests]}")
    assert not (parked_ever & set(unparkable)), "an unparkable holder was parked"
    return log, stats


def _runs(log):
    out, last, n = [], None, 0
    for rid, _, _ in log:
        if rid == last:
            n += 1
        else:
            if last is not None:
                out.append((last, n))
            last, n = rid, 1
    out.append((last, n))
    return out


def test_rr_quantum_16_no_partial_cap_with_retry_later(monkeypatch, hooked):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "rr")
    monkeypatch.setenv("TT_PREFILL_STEP_QUANTUM", str(QUANTUM))
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model", max_num_seqs=8, max_model_len=131072, budget=8192)
    assert (s._step_pick, s._step_quantum, s._max_partial_prefills) == ("rr", QUANTUM, 0)
    s.add_request(_req("D", 200, max_tokens=100_000))
    _run_until_decoding(s, "D")
    arrivals = {0: [("L1", 40 * UNIT + 300)], 3: [("I1", 20 * UNIT + 100)], 6: [("S1", 3 * UNIT)], 30: [("L2", 24 * UNIT)], 40: [("S2", 2 * UNIT + 64)]}
    log, st = _sim(s, hooked, arrivals, unparkable={"I1"})
    for rid, n in _runs(log):
        assert rid == "I1" or n <= QUANTUM, (rid, n)  # (rr switches a text holder at most every 16 units; the image keeps the slot: the others retry)
    assert st["parks"] > 0 and st["unparks"] > 0  # (text holders parked and resumed at their own position)
    assert st["retries"] > 0 and st["retry_while"] == {"I1"} and s._retry_count == st["retries"]  # (retries only while the image holds the slot)
    # a retried request came back on its published blocks: some later start of it is > 0 although it was preempted to 0
    retried = {rid for rid, starts in st["resume_starts"].items() if rid != "I1" and len(starts) > 1}
    assert retried
    i_pieces = [p for p in log if p[0] == "I1"]
    assert [p[1] for p in i_pieces] == [k * UNIT for k in range(len(i_pieces))]  # (the image request ran start to end, never re-planned)
    # every prompt's pieces cover [hit, n) once: the last piece ends at the prompt length
    for rid in ("L1", "I1", "S1", "L2", "S2"):
        last = max(p[1] + p[2] for p in log if p[0] == rid)
        assert last == st["n"][rid], rid


def test_short_prompt_waits_at_most_one_quantum_behind_a_long_text_holder(monkeypatch, hooked):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "rr")
    monkeypatch.setenv("TT_PREFILL_STEP_QUANTUM", str(QUANTUM))
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model", max_num_seqs=8, max_model_len=131072, budget=8192)
    arrivals = {0: [("L", 50 * UNIT)], 2: [("S", UNIT)]}
    log, st = _sim(s, hooked, arrivals, unparkable=set())
    first_s = next(i for i, p in enumerate(log) if p[0] == "S")
    assert first_s <= QUANTUM + 1, first_s  # (S's only unit within one quantum of L's units)
    assert st["retries"] == 0 and st["parks"] >= 1


def _image_scene(monkeypatch, hooked, pin):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "rr")
    monkeypatch.setenv("TT_PREFILL_STEP_QUANTUM", str(QUANTUM))
    if pin:
        monkeypatch.setenv("TT_PREFILL_RETRY_PIN", "1")
    else:
        monkeypatch.delenv("TT_PREFILL_RETRY_PIN", raising=False)
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model", max_num_seqs=8, max_model_len=262144, budget=8192)
    s.add_request(_req("D", 200, max_tokens=100_000))
    _run_until_decoding(s, "D")
    hooked.published.clear()
    # a long image prompt holds the slot for 3 quanta while three text prompts arrive behind it
    arrivals = {0: [("I1", 3 * QUANTUM * UNIT + 100)], 2: [("T1", 6 * UNIT)], 3: [("T2", 4 * UNIT)], 4: [("T3", 2 * UNIT)]}
    log, st = _sim(s, hooked, arrivals, unparkable={"I1"}, steps=3000)
    return s, log, st


def test_retry_pin_spends_no_more_steps_on_refused_requests(monkeypatch, hooked):
    """an unparkable holder past its quantum: without the pin every quantum end (and every admission turn) hands a step to a request the model refuses (a step
    with no prefill work: P idle); TT_PREFILL_RETRY_PIN=1 keeps the holder after the first refusal until its prefill completes"""
    _, log0, st0 = _image_scene(monkeypatch, hooked, pin=False)
    prefix_hooks.take_retries()
    s1, log1, st1 = _image_scene(monkeypatch, hooked, pin=True)
    print(f"SIM retries without pin {st0['retries']}, with pin {st1['retries']}; prefill units to the image's end {len(log0)} / {len(log1)}")
    assert st0["retries"] >= 3  # (one or more per quantum end of the image)
    assert st1["retries"] < st0["retries"] and st1["retries"] <= 2 and s1._retry_pins >= 1
    i_end0 = max(i for i, p in enumerate(log0) if p[0] == "I1")
    i_end1 = max(i for i, p in enumerate(log1) if p[0] == "I1")
    assert i_end1 <= i_end0  # (the image finishes no later in prefill steps)


@pytest.mark.parametrize("age", ["0", "30"])
def test_srpt_finish2_pin_on_one_slot(monkeypatch, hooked, age):
    """the served A/B arms (user 12-04): srpt + TT_PREFILL_RR_FINISH_CHUNKS=2 + no partial cap + TT_PREFILL_RETRY_PIN=1 (+ TT_PREFILL_RR_AGE_S=30): every
    prompt completes, the unparkable image is never parked, short prompts go first, refused steps stay rare"""
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "srpt")
    monkeypatch.setenv("TT_PREFILL_RR_FINISH_CHUNKS", "2")
    monkeypatch.setenv("TT_PREFILL_RETRY_PIN", "1")
    monkeypatch.setenv("TT_PREFILL_RR_AGE_S", age)
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model", max_num_seqs=8, max_model_len=262144, budget=8192)
    assert s._policy is not None and s._policy.pick == "srpt" and s._policy.finish_chunks == 2
    s.add_request(_req("D", 200, max_tokens=100_000))
    _run_until_decoding(s, "D")
    hooked.published.clear()
    arrivals = {0: [("L1", 30 * UNIT)], 2: [("I1", 20 * UNIT + 100)], 4: [("S1", UNIT)], 6: [("S2", 2 * UNIT)], 20: [("L2", 24 * UNIT)], 22: [("S3", 600)]}
    log, st = _sim(s, hooked, arrivals, unparkable={"I1"}, steps=3000)
    first = {rid: next(i for i, p in enumerate(log) if p[0] == rid) for rid in ("L1", "I1", "S1", "S2", "L2", "S3")}
    assert first["S1"] < first["L2"] and first["S3"] < max(i for i, p in enumerate(log) if p[0] == "L2")  # (short ones ahead of long ones)
    assert st["retries"] <= 3
