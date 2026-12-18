# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""DSV41_PFSHORT_BATCH: new short prompts that wait together share one prefill step under the srpt policy (real vLLM scheduler, stub model, no device)."""

from .test_prefill_step_unit import _req, _sched, _step

UNIT = 5120


def _s(monkeypatch, batch=None, **kw):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "srpt")
    if batch is None:
        monkeypatch.delenv("DSV41_PFSHORT_BATCH", raising=False)
    else:
        monkeypatch.setenv("DSV41_PFSHORT_BATCH", str(batch))
    monkeypatch.delenv("DSV41_PFSHORT_BATCH_FILE", raising=False)
    monkeypatch.delenv("DSV41_PFSHORT_BATCH_TOKENS", raising=False)
    return _sched(prefill_step_tokens=UNIT, max_model_len=131072, budget=16384, max_num_seqs=8, **kw)


def _prefill_steps(s, limit=40):
    steps = []
    for _ in range(limit):
        phase, sched = _step(s)
        if phase == "P":
            steps.append(sorted(sched))
        if not s.waiting and not any(r.is_prefill_chunk for r in s.running):
            break
    return steps


def test_off_one_request_per_step(monkeypatch):
    s = _s(monkeypatch)
    for k in range(3):
        s.add_request(_req(f"S{k}", 363))
    assert all(len(x) == 1 for x in _prefill_steps(s))


def test_short_prompts_share_a_step(monkeypatch):
    s = _s(monkeypatch, batch=2)
    for k in range(4):
        s.add_request(_req(f"S{k}", 363 if k % 2 else 18))
    steps = _prefill_steps(s)
    assert [len(x) for x in steps] == [2, 2], steps
    assert s._policy_stats["pfshort_steps"] == 2 and s._policy_stats["pfshort_extra"] == 2


def test_batch_of_three_and_the_budget(monkeypatch):
    s = _s(monkeypatch, batch=3)
    for k in range(3):
        s.add_request(_req(f"S{k}", 1000))
    assert _prefill_steps(s)[0] == ["S0", "S1", "S2"]
    monkeypatch.setenv("DSV41_PFSHORT_BATCH_TOKENS", "2000")
    s = _s(monkeypatch, batch=4)
    monkeypatch.setenv("DSV41_PFSHORT_BATCH_TOKENS", "2000")
    for k in range(4):
        s.add_request(_req(f"T{k}", 2000))
    first = _prefill_steps(s)[0]
    assert len(first) == 2, first  # (3 x 2000 > the 5120 unit)


def test_long_prompts_never_join(monkeypatch):
    s = _s(monkeypatch, batch=4)
    s.add_request(_req("S0", 300))
    s.add_request(_req("L", 3000))
    s.add_request(_req("S1", 300))
    steps = _prefill_steps(s)
    assert steps[0] == ["S0", "S1"], steps  # (the short one behind the long one moves up)
    assert all("L" not in x or len(x) == 1 for x in steps)


def test_a_long_pick_admits_alone(monkeypatch):
    s = _s(monkeypatch, batch=4)
    s.add_request(_req("L", 3000))
    _step(s)  # (L alone: nothing else waits)
    s.add_request(_req("L2", 3000))
    s.add_request(_req("S", 2000))
    monkeypatch.setenv("DSV41_PFSHORT_BATCH_TOKENS", "1024")
    steps = _prefill_steps(s)
    assert all(len(x) == 1 for x in steps), steps


def test_live_switch_file(monkeypatch, tmp_path):
    s = _s(monkeypatch, batch=2)
    f = tmp_path / "sw"
    f.write_text("0\n")
    monkeypatch.setenv("DSV41_PFSHORT_BATCH_FILE", str(f))
    for k in range(2):
        s.add_request(_req(f"S{k}", 100))
    assert [len(x) for x in _prefill_steps(s)] == [1, 1]
    f.write_text("1\n")
    for k in range(2):
        s.add_request(_req(f"R{k}", 100))
    assert [len(x) for x in _prefill_steps(s)] == [2]


def test_free_slots_bound_the_batch(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "srpt")
    monkeypatch.setenv("DSV41_PFSHORT_BATCH", "4")
    s = _sched(prefill_step_tokens=UNIT, max_model_len=131072, budget=16384, max_num_seqs=2)
    for k in range(4):
        s.add_request(_req(f"S{k}", 100, max_tokens=50))
    phase, sched = _step(s)
    assert phase == "P" and len(sched) == 2
