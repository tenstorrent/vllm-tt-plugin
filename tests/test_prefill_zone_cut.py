# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The model's zone cut (capability ``prefill_zone_cut``, default off): DeepSeek-V4.1's P-only prefill runs the last R tokens of a sequence through
more layers (its tail zone); with ``PONE_TAIL_STAIR=split`` that zone is ONE P chunk when the piece before it ends at floor512(total - R). Real vLLM
scheduler, stub model, no device: the pieces follow the split grid (tt-metal ``p_tail.zone_plan(split=True)``), the number of prefill steps and the
2 prefill : 1 decode cadence are unchanged, and a request admitted on a prefix hit at h (or resumed from its own blocks after a preemption) is cut
at the same place.
"""

import time

import pytest
from vllm.v1.request import RequestStatus

from vllm_tt_plugin.config import get_tt_prefill_zone_align, get_tt_prefill_zone_cut
from vllm_tt_plugin.scheduler import unit_align_end, zone_cut_piece_end

from .test_prefill_step_unit import _Hook, _req, _run_until_decoding, _sched, _step, _with_decoder, hooked  # noqa: F401

UNIT = 5120  # P's chunk
ROWS = 3072  # the tail zone R (D4)
GRID = 512  # the APC grid = DSV41_VLLM_CHUNK
CUT = {"rows": ROWS, "unit": UNIT, "grid": GRID}


def _split_grid(n, start=0, unit=UNIT, rows=ROWS, grid=GRID):
    """reference (independent of the plugin's rule): P's grid from ``start``; when the zone [n - rows, n) spans two chunks, the second to last one
    ends at floor_grid(n - rows) if the zone then fits one chunk (tt-metal p_tail.zone_plan(split=True))"""
    out = [(lo, min(lo + unit, n)) for lo in range(start, n, unit)]
    z = max(start, n - rows)
    zone = [i for i, (_, hi) in enumerate(out) if hi > z]
    if len(zone) == 2:
        a = out[zone[0]][0]
        cut = max(a, z // grid * grid)
        if n - cut <= unit:
            out = out[: zone[0]] + ([(a, cut)] if cut > a else []) + [(cut, n)]
    return out


def _pieces(s, rid, limit=200):
    """[(start, end)] of every prefill piece of ``rid`` until its prompt is done (other requests' steps are skipped)"""
    out = []
    for _ in range(limit):
        r = s.requests.get(rid)
        if r is not None and r.num_computed_tokens >= r.num_prompt_tokens:
            return out
        _, sched = _step(s)
        if rid in sched:
            r = s.requests[rid]
            out.append((r.num_computed_tokens - sched[rid], r.num_computed_tokens))
    raise AssertionError(f"{rid} never finished its prefill: {out}")


# ---- the rule -------------------------------------------------------------------------------------------------------------------------------------------------------


def test_rule_cuts_only_where_the_zone_becomes_one_unit():
    # n 10317: uniform [0, 5120) [5120, 10240) [10240, 10317) holds the zone [7245, 10317) in two chunks -> the piece [5120, 10240) ends at 7168
    assert zone_cut_piece_end(5120, 10240, 10317, ROWS, UNIT, GRID) == 7168
    assert zone_cut_piece_end(0, 5120, 10317, ROWS, UNIT, GRID) == 5120  # (the cut is not inside this piece)
    assert zone_cut_piece_end(7168, 10317, 10317, ROWS, UNIT, GRID) == 10317  # (the rest fits one unit)
    # n 12017 (tail's g2s_a request): the zone [8945, 12017) spans [5120, 10240) + [10240, 12017) -> cut 8704
    assert zone_cut_piece_end(5120, 10240, 12017, ROWS, UNIT, GRID) == 8704
    # n 13312: the last chunk [10240, 13312) holds the whole zone [10240, 13312) -> no cut
    assert zone_cut_piece_end(5120, 10240, 13312, ROWS, UNIT, GRID) == 10240
    # n 15361: zone [12289, 15361) spans [10240, 15360) + [15360, 15361); cut 12288, [12288, 15361) = 3073 rows: one unit
    assert zone_cut_piece_end(10240, 15360, 15361, ROWS, UNIT, GRID) == 12288
    # a short request, a request shorter than the zone: never cut
    assert zone_cut_piece_end(0, 2048, 2560, ROWS, UNIT, GRID) == 2048
    assert zone_cut_piece_end(0, 5120, 6000, 8192, UNIT, GRID) == 5120


@pytest.mark.parametrize("start", [0, 512, 4096, 10240])
def test_rule_reproduces_the_split_grid(start):
    for n in range(start + 1, start + 4 * UNIT + 1, 97):
        pos, got = start, []
        while pos < n:
            end = zone_cut_piece_end(pos, min(pos + UNIT, n), n, ROWS, UNIT, GRID)
            got.append((pos, end))
            pos = end
        assert got == _split_grid(n, start), (n, start)


# ---- capability plumbing ------------------------------------------------------------------------------------------------------------------------------------------


def test_off_by_default_and_pieces_unchanged():
    s = _sched(prefill_step_tokens=UNIT, max_model_len=65536)
    assert s._zone_cut is None and get_tt_prefill_zone_cut(s.vllm_config) is None
    s.add_request(_req("A", 10317))
    assert _pieces(s, "A") == [(0, 5120), (5120, 10240), (10240, 10317)]
    assert s._zone_cuts == 0


def test_capability_reaches_the_scheduler_and_env_turns_it_off(monkeypatch):
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT, max_model_len=65536)
    assert s._zone_cut == (ROWS, UNIT, GRID) and get_tt_prefill_zone_cut(s.vllm_config) == (ROWS, UNIT, GRID)
    monkeypatch.setenv("TT_PREFILL_ZONE_CUT", "0")
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT, max_model_len=65536)
    assert s._zone_cut is None


@pytest.mark.parametrize(
    "bad", [{"rows": ROWS, "unit": UNIT}, {"rows": 0, "unit": UNIT, "grid": GRID}, {"rows": ROWS, "unit": UNIT, "grid": True}, [ROWS, UNIT, GRID]]
)
def test_malformed_capability_is_refused(bad):
    with pytest.raises(ValueError, match="prefill_zone_cut"):
        _sched(prefill_step_tokens=UNIT, prefill_zone_cut=bad, max_model_len=65536)


def test_grid_off_the_alignment_is_refused():
    with pytest.raises(ValueError, match="resume grid"):
        _sched(prefill_step_tokens=UNIT, prefill_zone_cut={"rows": ROWS, "unit": UNIT, "grid": 256}, max_model_len=65536)


# ---- the cut is honoured ------------------------------------------------------------------------------------------------------------------------------------------


N_SWEEP = [5121, 7000, 8191, 8192, 8193, 10240, 10317, 11000, 12017, 13312, 15360, 15361, 16000, 20000, 25000, 30000, 30820, 40961]


@pytest.mark.parametrize("n", N_SWEEP)
def test_pieces_follow_the_split_grid(n):
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT, max_model_len=65536)
    s.add_request(_req("A", n))
    got = _pieces(s, "A")
    assert got == _split_grid(n), n
    uniform = [(lo, min(lo + UNIT, n)) for lo in range(0, n, UNIT)]
    assert len(got) == len(uniform)  # the number of prefill steps is unchanged
    assert all(e % GRID == 0 for _, e in got[:-1])  # every piece end but the last stays on the APC grid
    assert s._zone_cuts == int(got != uniform)


def test_final_piece_is_never_cut():
    # no step unit, a budget that holds the whole prompt: one final piece (the model splits it at the same cut inside the step)
    s = _sched(prefill_zone_cut=CUT, max_model_len=65536, budget=16384)
    s.add_request(_req("A", 10317))
    assert _pieces(s, "A") == [(0, 10317)] and s._zone_cuts == 0


# ---- the 2 prefill : 1 decode cadence is unchanged ----------------------------------------------------------------------------------------------------------------


def _cadence(cut):
    caps = {"prefill_zone_cut": CUT} if cut else {}
    s = _sched(prefill_step_tokens=UNIT, max_model_len=65536, **caps)
    _with_decoder(s)
    s.add_request(_req("A", 10317))
    s.add_request(_req("B", 15361))
    phases, pieces = [], {"A": [], "B": []}
    for _ in range(60):
        phase, sched = _step(s)
        phases.append(phase)
        if phase == "P":
            assert len(sched) == 1 and sum(sched.values()) <= UNIT, sched  # one request, one unit per prefill step
            ((rid, n),) = sched.items()
            r = s.requests[rid]
            pieces[rid].append((r.num_computed_tokens - n, r.num_computed_tokens))
        if all(s.requests[x].num_computed_tokens >= s.requests[x].num_prompt_tokens for x in ("A", "B")):
            break
    return "".join(phases), pieces, s


def test_two_to_one_cadence_is_unchanged():
    run0, pieces0, _ = _cadence(False)
    run1, pieces1, s1 = _cadence(True)
    assert run1 == run0  # the same step sequence: P P D P P D ...
    assert "PPP" not in run1 and "D" in run1
    assert pieces1["A"] == _split_grid(10317) and pieces1["B"] == _split_grid(15361)
    assert [len(pieces1[r]) for r in "AB"] == [len(pieces0[r]) for r in "AB"]
    assert pieces0["A"] == [(0, 5120), (5120, 10240), (10240, 10317)]  # (without the cut: the zone [7245, 10317) in two chunks)
    assert s1._zone_cuts == 2


# ---- resume start h --------------------------------------------------------------------------------------------------------------------------------------------------


def _primed(n, tok):
    """a scheduler with the model's prefix policy whose vLLM cache holds a prompt of n tokens ``tok`` (an earlier turn, fully computed)"""
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT, max_model_len=65536, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("P", n, tok=tok))
    _run_until_decoding(s, "P")
    return s


def test_resume_at_a_prefix_hit_h_is_cut_on_the_same_grid(hooked):
    # n 11216 admitted at h 4096: the grid from h [4096, 9216) [9216, 11216) holds the zone [8144, 11216) twice -> cut at 7680
    s = _primed(11216, tok=23)
    hooked.published["A"] = 4096
    s.add_request(_req("A", 11216, tok=23))
    got = _pieces(s, "A")
    assert got == [(4096, 7680), (7680, 11216)] == _split_grid(11216, start=4096)
    s.finish_requests(["A", "P"], RequestStatus.FINISHED_ABORTED)


def test_resume_past_the_cut_is_one_final_piece(hooked):
    s = _primed(11216, tok=29)
    hooked.published["A"] = 8192
    s.add_request(_req("A", 11216, tok=29))
    assert _pieces(s, "A") == [(8192, 11216)]
    s.finish_requests(["A", "P"], RequestStatus.FINISHED_ABORTED)


def test_preempted_request_resumes_from_its_own_blocks_on_the_split_grid(hooked):
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT, max_model_len=65536, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("A", 11216, tok=31))
    _step(s)
    a = s.requests["A"]
    assert a.num_computed_tokens == UNIT
    hooked.published["A"] = UNIT  # (the model committed A's blocks as its chunk was enqueued)
    s.running.remove(a)
    s._preempt_request(a, time.monotonic())
    assert a.num_computed_tokens == 0
    got = _pieces(s, "A")
    assert got == [(5120, 7680), (7680, 11216)] == _split_grid(11216, start=5120) == _split_grid(11216)[1:]
    assert a.status == RequestStatus.RUNNING


# ---- the zone cut's align (``"align": 1``; tt-metal PONE_RESUME_ALIGN, p_tail.align_end) ------------------------------------------------------------------------

CUT_A = dict(CUT, align=1)


def _replays(pieces, n, unit=UNIT):
    """pieces the model replays (``pieces`` from the request's start): on the unit grid, one full unit, not ending the sequence, after a
    whole unit (after a partial piece, or at the start itself, the model's window carry comes from a path it does not replay)"""
    return sum(
        1
        for i, (lo, hi) in enumerate(pieces)
        if lo % unit == 0 and hi - lo == unit and hi < n and i > 0 and pieces[i - 1][1] - pieces[i - 1][0] == unit
    )


def _rule_pieces(h, n, align):
    pos, out = h, []
    while pos < n:
        end = min(pos + UNIT, n)
        if end < n:
            end = zone_cut_piece_end(pos, end, n, ROWS, UNIT, GRID, align=align)
        out.append((pos, end))
        pos = end
    return out


def test_align_rule_examples():
    # a prefix hit at 11776 = 2 * 5120 + 1536 of a long request: the first piece ends at 15360, every later one is a full unit on the grid
    assert zone_cut_piece_end(11776, 16896, 60000, ROWS, UNIT, GRID, align=True) == 15360
    assert _rule_pieces(11776, 60000, True)[:3] == [(11776, 15360), (15360, 20480), (20480, 25600)]
    # off by default; on the grid already; the rest fits one unit; a piece that ends before the boundary: unchanged
    assert zone_cut_piece_end(11776, 16896, 60000, ROWS, UNIT, GRID) == 16896
    assert zone_cut_piece_end(10240, 15360, 60000, ROWS, UNIT, GRID, align=True) == 15360
    assert zone_cut_piece_end(11776, 15000, 16896, ROWS, UNIT, GRID, align=True) == 15000
    assert zone_cut_piece_end(11776, 14336, 60000, ROWS, UNIT, GRID, align=True) == 14336
    # the zone cut keeps priority (h 4096, n 11216: cut 7680, not 5120)
    assert zone_cut_piece_end(4096, 9216, 11216, ROWS, UNIT, GRID, align=True) == 7680
    # no gain: n 21504 would take three pieces, none replayed, instead of two; n 23552: [15360, 20480) follows the partial [11776, 15360),
    # no replay -> unchanged; n 28672: [20480, 25600) replays, no added piece -> aligned
    assert unit_align_end(11776, 16896, 21504, ROWS, UNIT, GRID) == 16896
    assert unit_align_end(11776, 16896, 23552, ROWS, UNIT, GRID) == 16896
    assert unit_align_end(11776, 16896, 28672, ROWS, UNIT, GRID) == 15360


def test_align_never_loses_replays_and_adds_at_most_one_piece():
    n_al = 0
    for h in range(GRID, 8 * UNIT, GRID):
        for n in range(h + UNIT + GRID, h + 8 * UNIT + 1, GRID):
            on, off = _rule_pieces(h, n, True), _rule_pieces(h, n, False)
            assert on[-1][1] == n and all(e % GRID == 0 for _, e in on[:-1])
            assert _replays(on, n) >= _replays(off, n) and len(on) <= len(off) + 1
            assert _replays(on, n) - _replays(off, n) > len(on) - len(off) or on == off  # (aligned only when it gains replays)
            n_al += on != off
    assert n_al > 1000


def test_align_capability_plumbing(monkeypatch):
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT, max_model_len=65536)
    assert s._zone_cut == (ROWS, UNIT, GRID) and not s._zone_align and not get_tt_prefill_zone_align(s.vllm_config)
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT_A, max_model_len=65536)
    assert s._zone_cut == (ROWS, UNIT, GRID) and s._zone_align and get_tt_prefill_zone_align(s.vllm_config)
    monkeypatch.setenv("TT_PREFILL_ZONE_ALIGN", "0")
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT_A, max_model_len=65536)
    assert s._zone_cut == (ROWS, UNIT, GRID) and not s._zone_align


@pytest.mark.parametrize("bad", [dict(CUT, align=2), dict(CUT, align=True), dict(CUT, align="1"), dict(CUT, other=1)])
def test_malformed_align_is_refused(bad):
    with pytest.raises(ValueError, match="prefill_zone_cut"):
        _sched(prefill_step_tokens=UNIT, prefill_zone_cut=bad, max_model_len=65536)


@pytest.mark.parametrize("n", N_SWEEP)
def test_align_leaves_fresh_requests_alone(n):
    """a request from position 0 starts on the grid: the same pieces as the zone cut alone, no alignment"""
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT_A, max_model_len=65536)
    s.add_request(_req("A", n))
    assert _pieces(s, "A") == _split_grid(n) and s._unit_aligns == 0


def test_resume_at_an_off_grid_hit_aligns(hooked):
    # n 40000 admitted at h 11776: [11776, 15360) then full units on the grid; the zone [36928, 40000) lies in the final piece
    s = _sched(prefill_step_tokens=UNIT, prefill_zone_cut=CUT_A, max_model_len=65536, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("P", 40000, tok=37))
    _run_until_decoding(s, "P")
    hooked.published["A"] = 11776
    s.add_request(_req("A", 40000, tok=37))
    got = _pieces(s, "A")
    assert got == [(11776, 15360), (15360, 20480), (20480, 25600), (25600, 30720), (30720, 35840), (35840, 40000)] == _rule_pieces(11776, 40000, True)
    assert s._unit_aligns == 1 and s._zone_cuts == 0
    s.finish_requests(["A", "P"], RequestStatus.FINISHED_ABORTED)
