# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The serving loop with Hy4's DFly2 drafter on the device (tt-metal#68939, its spec 3.7; WP8).

The engine says ``drafts_on_device``: a pass makes its blocks' drafts, so a block carries none, its rows behind the
first are DRAFT rows, and it may be wider than one row only while its conversation's draft state is valid (R3: it
ran in the immediately preceding decode pass whose results were used); ``Block.src`` names the state's row (that
pass's first row of the conversation + the drafts accepted there). Held here on the emulated engine, which asserts
R3 on every block, on the policy's gains up to six drafts, on the DFly2 pass shape and on the simulator.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from vllm_tt_plugin.hy4 import pass_shape as PS
from vllm_tt_plugin.hy4 import policy as pol
from vllm_tt_plugin.hy4.config import (
    ACCEPT_HIST,
    ServeConfig,
    accept_ge,
    gains,
    geometric_hist,
)
from vllm_tt_plugin.hy4.engine import Block, EmulatedEngine
from vllm_tt_plugin.hy4.scheduler import Request, Scheduler

FRAME = 8192


def loop(block_max=7, users=4, limits=(90, 40, 200, 7), **fields):
    """A scheduler turned by hand on the emulated engine in the DFly2 form; every block it hands the engine is
    recorded with the pass's results."""
    cfg = ServeConfig.load(
        time_scale=0.0, kv_tokens=64 * FRAME, max_context=16 * FRAME, pass_rows=True, block_max=block_max,
        dfly2=True, accept="dfly2_mid", policy="ratio", policy_k=4, **fields,
    )  # fmt: skip
    eng = EmulatedEngine(cfg, filler_ids=tuple(range(100, 400)))
    passes = []
    inner = eng.decode_blocks

    def recorded(blocks):
        out = inner(blocks)
        passes.append((list(blocks), list(out)))
        return out

    eng.decode_blocks = recorded
    sched = Scheduler(cfg, eng)
    ends, reqs = {}, []
    for i in range(users):
        ids = np.arange(1000, 1000 + 300 + 50 * i, dtype=np.int32) + 7919 * i

        def emit(token, finish, i=i):
            if token is None:
                ends[i] = finish

        reqs.append(Request(ids, limits[i % len(limits)], emit, ignore_eos=True))
        sched.submit(reqs[-1])
    for _ in range(5000):
        if len(ends) == users:
            break
        sched.turn()
    return sched, eng, reqs, ends, passes


def test_the_engine_says_it_makes_the_drafts():
    sched, eng, _, _, _ = loop(users=1, limits=(3,))
    assert eng.drafts_on_device and sched._dfly and sched.block_max == 7
    assert len(sched._accept_ge) >= 6, sched._accept_ge


def test_blocks_carry_no_drafts_and_widen_only_with_a_valid_state():
    sched, eng, reqs, ends, passes = loop()
    assert ends == {i: "length" for i in range(len(reqs))}, ends
    assert all(r.generated == r.max_new for r in reqs)
    widths = [len(b.rows) for blocks, _ in passes for b in blocks]
    assert max(widths) > 2 and max(widths) <= 7, widths
    assert all(not b.drafts for blocks, _ in passes for b in blocks)
    # R3 as the loop applies it: a block wider than one row has the source row its conversation had in the pass
    # before (first row + accepted); the emulated engine asserted it for every such block
    assert eng.sources_checked == sum(w > 1 for w in widths) > 0
    prev = {}
    for blocks, out in passes:
        now = {}
        for b, res in zip(blocks, out):
            key = (
                b.start,
                b.position,
            )  # (the request by its first decode position, and where its block stands)
            if len(b.rows) > 1:
                assert b.src >= 0
            now[(b.start, b.position + res.accepted + 1)] = b.rows[0] + res.accepted
            if b.src >= 0:
                assert prev.get(key) == b.src, (key, b.src, prev)
            assert res.drafts == () and 0 <= res.accepted < len(b.rows)
        prev = now
    # a request's first block is one row (no state before its first decode pass)
    first = {}
    for blocks, _ in passes:
        for b in blocks:
            first.setdefault(b.start, len(b.rows))
    assert set(first.values()) == {1}, first
    assert (
        sched.c["draft_rows"] == sum(w - 1 for w in widths)
        and sched.c["drafts_accepted"] > 0
    )


def test_sequential_requests_never_inherit_a_source_row():
    """R3 across requests: a server drops a finished Request, and the next one may get its address. The loop keys
    a conversation's source row by the request's serial, so a new request's first block is one row with no source
    (the emulated engine would raise on a stale one)."""
    import gc

    cfg = ServeConfig.load(
        time_scale=0.0, kv_tokens=64 * FRAME, max_context=16 * FRAME, pass_rows=True, block_max=7,
        dfly2=True, accept="dfly2_mid", policy="ratio", policy_k=4,
    )  # fmt: skip
    eng = EmulatedEngine(cfg, filler_ids=tuple(range(100, 400)))
    firsts = []
    inner = eng.decode_blocks
    state = {"first": False}

    def recorded(blocks):
        if state["first"]:
            firsts.append([(len(b.rows), b.src) for b in blocks])
            state["first"] = False
        return inner(blocks)

    eng.decode_blocks = recorded
    sched = Scheduler(cfg, eng)
    addresses = []
    for k in range(40):
        done = []
        ids = np.arange(1000, 1300 + 37 * (k % 5), dtype=np.int32) + 7919 * k
        req = Request(
            ids,
            20,
            lambda t, f, done=done: done.append(f) if t is None else None,
            ignore_eos=True,
        )
        addresses.append(id(req))
        state["first"] = True
        sched.submit(req)
        for _ in range(2000):
            if done:
                break
            sched.turn()
        assert done == ["length"], (k, done)
        assert req.rid not in sched._sources
        del req
        gc.collect()
    assert len(set(addresses)) < len(addresses), (
        "no address was reused: the test did not reach the case"
    )
    assert len(firsts) == 40 and all(f == [(1, -1)] for f in firsts), firsts


def test_a_stale_source_is_refused_by_the_engine():
    """The emulated engine holds the loop to R3: a block wider than one row whose source row is not its
    conversation's state from the pass before is a books error."""
    cfg = ServeConfig.load(
        time_scale=0.0, pass_rows=True, block_max=7, dfly2=True, accept="dfly2_mid"
    )
    eng = EmulatedEngine(cfg)
    eng.write_tables(
        {
            "frames": [[10 + r] for r in range(8)],
            "frames_by_row": [[10]] * 3 + [[20]] * 5,
        }
    )
    (res,) = eng.decode_blocks([Block((0,), 5, 100, src=-1)])
    eng.decode_blocks(
        [Block((0, 1, 2), 6, 101 + res.accepted, src=0)]
    )  # (its state: row 0 + its accepted 0)
    with pytest.raises(AssertionError, match="R3"):
        eng.decode_blocks(
            [Block((3, 4), 6, 300, src=3)]
        )  # (conversation 20 did not run in the pass before)
    with pytest.raises(AssertionError, match="Block.drafts is empty"):
        eng.decode_blocks([Block((0, 1), 6, 300, drafts=(7,), src=0)])


def test_a_prompt_forced_block_has_no_accept_rule():
    cfg = ServeConfig.load(
        time_scale=0.0, pass_rows=True, block_max=7, dfly2=True, accept="dfly2_mid"
    )
    eng = EmulatedEngine(cfg)
    (res,) = eng.decode_blocks([Block((0, 1, 2, 3), 5, 100, forced=(6, 7, 8))])
    assert res.accepted == 3 and len(res.tokens) == 4 and res.drafts == ()


def test_the_mtp_form_is_unchanged():
    """Without dfly2 the engine is the MTP form's: drafts in the block, depth 3, no source."""
    cfg = ServeConfig.load(time_scale=0.0, pass_rows=True, block_max=4)
    eng = EmulatedEngine(cfg)
    assert not eng.drafts_on_device
    (res,) = eng.decode_blocks([Block((0, 1, 2), 5, 100, drafts=(6, 7), want=3)])
    assert 0 <= res.accepted <= 2 and len(res.drafts) <= 3
    assert gains(ACCEPT_HIST["prefilled"], 3) == accept_ge("prefilled")


def test_gains_by_depth():
    h = geometric_hist(0.83)
    assert len(h) == 7 and abs(sum(h) - 10_000) <= 3
    ge = gains(h)
    assert len(ge) == 6 and all(a > b for a, b in zip(ge, ge[1:]))
    assert abs(ge[0] - 0.83) < 1e-3 and abs(ge[5] - 0.83**6) < 1e-3
    assert gains(ACCEPT_HIST["agentx"], 6)[3:] == (0.0, 0.0, 0.0)
    # deal_rows with six gains deals a lone conversation the whole block while rows are cheap
    width = pol.deal_rows(1, 8, 7, ge, lambda n: 0.020 + 0.001 * n, 0.002)
    assert width == [7], width


def test_hy4_measured_acceptance_histograms():
    expected = {
        "hy4_s123": ((0.831, 0.654, 0.496, 0.400, 0.338, 0.279), 3.997),
        "hy4_s4": ((0.729, 0.516, 0.362, 0.270, 0.205, 0.175), 3.256),
    }
    for name, (by_depth, e7) in expected.items():
        hist = ACCEPT_HIST[name]
        assert len(hist) == 7 and sum(hist) == 10_000, (name, hist)
        ge = gains(hist)
        assert len(ge) == 6
        for d, (got, want) in enumerate(zip(ge, by_depth), start=1):
            assert abs(got - want) < 1e-3, (name, d, got, want)
        assert abs((1.0 + sum(ge)) - e7) < 1e-3, (name, 1.0 + sum(ge), e7)
    for name in ("dfly2_low", "dfly2_mid", "dfly2_high"):
        assert name in ACCEPT_HIST
    assert ServeConfig().accept == "prefilled"


def test_deal_rows_prices_every_step_of_the_widest_block():
    """The DFly2 drafter runs w - 1 steps for a block of w rows: deal_rows' step_s prices the steps behind the first
    (draft_s holds the first). Default 0: the rule as before."""
    ge = gains(geometric_hist(0.83))
    cost = lambda n: 0.020 + 0.001 * n
    assert (
        pol.deal_rows(1, 8, 7, ge, cost, 0.002)
        == pol.deal_rows(1, 8, 7, ge, cost, 0.002, step_s=0.0)
        == [7]
    )
    # (a step as dear as a deep row's gain is worth: the block stops short of 7 rows)
    cheap = pol.deal_rows(1, 8, 7, ge, cost, 0.002, step_s=0.00035)
    dear = pol.deal_rows(1, 8, 7, ge, cost, 0.002, step_s=0.004)
    assert cheap == [7] and 2 <= dear[0] < 7, (cheap, dear)
    # (the steps follow the WIDEST block: four conversations of two rows pay one step, as with step_s 0)
    assert pol.deal_rows(4, 8, 7, (0.9, 0.0), cost, 0.002, step_s=0.004) == [2, 2, 2, 2]


def test_the_dfly2_pass_shape():
    s = PS.DFLY2_ESTIMATE
    assert s.pass_ms(8, 1) == pytest.approx(19.0 + 8 * 1.05 + 0.195)
    assert s.pass_ms(8, 1, state=False) == pytest.approx(19.0 + 8 * 1.05)
    assert s.pass_ms(6, 6) == pytest.approx(
        19.0 + 6 * 1.05 + 0.195 + 1.81 + 6 * 0.0095 + 5 * 0.35
    )
    widths, rate = PS.best_widths(1, block_max=7, shape=s)
    assert widths[0] >= 5 and rate > 0, widths
    two, _ = PS.best_widths(2, block_max=7, shape=s)
    assert sum(two) <= 8 and len(two) == 2
    # the MTP form's call is as it was
    assert (
        PS.best_widths(2)[0] == PS.best_widths(2, accept=PS.ACCEPT, shape=PS.DEFAULT)[0]
    )


def test_fit_dfly_recovers_its_terms():
    truth = PS.DflyShape(20.0, 1.0, 0.3, 1.5, 0.01, 0.4)
    table = {}
    for widths in (
        (1,) * 8,
        (1,) * 4,
        (1, 1),
        (6,),
        (7,),
        (4, 4),
        (2, 2, 2, 2),
        (3, 3),
        (5, 1),
    ):
        rows, widest = sum(widths), max(widths)
        table[PS.layout_key(widths)] = (
            rows,
            len(widths),
            truth.pass_ms(rows, widest),
            widest - 1,
            True,
        )
    for widths in ((1,) * 8, (1,) * 4):
        rows = sum(widths)
        table[PS.layout_key(widths) + " off"] = (
            rows,
            len(widths),
            truth.pass_ms(rows, 1, state=False),
            0,
            False,
        )
    got = PS.fit_dfly(table)
    for name in ("base_ms", "row_ms", "state_ms", "d0_ms", "d_row_ms", "d_step_ms"):
        assert getattr(got, name) == pytest.approx(getattr(truth, name), abs=1e-3), name


def test_fit_dfly_takes_the_board_tests_table():
    """The table tt-metal's fused/dfly2/tests/test_pass_board.py::test_pass_time logs (its keys exactly: TIMED there,
    every plain layout with the state on and off), values from the estimate: fit_dfly determines every term, so the
    table pasted into MEASURED_DFLY2 imports. Without the plain 4x1 / 1x1 layouts it cannot (one plain row count)."""
    timed = {
        "1x6": (6,),
        "1x7": (7,),
        "4+4": (4, 4),
        "2+2+2+2": (2, 2, 2, 2),
        "8x1": (1,) * 8,
        "4x1": (1,) * 4,
        "1x1": (1,),
    }
    truth = PS.DFLY2_ESTIMATE

    def table_of(layouts):
        table = {}
        for name, widths in layouts.items():
            rows, steps = sum(widths), max(widths) - 1
            table[name] = (
                rows,
                len(widths),
                round(truth.pass_ms(rows, steps + 1, True), 4),
                steps,
                True,
            )
            if steps == 0:
                table[name + " state off"] = (
                    rows,
                    len(widths),
                    round(truth.pass_ms(rows, 1, False), 4),
                    0,
                    False,
                )
        return table

    got = PS.fit_dfly(table_of(timed), "measured")
    for name in ("base_ms", "row_ms", "state_ms", "d0_ms", "d_row_ms", "d_step_ms"):
        assert getattr(got, name) == pytest.approx(getattr(truth, name), abs=2e-3), (
            name,
            got,
        )
    with pytest.raises(AssertionError, match="do not determine"):
        PS.fit_dfly(
            table_of({k: v for k, v in timed.items() if k not in ("4x1", "1x1")})
        )


def test_dfly_cost_terms():
    cfg = ServeConfig.load(dfly2=True)
    assert cfg.dfly_cost(8, 1) == pytest.approx(cfg.dfly_state_s)
    assert cfg.dfly_cost(6, 6) == pytest.approx(
        cfg.dfly_state_s + cfg.dfly_d0_s + 6 * cfg.dfly_row_s + 5 * cfg.dfly_step_s
    )
    assert ServeConfig.load().dfly_cost(6, 6) == 0.0


@pytest.mark.skipif(
    not os.environ.get("HY4_SIM_RUN")
    or not (
        Path(os.environ.get("HY4_SIM_RUN", "")) / "agentx" / "profile_export.jsonl"
    ).exists(),
    reason="HY4_SIM_RUN: a recorded AgentX run directory (and the AgentX model the simulator imports)",
)
def test_the_simulator_with_the_drafter():
    """sim_blocks.BlockSim in the DFly2 form: blocks of up to 7 rows, the drafter's costs, acceptance by depth up to
    six; a pass by (conversations, rows) adds up, the per-user figure is reported beside the MTP form's."""
    from vllm_tt_plugin.hy4 import sim_blocks as SB

    reqs, trees = SB.load(Path(os.environ["HY4_SIM_RUN"]))
    base = dict(rows=8, pass_a_s=0.0203, pass_b_s=0.00102, prefill_pass_s=0.96, prefill_per_token_s=0.0,
                prefill_per_context_token_s=0.0, kv_tokens=391 * FRAME, policy="guard", policy_k=256, max_wait_s=7.0,
                queue="sjf", prefill_cap=8, draft_pass_s=0.0, pass_rows=True)  # fmt: skip
    out = {}
    for name, over, verify in (
        ("mtp", dict(block_max=4, accept_hist=(16, 28, 21, 35)), 4),
        ("dfly2", dict(block_max=7, dfly2=True, accept="dfly2_mid"), 7),
    ):
        cfg = ServeConfig.load(**base, **over)
        sim = SB.BlockSim(
            reqs,
            trees,
            cfg,
            8,
            330.0,
            hold_truncated=True,
            stop_arrivals_at=300.0,
            verify=verify,
        )
        r = out[name] = sim.run()
        assert sum(r["passes_by_users_rows"].values()) == r["decode_passes"] > 0
        assert r["per_user_avg"] > 0
    assert max(int(w) for w in out["dfly2"]["width_row_passes"]) > 4
    print(
        f"\nHY4_DF8 sim per user avg: MTP {out['mtp']['per_user_avg']:.1f}, DFly2 (mid) {out['dfly2']['per_user_avg']:.1f}"
    )


def test_sweep_dfly2_grid_and_objective():
    from vllm_tt_plugin.hy4 import sweep_dfly2 as SW

    cells = SW.build_grid()
    baselines = [c for c in cells if c.kind == "baseline"]
    grid = [c for c in cells if c.kind == "grid"]
    assert {b.label for b in baselines} == {
        "baseline:8x1_always",
        "baseline:serve_hy4_today",
    }
    # 4 rules x (1 no-park cell + 3 park_rows x 2 park_short x 3 park_max_s) = 76 grid cells
    assert len(grid) == 76
    assert {c.block_rule for c in grid} == {"equal", "short", "young", "rate"}
    assert {c.park_rows for c in grid} == {0, 5, 6, 7}

    rows = [
        {
            "label": "baseline:8x1_always",
            "kind": "baseline",
            "block_rule": "equal",
            "park_rows": 0,
            "park_short": 0,
            "park_max_s": 0.0,
            "per_user_avg": 29.0,
            "e2e_avg": 22.0,
            "client_tokens_per_s": 100.0,
            "ttft_mean": 3.0,
            "tokens_per_pass": 5.0,
            "parks": 0,
        },
        {
            "label": "equal/park=0",
            "kind": "grid",
            "block_rule": "equal",
            "park_rows": 0,
            "park_short": 0,
            "park_max_s": 0.0,
            "per_user_avg": 40.0,
            "e2e_avg": 30.0,
            "client_tokens_per_s": 150.0,
            "ttft_mean": 2.5,
            "tokens_per_pass": 6.5,
            "parks": 0,
        },
        {
            "label": "short/park=5/short=256/max=2s",
            "kind": "grid",
            "block_rule": "short",
            "park_rows": 5,
            "park_short": 256,
            "park_max_s": 2.0,
            "per_user_avg": 60.0,
            "e2e_avg": 29.5,  # >= 0.98 * 30.0 = 29.4 -> feasible
            "client_tokens_per_s": 145.0,
            "ttft_mean": 2.0,
            "tokens_per_pass": 6.2,
            "parks": 100,
        },
        {
            "label": "short/park=5/short=512/max=4s",
            "kind": "grid",
            "block_rule": "short",
            "park_rows": 5,
            "park_short": 512,
            "park_max_s": 4.0,
            "per_user_avg": 70.0,
            "e2e_avg": 29.0,  # < 29.4 -> excluded by E2E floor
            "client_tokens_per_s": 130.0,
            "ttft_mean": 2.1,
            "tokens_per_pass": 6.0,
            "parks": 200,
        },
    ]
    best = SW.select_best(rows, top_n=3)
    assert [r["label"] for r in best["top"]] == [
        "short/park=5/short=256/max=2s",
        "equal/park=0",
    ]
    comb = SW.select_combined_best({"r1": rows, "r2": rows}, top_n=3)
    assert [r["label"] for r in comb["top"]] == [
        "short/park=5/short=256/max=2s",
        "equal/park=0",
    ]
    k_dist, k_mean, k8 = SW._k_distribution({"1x7": 2, "8x8": 8}, 10)
    assert k_dist["1"] == pytest.approx(0.2) and k_dist["8"] == pytest.approx(0.8)
    assert k_mean == pytest.approx(6.6) and k8 == pytest.approx(0.8)
