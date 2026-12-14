# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""tencent/Hy4 with the DFly2 drafter on the device behind ``vllm serve``: the loop's DFly2 terms follow the engine.

The model class vLLM loads (tt-metal ``generator_vllm_board.HYV4BoardEngine`` with HY4_VLLM_MODEL_ARGS
``{"dfly2": "bf16", ...}``) is an engine with ``drafts_on_device``; ``ServingLoop.for_engine`` takes its ServeConfig
from HY4_VLLM_SERVE. Held here on the emulated engine: the DFly2 defaults (the standalone launch's), what the launch
names over them, the refusal of a loop whose DFly2 terms disagree with the engine's form, and blocks wider than one
row through ``serve_step`` with every committed token handed to vLLM.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.vllm_loop import DFLY2_DEFAULTS, SERVE_DEFAULTS, SERVE_ENV, ServingLoop, serve_fields

FRAME = 8192


def test_defaults_follow_the_engine_form():
    plain = serve_fields(SimpleNamespace(max_block=1), {})
    assert plain == SERVE_DEFAULTS and "dfly2" not in plain
    dfly = serve_fields(SimpleNamespace(drafts_on_device=True, max_block=7), {})
    assert dfly == {**SERVE_DEFAULTS, **DFLY2_DEFAULTS, "block_max": 7}
    assert dfly["accept"] == "hy4_s4" and dfly["block_rule"] == "short" and dfly["dfly2"] is True
    ServeConfig.load(None, **dfly)  # (every field is one of ServeConfig's)


def test_the_launch_names_over_the_defaults():
    asked = {"block_max": 6, "accept": "dfly2_mid", "dfly_d0_s": 0.004, "policy_k": 128}
    got = serve_fields(SimpleNamespace(drafts_on_device=True, max_block=7), asked)
    assert {k: got[k] for k in asked} == asked and got["dfly2"] is True


@pytest.mark.parametrize(
    "engine, asked",
    [
        (SimpleNamespace(drafts_on_device=True, max_block=7), {"dfly2": False}),
        (SimpleNamespace(max_block=4), {"dfly2": True}),
    ],
)
def test_terms_that_disagree_with_the_engine_are_refused(engine, asked):
    with pytest.raises(ValueError, match="drafts_on_device"):
        serve_fields(engine, asked)


def _arrival(rid, ids, n):
    return SimpleNamespace(request_id=rid, prompt_token_ids=list(ids), max_tokens=n, eos_token_id=None)


def test_dfly2_blocks_through_serve_step(monkeypatch):
    """The loop the plugin's runner builds over an engine in the DFly2 form (the emulated one, which asserts R3 on
    every block): the DFly2 defaults reach the scheduler, blocks wider than one row run, a step can commit several
    tokens of a request, and every request gets exactly its limit."""
    cfg = ServeConfig.load(
        time_scale=0.0, kv_tokens=64 * FRAME, max_context=16 * FRAME, pass_rows=True, block_max=7, dfly2=True,
        accept="dfly2_mid",
    )  # fmt: skip
    engine = EmulatedEngine(cfg, filler_ids=tuple(range(100, 400)))
    assert engine.drafts_on_device and engine.max_block == 7
    engine.close = lambda: None  # (the loop releases the engine at shutdown; the emulated one holds nothing)
    monkeypatch.setenv(SERVE_ENV, '{"policy": "ratio", "policy_k": 4}')
    monkeypatch.setenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", "mock")  # (on_mock: the loop's board-only checks off)
    loop = ServingLoop.for_engine(engine, max_seq_len=16 * FRAME, max_batch_size=8)
    try:
        assert loop.cfg.dfly2 and loop.cfg.accept == "hy4_s4" and loop.sched.block_max == 7
        limits = {f"r{i}": n for i, n in enumerate((90, 40, 200, 7))}
        arrivals = [
            _arrival(rid, np.arange(1000, 1300 + 50 * i) + 7919 * i, n) for i, (rid, n) in enumerate(limits.items())
        ]
        got, most = {rid: [] for rid in limits}, 0
        for _ in range(5000):
            step = loop.serve_step(arrivals, [])
            arrivals = []
            assert not step.errors, step.errors
            for rid, toks in step.tokens.items():
                got[rid].extend(toks)
                most = max(most, len(toks))
            if all(len(got[r]) >= n for r, n in limits.items()) and not loop._live:
                break
        assert {r: len(t) for r, t in got.items()} == limits
        assert most > 1, "no step committed more than one token of a request"
        s = loop.stats()
        assert s["drafts_on_device"] is True and s["dfly2"] is True
        assert any(int(k) > 1 for k in s["blocks_by_rows"]), s["blocks_by_rows"]
    finally:
        loop.release_persistent_capture()
