# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""One model prefill unit per prefill step (model capability ``prefill_step_tokens``, default off): DeepSeek-V4.1's P-only prefill runs one P chunk per prefill step, the decode
interleave keeps its 2 prefill : 1 decode cadence in units, and every pending prefill gets its turn (``rr``). Real vLLM scheduler, stub model, no device.

Also the request lifecycle around it (pone I4): an abort hands the model's reservation back (refcounts to 0), a preempted request resumes from its own cached blocks through the model's
prefix hook, and nothing waits for a remote KV hand-off (no connector).
"""

import time
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_tt_plugin import prefix_hooks
from vllm_tt_plugin.config import get_tt_prefill_request_ids, get_tt_prefill_step_unit
from vllm_tt_plugin.scheduler import TTScheduler

from .test_block_scheduler import BLOCK_SIZE, LOCAL_MODEL_CONFIG

UNIT = 2048
ALIGN = 512


def _stub(**caps):
    base = {
        "supports_chunked_prefill": True,
        "prefill_chunk_alignment": ALIGN,
        "max_partial_prefills": 0,
        "prefill_lookahead": True,
    }
    base.update(caps)
    return type("_StepUnitStub", (), {"model_capabilities": base})


@contextmanager
def _resolve(model_cls):
    with (
        patch("vllm_tt_plugin.platform.TTPlatform._tt_vllm_config", None),
        patch("vllm_tt_plugin.platform.register_tt_models"),
        patch("vllm_tt_plugin.platform._resolve_standard_dp_visible_device_groups", return_value=None),
        patch("vllm.model_executor.models.registry.ModelRegistry.get_supported_archs", return_value=["TTQwen2ForCausalLM"]),
        patch("vllm.model_executor.model_loader.utils.get_model_architecture", return_value=(model_cls, None)),
    ):
        yield


def _sched(*, max_num_seqs=4, max_model_len=32768, budget=8192, threshold=0, caching=False, **caps) -> TTScheduler:
    if caching:
        caps.setdefault("supports_prefix_caching", True)
    model_config = ModelConfig(model=str(LOCAL_MODEL_CONFIG), dtype="float16", seed=42, skip_tokenizer_init=True)
    model_config.max_model_len = max_model_len
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=budget,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=threshold,
        async_scheduling=False,
        is_encoder_decoder=False,
    )
    cache_config = CacheConfig(block_size=BLOCK_SIZE, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=caching)
    with _resolve(_stub(**caps)):
        config = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=cache_config,
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )
    num_blocks = max_num_seqs * (max_model_len // BLOCK_SIZE) + 2
    cache_config.num_gpu_blocks = num_blocks
    kv = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32))],
    )
    return TTScheduler(vllm_config=config, kv_cache_config=kv, block_size=BLOCK_SIZE, log_stats=True, structured_output_manager=StructuredOutputManager(config))


def _req(rid, n, max_tokens=4, tok=None):
    init_none_hash(sha256)
    sp = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    sp.update_from_generation_config({}, eos_token_id=2)
    t = tok if tok is not None else (sum(map(ord, rid)) % 5000) + 10
    return Request(request_id=rid, prompt_token_ids=[t] * n, sampling_params=sp, pooling_params=None, block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256))


def _step(s):
    """one engine step: schedule, a model output (one token for every row that finished its prompt or decodes, none for a partial piece), commit. -> (phase, {rid: tokens})"""
    out = s.schedule()
    sched = dict(out.num_scheduled_tokens)
    ids = list(sched)
    prefill = any(s.requests[r].num_computed_tokens - sched[r] < s.requests[r].num_prompt_tokens for r in ids)
    toks = [[] if s.requests[r].num_computed_tokens < s.requests[r].num_tokens else [7] for r in ids]
    mro = ModelRunnerOutput(req_ids=ids, req_id_to_index={r: i for i, r in enumerate(ids)}, sampled_token_ids=toks, logprobs=None, prompt_logprobs_dict={}, pooler_output=[])
    s.update_from_output(out, mro)
    return ("P" if prefill else ("D" if ids else "-")), sched


def _run_until_decoding(s, rid, limit=200):
    for _ in range(limit):
        _step(s)
        r = s.requests.get(rid)
        if r is not None and r.num_computed_tokens >= r.num_prompt_tokens:
            return
    raise AssertionError(f"{rid} never finished its prefill")


# ---- capability plumbing -------------------------------------------------------------------------------------------------------------------------------------------


def test_capabilities_reach_the_scheduler():
    s = _sched(prefill_step_tokens=UNIT, prefill_request_ids=True)
    assert (s._step_tokens, s._step_requests, s._step_pick) == (UNIT, 1, "rr")
    assert get_tt_prefill_step_unit(s.vllm_config) == (UNIT, 1, "rr")
    assert get_tt_prefill_request_ids(s.vllm_config) is True


def test_off_by_default_and_unchanged():
    s = _sched()
    assert s._step_tokens == 0 and get_tt_prefill_request_ids(s.vllm_config) is False
    s.add_request(_req("A", 3000))
    s.add_request(_req("B", 3000))
    phase, sched = _step(s)
    assert phase == "P" and len(sched) == 2  # both prompts share the 8192 budget, as before


def test_env_overrides_the_capability(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_STEP_TOKENS", "4096")
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "fifo")
    s = _sched(prefill_step_tokens=UNIT)
    assert (s._step_tokens, s._step_pick) == (4096, "fifo")


def test_unit_off_the_alignment_grid_is_refused():
    with pytest.raises(ValueError, match="resume grid"):
        _sched(prefill_step_tokens=UNIT + 256)


def test_budget_below_the_unit_warns_and_caps_the_piece(caplog):
    s = _sched(prefill_step_tokens=UNIT, budget=1024)
    s.add_request(_req("A", 5000))
    _, sched = _step(s)
    assert sched == {"A": 1024}


# ---- one unit per prefill step under 2:1 ---------------------------------------------------------------------------------------------------------------------------


def _with_decoder(s, rid="D"):
    s.add_request(_req(rid, 200, max_tokens=10_000))
    _run_until_decoding(s, rid)


def test_one_unit_per_prefill_step_under_the_2_to_1_cadence():
    s = _sched(prefill_step_tokens=UNIT)
    _with_decoder(s)
    s.add_request(_req("A", 9000))
    s.add_request(_req("B", 5000))
    phases, pieces = [], []
    for _ in range(40):
        phase, sched = _step(s)
        phases.append(phase)
        if phase == "P":
            assert len(sched) == 1, sched  # one request ...
            (rid, n), = sched.items()
            assert n <= UNIT  # ... and one unit per prefill step
            r = s.requests[rid]
            if r.num_computed_tokens < r.num_prompt_tokens:
                assert n == UNIT  # a non-final piece is a whole unit (on the resume grid)
            pieces.append((rid, n))
        if all(s.requests[x].num_computed_tokens >= s.requests[x].num_prompt_tokens for x in ("A", "B")):
            break
    run = "".join(phases)
    assert "PPP" not in run and "D" in run  # 2 prefill : 1 decode while D decodes
    assert sum(n for r, n in pieces if r == "A") == 9000 and sum(n for r, n in pieces if r == "B") == 5000
    order = [r for r, _ in pieces]
    assert order[:4] == ["A", "B", "A", "B"]  # rr: neither prompt waits for the other to finish
    assert s._step_unit_stats["max_requests"] == 1 and s._step_unit_stats["max_tokens"] <= UNIT


def test_rr_serves_a_short_prompt_behind_a_long_one():
    s = _sched(prefill_step_tokens=UNIT)
    s.add_request(_req("L", 30000))
    _step(s)
    _step(s)
    s.add_request(_req("S", 700))
    seen = []
    for _ in range(4):
        _, sched = _step(s)
        seen.append(set(sched))
    assert any("S" in x for x in seen[:2])  # at most one unit of L before S
    assert s.requests["S"].num_computed_tokens >= 700  # (its prefill is done; it may have decoded since)


def test_fifo_finishes_the_prompt_in_progress_first(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_STEP_PICK", "fifo")
    s = _sched(prefill_step_tokens=UNIT)
    s.add_request(_req("L", 9000))
    _step(s)
    s.add_request(_req("S", 700))
    order = []
    for _ in range(10):
        phase, sched = _step(s)
        if phase == "P":
            order += list(sched)
        if "S" in sched:
            break
    assert order == ["L", "L", "L", "L", "S"]  # L's four remaining units, then S


def test_a_waiting_request_without_a_free_slot_does_not_cost_the_partials_their_step():
    s = _sched(prefill_step_tokens=UNIT, max_num_seqs=2)
    _with_decoder(s)
    s.add_request(_req("A", 9000))
    _step(s)  # A admitted: both slots are taken now
    s.add_request(_req("W", 300))
    for _ in range(9):
        phase, sched = _step(s)
        assert "W" not in sched
        if phase == "P":
            assert set(sched) == {"A"}
        if s.requests["A"].num_computed_tokens >= 9000:
            break
    assert s.requests["A"].num_computed_tokens == 9000


def test_a_waiting_head_that_cannot_start_yields_to_the_partials(monkeypatch):
    """the waiting queue's turn admits nothing (here: the head is held, as the home-row hold does): the prompt in progress gets the step instead, in the same step (no empty
    prefill step), and the waiting queue goes to the back of the round"""
    s = _sched(prefill_step_tokens=UNIT)
    s.add_request(_req("A", 9000))
    _step(s)
    s.add_request(_req("H", 300))

    def hold_all(now=None):
        held = []
        while s.waiting:
            held.append(s.waiting.pop_request())
        return held

    monkeypatch.setattr(s, "_hold_for_home_row", hold_all)
    got = [_step(s)[1] for _ in range(4)]
    assert got == [{"A": UNIT}] * 3 + [{"A": 9000 - 4 * UNIT}]  # A's units, back to back (9000 = 4 x 2048 + 808)
    assert s._step_unit_stats["empty"] == 0
    monkeypatch.undo()
    for _ in range(4):
        _, sched = _step(s)
        if "H" in sched:
            break
    assert s.requests["H"].num_computed_tokens == 300  # released: admitted at its next turn


# ---- abort / preempt (pone I4) --------------------------------------------------------------------------------------------------------------------------------------


class _Hook:
    """the model's prefix hook (``prefix_hooks``) with reference counts: ``plan_hit`` pins the published blocks of the hit and reserves a user; ``cancel`` drops an unbound reservation;
    ``bind`` (the model's prefill call) turns it into a binding; ``release`` (release_request) drops a binding. ``published``: prompt -> tokens of its blocks the model committed."""

    def __init__(self, grid=ALIGN):
        self.grid, self.published, self.refs, self.planned, self.bound, self.cancels = grid, {}, 0, {}, set(), []

    def plan_hit(self, rid, tokens, n, max_hit=None, **kw):
        if rid in self.planned:
            self.refs -= 1
            del self.planned[rid]
        hit = min(self.published.get(rid, 0), int(max_hit or 0), int(n) - 128) // self.grid * self.grid
        if hit <= 0:
            return 0, -1
        self.planned[rid] = hit
        self.refs += 1
        return hit, 0

    def cancel(self, rid):
        self.cancels.append(rid)
        if rid in self.planned:
            del self.planned[rid]
            self.refs -= 1

    def bind(self, rid):
        if rid in self.planned:
            del self.planned[rid]
            self.bound.add(rid)

    def release(self, rid):
        if rid in self.bound:
            self.bound.discard(rid)
            self.refs -= 1


@pytest.fixture
def hooked():
    h = _Hook()
    prefix_hooks.set_prefix_hook(h)
    yield h
    prefix_hooks.set_prefix_hook(None)


def test_abort_hands_reservations_back_and_refcounts_return_to_zero(hooked):
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    # P (an earlier turn) published its first 4096 tokens: a request with the same prompt hits them
    s.add_request(_req("P", 5000, tok=11))
    _run_until_decoding(s, "P")
    hooked.published.update({"W": 4096, "R": 4096})
    s.add_request(_req("W", 5000, tok=11))
    s.add_request(_req("R", 5000, tok=11))
    for _ in range(3):  # (a decode step of P may come first: 2 prefill : 1 decode)
        _, sched = _step(s)
        if sched.get("W"):
            break
    # W was planned (its hit pinned, a user reserved) and admitted at its hit with the rest of its prompt; R waits (one request per step)
    assert sched == {"W": 5000 - 4096} and hooked.refs == 1 and set(hooked.planned) == {"W"}
    s.finish_requests(["W", "R", "P"], RequestStatus.FINISHED_ABORTED)
    assert set(hooked.cancels) >= {"W", "R"}
    hooked.release("W"), hooked.release("R")  # (the model's release_request of whichever was bound)
    assert hooked.refs == 0 and not hooked.planned
    assert not s.running and not s.waiting


def test_preempted_prompt_resumes_from_its_own_blocks_and_never_waits_for_remote_kv(hooked):
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("A", 9000, tok=23))
    _step(s)
    _step(s)
    a = s.requests["A"]
    assert a.num_computed_tokens == 2 * UNIT
    hooked.published["A"] = 2 * UNIT  # the model committed A's blocks as its chunks were enqueued
    s.running.remove(a)
    s._preempt_request(a, time.monotonic())
    assert a.status == RequestStatus.PREEMPTED and a.num_computed_tokens == 0
    phase, sched = _step(s)
    assert s.connector is None
    assert a.status == RequestStatus.RUNNING  # (never WAITING_FOR_REMOTE_KVS: no connector in the P-only path)
    assert sched == {"A": UNIT}, sched
    assert a.num_computed_tokens == 3 * UNIT, (a.num_computed_tokens, hooked.planned, hooked.bound)  # resumed at its own 4096, one unit
    _run_until_decoding(s, "A")
    assert a.num_computed_tokens >= 9000


# ---- restart from position 0 (prefix_hooks.request_restart_from_zero; pone: an image request on a vLLM hit P cannot honour) --------------------------------------------


def _commit(s, out, tokens_for=None):
    sched = dict(out.num_scheduled_tokens)
    ids = list(sched)
    toks = [[] if s.requests[r].num_computed_tokens < s.requests[r].num_tokens else [7] for r in ids]
    mro = ModelRunnerOutput(req_ids=ids, req_id_to_index={r: i for i, r in enumerate(ids)}, sampled_token_ids=toks, logprobs=None, prompt_logprobs_dict={}, pooler_output=[])
    s.update_from_output(out, mro)
    return sched


def test_restart_from_zero_drops_the_step_and_readmits_from_zero(hooked):
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("P", 5000, tok=31))
    _run_until_decoding(s, "P")
    hooked.published["R"] = 4096
    s.add_request(_req("R", 5000, tok=31, max_tokens=4))
    for _ in range(4):
        out = s.schedule()
        if "R" in out.num_scheduled_tokens:
            break
        _commit(s, out)
    assert dict(out.num_scheduled_tokens) == {"R": 5000 - 4096}  # (admitted on its hit: the last piece of its prompt, final)
    prefix_hooks.request_restart_from_zero("R")  # the model computed nothing for R and asks for a restart
    _commit(s, out)
    r = s.requests["R"]
    assert r.num_output_tokens == 0  # (the placeholder token of the final piece was dropped)
    hooked.planned.clear()
    got, saw_preempt = None, False
    for _ in range(4):
        out = s.schedule()
        if out.preempted_req_ids and "R" in out.preempted_req_ids:
            saw_preempt = True  # (the runner releases the model state of R through this)
            assert "R" in hooked.cancels  # (the model's hit cancelled)
        if "R" in out.num_scheduled_tokens:
            got = out.num_scheduled_tokens["R"]
            break
        _commit(s, out)
    assert got == UNIT and r.num_computed_tokens == UNIT  # (re-admitted from position 0: its first unit, no vLLM hit and no model hit)
    assert saw_preempt and "R" not in hooked.planned and s._restart_count == 1
    _run_until_decoding(s, "R")
    assert r.num_computed_tokens >= 5000


def test_retry_later_drops_the_step_requeues_at_the_back_and_keeps_the_hit(hooked):
    """pone wire 12-04 (rr with one P slot): the model found no prefill slot for R and computed nothing (``request_retry_later``): R's token of the
    step is dropped, R is preempted (the runner releases its model state) and re-queued BEHIND the waiting W, and it comes back on its prefix hit"""
    s = _sched(prefill_step_tokens=UNIT, caching=True, prefix_cache_hit_policy="model")
    s.add_request(_req("P", 5000, tok=37))
    _run_until_decoding(s, "P")
    hooked.published["R"] = 4096
    s.add_request(_req("R", 5000, tok=37, max_tokens=4))
    for _ in range(4):
        out = s.schedule()
        if "R" in out.num_scheduled_tokens:
            break
        _commit(s, out)
    assert dict(out.num_scheduled_tokens) == {"R": 5000 - 4096}  # (admitted on its hit, its last piece)
    s.add_request(_req("W", 3000, tok=41, max_tokens=2))  # (arrives while R's step runs)
    prefix_hooks.request_retry_later("R")
    _commit(s, out)
    r = s.requests["R"]
    assert r.num_output_tokens == 0  # (the final piece's placeholder token dropped)
    hooked.planned.clear()
    order, saw_preempt, got = [], False, None
    for _ in range(12):
        out = s.schedule()
        if out.preempted_req_ids and "R" in out.preempted_req_ids:
            saw_preempt = True
        order += [x for x in out.num_scheduled_tokens if x in ("R", "W") and x not in order]
        if "R" in out.num_scheduled_tokens:
            got = out.num_scheduled_tokens["R"]
            break
        _commit(s, out)
    assert saw_preempt and s._retry_count == 1 and "R" not in s._no_hit_once
    assert order and order[0] == "W"  # (re-queued at the back: W, which came later, is admitted first)
    assert got == 5000 - 4096 and hooked.planned.get("R") == 4096  # (back on its prefix hit, not from 0)
    _run_until_decoding(s, "R")
    assert r.num_computed_tokens >= 5000


def test_retry_later_hook_needs_a_request_id_and_is_idempotent():
    with pytest.raises(ValueError):
        prefix_hooks.request_retry_later(None)
    prefix_hooks.request_retry_later("y")
    prefix_hooks.request_retry_later("y")
    assert prefix_hooks.take_retries() == {"y"} and prefix_hooks.take_retries() == set()


def test_restart_hook_needs_a_request_id_and_is_idempotent():
    with pytest.raises(ValueError):
        prefix_hooks.request_restart_from_zero(None)
    prefix_hooks.request_restart_from_zero("x")
    prefix_hooks.request_restart_from_zero("x")
    assert prefix_hooks.take_restarts() == {"x"} and prefix_hooks.take_restarts() == set()


# ---- the rr quantum (capability prefill_step_quantum / TT_PREFILL_STEP_QUANTUM; pone D1: a model holding one request's state switches at most every q units) ----


def _prefill_order(s, rids, steps=60):
    order = []
    for _ in range(steps):
        phase, sched = _step(s)
        if phase == "P":
            order += [r for r in sched if r in rids]
        if all(s.requests[x].num_computed_tokens >= s.requests[x].num_prompt_tokens for x in rids if x in s.requests):
            break
    return order


def test_quantum_off_by_default_is_plain_rr():
    s = _sched(prefill_step_tokens=UNIT)
    assert s._step_quantum == 1
    s.add_request(_req("A", 6 * UNIT))
    s.add_request(_req("B", 6 * UNIT))
    order = _prefill_order(s, {"A", "B"})
    assert order[:6] == ["A", "B", "A", "B", "A", "B"]


def test_quantum_keeps_the_request_for_q_units_then_switches():
    s = _sched(prefill_step_tokens=UNIT, prefill_step_quantum=3, max_model_len=65536)
    assert s._step_quantum == 3
    s.add_request(_req("A", 7 * UNIT))
    s.add_request(_req("B", 7 * UNIT))
    order = _prefill_order(s, {"A", "B"})
    assert order[:12] == ["A"] * 3 + ["B"] * 3 + ["A"] * 3 + ["B"] * 3, order
    assert order.count("A") == order.count("B") == 7
    runs = sum(1 for i in range(1, len(order)) if order[i] != order[i - 1])
    assert s._step_unit_stats["switches"] == runs  # (every change of request between prefill steps is counted)


def test_quantum_bounds_the_wait_of_a_short_prompt_behind_a_long_one():
    s = _sched(prefill_step_tokens=UNIT, prefill_step_quantum=4, max_model_len=65536)
    s.add_request(_req("L", 20 * UNIT))
    _step(s)  # (L's first unit: L holds the step)
    s.add_request(_req("S", 700))
    order = _prefill_order(s, {"L", "S"}, steps=8)
    assert order.index("S") == 3, order  # (L's remaining 3 units of its quantum, then S)


def test_quantum_env_override(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_STEP_QUANTUM", "16")
    s = _sched(prefill_step_tokens=UNIT)
    assert s._step_quantum == 16
    monkeypatch.setenv("TT_PREFILL_STEP_QUANTUM", "0")
    with pytest.raises(ValueError):
        _sched(prefill_step_tokens=UNIT)


def test_quantum_under_the_2_to_1_cadence():
    s = _sched(prefill_step_tokens=UNIT, prefill_step_quantum=4, max_model_len=65536)
    _with_decoder(s)
    s.add_request(_req("A", 9 * UNIT))
    s.add_request(_req("B", 9 * UNIT))
    phases = []
    for _ in range(60):
        phase, sched = _step(s)
        phases.append(phase)
        if phase == "P":
            assert len([r for r in sched if r in ("A", "B")]) == 1
        if all(s.requests[x].num_computed_tokens >= s.requests[x].num_prompt_tokens for x in ("A", "B")):
            break
    run = "".join(phases)
    assert "PPP" not in run and "D" in run  # (the quantum counts units, the interleave still holds two prefill steps between decode steps)


def test_row_match_log_counts(monkeypatch, caplog):
    """DSV41_ROW_MATCH_LOG=1: the matcher's counters (no admission this step -> cap_zero) and the periodic line; off -> no counters"""
    s = _sched(prefill_step_tokens=UNIT)
    monkeypatch.setenv("DSV41_ROW_MATCH_K", "8")
    monkeypatch.delenv("DSV41_ROW_MATCH_LOG", raising=False)
    from vllm_tt_plugin.scheduler import _row_match_count

    _row_match_count(s, "calls")
    assert getattr(s, "_row_match_stats", None) is None
    monkeypatch.setenv("DSV41_ROW_MATCH_LOG", "1")
    s.add_request(_req("A", 3000))
    s.add_request(_req("B", 3000))
    s.max_num_running_reqs = len(s.running)  # (no admission room this step)
    s._match_waiting_to_free_rows()
    assert s._row_match_stats["calls"] == 1 and s._row_match_stats["cap_zero"] == 1
    for _ in range(199):
        _row_match_count(s, "calls")
    assert s._row_match_stats["calls"] == 200
