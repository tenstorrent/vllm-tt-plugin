# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""P-slot livelock of the ad8_a2 greedy replay (DSV41_ADMIT_LEAD with
TT_PREFILL_PREBIND, srpt, one P slot).

1. A lead decode step pre-binds X (the policy's pick then); the model gives X
   P's only slot. Y arrives during that step and is shorter, so the next
   prefill step admits Y instead of X. P is held by X: Y is handed back
   (retry later) on every step until X's pre-bind TTL cancels it.
2. Each time Y's final piece is refused, the runner has already appended the
   step's token to its own copy of Y; the scheduler drops it
   (``_collect_restarts``). After the preemption the runner sends the model
   n + 1 tokens: the scheduler's final piece runs as a non-final chunk, the
   row returns no token, Y holds P waiting for a piece that is never
   scheduled, and its decode keeps an output placeholder that vLLM's
   max_tokens guard never clears. Y never finishes, P is never released, and
   every other admission is refused forever.

Real vLLM scheduler (TTScheduler) and the real runner's request-state code
(``_update_states``, ``hand_prebinds``, ``_apply_sampled_tokens_to_state``);
the model is a stand-in for pone's P slot (lane requests cannot be parked).
A fake clock drives the scheduler's time; the pre-bind TTL counts schedule()
calls."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from vllm_tt_plugin import prefix_hooks
from vllm_tt_plugin import scheduler as sched_mod
from vllm_tt_plugin.input_batch import InputBatch
from vllm_tt_plugin.model_runner import TTModelRunner

from .test_block_scheduler import BLOCK_SIZE
from .test_prefill_step_unit import ALIGN, UNIT, _req, _sched

MAX_LEN = 32768
SEQS = 4
TTL = 16
WATCH = 32  # (passes a P-slot owner may go without a chunk)


class _Clock:
    """the scheduler module's ``time``: advances one step per engine pass"""

    def __init__(self):
        self.t = 1000.0

    def tick(self, dt=0.03):
        self.t += dt

    def monotonic(self):
        return self.t

    def time(self):
        return self.t

    def perf_counter(self):
        return self.t


class _P:
    """the model side: the prefix hook and P's one prefill slot.

    The slot goes to a request at its first chunk, or at its pre-bind. Its
    owner keeps it until its final chunk, its pre-bind is cancelled, or the
    request is released (finish, abort, preemption). A lane request cannot be
    parked, so a piece of any other request finds P busy and is handed back
    (``request_retry_later``). ``idle`` counts the passes the owner has gone
    without a chunk (the watchdog invariant)."""

    def __init__(self):
        self.published, self.planned, self.life = {}, {}, {}
        self.owner = None
        self.events = []
        self.idle = 0
        self.max_idle = 0
        self._chunk_this_pass = False

    # prefix hook
    def plan_hit(self, rid, tokens, n, max_hit=None, **kw):
        cap = int(max_hit) if max_hit is not None else 1 << 30
        hit = min(self.published.get(rid, 0), cap, int(n) - 128) // ALIGN * ALIGN
        if hit <= 0:
            return 0, -1
        self.planned[rid] = hit
        return hit, 0

    def peek_home(self, rid, tokens, n, **kw):
        return (min(self.published.get(rid, 0), int(n) - 128) // ALIGN * ALIGN, 0, [1])

    def cancel(self, rid):
        self.planned.pop(rid, None)

    # pre-bind (the runner's hand_prebinds)
    def pone_prebind(self, rid, user, hit, total):
        if self.owner is not None:
            self.events.append(("prebind_declined", rid))
            return
        self.owner = rid
        self.life[rid] = {"pos": int(hit), "total": int(total), "chunks": 0}
        self.events.append(("prebind", rid, int(hit), int(total)))

    def pone_prebind_cancel(self, rid, why):
        self.events.append(("prebind_cancel", rid, why))
        if self.life.get(rid, {}).get("chunks", 1) == 0:
            self.release(rid)

    def release(self, rid):
        life = self.life.pop(rid, None)
        if life is not None:
            self.events.append(("drop", rid, life["pos"], life["total"]))
        if self.owner == rid:
            self.owner = None

    def prefill(self, rid, start, end, total, final):
        if self.owner not in (None, rid):
            self.life.pop(rid, None)
            prefix_hooks.request_retry_later(rid)
            self.events.append(("retry", rid, self.owner))
            return False
        life = self.life.get(rid)
        if life is None:
            life = self.life[rid] = {"pos": start, "total": total, "chunks": 0}
            self.events.append(("bind", rid, start, total))
        self.owner = rid
        life.update(pos=end, total=total, chunks=life["chunks"] + 1)
        self._chunk_this_pass = True
        self.events.append(("chunk", rid, start, end, total, final))
        if final:
            self.owner = None
        return True

    def end_pass(self):
        if self.owner is not None and not self._chunk_this_pass:
            self.idle += 1
        else:
            self.idle = 0
        self.max_idle = max(self.max_idle, self.idle)
        self._chunk_this_pass = False


def _runner(model) -> SimpleNamespace:
    """the runner's request-state code, real; no device, no sampling"""
    batch = InputBatch(
        max_num_reqs=SEQS,
        max_model_len=MAX_LEN,
        max_num_batched_tokens=MAX_LEN,
        vocab_size=32000,
        block_sizes=[BLOCK_SIZE],
        kernel_block_sizes=[BLOCK_SIZE],
    )
    runner = SimpleNamespace(
        model=model,
        input_batch=batch,
        requests={},
        encoder_cache={},
        _output_tokens_per_step=1,
        _is_block_output_model=False,
        _is_adaptive_block_output=False,
        _num_speculative_tokens=0,
        _req_state_slot={},
        supports_stage_inputs=False,
        supports_stage_outputs=False,
        model_config=SimpleNamespace(is_multimodal_model=False, max_model_len=MAX_LEN),
        _decode_layout_changed_since_last_decode=False,
    )
    for name, member in vars(TTModelRunner).items():
        if hasattr(runner, name):
            continue
        if isinstance(member, staticmethod):
            setattr(runner, name, member.__func__)
        elif isinstance(member, classmethod):
            setattr(runner, name, member.__func__.__get__(TTModelRunner))
        elif inspect.isfunction(member):
            setattr(runner, name, member.__get__(runner))
    return runner


class _Engine:
    """schedule -> the runner's state update (pre-bind cancels and pre-binds
    reach the model there) -> the model's step -> the runner's output path ->
    update_from_output, in the served order"""

    def __init__(self, s, model, clock):
        self.s, self.p, self.clock = s, model, clock
        self.r = _runner(model)
        self.passes = 0

    def step(self):
        self.clock.tick()
        self.passes += 1
        s, p, r = self.s, self.p, self.r
        out = s.schedule()
        # (the runner's release_request of finished and preempted requests,
        # which _update_states makes before it hands the pre-binds over)
        for rid in set(out.finished_req_ids) | set(out.preempted_req_ids or ()):
            p.release(rid)
        r._update_states(out)
        new = {d.req_id for d in out.scheduled_new_reqs}
        resumed = set(out.scheduled_cached_reqs.resumed_req_ids)
        ids = list(out.num_scheduled_tokens)
        rows = {}
        for rid in ids:
            row = r.input_batch.req_id_to_index[rid]
            nc = int(r.input_batch.num_computed_tokens_cpu[row])
            total = int(r.input_batch.num_tokens[row])
            prompt = int(r.input_batch.num_prompt_tokens[row])
            rows[rid] = (nc, nc + int(out.num_scheduled_tokens[rid]), total, prompt)
        # (model_runner._prepare_model_inputs: a step is a prefill when it holds a
        # new or resumed request or a continuation; a piece is final when it
        # reaches the runner's own token count)
        prefill = bool(new or resumed) or any(
            nc < pr or nc + 1 < tot for nc, _e, tot, pr in rows.values()
        )
        toks = []
        for rid in ids:
            nc, end, total, _pr = rows[rid]
            if prefill:
                final = end >= total
                ok = p.prefill(rid, nc, end, total, final)
                if not final:
                    toks.append([])
                    continue
                tok = 7 if ok else 0
            else:
                tok = 7
            r._apply_sampled_tokens_to_state(
                torch.tensor([[tok]], dtype=torch.int32), req_ids=[rid]
            )
            toks.append([tok])
        mro = ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={x: i for i, x in enumerate(ids)},
            sampled_token_ids=toks,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        s.update_from_output(out, mro)
        p.end_pass()
        return out

    def run_until(self, done, limit):
        for _ in range(limit):
            if done():
                return True
            self.step()
        return done()


def _env(monkeypatch, *, lead=True, prebind=True):
    for k, v in (
        ("TT_PREFILL_STEP_PICK", "srpt"),
        ("TT_PREFILL_RETRY_PIN", "1"),
        ("TT_PREFILL_PREBIND", "1" if prebind else "0"),
        ("TT_PREFILL_PREBIND_TTL", str(TTL)),
        ("DSV41_ADMIT_LEAD", "1" if lead else "0"),
    ):
        monkeypatch.setenv(k, v)
    for k in ("DSV41_ADMIT_PREHASH", "DSV41_ADMIT_RESUME_SYNC"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def engine(monkeypatch):
    def make(**env):
        _env(monkeypatch, **env)
        clock = _Clock()
        monkeypatch.setattr(sched_mod, "time", clock)
        p = _P()
        prefix_hooks.set_prefix_hook(p)
        s = _sched(
            prefill_step_tokens=UNIT,
            caching=True,
            prefix_cache_hit_policy="model",
            max_num_seqs=SEQS,
        )
        e = _Engine(s, p, clock)
        # an earlier turn computed once: vLLM's blocks back the model's hits
        s.add_request(_req("R0", 5000, tok=53))
        assert e.run_until(lambda: s.requests["R0"].num_output_tokens > 0, 40)
        s.finish_requests(["R0"], RequestStatus.FINISHED_ABORTED)
        s.add_request(_req("D", 200, max_tokens=100_000))
        assert e.run_until(lambda: s.requests["D"].num_output_tokens > 0, 40)
        for _ in range(3):
            e.step()
        return e

    yield make
    prefix_hooks.set_prefix_hook(None)
    prefix_hooks.take_retries()


def _finished(s, *rids):
    return lambda: all(r not in s.requests for r in rids)


def _x_prebound_then_y(e):
    """X (hit 4096 of 4700: 604 left) is pre-bound; Y (hit 4096 of 4650: 554
    left, the srpt pick from then on) arrives in the same pass"""
    s, p = e.s, e.p
    p.published.update(X=4096, Y=4096)
    s.add_request(_req("X", 4700, tok=53, max_tokens=8))
    for _ in range(12):
        e.step()
        if any(ev[:2] == ("prebind", "X") for ev in p.events):
            break
    assert p.owner == "X", p.events
    s.add_request(_req("Y", 4650, tok=53, max_tokens=8))


def test_lead_prebind_ttl_cancel_does_not_livelock_the_p_slot(engine):
    """the ad8_a2 opening: X pre-bound by a lead step, Y arrives and wins srpt.
    Before the fix: Y refused until X's TTL cancel, Y bound one token long, X
    refused for good (the trace in the failure message). Now the prefill step
    after the lead step admits X, then Y; nothing is handed back, both finish
    and P's owner always gets its next chunk within WATCH passes"""
    e = engine(lead=True)
    s, p = e.s, e.p
    _x_prebound_then_y(e)
    done = e.run_until(_finished(s, "X", "Y"), 600)
    trace = [ev for ev in p.events if ev[1] in ("X", "Y")][:40]
    assert done, (
        f"X / Y never finished; P owner {p.owner}, idle {p.idle} passes; {trace}"
    )
    assert p.max_idle <= WATCH, (
        f"P's owner went {p.max_idle} passes without a chunk; {trace}"
    )
    # (the lead step's admission keeps X: no request is handed back)
    assert not [ev for ev in p.events if ev[0] == "retry"], trace
    firsts = [ev[1] for ev in p.events if ev[0] == "chunk" and ev[1] in ("X", "Y")]
    assert firsts[:2] == ["X", "Y"]
    assert s._admit_stats.get("lead_pinned", 0) >= 1


def test_prebind_inversion_without_lead_recovers_with_resume_sync(engine, monkeypatch):
    """flags off (LEAD 0, TT_PREFILL_PREBIND 1): the decode interleave's own
    pre-bind meets the same inversion; with DSV41_ADMIT_RESUME_SYNC the runner
    keeps the scheduler's token count across the retry, Y's final piece is
    final, Y finishes and X binds again after its TTL cancel"""
    e = engine(lead=False)
    monkeypatch.setenv("DSV41_ADMIT_RESUME_SYNC", "1")
    s, p = e.s, e.p
    # (two short cold prompts go first (srpt); the decode step the 2:1
    # interleave puts after them carries X's pre-bind)
    p.published.update(X=4096, Y=4096)
    s.add_request(_req("A", 600, tok=61, max_tokens=8))
    s.add_request(_req("B", 600, tok=62, max_tokens=8))
    s.add_request(_req("X", 5000, tok=53, max_tokens=8))
    for _ in range(12):
        out = e.step()
        if any(ev[:2] == ("prebind", "X") for ev in p.events):
            break
        assert "X" not in out.num_scheduled_tokens, p.events
    assert p.owner == "X", p.events
    s.add_request(_req("Y", 4650, tok=53, max_tokens=8))
    done = e.run_until(_finished(s, "X", "Y"), 600)
    trace = [ev for ev in p.events if ev[1] in ("X", "Y")][:40]
    assert done, f"X / Y never finished; P owner {p.owner}; {trace}"
    assert ("prebind_cancel", "X", "ttl") in p.events, trace
    assert any(ev[0] == "retry" and ev[1] == "Y" for ev in p.events), trace
    # (Y's chunk is its final piece at its own length: no runner token leaked)
    assert ("chunk", "Y", 4096, 4650, 4650, True) in p.events, trace
    # (X's binding goes with the cancel; X binds again once Y is done)
    i = p.events.index(("prebind_cancel", "X", "ttl"))
    later = [ev[:2] for ev in p.events[i + 1 :] if ev[1] == "X"]
    assert later[0] == ("drop", "X") and ("chunk", "X") in later, trace
    assert p.max_idle <= WATCH


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_p_slot_owner_always_gets_a_chunk(engine, seed):
    """watchdog invariant over random arrivals with LEAD on: no request owns
    P's slot for WATCH passes without a chunk, every request finishes, and the
    model never sees a request longer than its prompt (a cold partial still
    makes a newcomer retry: the stand-in parks nothing)"""
    import random

    rng = random.Random(seed)
    e = engine(lead=True)
    s, p = e.s, e.p
    rids, lens = [], {}
    for i in range(14):
        rid = f"q{i}"
        n = lens[rid] = rng.choice([4300, 4650, 4700, 5100, 6600])
        p.published[rid] = rng.choice([0, 4096, 4096])
        s.add_request(_req(rid, n, tok=53, max_tokens=rng.randrange(2, 9)))
        rids.append(rid)
        for _ in range(rng.randrange(0, 4)):
            e.step()
    done = e.run_until(_finished(s, *rids), 1500)
    left = [r for r in rids if r in s.requests]
    assert done, f"unfinished {left}; P owner {p.owner} idle {p.idle}"
    assert p.max_idle <= WATCH
    seen = {ev[1]: ev[4] for ev in p.events if ev[0] == "chunk" and ev[1] in lens}
    assert seen == {r: lens[r] for r in seen}


def test_runner_drops_a_refused_final_token_at_resume(monkeypatch):
    """the runner half alone: a final piece the model refused committed its
    token in the runner; the scheduler dropped it. At the resume the runner
    holds the scheduler's count again (row kept in the batch, or re-added)"""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )

    def step(new=(), cached=None, scheduled=None, preempted=()):
        out = SchedulerOutput.make_empty()
        out.scheduled_new_reqs = list(new)
        out.scheduled_cached_reqs = cached or CachedRequestData(
            req_ids=[],
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        )
        out.num_scheduled_tokens = dict(scheduled or {})
        out.total_num_scheduled_tokens = sum(out.num_scheduled_tokens.values())
        out.finished_req_ids = set()
        out.preempted_req_ids = set(preempted)
        return out

    def resumed(rid, n_out):
        return CachedRequestData(
            req_ids=[rid],
            resumed_req_ids={rid},
            new_token_ids=[[]],
            all_token_ids={},
            new_block_ids=[([1],)],
            num_computed_tokens=[0],
            num_output_tokens=[n_out],
        )

    for keep_row in (True, False):
        for sync in (False, True):
            monkeypatch.setenv("DSV41_ADMIT_RESUME_SYNC", "1" if sync else "0")
            monkeypatch.delenv("DSV41_ADMIT_LEAD", raising=False)
            r = _runner(SimpleNamespace())
            new = NewRequestData(
                req_id="Y",
                prompt_token_ids=[5] * 600,
                mm_features=[],
                sampling_params=SamplingParams(temperature=0.0),
                pooling_params=None,
                block_ids=([0],),
                num_computed_tokens=512,
                lora_request=None,
            )
            r._update_states(step(new=[new], scheduled={"Y": 88}))
            # (the refused final piece: the runner commits the step's token)
            r._apply_sampled_tokens_to_state(
                torch.tensor([[0]], dtype=torch.int32), req_ids=["Y"]
            )
            assert r.requests["Y"].num_tokens == 601
            if not keep_row:
                r._update_states(step(preempted={"Y"}))
                assert "Y" not in r.input_batch.req_id_to_index
            r._update_states(
                step(
                    cached=resumed("Y", 0),
                    scheduled={"Y": 600},
                    preempted={"Y"} if keep_row else (),
                )
            )
            row = r.input_batch.req_id_to_index["Y"]
            want = 600 if sync else 601
            assert int(r.input_batch.num_tokens[row]) == want, (keep_row, sync)
            assert r.requests["Y"].num_tokens == want
            assert len(r.input_batch.req_output_token_ids[row]) == want - 600
