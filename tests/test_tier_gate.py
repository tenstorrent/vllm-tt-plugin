# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Tiered prefix cache, plugin side (release 0.30.1, lane T6; ``DSV41_TIER=1``, default off): a hit the model holds beyond vLLM's own blocks (host / SSD tier) reaches admission as
EXTERNAL computed tokens through the duck-typed ``TierGateConnector``; ``cached_tokens`` counts it; ``reset_prefix_cache`` wipes the model's tiers synchronously; the pin hint rides
``vllm_xargs.tt_pin``. Real vLLM ``TTScheduler`` (the harness of test_prefill_step_unit / test_prebind), stub model hook, no device."""

import time
from types import SimpleNamespace

import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from vllm_tt_plugin import prefix_hooks, tier_gate
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.scheduler import (
    get_tt_pone_prebind,
    get_tt_prefix_cache_reset,
)
from vllm_tt_plugin.tier_gate import TierGateConnector, parse_pin

from .test_prefill_step_unit import (
    ALIGN,
    UNIT,
    _commit,
    _Hook,
    _req,
    _run_until_decoding,
    _sched,
    _step,
)

BLOCK = 128


class _TierHook(_Hook):
    """``_Hook`` + the tier contract: ``tier[rid]`` = tokens the model can restore for that prompt (host / SSD), ``plan_hit`` honours ``max_hit`` (the scheduler asks with
    ``num_tokens - 128`` when the gate is open), ``tier_nonempty`` / ``reset_tiers`` / ``prepare`` / ``pin``. Every call is recorded."""

    def __init__(self):
        super().__init__()
        self.tier = {}
        self.calls = []  # (rid, max_hit, kwargs)
        self.nonempty_calls = 0
        self.wipes = 0
        self.prepared = []
        self.raise_plan = False
        self.wipe_raises = False

    def tier_nonempty(self, salt=None):
        self.nonempty_calls += 1
        return bool(self.tier)

    def reset_tiers(self):
        if self.wipe_raises:
            raise RuntimeError("tier store busy")
        self.wipes += 1
        self.tier.clear()

    def prepare(self, rid, tokens, n, **kw):
        self.prepared.append(rid)
        return True

    def plan_hit(self, rid, tokens, n, max_hit=None, **kw):
        self.calls.append((rid, max_hit, dict(kw)))
        if self.raise_plan:
            raise RuntimeError("model hook broke")
        if rid in self.planned:
            self.refs -= 1
            del self.planned[rid]
        have = max(self.tier.get(rid, 0), self.published.get(rid, 0))
        hit = min(have, int(max_hit or 0), int(n) - 128) // self.grid * self.grid
        if hit <= 0:
            return 0, -1
        self.planned[rid] = hit
        self.refs += 1
        return hit, 0


@pytest.fixture
def hook():
    h = _TierHook()
    prefix_hooks.set_prefix_hook(h)
    yield h
    prefix_hooks.set_prefix_hook(None)


def _tsched(monkeypatch, tier=True, **kw):
    if tier:
        monkeypatch.setenv("DSV41_TIER", "1")
    else:
        monkeypatch.delenv("DSV41_TIER", raising=False)
    kw.setdefault("prefill_step_tokens", UNIT)
    return _sched(caching=True, prefix_cache_hit_policy="model", **kw)


def _admit(s, rid, limit=6):
    """schedule (and commit the other steps) until ``rid`` is in a step -> (SchedulerOutput of that step, uncommitted)"""
    for _ in range(limit):
        out = s.schedule()
        if rid in out.num_scheduled_tokens:
            return out
        _commit(s, out)
    raise AssertionError(f"{rid} never scheduled")


def _nblocks(n):
    return -(-n // BLOCK)


# ---- 1. off by default ---------------------------------------------------------------------------------------------------------------------------------------------


def test_off_by_default_no_connector_no_new_calls(monkeypatch, hook):
    s = _tsched(monkeypatch, tier=False)
    assert s.connector is None and s.get_kv_connector() is None and s._tier_on is False
    hook.tier["R"] = 4096
    s.add_request(_req("R", 5000, tok=4242))
    out = _admit(s, "R")
    assert out.num_scheduled_tokens["R"] == UNIT  # cold: the tier is not consulted
    assert hook.calls == [] and hook.nonempty_calls == 0
    assert s.tier_stats()["asked"] == 0 and s._tier_ext == {}
    assert s.has_finished_requests() is False


def test_on_but_model_policy_missing_or_lanes_leaves_the_gate_off(monkeypatch):
    monkeypatch.setenv("DSV41_TIER", "1")
    s = _sched(
        caching=True, prefill_step_tokens=UNIT
    )  # (no prefix_cache_hit_policy=model)
    assert s._tier_on is False and s.connector is None
    monkeypatch.setattr(
        "vllm_tt_plugin.scheduler.get_tt_data_parallel_size", lambda cfg: 2
    )
    s = _sched(caching=True, prefill_step_tokens=UNIT, prefix_cache_hit_policy="model")
    assert s._tier_on is False and s.connector is None


def test_on_installs_the_duck_connector_and_keeps_get_kv_connector_none(monkeypatch):
    s = _tsched(monkeypatch)
    assert isinstance(s.connector, TierGateConnector) and s.get_kv_connector() is None
    assert s.connector_prefix_cache_stats is not None  # (log_stats on)
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

    assert not isinstance(
        s.connector, KVConnectorBase_V1
    )  # (its __init__ would raise without a kv_transfer_config)
    # what EngineCore does with ``scheduler.connector`` at start-up
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator

    assert KVOutputAggregator.from_connector(s.connector, 1) is not None


# ---- 2. a tier-only hit is admitted as external tokens ----------------------------------------------------------------------------------------------------------


def test_cold_request_with_a_tier_hit_is_admitted_with_external_tokens(
    monkeypatch, hook
):
    s = _tsched(monkeypatch)
    n, hit = 5000, 4096
    hook.tier["R"] = hit
    s.add_request(
        _req("R", n, tok=4242)
    )  # (a prompt vLLM never saw: its local hit is 0)
    out = _admit(s, "R")
    assert dict(out.num_scheduled_tokens) == {
        "R": n - hit
    }  # (only the tail is computed)
    new = out.scheduled_new_reqs[0]
    assert new.req_id == "R" and new.num_computed_tokens == hit
    assert len(new.block_ids[0]) == _nblocks(
        n
    )  # (real pool blocks for the whole range, the external one included)
    assert [c for c in hook.calls if c[0] == "R"] == [
        ("R", n - BLOCK, {})
    ]  # (one plan, asked with max_hit = n - 128)
    ps = s.requests["R"].prefill_stats
    assert (
        ps.num_local_cached_tokens,
        ps.num_external_cached_tokens,
        ps.num_cached_tokens,
    ) == (0, hit, hit)
    assert s._tier_ext == {"R": hit} and s._tier_plan == {}
    assert s.tier_stats()["hits"] == 1 and s.tier_stats()["ext_tokens"] == hit
    assert out.kv_connector_metadata is None
    assert hook.planned.get("R") == hit and hook.refs == 1
    hook.bind("R")
    _commit(s, out)
    _run_until_decoding(s, "R")


# ---- 3. cached_tokens counts the tier hit ---------------------------------------------------------------------------------------------------------------------


def test_cached_tokens_counts_the_tier_hit_through_stats_and_the_output_processor(
    monkeypatch, hook
):
    s = _tsched(monkeypatch)
    n, hit = 5000, 4096
    hook.tier["R"] = hit
    sp = SamplingParams(max_tokens=3, ignore_eos=True, detokenize=False)
    s.add_request(_req("R", n, tok=4242, max_tokens=3))
    proc = OutputProcessor(None, log_stats=True)
    proc.add_request(
        EngineCoreRequest(
            request_id="R",
            prompt_token_ids=[4242] * n,
            mm_features=None,
            sampling_params=sp,
            pooling_params=None,
            arrival_time=time.time(),
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            external_req_id="R",
        ),
        None,
    )
    seen, cstats = [], []
    for _ in range(8):
        out = s.schedule()
        sched = dict(out.num_scheduled_tokens)
        if not sched:
            continue
        if not cstats:  # (``make_stats`` swaps the connector's counters after every step: read them at the admission)
            cstats.append(
                (
                    s.connector_prefix_cache_stats.queries,
                    s.connector_prefix_cache_stats.hits,
                )
            )
        ids = list(sched)
        toks = [
            [] if s.requests[r].num_computed_tokens < s.requests[r].num_tokens else [7]
            for r in ids
        ]
        mro = ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            sampled_token_ids=toks,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        eco = s.update_from_output(out, mro)
        for o in eco.get(0).outputs if eco.get(0) else []:
            seen.append(o)
            res = proc.process_outputs([o])
            for ro in res.request_outputs:
                assert (
                    ro.num_cached_tokens == hit
                )  # (RequestOutput -> usage.prompt_tokens_details.cached_tokens)
        if seen and seen[-1].finish_reason is not None:
            break
    first = next(o for o in seen if o.prefill_stats is not None)
    assert (
        first.prefill_stats.num_cached_tokens == hit
        and first.prefill_stats.num_external_cached_tokens == hit
    )
    assert first.prefill_stats.num_local_cached_tokens == 0
    # (the Prometheus prefix counters stay local-only; the external hit is in the connector's own stats)
    assert cstats == [(n, hit)]


# ---- 4. mixed: vLLM local + tier --------------------------------------------------------------------------------------------------------------------------------


def test_local_hit_plus_tier_hit_and_a_model_hit_below_vllms_still_truncates(
    monkeypatch, hook
):
    s = _tsched(monkeypatch)
    s.add_request(
        _req("P", 2100, tok=11)
    )  # (vLLM caches P's 16 full blocks = 2048 tokens)
    _run_until_decoding(s, "P")
    p_ids = list(s.kv_cache_manager.get_block_ids("P")[0])
    s.finish_requests(["P"], RequestStatus.FINISHED_ABORTED)
    hook.tier["M"] = (
        6144  # (the model holds 6144 tokens of the same prompt: 2048 are also vLLM's)
    )
    s.add_request(_req("M", 9000, tok=11))
    out = _admit(s, "M")
    assert out.scheduled_new_reqs[0].num_computed_tokens == 6144
    assert dict(out.num_scheduled_tokens) == {"M": min(9000 - 6144, UNIT)}
    ps = s.requests["M"].prefill_stats
    assert (ps.num_local_cached_tokens, ps.num_external_cached_tokens) == (2048, 4096)
    assert 4096 % BLOCK == 0 and 6144 % ALIGN == 0
    m_ids = list(s.kv_cache_manager.get_block_ids("M")[0])
    assert m_ids[:16] == p_ids[:16]  # (vLLM's own blocks adopted, touched)
    assert len(m_ids) >= _nblocks(6144) and not set(m_ids[16 : _nblocks(6144)]) & set(
        p_ids[:16]
    )  # (fresh pool blocks for the external range)
    _commit(s, out)
    # a model hit BELOW vLLM's local hit truncates exactly as without the tier
    s.finish_requests(["M"], RequestStatus.FINISHED_ABORTED)
    hook.tier["T"] = 1024
    s.add_request(_req("T", 9000, tok=11))
    out = _admit(s, "T")
    assert out.scheduled_new_reqs[0].num_computed_tokens == 1024
    ps = s.requests["T"].prefill_stats
    assert (ps.num_local_cached_tokens, ps.num_external_cached_tokens) == (1024, 0)
    assert "T" not in s._tier_ext


# ---- 5. the model says 0 / raises / is missing -----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["zero", "raises", "no_hook", "no_method"])
def test_no_tier_hit_means_cold_and_the_request_completes(monkeypatch, hook, how):
    s = _tsched(monkeypatch)
    if how == "zero":
        hook.tier["R"] = 0
        hook.published["Z"] = 1  # (non-empty tier answer, nothing for R)
        hook.tier["Z"] = 4096
    elif how == "raises":
        hook.tier["R"] = 4096
        hook.raise_plan = True
    elif how == "no_hook":
        prefix_hooks.set_prefix_hook(None)
    else:  # a hook with plan_hit only: the scheduler cannot tell whether the tier is empty and asks the model
        prefix_hooks.set_prefix_hook(
            SimpleNamespace(plan_hit=lambda *a, **k: (0, -1), cancel=lambda rid: None)
        )
    s.add_request(_req("R", 5000, tok=4242, max_tokens=2))
    out = _admit(s, "R")
    assert (
        out.scheduled_new_reqs[0].num_computed_tokens == 0
        and out.num_scheduled_tokens["R"] == UNIT
    )
    assert s._tier_ext == {} and s.tier_stats()["hits"] == 0
    assert s.requests["R"].prefill_stats.num_external_cached_tokens == 0
    _commit(s, out)
    _run_until_decoding(s, "R")
    assert s.requests["R"].num_computed_tokens >= 5000


# ---- 6. record lifecycle: abort / preempt / restart / retry --------------------------------------------------------------------------------------------------------


def _admitted_on_tier(monkeypatch, hook, rid="R", n=5000, tok=4242, hit=4096, **kw):
    s = _tsched(monkeypatch)
    hook.tier[rid] = hit
    s.add_request(_req(rid, n, tok=tok, **kw))
    out = _admit(s, rid)
    assert s._tier_ext == {rid: hit}
    return s, out


def test_abort_drops_the_record_and_the_reservation(monkeypatch, hook):
    s, out = _admitted_on_tier(monkeypatch, hook)
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    assert s._tier_ext == {} and s._tier_plan == {}
    assert "R" in hook.cancels
    hook.bind("R"), hook.release("R")
    assert hook.refs == 0


def test_preempt_drops_the_record_and_the_request_replans(monkeypatch, hook):
    s, out = _admitted_on_tier(monkeypatch, hook, max_tokens=4)
    _commit(s, out)
    r = s.requests["R"]
    hook.bind("R")
    s.running.remove(r)
    s._preempt_request(r, time.monotonic())
    assert s._tier_ext == {} and r.status == RequestStatus.PREEMPTED
    hook.release("R")
    # (vLLM registered the external range's blocks in its own hash map at the first admission: the next one is a LOCAL hit, not counted twice)
    out = _admit(s, "R")
    assert (
        s._tier_ext == {}
        and out.scheduled_new_reqs == []
        and s.tier_stats()["hits"] == 1
    )
    assert s.requests["R"].num_preemptions == 1 and s.tier_stats()["ext_tokens"] == 4096
    # ... and once vLLM's hashes are gone (evicted / reset) the tier plans it again
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    s.add_request(_req("R", 5000, tok=4242, max_tokens=4))
    s.kv_cache_manager.reset_prefix_cache()
    out = _admit(s, "R")
    assert (
        s._tier_ext == {"R": 4096}
        and out.scheduled_new_reqs[0].num_computed_tokens == 4096
    )


def test_restart_from_zero_forgets_the_tier_and_replans_nothing(monkeypatch, hook):
    s, out = _admitted_on_tier(monkeypatch, hook, max_tokens=4)
    prefix_hooks.request_restart_from_zero("R")
    _commit(s, out)
    hook.planned.clear()
    hook.refs = 0
    calls_before = len([c for c in hook.calls if c[0] == "R"])
    out = _admit(s, "R")
    assert (
        s._tier_ext == {} and out.num_scheduled_tokens["R"] == UNIT
    )  # (from 0, no hit of any kind)
    assert (
        len([c for c in hook.calls if c[0] == "R"]) == calls_before
    )  # (the restart's lookup is a forced miss: no model call)
    assert s.requests["R"].num_computed_tokens == UNIT
    _commit(s, out)
    _run_until_decoding(s, "R")


def test_retry_later_forgets_the_record_and_comes_back_on_the_tier(monkeypatch, hook):
    s, out = _admitted_on_tier(monkeypatch, hook, max_tokens=4)
    prefix_hooks.request_retry_later("R")
    _commit(s, out)
    hook.planned.clear()
    hook.refs = 0
    assert s._tier_ext == {"R": 4096} and s._retry_pending == {
        "R"
    }  # (applied at the start of the next schedule())
    s._apply_retries()
    assert s._tier_ext == {} and s.requests["R"].status == RequestStatus.PREEMPTED
    s.kv_cache_manager.reset_prefix_cache()  # (vLLM's own hashes of the range are gone: the model's tier is what remains)
    out = _admit(s, "R")
    assert s._tier_ext == {"R": 4096}  # (retry keeps hits on: the tier plans it again)
    assert out.num_scheduled_tokens["R"] == 5000 - 4096 and s._retry_count == 1


def test_finished_request_drops_its_record(monkeypatch, hook):
    s, out = _admitted_on_tier(monkeypatch, hook, max_tokens=2)
    hook.bind("R")
    _commit(s, out)
    for _ in range(6):
        _step(s)
        if "R" not in s.requests:
            break
    assert "R" not in s.requests and s._tier_ext == {}


# ---- 7. reset_prefix_cache: the tiers are wiped synchronously, on success only ------------------------------------------------------------------------------------


def test_reset_wipes_the_tiers_before_it_returns_and_no_later_admission_plans_a_tier_hit(
    monkeypatch, hook
):
    s = _tsched(monkeypatch)
    hook.tier["R"] = 4096
    assert s.reset_prefix_cache() is True
    assert hook.wipes == 1  # (before reset_prefix_cache returned: not at the next step)
    assert (
        s._pending_prefix_cache_reset is True
    )  # (the device part still travels with the next SchedulerOutput)
    s.add_request(
        _req("R", 5000, tok=4242)
    )  # (the same turn: the model's device reset has not run yet)
    out = s.schedule()
    assert out.scheduled_new_reqs[0].num_computed_tokens == 0 and s._tier_ext == {}
    assert get_tt_prefix_cache_reset(out) is True
    _commit(s, out)
    # and after the flag has gone out the gate is open again but the tier is empty
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    s.add_request(_req("R2", 5000, tok=4243))
    hook.tier["R2"] = (
        4096  # (a NEW tier entry written after the wipe is a legitimate hit)
    )
    out = _admit(s, "R2")
    assert out.scheduled_new_reqs[0].num_computed_tokens == 4096


def test_reset_race_without_the_synchronous_wipe_leaks_a_stale_tier_hit(
    monkeypatch, hook
):
    """the fix is what stops the leak: with ``reset_model_tiers`` a no-op (the old behaviour: the model learns of the reset with the next step) the gate would plan a tier hit
    against data the caller asked to drop, as soon as the pending flag has gone out with a step"""
    monkeypatch.setattr("vllm_tt_plugin.scheduler.reset_model_tiers", lambda: True)
    s = _tsched(monkeypatch)
    hook.tier["R"] = 4096
    assert s.reset_prefix_cache() is True
    assert hook.wipes == 0  # (nothing wiped)
    out = s.schedule()  # (an empty step carries the reset flag to the runner; the model resets only when it runs it)
    _commit(s, out)
    s.add_request(_req("R", 5000, tok=4242))
    out = _admit(s, "R")
    assert (
        out.scheduled_new_reqs[0].num_computed_tokens == 4096
    )  # (the stale tier hit: a reset that did not reset)


def test_reset_refused_wipes_nothing(monkeypatch, hook):
    s = _tsched(monkeypatch)
    s.add_request(_req("A", 3000, tok=77, max_tokens=50))
    _run_until_decoding(s, "A")
    hook.tier["R"] = 4096
    assert s.reset_prefix_cache() is False  # (A holds blocks)
    assert (
        hook.wipes == 0
        and not s._pending_prefix_cache_reset
        and hook.tier == {"R": 4096}
    )
    s.add_request(_req("R", 5000, tok=4242))
    out = _admit(s, "R")
    assert (
        out.scheduled_new_reqs[0].num_computed_tokens == 4096
    )  # (the tier still serves)


def test_reset_connector_true_and_running_requests_preempted(monkeypatch, hook):
    s = _tsched(monkeypatch)
    hook.tier["R"] = 4096
    assert s.reset_prefix_cache(reset_connector=True) is True
    assert s.connector_prefix_cache_stats.reset is True
    s.add_request(_req("A", 3000, tok=77, max_tokens=50))
    _run_until_decoding(s, "A")
    hook.tier["R"] = 4096
    assert s.reset_prefix_cache(reset_running_requests=True) is True
    assert (
        hook.wipes == 2
        and s.requests["A"].status == RequestStatus.PREEMPTED
        and s._tier_ext == {}
    )


def test_failed_wipe_reports_false_and_keeps_the_gate_shut_until_one_succeeds(
    monkeypatch, hook
):
    s = _tsched(monkeypatch)
    hook.tier["R"] = 4096
    hook.wipe_raises = True
    assert s.reset_prefix_cache() is False and s._tier_wipe_failed is True
    s.add_request(_req("R", 5000, tok=4242))
    out = s.schedule()
    assert (
        out.scheduled_new_reqs[0].num_computed_tokens == 0 and hook.calls == []
    )  # (the model is not asked)
    _commit(s, out)
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    hook.wipe_raises = False
    assert (
        s.reset_prefix_cache() is True
        and s._tier_wipe_failed is False
        and hook.wipes == 1
    )


# ---- 8. idle: no spin, no connector metadata ------------------------------------------------------------------------------------------------------------------------


def test_idle_after_finish_has_no_requests_and_no_connector_metadata(monkeypatch, hook):
    s = _tsched(monkeypatch)
    hook.tier["R"] = 4096
    s.add_request(_req("R", 5000, tok=4242, max_tokens=2))
    metas = []
    for _ in range(12):
        out = s.schedule()
        metas.append(out.kv_connector_metadata)
        _commit(s, out) if out.num_scheduled_tokens else None
        if not s.has_unfinished_requests():
            break
    out = s.schedule()  # (flushes the finished ids to the runner)
    metas.append(out.kv_connector_metadata)
    assert all(m is None for m in metas)
    assert (
        s.has_unfinished_requests() is False
        and s.has_finished_requests() is False
        and s.has_requests() is False
    )
    assert s.requests == {}
    assert s.get_kv_connector() is None
    assert (
        s.connector.has_pending_push_work() is False
        and s.connector.has_pending_block_frees() is False
    )


# ---- 9. pool pressure --------------------------------------------------------------------------------------------------------------------------------------------


def _squeeze_pool(s, leave):
    """take all but ``leave`` free blocks out of the pool (as running requests would): -> the blocks, to give back"""
    pool = s.kv_cache_manager.block_pool
    taken = pool.get_new_blocks(pool.get_num_free_blocks() - leave)
    assert pool.get_num_free_blocks() == leave
    return taken


def test_tier_hit_larger_than_the_free_pool_waits_without_a_leak_and_is_admitted_later(
    monkeypatch, hook
):
    s = _tsched(monkeypatch)
    taken = _squeeze_pool(
        s, _nblocks(5000) - 5
    )  # (the request needs 40 blocks for its 5000 tokens, a tier hit's 32 included)
    hook.tier["R"] = 4096
    s.add_request(_req("R", 5000, tok=4242))
    for _ in range(4):
        out = s.schedule()
        assert "R" not in out.num_scheduled_tokens
        _commit(s, out)
    assert (
        s.requests["R"].status == RequestStatus.WAITING
        and s._tier_ext == {}
        and s._tier_plan == {}
    )
    assert (
        hook.refs == 1 and s.tier_stats()["asked"] >= 4
    )  # (re-planned on every pass: the plan is replaced, never piled up)
    s.kv_cache_manager.block_pool.free_blocks(taken)
    out = _admit(s, "R")
    assert out.scheduled_new_reqs[0].num_computed_tokens == 4096 and s._tier_ext == {
        "R": 4096
    }
    assert hook.refs == 1
    hook.bind("R")
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    hook.release("R")
    assert hook.refs == 0 and not hook.planned and s._tier_ext == {}


def test_a_waiting_tier_request_aborted_returns_every_reference(monkeypatch, hook):
    s = _tsched(monkeypatch)
    _squeeze_pool(s, _nblocks(5000) - 5)
    hook.tier["R"] = 4096
    s.add_request(_req("R", 5000, tok=4242))
    out = s.schedule()
    _commit(s, out)
    assert hook.refs == 1  # (planned, not bound)
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    assert hook.refs == 0 and s._tier_plan == {} and s._tier_ext == {}


# ---- 10. pin hint ------------------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expect",
    [(True, 3600), (1, 3600), ("1", 3600), ("pin", 3600), ("1h", 3600), ("24h", 86400), ("30m", 1800), ("7d", 604800), (90, 90), ("90", 90), ("1.5h", 5400),
     (10**9, 604800), ("30d", 604800), (0, None), (False, None), (-5, None), ("0", None), ("in_memory", None), ("", None), ("soon", None), (None, None), ([1], None),
     (float("nan"), None)],
)  # fmt: skip
def test_parse_pin(value, expect):
    assert parse_pin(value) == expect


def test_pin_reaches_plan_hit_only_when_given_and_old_hooks_keep_working(
    monkeypatch, hook
):
    s = _tsched(monkeypatch)
    hook.tier["R"] = 4096
    r = _req("R", 5000, tok=4242)
    r.sampling_params.extra_args = {"tt_pin": 1}
    s.add_request(r)
    _admit(s, "R")
    assert hook.calls[-1][2].get("pin") == 3600
    # no pin key: no ``pin`` kwarg (a hook written before the tier takes plan_hit(rid, tokens, n, max_hit=None, **kw) or without **kw)
    hook.tier["Q"] = 4096
    s.add_request(_req("Q", 5000, tok=4243))
    s.finish_requests(["R"], RequestStatus.FINISHED_ABORTED)
    _admit(s, "Q")
    assert "pin" not in hook.calls[-1][2]


def test_invalid_pin_is_ignored_and_an_old_signature_hook_works(monkeypatch):
    class Old:  # (no **kw: a pin kwarg would be a TypeError, which plan_model_hit would swallow as a miss)
        def plan_hit(self, rid, tokens, n, max_hit=None):
            return min(4096, max_hit), 0

        def cancel(self, rid):
            pass

    prefix_hooks.set_prefix_hook(Old())
    try:
        s = _tsched(monkeypatch)
        r = _req("R", 5000, tok=4242)
        r.sampling_params.extra_args = {"tt_pin": "garbage"}
        s.add_request(r)
        out = _admit(s, "R")
        assert out.scheduled_new_reqs[0].num_computed_tokens == 4096
    finally:
        prefix_hooks.set_prefix_hook(None)


def test_pin_is_not_forwarded_with_the_tier_off(monkeypatch, hook):
    s = _tsched(monkeypatch, tier=False)
    hook.published["R"] = 4096
    s.add_request(_req("P", 5000, tok=4242))
    _run_until_decoding(s, "P")
    r = _req("R", 5000, tok=4242)
    r.sampling_params.extra_args = {"tt_pin": 1}
    s.add_request(r)
    _admit(s, "R")
    assert (
        "pin" not in [c for c in hook.calls if c[0] == "R"][0][2]
        if hook.calls
        else True
    )


def test_platform_clone_normalizes_the_pin_and_drops_garbage():
    p = SamplingParams(extra_args={"tt_pin": "24h", "other": 1})
    tier_gate.normalize_pin_extra_args(p)
    assert p.extra_args == {"tt_pin": 86400, "other": 1}
    p = SamplingParams(extra_args={"tt_pin": "never"})
    tier_gate.normalize_pin_extra_args(p)
    assert p.extra_args is None
    p = SamplingParams(extra_args={"x": 1})
    tier_gate.normalize_pin_extra_args(p)
    assert p.extra_args == {"x": 1}


def test_prompt_cache_retention_is_mirrored_into_the_pin(monkeypatch):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    for cls in (ChatCompletionRequest, CompletionRequest):
        monkeypatch.setattr(
            cls, "to_sampling_params", cls.to_sampling_params
        )  # (restored at teardown)
    monkeypatch.delenv("DSV41_TIER", raising=False)
    assert tier_gate.install_retention_mirror() is False
    monkeypatch.setenv("DSV41_TIER", "1")
    assert (
        tier_gate.install_retention_mirror() is True
        and tier_gate.install_retention_mirror() is True
    )  # (idempotent)
    msgs = [{"role": "user", "content": "hi"}]
    base = dict(model="m", messages=msgs)
    sp = ChatCompletionRequest(**base, prompt_cache_retention="1h").to_sampling_params(
        16, {}
    )
    assert (sp.extra_args or {}).get("tt_pin") == 3600
    sp = ChatCompletionRequest(
        **base, prompt_cache_retention="24h", vllm_xargs={"tt_pin": "30m"}
    ).to_sampling_params(16, {})
    assert (
        sp.extra_args["tt_pin"] == "30m"
    )  # (an explicit xarg wins; the platform clone normalizes it)
    sp = ChatCompletionRequest(
        **base, prompt_cache_retention="in_memory"
    ).to_sampling_params(16, {})
    assert "tt_pin" not in (sp.extra_args or {})
    sp = ChatCompletionRequest(**base).to_sampling_params(16, {})
    assert "tt_pin" not in (sp.extra_args or {})
    sp = CompletionRequest(
        model="m", prompt="hi", prompt_cache_retention="2h"
    ).to_sampling_params(16, {})
    assert sp.extra_args["tt_pin"] == 7200


def test_runner_forwards_the_pin_as_mm_pin_only_with_the_tier_on(monkeypatch):
    sp = SimpleNamespace(extra_args={"tt_pin": 3600})
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(num_reqs=2, req_ids=["T", "I"]),
        requests={
            "T": SimpleNamespace(mm_features=None, sampling_params=sp),
            "I": SimpleNamespace(
                mm_features=[], sampling_params=SimpleNamespace(extra_args=None)
            ),
        },
        _MM_BASE_FIELDS=TTModelRunner._MM_BASE_FIELDS,
        _MM_PLACEHOLDER_FIELDS=TTModelRunner._MM_PLACEHOLDER_FIELDS,
    )
    monkeypatch.delenv("DSV41_TIER", raising=False)
    assert "mm_pin" not in TTModelRunner._gather_multi_modal_inputs(runner)
    monkeypatch.setenv("DSV41_TIER", "1")
    out = TTModelRunner._gather_multi_modal_inputs(runner)
    assert out["mm_pin"] == [[3600], None]


# ---- 11. pre-bind ------------------------------------------------------------------------------------------------------------------------------------------------


class _PeekTierHook(_TierHook):
    """``peek_home`` reporting a resident hit for R; ``tier_flag`` adds the optional 4th element (the hit is a tier hit, no home row)"""

    def __init__(self, resident, tier_flag):
        super().__init__()
        self.resident, self.tier_flag, self.free = resident, tier_flag, [1, 1]

    def peek_home(self, rid, tokens, n, **kw):
        if rid != "R":
            return 0, 0, list(self.free)
        base = (self.resident, 0, list(self.free))
        return base + (True,) if self.tier_flag else base


@pytest.mark.parametrize("tier_flag", [True, False])
def test_prebind_skips_a_head_whose_hit_goes_beyond_vllms_and_admission_uses_the_gate(
    monkeypatch, tier_flag
):
    h = _PeekTierHook(4096, tier_flag)
    prefix_hooks.set_prefix_hook(h)
    try:
        monkeypatch.setenv("TT_PREFILL_PREBIND", "1")
        monkeypatch.setenv("TT_PREFILL_STEP_PICK", "fifo")
        s = _tsched(monkeypatch)
        s.add_request(_req("D", 200, max_tokens=10_000))
        _run_until_decoding(s, "D")
        h.tier["R"] = 4096
        s.add_request(
            _req("A", 3 * UNIT, tok=59)
        )  # (2 prefill : 1 decode: the decode step after A's last unit has P idle and R waiting)
        s.add_request(_req("R", 5000, tok=4242))
        admitted = None
        prebinds = []
        for _ in range(20):
            out = s.schedule()
            prebinds += get_tt_pone_prebind(out)
            if "R" in out.num_scheduled_tokens:
                admitted = out
                break
            _commit(s, out)
        assert (
            admitted is not None and not prebinds
        )  # (no pre-bind: the decode step that would have carried one did not)
        assert s._prebind_stats.get("skip_tier", 0) >= 1 and not any(
            k.startswith("cancel_") for k in s._prebind_stats
        )
        assert admitted.scheduled_new_reqs[
            0
        ].num_computed_tokens == 4096 and s._tier_ext == {"R": 4096}
        assert (
            len([c for c in h.calls if c[0] == "R"]) == 1
        )  # (one plan: no cancel storm, no pre-plan)
        assert s._prebind_cancels == [] and not s._prebound
    finally:
        prefix_hooks.set_prefix_hook(None)


# ---- 12. image requests ------------------------------------------------------------------------------------------------------------------------------------------


def test_image_request_gets_no_tier_plan_and_no_external_tokens(monkeypatch, hook):
    s = _tsched(monkeypatch)
    hook.tier["R"] = 4096
    r = _req("R", 5000, tok=4242)
    r.mm_features = [
        SimpleNamespace(
            mm_position=SimpleNamespace(offset=10, length=100),
            identifier="img0",
            data=None,
            modality="image",
        )
    ]
    monkeypatch.delenv("TT_MM_PREFIX_KEYS", raising=False)
    assert s._tier_eligible(r) is False
    r.mm_features = []
    r.skip_reading_prefix_cache = True  # (what the platform sets on an image request)
    assert s._tier_eligible(r) is False
    s.add_request(r)
    out = _admit(s, "R")
    assert (
        out.scheduled_new_reqs[0].num_computed_tokens == 0
        and hook.calls == []
        and s._tier_ext == {}
    )
    assert s.requests["R"].prefill_stats.num_external_cached_tokens == 0


# ---- 13. gate cost -----------------------------------------------------------------------------------------------------------------------------------------------


def test_short_prompts_and_an_empty_tier_never_reach_the_model(monkeypatch, hook):
    s = _tsched(monkeypatch)
    hook.tier["Z"] = 4096  # (non-empty tier, no entry for these prompts)
    s.add_request(_req("S", 1500, tok=71, max_tokens=2))
    out = _admit(s, "S")
    assert (
        hook.calls == [] and hook.nonempty_calls == 0
    )  # (short: not even the tier_nonempty question)
    _commit(s, out)
    for _ in range(8):
        _step(s)
    assert "S" not in s.requests
    hook.tier.clear()
    s.add_request(_req("L", 5000, tok=73, max_tokens=2))
    _admit(s, "L")
    assert (
        hook.calls == [] and hook.nonempty_calls >= 1
    )  # (long prompt, empty tier: asked about the tier only)
    st = s.tier_stats()
    assert st["short"] >= 1 and st["empty"] >= 1 and st["asked"] == 0


def test_gate_counters_are_logged_every_60_s(monkeypatch, hook, caplog):
    """the gate's counters (why a request was or was not asked) reach the log, next to the model's stats line: at most once a minute"""
    import logging

    s = _tsched(monkeypatch)
    clock = [1000.0]
    monkeypatch.setattr("vllm_tt_plugin.scheduler.time.monotonic", lambda: clock[0])
    s._tier_stats_log_t = 0.0
    req = _req("L", 5000, tok=73, max_tokens=2)
    with caplog.at_level(logging.INFO):
        s._tier_gate_open(req)
        s._tier_gate_open(req)  # (the same minute: no second line)
        clock[0] += 61.0
        s._tier_gate_open(req)
    lines = [r.getMessage() for r in caplog.records if "tier gate counters" in r.getMessage()]
    assert len(lines) == 2 and "'empty'" in lines[0]


def test_only_gate_eligible_waiting_requests_are_prepared_without_admit_prehash(
    monkeypatch, hook
):
    monkeypatch.delenv("DSV41_ADMIT_PREHASH", raising=False)
    s = _tsched(monkeypatch)
    hook.tier["W1"] = 4096
    s.add_request(_req("A", 9000, tok=79))
    s.add_request(_req("W0", 900, tok=83))  # (short)
    s.add_request(_req("W1", 5000, tok=89))
    out = s.schedule()  # (one request per step: A; W0 and W1 wait)
    assert "A" in out.num_scheduled_tokens
    assert (
        hook.prepared.count("W1") == 1
        and "W0" not in hook.prepared
        and "A" not in hook.prepared
    )
    s.schedule()
    assert (
        hook.prepared.count("W1") == 1
    )  # (prepared once per length, not on every pass)
    assert [
        c for c in hook.calls if c[0] == "W1"
    ] == []  # (no plan for a request that is not being admitted)


def test_with_admit_prehash_on_every_waiting_request_is_still_prepared(
    monkeypatch, hook
):
    monkeypatch.setenv("DSV41_ADMIT_PREHASH", "1")
    s = _tsched(monkeypatch)
    s.add_request(_req("A", 9000, tok=79))
    s.add_request(_req("W0", 900, tok=83))
    s.schedule()
    assert "W0" in hook.prepared


# ---- the connector contract itself ---------------------------------------------------------------------------------------------------------------------------------


def test_connector_reports_hit_minus_local_once_and_is_inert_otherwise(monkeypatch):
    s = _tsched(monkeypatch)
    c = s.connector
    s._tier_plan["x"] = 6144
    req = SimpleNamespace(request_id="x")
    assert c.get_num_new_matched_tokens(req, 2048) == (4096, False)
    assert c.get_num_new_matched_tokens(req, 2048) == (0, False)  # (consumed)
    s._tier_plan["y"] = 1024
    assert c.get_num_new_matched_tokens(SimpleNamespace(request_id="y"), 2048) == (
        0,
        False,
    )  # (below vLLM's local hit: nothing external)
    assert c.build_connector_meta(None) is None and c.request_finished(req, []) == (
        False,
        None,
    )
    assert (
        c.get_finished_count() is None
        and c.get_kv_connector_stats() is None
        and list(c.take_events()) == []
    )
    assert (
        c.supports_divergent_local_hybrid_hits is False
        and c.requires_kv_delivery is False
    )
