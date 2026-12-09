# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""DSV41_SCHED_KEEP_PREV: an empty prefill-only pass keeps the previous step's ids.

The ids are ``prev_step_scheduled_req_ids``.

With every slot taken and a request waiting, ``TTScheduler.schedule`` runs a
prefill-only pass that admits nothing, then falls back to decode. The empty
pass's base ``schedule()`` resets ``prev_step_scheduled_req_ids`` to the nothing
it scheduled, so the fallback's ``_make_cached_request_data`` copies every
running request's whole token history into ``CachedRequestData.all_token_ids``
(the MRV1 contract the plugin pins). The TT runner never reads it.

These tests show that the copy happens with the flag off and is gone with it
on, at 1-3 M history tokens, and that everything else the scheduler hands the
runner is identical with the flag off and on. The second claim is checked over
randomized schedules that include full batches with requests waiting,
admissions, partial prefills under DeepSeek-V4.1's prefill step unit,
KV-pressure preemption and resumption, length and EOS finishes, and aborts.
"""

import gc
import random
import statistics
import time

import pytest
import torch
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_tt_plugin.config import store_tt_output_tokens_per_step
from vllm_tt_plugin.scheduler import TT_SCHEDULER_OUTPUT_FIELDS, TTScheduler

from .test_block_scheduler import LOCAL_MODEL_CONFIG, _stub_model_resolution

FLAG = "DSV41_SCHED_KEEP_PREV"
EOS = 2


def _scheduler(
    monkeypatch,
    keep_prev,
    *,
    max_num_seqs,
    max_model_len,
    block_size,
    num_blocks,
    budget,
    async_scheduling=False,
    unit=0,
):
    """A TTScheduler on the stub qwen2 config.

    ``unit`` > 0: DeepSeek-V4.1's prefill step unit (``TT_PREFILL_STEP_TOKENS``,
    served 5120) with chunked prefill on, so prompts longer than the unit run as
    partial prefills that hold a running slot.
    """
    monkeypatch.setenv(FLAG, "1" if keep_prev else "0")
    if unit:
        monkeypatch.setenv("TT_PREFILL_STEP_TOKENS", str(unit))
    else:
        monkeypatch.delenv("TT_PREFILL_STEP_TOKENS", raising=False)
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    model_config.max_model_len = max_model_len
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=budget,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        async_scheduling=False,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    with _stub_model_resolution():
        config = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=cache_config,
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )
    config.scheduler_config.async_scheduling = async_scheduling
    store_tt_output_tokens_per_step(config, 1)
    cache_config.num_gpu_blocks = num_blocks
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    sched = TTScheduler(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(config),
    )
    if unit:
        sched.scheduler_config.enable_chunked_prefill = True
        assert sched._step_tokens == unit
    assert sched._keep_prev_on_empty_prefill is keep_prev
    assert not sched.use_v2_model_runner
    return sched


def _request(rid, prompt, max_tokens, block_size, ignore_eos):
    init_none_hash(sha256)
    sp = SamplingParams(max_tokens=max_tokens, ignore_eos=ignore_eos)
    sp.update_from_generation_config({}, eos_token_id=EOS)
    return Request(
        request_id=rid,
        prompt_token_ids=list(prompt),
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def _runner_output(sched, out, token_of):
    """One sampled token per scheduled request, none for a partial prefill chunk.

    Chunk or not as ``_update_after_schedule`` left it for this step.
    """
    req_ids = list(out.num_scheduled_tokens)
    sampled = []
    for rid in req_ids:
        req = sched.requests[rid]
        sampled.append([] if req.is_prefill_chunk else [token_of(rid)])
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _runner_view(out):
    """A SchedulerOutput without the histories of requests not resumed.

    Everything but ``CachedRequestData.all_token_ids`` of the requests that were
    not resumed from preemption.
    """
    c = out.scheduled_cached_reqs
    resumed = set(c.resumed_req_ids)
    return dict(
        new=[
            (
                r.req_id,
                list(r.prompt_token_ids or ()),
                r.block_ids,
                r.num_computed_tokens,
                r.sampling_params.max_tokens,
            )
            for r in out.scheduled_new_reqs
        ],
        cached=dict(
            req_ids=list(c.req_ids),
            resumed=sorted(resumed),
            new_token_ids=[list(x) for x in c.new_token_ids],
            new_block_ids=list(c.new_block_ids),
            num_computed_tokens=list(c.num_computed_tokens),
            num_output_tokens=list(c.num_output_tokens),
            resumed_all_token_ids={
                k: list(v) for k, v in c.all_token_ids.items() if k in resumed
            },
            context_phase=[c.is_context_phase(r) for r in c.req_ids],
        ),
        num_scheduled_tokens=dict(out.num_scheduled_tokens),
        total=out.total_num_scheduled_tokens,
        spec=dict(out.scheduled_spec_decode_tokens),
        encoder=dict(out.scheduled_encoder_inputs),
        common_prefix=list(out.num_common_prefix_blocks),
        finished=sorted(out.finished_req_ids),
        preempted=sorted(out.preempted_req_ids or ()),
        free_mm=list(out.free_encoder_mm_hashes),
        zero=out.new_block_ids_to_zero,
        tt={
            name: repr(getattr(out, name, None)) for name in TT_SCHEDULER_OUTPUT_FIELDS
        },
    )


def _history_copies(out):
    """(requests, list items) in ``all_token_ids`` for requests not resumed."""
    c = out.scheduled_cached_reqs
    resumed = set(c.resumed_req_ids)
    items = [len(v) for k, v in c.all_token_ids.items() if k not in resumed]
    return len(items), sum(items)


def _drive(monkeypatch, seed, unit):
    """Two schedulers, flag off and on, on the same random requests and outputs.

    Asserts the runner view matches at every step; returns coverage counts.
    """
    bs, B, steps = 16, 4, 400
    kw = dict(
        max_num_seqs=B,
        max_model_len=2048,
        block_size=bs,
        num_blocks=60,
        budget=256,
        unit=unit,
    )
    off = _scheduler(monkeypatch, False, **kw)
    on = _scheduler(monkeypatch, True, **kw)
    rng = random.Random(seed)
    stats = dict(
        fallback_copy_steps=0,
        items_off=0,
        items_on=0,
        preempted=0,
        resumed=0,
        finished=0,
        aborted=0,
        full_waiting_steps=0,
        admission_steps=0,
        chunk_steps=0,
        idle_steps=0,
    )
    nreq = 0
    for step in range(steps):
        # arrivals in bursts (the batch fills up and requests wait), then quiet
        # phases (the batch drains, admissions resume)
        for _ in range(rng.choice((0, 0, 1, 1, 3)) if step % 100 < 25 else 0):
            prompt = [rng.randrange(3, 30000) for _ in range(rng.randrange(8, 400))]
            max_tokens, ignore_eos = rng.randrange(2, 120), rng.random() < 0.7
            for s in (off, on):
                s.add_request(_request(f"r{nreq}", prompt, max_tokens, bs, ignore_eos))
            nreq += 1
        # aborts (a running or a waiting request)
        if rng.random() < 0.04 and off.requests:
            rid = rng.choice(sorted(off.requests))
            for s in (off, on):
                s.finish_requests([rid], RequestStatus.FINISHED_ABORTED)
            stats["aborted"] += 1
        full_and_waiting = len(off.running) >= B and len(off.waiting) > 0
        a, b = off.schedule(), on.schedule()
        va, vb = _runner_view(a), _runner_view(b)
        assert va == vb, f"seed {seed} step {step}: runner view differs"
        # all_token_ids with the flag on: a subset of the flag-off copies, same content
        ca, cb = (
            a.scheduled_cached_reqs.all_token_ids,
            b.scheduled_cached_reqs.all_token_ids,
        )
        assert set(cb) <= set(ca) and all(list(cb[k]) == list(ca[k]) for k in cb)
        n_off, i_off = _history_copies(a)
        n_on, i_on = _history_copies(b)
        stats["items_off"] += i_off
        stats["items_on"] += i_on
        stats["fallback_copy_steps"] += int(n_off > n_on)
        stats["preempted"] += len(a.preempted_req_ids or ())
        stats["resumed"] += len(a.scheduled_cached_reqs.resumed_req_ids)
        stats["full_waiting_steps"] += int(full_and_waiting)
        stats["admission_steps"] += int(bool(a.scheduled_new_reqs))
        stats["chunk_steps"] += int(
            any(off.requests[r].is_prefill_chunk for r in a.num_scheduled_tokens)
        )
        stats["idle_steps"] += int(a.total_num_scheduled_tokens == 0)
        # the same runner output for both (EOS sometimes, for requests that stop on it)
        draws = {}

        def token_of(rid, draws=draws):
            if rid not in draws:
                draws[rid] = EOS if rng.random() < 0.03 else rng.randrange(3, 30000)
            return draws[rid]

        ra, rb = _runner_output(off, a, token_of), _runner_output(on, b, token_of)
        assert ra.req_ids == rb.req_ids and ra.sampled_token_ids == rb.sampled_token_ids
        before = set(off.requests)
        off.update_from_output(a, ra)
        on.update_from_output(b, rb)
        stats["finished"] += len(
            before - set(off.requests)
        )  # length / EOS finishes (aborts leave in finish_requests)
        assert sorted(off.requests) == sorted(on.requests)
        assert [r.request_id for r in off.running] == [r.request_id for r in on.running]
        assert [r.num_computed_tokens for r in off.running] == [
            r.num_computed_tokens for r in on.running
        ]
    print(f"seed {seed} unit {unit}: {nreq} requests, {stats}")
    return stats


@pytest.mark.parametrize("unit", [0, 128])
def test_runner_view_identical_flag_off_and_on(monkeypatch, unit):
    """Eight randomized schedules per prefill mode.

    TTScheduler is an AsyncScheduler: output placeholders are on whatever
    ``async_scheduling`` says, so there is no separate async variant.
    """
    total = {}
    for seed in range(8):
        stats = _drive(monkeypatch, seed, unit)
        # every schedule hit the state the flag is for, and finished / aborted requests
        assert (
            stats["fallback_copy_steps"] > 0 and stats["items_on"] < stats["items_off"]
        )
        assert (
            stats["finished"] > 0
            and stats["aborted"] > 0
            and stats["full_waiting_steps"] > 0
            and stats["admission_steps"] > 0
        )
        for k, v in stats.items():
            total[k] = total.get(k, 0) + v
    print(f"unit {unit} total over 8 seeds: {total}")
    # and, over the eight, KV-pressure preemption with resumption, and partial
    # prefills under the step unit
    assert (
        total["preempted"] > 0
        and total["resumed"] > 0
        and (total["chunk_steps"] > 0 or not unit)
    )


def _full_batch_waiting(monkeypatch, keep_prev, B, lens, seed=0):
    """B running decodes with ``lens`` history tokens each, and one waiting.

    Prompt ids are distinct int objects, as a tokenizer makes them.
    """
    bs = 256
    max_len = max(lens) + 4096
    num_blocks = sum(-(-(n + 512) // bs) for n in lens) + 64
    s = _scheduler(
        monkeypatch,
        keep_prev,
        max_num_seqs=B,
        max_model_len=max_len,
        block_size=bs,
        num_blocks=num_blocks,
        budget=max_len,
    )
    rng = random.Random(seed)
    for i, n in enumerate(lens):
        s.add_request(
            _request(
                f"u{i}", [rng.randrange(257, 129280) for _ in range(n)], 4096, bs, True
            )
        )
    for _ in range(4 * B):  # prefill every request, then one decode step for all
        if (
            all(not r.is_prefill_chunk and r.num_output_tokens >= 1 for r in s.running)
            and len(s.running) == B
        ):
            break
        out = s.schedule()
        s.update_from_output(
            out, _runner_output(s, out, lambda rid: rng.randrange(257, 129280))
        )
    assert len(s.running) == B and not s.waiting
    out = s.schedule()  # one plain decode step: the previous step's ids are now all B
    s.update_from_output(
        out, _runner_output(s, out, lambda rid: rng.randrange(257, 129280))
    )
    s.add_request(
        _request(
            "waiting", [rng.randrange(257, 129280) for _ in range(1000)], 16, bs, True
        )
    )
    return s, rng


@pytest.mark.parametrize("B,per_user", [(8, 130_000), (16, 150_000), (16, 180_000)])
def test_full_batch_waiting_history_copy_gone_with_flag(monkeypatch, B, per_user):
    """Flag off: every fallback step copies all B histories (N items); on: none.

    Times schedule() and the free at step end.
    """
    res = {}
    for keep in (False, True):
        s, rng = _full_batch_waiting(
            monkeypatch, keep, B, [per_user + 997 * i for i in range(B)]
        )
        n_hist = sum(r.num_tokens for r in s.running)
        t_sched, t_free, copies = [], [], []
        for _ in range(7):
            gc.collect()
            gc.disable()
            t0 = time.perf_counter()
            out = s.schedule()
            t1 = time.perf_counter()
            assert (
                out.scheduled_new_reqs == [] and len(out.num_scheduled_tokens) == B
            )  # the waiting request stays waiting
            copies.append(_history_copies(out))
            s.update_from_output(
                out,
                _runner_output(s, out, lambda rid, rng=rng: rng.randrange(257, 129280)),
            )
            t2 = time.perf_counter()
            del out  # the SchedulerOutput dies here, as at the end of EngineCore.step()
            t3 = time.perf_counter()
            gc.enable()
            t_sched.append((t1 - t0) * 1e3)
            t_free.append((t3 - t2) * 1e3)
        assert len(s.waiting) == 1
        res[keep] = (
            n_hist,
            statistics.median(t_sched),
            statistics.median(t_free),
            copies,
        )
        n_req, n_items = copies[0]
        sched_ms, free_ms = statistics.median(t_sched), statistics.median(t_free)
        print(
            f"B={B} keep_prev={int(keep)}: history N={n_hist / 1e6:.2f} M tokens; "
            f"all_token_ids copies per step {n_req} requests / {n_items / 1e6:.2f} M "
            f"items; schedule() p50 {sched_ms:.2f} ms; free at step end p50 "
            f"{free_ms:.2f} ms"
        )
    n_off, s_off, f_off, c_off = res[False]
    n_on, s_on, f_on, c_on = res[True]
    assert all(
        c == (B, c[1]) and c[1] >= n_off - B for c in c_off
    )  # every running history, every step
    assert all(c == (0, 0) for c in c_on)
    assert s_on < s_off / 4
