# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""DSV41_SRV292_PREP: the decode input build of a model that never reads the page table.

Flag on or off, the step carries the same tokens, positions and sampling rows; with the flag on and the model's
``page_table_unread`` capability, a decode step's page table is one shared zero table per shape (prefill steps and
models without the capability keep the real tables), and the async controller keeps it instead of cloning it.
"""

from dataclasses import fields
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin import srv292
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.input_batch import InputBatch
from vllm_tt_plugin.model_runner import TTModelRunner

VOCAB_SIZE = 64
BLOCK_SIZE = 16
MAX_MODEL_LEN = 64
MAX_NUM_SEQS = 4


def _runner(n_reqs, prompt_len, output_len, caps, temps):
    batch = InputBatch(
        max_num_reqs=MAX_NUM_SEQS,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        vocab_size=VOCAB_SIZE,
        block_sizes=[BLOCK_SIZE],
        kernel_block_sizes=[BLOCK_SIZE],
    )
    reqs = {}
    for i in range(n_reqs):
        r = CachedRequestState(
            req_id=f"r{i}",
            prompt_token_ids=[(7 * i + j) % VOCAB_SIZE for j in range(prompt_len)],
            mm_features=None,
            sampling_params=SamplingParams(temperature=temps[i], top_k=5 + i, top_p=0.9, seed=100 + i),
            generator=None,
            block_ids=([2 * i + 1, 2 * i + 2],),
            num_computed_tokens=prompt_len + output_len - 1 if output_len else 0,
            output_token_ids=[(3 * i + j) % VOCAB_SIZE for j in range(output_len)],
        )
        batch.add_request(r)
        reqs[r.req_id] = r
    runner = SimpleNamespace(
        input_batch=batch,
        requests=reqs,
        model=SimpleNamespace(model_capabilities=caps),
        _num_speculative_tokens=0,
        _output_tokens_per_step=1,
        _is_adaptive_block_output=False,
        tt_per_lane_max_num_seqs=MAX_NUM_SEQS,
        tt_data_parallel_size=1,
        max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK_SIZE,
        supports_stage_inputs=False,
        model_config=SimpleNamespace(is_multimodal_model=False),
        check_perform_device_sampling=lambda **_: True,
        _block_tables_per_layer=lambda _: None,
        _alloc_prefill_state_slots=lambda row_req_ids: list(range(len(row_req_ids))),
        _decode_state_slot_remap=lambda row_req_ids: None,
        _decode_layout_changed_since_last_decode=False,
        _build_host_generators=TTModelRunner._build_host_generators,
    )
    runner._sampling_params_for_padded_decode = partial(TTModelRunner._sampling_params_for_padded_decode, runner)
    return runner


def _step(runner, decode, prompt_len, output_len):
    ids = list(runner.requests)
    out = SchedulerOutput.make_empty()
    n_sched = 1 if decode else prompt_len
    out.num_scheduled_tokens = {r: n_sched for r in ids}
    out.total_num_scheduled_tokens = n_sched * len(ids)
    out.scheduled_cached_reqs = CachedRequestData(
        req_ids=ids,
        resumed_req_ids=set(),
        new_token_ids=[[] for _ in ids],
        all_token_ids={},
        new_block_ids=[None for _ in ids],
        num_computed_tokens=[prompt_len + output_len - 1 if decode else 0 for _ in ids],
        num_output_tokens=[output_len for _ in ids],
    )
    return TTModelRunner._prepare_model_inputs(runner, out, None)


def _eq(x, y):
    return torch.equal(torch.as_tensor(x), torch.as_tensor(y))


def _same_values(a, b):
    assert _eq(a.input_tokens, b.input_tokens)
    assert _eq(a.input_positions, b.input_positions)
    assert (a.prompt_lens is None) == (b.prompt_lens is None)
    if a.prompt_lens is not None:
        assert _eq(a.prompt_lens, b.prompt_lens)
    for f in fields(a.tt_sampling_params):
        x, y = getattr(a.tt_sampling_params, f.name), getattr(b.tt_sampling_params, f.name)
        if isinstance(x, torch.Tensor):
            assert x.dtype == y.dtype and torch.equal(x, y), f.name
        else:
            assert x == y, f.name


CAPS = {"page_table_unread": True}


@pytest.mark.parametrize("n_reqs", [1, 3, 4])
def test_decode_same_inputs_shared_zero_table(monkeypatch, n_reqs):
    temps = [0.0, 0.7, 1.0, 0.0]
    monkeypatch.setenv(srv292.FLAG, "0")
    ref = _step(_runner(n_reqs, 6, 3, CAPS, temps), True, 6, 3)
    monkeypatch.setenv(srv292.FLAG, "1")
    r = _runner(n_reqs, 6, 3, CAPS, temps)
    a = _step(r, True, 6, 3)
    b = _step(r, True, 6, 3)
    _same_values(ref, a)
    _same_values(ref, b)
    assert ref.block_tables.shape == a.block_tables.shape == (MAX_NUM_SEQS, MAX_MODEL_LEN // BLOCK_SIZE)
    assert int(ref.block_tables.abs().sum()) > 0  # (the real table has the requests' blocks)
    assert int(a.block_tables.abs().sum()) == 0 and a.block_tables.dtype == ref.block_tables.dtype
    assert a.block_tables_per_group[0] is b.block_tables_per_group[0]  # (built once, shared)
    ctl = SimpleNamespace(runner=r)
    kept = TTAsyncDecodeController._clone_page_tables(ctl, a)
    assert kept[0] is a.block_tables_per_group[0]
    # a real table is still cloned
    cl = TTAsyncDecodeController._clone_page_tables(ctl, ref)
    assert cl[0] is not ref.block_tables_per_group[0] and torch.equal(cl[0], ref.block_tables_per_group[0])


def test_prefill_keeps_real_tables(monkeypatch):
    temps = [0.0, 0.7, 1.0, 0.0]
    monkeypatch.setenv(srv292.FLAG, "0")
    ref = _step(_runner(2, 6, 0, CAPS, temps), False, 6, 0)
    monkeypatch.setenv(srv292.FLAG, "1")
    a = _step(_runner(2, 6, 0, CAPS, temps), False, 6, 0)
    _same_values(ref, a)
    assert torch.equal(ref.block_tables, a.block_tables)


def test_model_without_capability_keeps_real_tables(monkeypatch):
    temps = [0.0, 0.7, 1.0, 0.0]
    monkeypatch.setenv(srv292.FLAG, "0")
    ref = _step(_runner(3, 6, 3, {}, temps), True, 6, 3)
    monkeypatch.setenv(srv292.FLAG, "1")
    a = _step(_runner(3, 6, 3, {}, temps), True, 6, 3)
    _same_values(ref, a)
    assert torch.equal(ref.block_tables, a.block_tables)
