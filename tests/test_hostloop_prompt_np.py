# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""DSV41_HOSTLOOP_PROMPT_NP: ``InputBatch.add_request`` copies the prompt from an
int32 array kept on the cached state. A request is removed from the persistent
batch on every step that does not schedule it and added back on its next one,
so the same prompt is copied in many times. The flag must leave the batch
byte-identical to the list path, reuse the array across re-adds, rebuild it
when the state's prompt list is replaced, and fall back to the list for a
prompt that does not convert to int32 exactly.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils import torch_utils
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from vllm_tt_plugin import input_batch as IB

VOCAB = 1 << 17
BLOCK = 16
MAX_MODEL_LEN = 4096


@pytest.fixture(autouse=True)
def _disable_pinned_memory(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.delenv("DSV41_HOSTLOOP_SWITCH", raising=False)


def _batch() -> IB.InputBatch:
    config = SimpleNamespace(
        speculative_config=None, scheduler_config=SimpleNamespace(max_num_seqs=4)
    )
    return IB.InputBatch(
        max_num_reqs=4,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=[BLOCK],
        kernel_block_sizes=[BLOCK],
        logitsprocs=build_logitsprocs(
            config, torch.device("cpu"), is_pin_memory=False, is_pooling_model=False
        ),
    )


def _request(req_id, prompt, outputs=()) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=SamplingParams(),
        generator=None,
        block_ids=([0],),
        num_computed_tokens=len(prompt),
        output_token_ids=list(outputs),
    )


def _state(batch):
    return (
        batch.token_ids_cpu.copy(),
        batch.num_tokens.copy(),
        batch.num_prompt_tokens.copy(),
        list(batch.req_ids),
    )


def _drive(flag, monkeypatch, prompts):
    """add every request, hide two of them (a step that does not schedule them), add them back in another order, condense."""
    monkeypatch.setattr(IB, "_PROMPT_NP", flag)
    batch = _batch()
    reqs = [_request(f"r{i}", p, outputs=[7, 8, i]) for i, p in enumerate(prompts)]
    for r in reqs:
        batch.add_request(r)
    snaps = [_state(batch)]
    removed = sorted([batch.remove_request("r1"), batch.remove_request("r2")])
    batch.condense(removed)
    snaps.append(_state(batch))
    batch.add_request(reqs[2])
    batch.add_request(reqs[1])
    snaps.append(_state(batch))
    reqs[0].output_token_ids.append(9)  # (outputs keep the list path: they grow)
    batch.remove_request("r0")
    batch.add_request(reqs[0], 0)
    snaps.append(_state(batch))
    return snaps, reqs


def _same(a, b):
    for x, y in zip(a, b):
        for u, v in zip(x, y):
            if isinstance(u, np.ndarray):
                assert u.dtype == v.dtype and np.array_equal(u, v)
            else:
                assert u == v


def test_identical_batches_and_reuse(monkeypatch):
    rng = np.random.default_rng(0)
    prompts = [rng.integers(0, VOCAB, n).tolist() for n in (1, 3000, 4000)]
    prompts.append([0, VOCAB - 1, 2**31 - 1, -1])  # (int32 extremes and a negative id copy the same)
    off, _ = _drive(False, monkeypatch, prompts)
    on, reqs = _drive(True, monkeypatch, prompts)
    assert len(off) == len(on)
    for a, b in zip(off, on):
        _same([a], [b])
    for r in reqs:
        ids, arr = r._tt_prompt_np
        assert ids is r.prompt_token_ids and arr.dtype == np.int32 and arr.tolist() == ids


def test_array_built_once_and_rebuilt_for_a_new_list(monkeypatch):
    monkeypatch.setattr(IB, "_PROMPT_NP", True)
    r = _request("a", list(range(100)))
    first = IB.prompt_array(r)
    assert IB.prompt_array(r) is first  # re-add: no conversion
    r.prompt_token_ids = list(range(50))  # a replaced list: rebuilt
    second = IB.prompt_array(r)
    assert second is not first and second.tolist() == list(range(50))
    r.prompt_token_ids.append(5)  # a list that grew: rebuilt
    assert IB.prompt_array(r).tolist() == list(range(50)) + [5]


@pytest.mark.parametrize("bad", [[1, 2**31], [1.0, 2.0], [1, "x"]])
def test_falls_back_to_the_list_path(monkeypatch, bad):
    """Values int32 cannot hold exactly go through the stock assignment (same result, same error, as without the flag)."""
    assert IB.prompt_array(_request("b", bad)) is None
    results = []
    for flag in (False, True):
        monkeypatch.setattr(IB, "_PROMPT_NP", flag)
        batch = _batch()
        try:
            batch.add_request(_request("b", list(bad)))
            results.append(("ok", batch.token_ids_cpu[0, : len(bad)].tolist()))
        except Exception as e:  # noqa: BLE001
            results.append(("err", type(e)))
    assert results[0] == results[1]


def test_switch_file(monkeypatch, tmp_path):
    sw = tmp_path / "sw"
    monkeypatch.setattr(IB, "_PROMPT_NP", False)
    monkeypatch.setenv("DSV41_HOSTLOOP_SWITCH", str(sw))
    assert not IB._prompt_np_on()  # (missing file: the env value)
    sw.write_bytes(b"1")
    assert IB._prompt_np_on()
    r = _request("s", [4, 5, 6])
    batch = _batch()
    batch.add_request(r)
    assert hasattr(r, "_tt_prompt_np") and batch.token_ids_cpu[0, :3].tolist() == [4, 5, 6]
    sw.write_bytes(b"0")
    monkeypatch.setattr(IB, "_PROMPT_NP", True)
    assert not IB._prompt_np_on()
