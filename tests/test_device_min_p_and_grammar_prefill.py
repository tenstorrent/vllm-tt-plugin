# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Device min_p routing (``supports_device_min_p``) and deferred structured
prefill sampling (``supports_device_grammar_prefill``)."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinPLogitsProcessor,
)

from vllm_tt_plugin.input_batch import SamplingInputBatch
from vllm_tt_plugin.model_input import TTSamplingParams, slice_tt_sampling_params
from vllm_tt_plugin.model_runner import TTModelRunner, _SyncForward


def _min_p_proc(count):
    proc = MinPLogitsProcessor.__new__(MinPLogitsProcessor)
    proc.min_p_count = count
    return proc


def _bias_proc(biases):
    proc = LogitBiasLogitsProcessor.__new__(LogitBiasLogitsProcessor)
    proc.biases = biases
    return proc


def _runner(capabilities, procs, *, supports_device_grammar=False):
    sampling = SamplingInputBatch(2, LogitsProcessors(procs))
    sampling.top_k[:] = 32
    sampling.temperature[:] = 1.0
    return SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=4,
        tt_data_parallel_size=1,
        supports_device_grammar=supports_device_grammar,
        model=SimpleNamespace(model_capabilities={"max_device_top_k": 32, **capabilities}),
        model_config=SimpleNamespace(logits_processors=[]),
        input_batch=SimpleNamespace(
            sampling=sampling,
            req_id_to_index={"a": 0, "b": 1},
            no_penalties=True,
            no_allowed_token_ids=True,
            max_num_logprobs=None,
        ),
    )


@pytest.mark.parametrize("device_min_p", [False, True])
@pytest.mark.parametrize("is_decode", [False, True])
def test_min_p_stays_on_device_only_with_the_capability(device_min_p, is_decode):
    runner = _runner({"supports_device_min_p": device_min_p}, [_min_p_proc(1)])
    assert (
        TTModelRunner.check_perform_device_sampling(runner, is_decode, False)
        is device_min_p
    )


def test_other_host_only_processors_still_route_to_host_with_device_min_p():
    runner = _runner(
        {"supports_device_min_p": True}, [_min_p_proc(1), _bias_proc({0: {5: 1.0}})]
    )
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is False


def test_min_p_capability_must_be_boolean():
    runner = _runner({"supports_device_min_p": "yes"}, [_min_p_proc(1)])
    with pytest.raises(ValueError, match="supports_device_min_p"):
        TTModelRunner.check_perform_device_sampling(runner, True, False)


def test_min_p_travels_in_tt_sampling_params():
    sampling = SamplingInputBatch(3)
    sampling.min_p[1] = 0.005
    params = slice_tt_sampling_params(sampling, torch.tensor([1, 2]))
    assert params.min_p.tolist() == pytest.approx([0.005, 0.0])
    assert TTSamplingParams(temperature=[1.0], top_k=[1], top_p=[1.0]).min_p == 0.0


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("grammar", [False, True])
def test_structured_prefill_needs_deferral_and_device_grammar(deferred, grammar):
    runner = _runner({}, [], supports_device_grammar=grammar)
    got = TTModelRunner.check_perform_device_sampling(
        runner, False, True, structured_prefill_deferred=deferred
    )
    assert got is (deferred and grammar)


def test_structured_decode_routing_is_unchanged():
    runner = _runner({}, [], supports_device_grammar=True)
    assert TTModelRunner.check_perform_device_sampling(runner, True, True) is True
    runner = _runner({}, [], supports_device_grammar=False)
    assert TTModelRunner.check_perform_device_sampling(runner, True, True) is False


def _deferred_prefill_forward(bitmask, structured_ids):
    sampling = SamplingInputBatch(2)
    sampling.temperature[:] = 0.7
    sampling.top_k[:] = 20
    sampling.min_p[0] = 0.005
    params = slice_tt_sampling_params(sampling, torch.tensor([0, 1]))
    model_input = SimpleNamespace(
        grammar_bitmask=[bitmask],
        structured_output_req_ids=frozenset(structured_ids),
        defer_device_sampling=True,
    )
    return _SyncForward(
        tt_out="payload",
        tt_log_probs=None,
        sampling_params=params,
        model_input=model_input,
        batch_size_per_dp=[2],
        perform_device_sampling=True,
        is_decode=False,
    )


def test_deferred_prefill_samples_with_the_mask(monkeypatch):
    import vllm_tt_plugin.model_runner as mr

    monkeypatch.setattr(mr, "replace", lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw}))
    calls = []

    def sample_deferred_prefill(payload, sampling_params=None, *, grammar_bitmask=None):
        calls.append((payload, sampling_params, grammar_bitmask))
        return torch.tensor([[7], [9]])

    runner = SimpleNamespace(model=SimpleNamespace(sample_deferred_prefill=sample_deferred_prefill))
    mask = torch.full((2, 4), -1, dtype=torch.int32)
    fwd = TTModelRunner._complete_deferred_prefill_sampling(
        runner, _deferred_prefill_forward(mask, {"r0"})
    )
    (payload, params, got_mask), = calls
    assert payload == "payload" and got_mask is mask
    assert params.min_p == pytest.approx([0.005, 0.0])
    assert params.top_k == [20, 20] and params.seed == [None, None]
    assert fwd.tt_out.tolist() == [[7], [9]]
    assert fwd.model_input.grammar_bitmask == [None]
    assert fwd.model_input.defer_device_sampling is False


def test_deferred_prefill_without_mask_for_structured_rows_raises(monkeypatch):
    runner = SimpleNamespace(model=SimpleNamespace(sample_deferred_prefill=lambda *a, **k: None))
    with pytest.raises(RuntimeError, match="without a sample-time grammar bitmask"):
        TTModelRunner._complete_deferred_prefill_sampling(
            runner, _deferred_prefill_forward(None, {"r0"})
        )


def test_deferred_prefill_requires_the_model_hook():
    runner = SimpleNamespace(model=SimpleNamespace())
    with pytest.raises(AttributeError, match="sample_deferred_prefill"):
        TTModelRunner._complete_deferred_prefill_sampling(
            runner, _deferred_prefill_forward(torch.full((2, 4), -1, dtype=torch.int32), {"r0"})
        )


@pytest.mark.parametrize("cap", [False, True])
@pytest.mark.parametrize("min_p", [0.0, 0.005])
@pytest.mark.parametrize("top_k", ["unset", 32, 64])
def test_unset_top_k_with_min_p_routes_to_device_only_with_capability(cap, min_p, top_k):
    runner = _runner(
        {"supports_device_min_p": True, "supports_device_min_p_unset_top_k": cap},
        [_min_p_proc(1 if min_p else 0)],
    )
    runner.vocab_size = 262144
    sampling = runner.input_batch.sampling
    sampling.top_k[:] = runner.vocab_size if top_k == "unset" else top_k
    sampling.min_p[:] = min_p
    expected = top_k == 32 or (top_k == "unset" and cap and min_p > 0)
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is expected


def test_unset_top_k_min_p_needs_device_min_p():
    runner = _runner(
        {"supports_device_min_p": False, "supports_device_min_p_unset_top_k": True},
        [_min_p_proc(1)],
    )
    runner.vocab_size = 262144
    runner.input_batch.sampling.top_k[:] = runner.vocab_size
    runner.input_batch.sampling.min_p[:] = 0.005
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is False


def test_unset_top_k_min_p_mixed_with_an_unset_row_without_min_p_stays_on_host():
    runner = _runner(
        {"supports_device_min_p": True, "supports_device_min_p_unset_top_k": True},
        [_min_p_proc(1)],
    )
    runner.vocab_size = 262144
    sampling = runner.input_batch.sampling
    sampling.top_k[:] = runner.vocab_size
    sampling.min_p[0] = 0.005
    sampling.min_p[1] = 0.0
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is False
