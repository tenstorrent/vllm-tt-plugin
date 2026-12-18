# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Seeded companions retain device IDs at the ordinary vLLM sampler."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_tt_plugin.host_sampler import create_host_sampler
from vllm_tt_plugin.mixed_sampling import selected_plan
from vllm_tt_plugin.model_input import TTSamplingParams
from vllm_tt_plugin.model_runner import TTModelRunner


def runner(v=37):
    caps = dict(
        device_seeded_companions=True,
        supports_sample_on_device=True,
        supports_prefill_sampling_mask=True,
        device_sampler_full_vocab=True,
        device_prefill_min_p=True,
        supports_device_penalties=False,
        host_resume_sampling_history=True,
    )
    r = NS(
        model=NS(model_capabilities=caps),
        model_config=NS(logits_processors=[], logprobs_mode="raw_logprobs"),
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        tt_data_parallel_size=1,
        tt_per_lane_max_num_seqs=8,
        _num_speculative_tokens=0,
        _output_tokens_per_step=1,
        _is_block_output_model=False,
        _is_adaptive_block_output=False,
        vocab_size=v,
        input_batch=NS(
            no_allowed_token_ids=True,
            sampling=NS(
                bad_words_token_ids={},
                has_active_logitsprocs=lambda **kw: False,
                prefill_min_p=lambda idx: [0.005 * i for i in idx],
            ),
        ),
        host_sampler=create_host_sampler(),
    )
    r._check_host_logits = lambda *args, **kwargs: TTModelRunner._check_host_logits(
        r, *args, **kwargs
    )
    return r


def params(v=37, n=8):
    return TTSamplingParams(
        temperature=torch.ones(n),
        top_k=torch.full((n,), v),
        top_p=torch.ones(n),
        presence_penalty=torch.zeros(n),
        frequency_penalty=torch.zeros(n),
        repetition_penalty=torch.ones(n),
        seed=torch.arange(n, dtype=torch.long) + 2**61,
    )


def sample(r, data, p, plan, gens, k, decode=True, explicit=None):
    return TTModelRunner._get_output_tokens(
        r,
        data.clone(),
        None,
        p,
        NS(
            intermediate_prefill_mask=None,
            grammar_bitmask=[None],
            logprob_token_ids=explicit,
            max_num_logprobs=[k],
            generators_list=[gens],
            seeded_plan=plan,
            output_tokens=torch.tensor([[1, 2, -1]] * 8),
            prompt_tokens=torch.tensor([[0, 3]] * 8),
            allowed_token_ids_mask_list=[None],
            bad_words_token_ids_list=[{}],
            logitsprocs_list=[None],
        ),
        [len(gens)],
        perform_device_sampling=False,
        is_decode=decode,
    )


@pytest.mark.parametrize("k", [None, 0, 5])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("v", [37, 4101])
def test_mixed(k, decode, v):
    r = runner(v)
    p = params(v)
    p.temperature[2] = 0
    p.top_k[3] = 7
    p.top_p[4] = 0.85
    p.presence_penalty[5] = 1.5
    p.seed[6] = -1
    idx = [4, 3, 2, 0, 7, 5, 6]
    plan = selected_plan(r, p, idx, None, False, -1)
    assert plan.rows == (0, 1)
    assert plan.policy.min_p == [0.02, 0.015] + [0.0] * 6
    assert plan.policy.seed == [2**61, 2**61 + 1] + [0] * 6
    plan.tokens[:2] = torch.tensor([12, 13])
    data = torch.randn(8, 1, v, generator=torch.Generator().manual_seed(431))
    data[1, 0, 13] = -100.0
    gens = {i: torch.Generator().manual_seed(i + 21) for i in range(7)}
    ref = {i: torch.Generator().manual_seed(i + 21) for i in range(7)}
    old = [g.get_state() for g in gens.values()]
    (control,), _ = sample(r, data, p, None, ref, k, decode)
    (ids,), (got,) = sample(r, data, p, plan, gens, k, decode)
    assert ids[:2, 0].tolist() == [12, 13]
    assert torch.equal(ids[2:], control[2:])
    for i, g in gens.items():
        assert torch.equal(g.get_state(), old[i] if i < 2 else ref[i].get_state())
    if k is None:
        assert got is None
        return
    scores = data[:7, 0].log_softmax(-1)
    chosen = scores.gather(1, ids.long())
    assert torch.equal(got.logprobs, torch.cat([chosen, scores.topk(k).values], 1))
    assert torch.equal(got.logprob_token_ids[:, 0], ids[:, 0])
    assert torch.equal(got.selected_token_ranks, (scores >= chosen).sum(1))


@pytest.mark.parametrize(
    "reason",
    [
        "disabled",
        "other_model",
        "policy",
        "mode",
        "processor",
        "user_processor",
        "metadata",
        "sampler",
        "forbidden",
        "mask",
        "dp",
        "structured",
        "spec",
        "multi",
        "penalties",
        "prefill",
        "disabled_device",
        "unmasked",
        "full_vocab",
        "none",
        "mid",
        "zero",
        "top_p",
        "top_k",
        "presence",
        "freq",
        "rep",
    ],
)
def test_guards(reason):
    r = runner()
    m = r.model.model_capabilities
    p = params()
    if reason == "other_model":
        r.model = None
    elif reason == "disabled":
        m["device_seeded_companions"] = False
    elif reason == "mode":
        r.sample_on_device_mode = "decode_only"
    elif reason == "dp":
        r.tt_data_parallel_size = 2
    elif reason == "policy":
        r.seeded_sampling_policy = "host"
    elif reason == "processor":
        r.input_batch.sampling.has_active_logitsprocs = lambda **kw: True
    elif reason == "user_processor":
        r.model_config.logits_processors = ["proc"]
    elif reason == "metadata":
        r.model_config.logprobs_mode = "processed_logprobs"
    elif reason == "sampler":
        r.host_sampler.logprobs_mode = "raw_logits"
    elif reason == "forbidden":
        r.input_batch.sampling.bad_words_token_ids = {0: [[1]]}
    elif reason == "mask":
        r.input_batch.no_allowed_token_ids = False
    elif reason == "spec":
        r._num_speculative_tokens = 1
    elif reason == "multi":
        r._output_tokens_per_step = 2
    elif reason == "penalties":
        m["supports_device_penalties"] = True
    elif reason == "prefill":
        m["device_prefill_min_p"] = False
    elif reason == "disabled_device":
        m["supports_sample_on_device"] = False
    elif reason == "unmasked":
        m["supports_prefill_sampling_mask"] = False
    elif reason == "full_vocab":
        m["device_sampler_full_vocab"] = False
    elif reason == "none":
        p.seed[0] = -1
    elif reason == "zero":
        p.temperature[0] = 0
    elif reason == "top_p":
        p.top_p[0] = 0.8
    elif reason == "top_k":
        p.top_k[0] = 33
    elif reason == "presence":
        p.presence_penalty[0] = 0.1
    elif reason == "freq":
        p.frequency_penalty[0] = -0.3
    elif reason == "rep":
        p.repetition_penalty[0] = 1.1
    intermediate = torch.tensor([reason == "mid"])
    assert selected_plan(r, p, [2], intermediate, reason == "structured", -1) is None


@pytest.mark.parametrize("value", [-1, 37, 38])
def test_reject_unfilled_or_invalid(value):
    r = runner()
    p = params()
    plan = selected_plan(r, p, [4], None, False, -1)
    plan.tokens[0] = value
    with pytest.raises(ValueError, match="invalid device-selected"):
        sample(r, torch.zeros(1, 1, 37), p, plan, {0: torch.Generator()}, None)


def test_all_chosen_logprobs():
    r = runner()
    p = params()
    plan = selected_plan(r, p, [5, 2], None, False, -1)
    plan.tokens[:2] = torch.tensor([14, 8])
    (ids,), (scores,) = sample(
        r,
        torch.randn(2, 1, 37),
        p,
        plan,
        {0: torch.Generator(), 1: torch.Generator()},
        0,
        False,
    )
    assert ids.flatten().tolist() == [14, 8]
    assert scores.logprob_token_ids.flatten().tolist() == [14, 8]


@pytest.mark.parametrize("rows", [(8, 3), (3, 8), (8, 8)])
def test_prefill_builder_and_wire(rows):
    from tests.test_model_runner import VOCAB_SIZE, _prepare
    from tests.test_prefill_sampling_mask import _runner

    r, _ = _runner(True, rows)
    r.vocab_size = VOCAB_SIZE
    r._is_block_output_model = False
    r.model.model_capabilities.update(runner().model.model_capabilities)
    r.model.model_capabilities["supports_original_prompt_lens"] = True
    r.model_config.logprobs_mode = "raw_logprobs"
    r.host_sampler = create_host_sampler()
    r.input_batch.sampling.seed[:2] = torch.tensor([2**61 + 3, 23])
    r.input_batch.sampling.temperature[:2] = 1
    r.input_batch.sampling.top_p[:2] = 1
    r.input_batch.sampling.top_k[:2] = VOCAB_SIZE
    r.input_batch.sampling.num_logprobs[:2] = 3
    r.check_perform_device_sampling = lambda **kw: False
    item = _prepare(r, ("r", rows[0], 0, 0), ("r1", rows[1], 0, 0))
    plan = item.seeded_plan
    assert plan.rows == tuple(i for i, n in enumerate(rows) if n == 8)
    TTModelRunner.submit_prefill(r, item, [2])
    call = r.model.calls[-1]
    assert call["seeded_plan"] is plan
    assert call["original_prompt_lens"] == [8, 8]
    assert "sampling_params" not in call


def test_decode_host_wire_and_reload():
    from tests.test_decode_reload_contract import (
        _submission_input,
        _verifying_controller,
    )

    c, model = _verifying_controller()
    plan = selected_plan(runner(), params(n=1), [2], None, False, -1)
    item = _submission_input(device_sampling=False)
    item.seeded_plan = plan
    item.prompt_lens = None
    c.submit_decode(item, read_from_device=True)
    first = model.calls[-1]
    assert first["seeded_plan"] is plan
    assert first["reload_inputs"] and not first["reload_sampling_params"]
    assert "sampling_params" not in first
    c.submit_decode(
        _submission_input(device_sampling=True, layout_changed=False),
        read_from_device=True,
    )
    second = model.calls[-1]
    assert second["reload_inputs"] and second["reload_sampling_params"]
    assert second["reset_sampling_state"] and "seeded_plan" not in second


@pytest.mark.parametrize("decode", [True, False])
@pytest.mark.parametrize("width", [0, 1, 5])
@pytest.mark.parametrize("seeded", [True, False])
def test_selected_scores(decode, width, seeded):
    r = runner()
    p = params()
    p.temperature[2] = 0
    p.presence_penalty[1] = 1.7
    p.top_k[3] = 4
    plan = selected_plan(r, p, list(range(4)), None, False, -1) if seeded else None
    if plan:
        assert plan.rows == (0,)
        plan.tokens[0] = 17
    explicit = {0: [2, 0, 17], 2: [5], 3: [6, 11]}
    data = torch.randn(4, 1, 37, generator=torch.Generator().manual_seed(33))
    refs = {i: torch.Generator().manual_seed(i + 7) for i in range(4)}
    gens = {i: torch.Generator().manual_seed(i + 7) for i in range(4)}
    (control,), (expected,) = sample(r, data, p, plan, refs, width, decode)
    (ids,), (got,) = sample(r, data, p, plan, gens, width, decode, explicit)
    assert torch.equal(ids, control)
    for i, g in gens.items():
        assert torch.equal(g.get_state(), refs[i].get_state())
    raw = data[:, 0, :].log_softmax(-1)
    assert torch.equal(expected.selected_token_ranks, got.selected_token_ranks)
    for i in range(4):
        wanted = explicit.get(i, expected.logprob_token_ids[i, 1:].tolist())
        want_ids = [ids[i, 0].item(), *wanted]
        assert got.logprob_token_ids[i, : len(want_ids)].tolist() == want_ids
        assert torch.equal(got.logprobs[i, : len(want_ids)], raw[i, want_ids])
        assert torch.isneginf(got.logprobs[i, len(want_ids) :]).all()
