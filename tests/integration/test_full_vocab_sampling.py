# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Exercise wide sampling through the runner's ordinary model interface."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import SchedulerOutput

from tests.support.front_packed import (
    PROMPT_LEN,
    VOCAB_SIZE,
    front_packed_runner,
    new_request,
    step,
)
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.model_input import (
    TTMinPSamplingParams,
    TTSamplingParams,
    slice_tt_sampling_params,
)
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.sample.logits_processor import build_logitsprocs


@pytest.fixture
def runner() -> SimpleNamespace:
    """Run real sampling decisions with a recording adapter and four slots."""
    tokens = torch.zeros((4, 1), dtype=torch.int32)
    model = SimpleNamespace(
        model_capabilities={
            "supports_sample_on_device": True,
            "supports_async_decode": True,
        },
        decode_input_update_contract=1,
        prefill_forward=Mock(),
        decode_forward=Mock(return_value=tokens),
        sample_deferred_decode=Mock(return_value=tokens),
    )
    runner = front_packed_runner(model)
    runner.sample_on_device_mode = "all"
    runner.seeded_sampling_policy = "auto"
    runner.num_devices = 2
    runner.supports_device_grammar = False
    runner.trace_mode = "all"
    runner.enable_model_warmup = True
    runner.async_decode_scheduling = True
    runner.async_decode = TTAsyncDecodeController(runner)
    runner.input_batch.sampling.logitsprocs = build_logitsprocs(runner.vllm_config)
    for name in (
        "check_perform_device_sampling",
        "_sampling_params_for_padded_decode",
        "note_decode_layout_consumed",
    ):
        setattr(runner, name, getattr(TTModelRunner, name).__get__(runner))
    return runner


@pytest.mark.parametrize("trace_mode", ["none", "decode_only", "all"])
def test_prefill_warmup_survives_until_first_request(
    runner: SimpleNamespace, trace_mode: str
) -> None:
    """Only reopen prefill warmup when the runner will capture prefill."""
    runner.trace_mode = trace_mode
    runner.max_num_blocks_per_req = 4
    runner.tt_max_batch_size = runner.input_batch.max_num_reqs
    model = runner.model
    model.already_warmed_up_prefill = False
    model.warmup_model_decode = Mock()
    passes: list[bool] = []

    def warmup(*, enable_trace: bool, **kwargs: object) -> None:
        """Record the passes a generator would actually execute."""
        if not model.already_warmed_up_prefill:
            passes.append(enable_trace)
            model.already_warmed_up_prefill = True

    model.warmup_model_prefill = warmup
    TTModelRunner.warmup_model(runner)
    assert model.already_warmed_up_prefill
    assert passes == ([False, True] if trace_mode == "all" else [False])


def _admit(runner: SimpleNamespace, *params: SamplingParams) -> SchedulerOutput:
    """Admit requests to the persistent batch and return their prefill step."""
    requests = [new_request(str(index)) for index in range(len(params))]
    for request, sampling in zip(requests, params, strict=True):
        request.sampling_params = sampling
    prefill = step(new=requests, scheduled={r.req_id: PROMPT_LEN for r in requests})
    runner._update_states(prefill)
    return prefill


def test_controls_follow_prefill_compaction_and_steady_decode(
    runner: SimpleNamespace,
) -> None:
    """Send normalized controls to the model and reuse resident inputs on replay."""
    prefill = _admit(
        runner,
        SamplingParams(top_k=-1, top_p=0.9, temperature=0.6),
        SamplingParams(top_k=1, top_p=0.8),
        SamplingParams(top_k=40, top_p=0.7, temperature=1.2),
    )
    prompt = runner._prepare_model_inputs(prefill, None)
    assert prompt.perform_device_sampling
    runner.submit_prefill(prompt, [3])
    params = runner.model.prefill_forward.call_args.kwargs["sampling_params"]
    assert params.top_k == [VOCAB_SIZE, 1, 40]
    assert params.top_p == pytest.approx([0.9, 0, 0.7])
    assert params.temperature == pytest.approx([0.6, 1, 1.2])

    decode = step(scheduled={"0": 1, "1": 1, "2": 1})
    model_input = runner._prepare_model_inputs(decode, None)
    assert model_input.perform_device_sampling
    runner.async_decode.submit_decode(model_input, read_from_device=True)
    params = runner.model.decode_forward.call_args.kwargs["sampling_params"]
    assert type(params) is TTSamplingParams
    assert params.top_k == [VOCAB_SIZE, 1, 40, 1]
    assert params.top_p == pytest.approx([0.9, 0, 0.7, 1])
    assert params.temperature == pytest.approx([0.6, 1, 1.2, 0])
    assert runner.async_decode.can_attempt_steady_decode_from_scheduler(decode)
    steady = runner._prepare_model_inputs(decode, None)
    assert runner.async_decode.can_use_steady_decode_fast_path(steady)
    runner.async_decode.submit_decode(steady, read_from_device=True)

    compact = step(finished=["0"], scheduled={"1": 1, "2": 1})
    runner._update_states(compact)
    moved = runner._prepare_model_inputs(compact, None)
    runner.async_decode.submit_decode(moved, read_from_device=True)
    params = runner.model.decode_forward.call_args.kwargs["sampling_params"]
    assert params.top_k == [40, 1, 1, 1]
    assert params.top_p == pytest.approx([0.7, 0, 1, 1])
    assert params.temperature == pytest.approx([1.2, 1, 0, 0])
    calls = runner.model.decode_forward.call_args_list
    for command in ("reload_inputs", "reload_sampling_params", "reset_sampling_state"):
        assert [call.kwargs[command] for call in calls] == [True, False, True]


@pytest.mark.parametrize("async_decode", [False, True])
@pytest.mark.parametrize(
    "mode, limit, device",
    [(None, None, False), ("decode_only", 32, False), ("decode_only", None, True)],
)
def test_mixed_decode_sampling(
    runner: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    mode: str | None,
    limit: int | None,
    device: bool,
    async_decode: bool,
) -> None:
    """Keep distinct top_k and min_p values in the same scheduled decode."""
    monkeypatch.setattr("vllm_tt_plugin.input_batch._metal_sampling_fields", {"min_p"})
    runner.input_batch.vocab_size = 256
    runner.sample_on_device_mode = mode
    runner.async_decode_scheduling = async_decode
    caps = runner.model.model_capabilities
    caps["supports_async_decode"] = async_decode
    if limit is not None:
        caps["max_device_top_k"] = limit
    prefill = _admit(
        runner,
        SamplingParams(top_k=32),
        SamplingParams(top_k=100, min_p=0.05),
        SamplingParams(top_k=0),
    )
    assert not runner._prepare_model_inputs(prefill, None).perform_device_sampling
    decode = step(scheduled={"0": 1, "1": 1, "2": 1})
    inputs = runner._prepare_model_inputs(decode, None)
    assert inputs.perform_device_sampling is device
    if device:
        runner.async_decode.submit_decode(inputs, read_from_device=True)
        params = runner.model.decode_forward.call_args.kwargs["sampling_params"]
        assert params.top_k == [32, 100, 256, 1]
        assert params.min_p == pytest.approx([0, 0.05, 0, 0])


@pytest.mark.parametrize("top_k", [1, 32, 64, 65, -1])
@pytest.mark.parametrize("threshold", [0.05, 1.0])
def test_decode_min_p_compacts_and_clears(
    runner: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    top_k: int,
    threshold: float,
) -> None:
    """Move a threshold to a new slot, then remove it on a live decode."""
    monkeypatch.setattr("vllm_tt_plugin.input_batch._metal_sampling_fields", {"min_p"})
    runner.input_batch.vocab_size = 256
    prefill = _admit(
        runner,
        SamplingParams(top_k=32),
        SamplingParams(top_k=5),
        SamplingParams(top_k=top_k, min_p=threshold, top_p=0.9, seed=7),
    )
    assert not runner._prepare_model_inputs(prefill, None).perform_device_sampling
    for finished, live, expected in [
        ([], ["0", "1", "2"], [0, 0, threshold, 0]),
        (["0"], ["1", "2"], [threshold, 0, 0, 0]),
        (["2"], ["1"], None),
    ]:
        decode = step(finished=finished, scheduled={r: 1 for r in live})
        runner._update_states(decode)
        inputs = runner._prepare_model_inputs(decode, None)
        assert inputs.perform_device_sampling
        runner.async_decode.submit_decode(inputs, read_from_device=True)
        args = runner.model.decode_forward.call_args.kwargs
        assert args["reload_sampling_params"]
        params = args["sampling_params"]
        if expected is None:
            assert params.min_p is None
        else:
            assert params.min_p == pytest.approx(expected)


@pytest.mark.parametrize(
    "reason", ["legacy", "bounded", "bias", "seed", "allowlist", "named"]
)
def test_min_p_keeps_host_filters(
    runner: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """One unsupported control keeps all rows on CPU, including the min_p processor."""
    monkeypatch.setattr(
        "vllm_tt_plugin.input_batch._metal_sampling_fields",
        set() if reason == "legacy" else {"min_p"},
    )
    if reason == "bounded":
        runner.model.model_capabilities["max_device_top_k"] = 32
    if reason == "seed":
        runner.seeded_sampling_policy = "host"
    other = {
        "bias": dict(logit_bias={1: 0.3}),
        "seed": dict(seed=7),
        "allowlist": dict(allowed_token_ids=[1]),
        "named": dict(logprob_token_ids=[3]),
    }
    _admit(
        runner,
        SamplingParams(top_k=32, min_p=0.1),
        SamplingParams(top_k=32, **other.get(reason, {})),
    )
    assert not runner.check_perform_device_sampling(True, False)
    assert runner.input_batch.sampling.has_active_logitsprocs(rows=[0])


def test_padded_decode_omits_unselected_min_p(
    runner: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exclude a resident threshold when selecting and padding a different row."""
    monkeypatch.setattr("vllm_tt_plugin.input_batch._metal_sampling_fields", {"min_p"})
    _admit(runner, SamplingParams(min_p=0.05), SamplingParams(top_k=32))
    params = runner._sampling_params_for_padded_decode(
        runner.input_batch.sampling, [1], 4
    )
    assert type(params) is TTSamplingParams
    assert params.top_k.tolist() == [32, 1, 1, 1]


def test_wide_rows_keep_their_controls_when_sliced(runner: SimpleNamespace) -> None:
    """Select noncontiguous rows in the order the adapter consumes them."""
    _admit(
        runner,
        SamplingParams(top_k=33),
        SamplingParams(top_k=2),
        SamplingParams(top_k=-1, top_p=0.7, seed=3),
    )
    model_input = runner._prepare_model_inputs(
        step(scheduled={"0": 1, "1": 1, "2": 1}), None
    )
    params = slice_tt_sampling_params(
        model_input.tt_sampling_params, torch.tensor([2, 0])
    )
    assert params.top_k.tolist() == [VOCAB_SIZE, 33]
    assert params.top_p.tolist() == pytest.approx([0.7, 1])
    assert params.seed[0] == 3


@pytest.mark.parametrize("top_k", [33, 40, -1, VOCAB_SIZE])
def test_bounded_adapter_retains_host_fallback(
    runner: SimpleNamespace, top_k: int
) -> None:
    """A wide companion alone sends both phases to the host for a bounded adapter."""
    runner.model.model_capabilities["max_device_top_k"] = 32
    prefill = _admit(runner, SamplingParams(top_k=32), SamplingParams(top_k=top_k))
    assert not runner._prepare_model_inputs(prefill, None).perform_device_sampling
    decode = step(scheduled={"0": 1, "1": 1})
    assert not runner._prepare_model_inputs(decode, None).perform_device_sampling
    remaining = step(finished=["1"], scheduled={"0": 1})
    runner._update_states(remaining)
    assert runner._prepare_model_inputs(remaining, None).perform_device_sampling


@pytest.mark.parametrize(
    ("controls", "device"),
    [
        pytest.param(dict(seed=0), True, id="seeded-device"),
        pytest.param(dict(frequency_penalty=0.2), True, id="device-penalty"),
        pytest.param(
            dict(seed=17, min_p=0.1, logit_bias={1: 1.0}), False, id="seeded-min-p-bias"
        ),
        pytest.param(dict(logprobs=0), False, id="sampled-logprob"),
        pytest.param(dict(logprob_token_ids=[3]), False, id="named-logprob"),
        pytest.param(dict(logit_bias={1: 0.3}), False, id="logit-bias"),
        pytest.param(dict(allowed_token_ids=[1]), False, id="allowlist"),
        pytest.param(dict(min_tokens=2, stop_token_ids=[5]), False, id="min-tokens"),
    ],
)
def test_wide_requests_respect_other_controls(
    runner: SimpleNamespace, controls: dict[str, object], device: bool
) -> None:
    """Preserve seed, penalty and host-only processor rules without a k bound."""
    prefill = _admit(
        runner, SamplingParams(top_k=40, **controls), SamplingParams(top_k=5)
    )
    prompt = runner._prepare_model_inputs(prefill, None)
    assert prompt.perform_device_sampling is device
    decode = step(scheduled={"0": 1, "1": 1})
    model_input = runner._prepare_model_inputs(decode, None)
    assert model_input.perform_device_sampling is device
    if device:
        runner.submit_prefill(prompt, [2])
        runner.async_decode.submit_decode(model_input, read_from_device=True)
        for forward in (runner.model.prefill_forward, runner.model.decode_forward):
            params = forward.call_args.kwargs["sampling_params"]
            assert params.top_k[:2] == [40, 5]
            assert params.seed[:2] == [controls.get("seed"), None]
            assert params.frequency_penalty[:2] == pytest.approx(
                [controls.get("frequency_penalty", 0), 0]
            )
    remaining = step(finished=["0"], scheduled={"1": 1})
    runner._update_states(remaining)
    resumed = runner._prepare_model_inputs(remaining, None)
    assert resumed.perform_device_sampling
    assert resumed.tt_sampling_params.top_k.tolist() == [5, 1, 1, 1]


def test_decode_only_and_host_seed_policy(runner: SimpleNamespace) -> None:
    """Respect explicit operator choices even on an unbounded sampler."""
    runner.sample_on_device_mode = "decode_only"
    runner.seeded_sampling_policy = "host"
    prefill = _admit(runner, SamplingParams(top_k=40), SamplingParams(top_k=40, seed=0))
    assert not runner._prepare_model_inputs(prefill, None).perform_device_sampling
    decode = step(scheduled={"0": 1, "1": 1})
    assert not runner._prepare_model_inputs(decode, None).perform_device_sampling
    remaining = step(finished=["1"], scheduled={"0": 1})
    runner._update_states(remaining)
    assert runner._prepare_model_inputs(remaining, None).perform_device_sampling


@pytest.mark.parametrize("min_p", [0.0, 0.05])
def test_wide_structured_decode_defers_sampling(
    runner: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, min_p: float
) -> None:
    """Retain top_k, top_p and min_p until the request's grammar mask arrives."""
    monkeypatch.setattr("vllm_tt_plugin.input_batch._metal_sampling_fields", {"min_p"})
    runner.supports_device_grammar = True
    prefill = _admit(
        runner,
        SamplingParams(
            top_k=40,
            top_p=0.8,
            min_p=min_p,
            structured_outputs=StructuredOutputsParams(json_object=True),
        ),
    )
    assert not runner._prepare_model_inputs(prefill, None).perform_device_sampling
    decode = runner._prepare_model_inputs(step(scheduled={"0": 1}), None)
    assert decode.perform_device_sampling and decode.defer_device_sampling
    submission = runner.async_decode.submit_decode(decode, read_from_device=False)
    assert "sampling_params" not in runner.model.decode_forward.call_args.kwargs
    mask = torch.full((4, VOCAB_SIZE // 32), -1, dtype=torch.int32)
    runner.async_decode.complete_deferred_device_sampling(
        submission, replace(decode, grammar_bitmask=[mask])
    )
    kwargs = runner.model.sample_deferred_decode.call_args.kwargs
    assert kwargs["grammar_bitmask"] is mask
    assert kwargs["sampling_params"].top_k == [40, 1, 1, 1]
    assert kwargs["sampling_params"].top_p == pytest.approx([0.8, 1, 1, 1])
    params = kwargs["sampling_params"]
    if min_p:
        assert isinstance(params, TTMinPSamplingParams)
        assert params.min_p == pytest.approx([min_p, 0, 0, 0])
    else:
        assert type(params) is TTSamplingParams
