# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A model whose decode returns token ids only, never logits.

Three capabilities serve such a model (a device drafter that answers every
decode step from its own rounds):

- ``spec_ids_carry_penalties``: its device draws apply the presence,
  frequency and repetition penalties, so a penalised request speculates on a
  device-sampled step instead of decoding plainly;
- ``spec_mask_every_step``: a step with a row a device token mask constrains
  is a token-masked ``argmax_ids`` verify even when no row carries a draft,
  instead of an ordinary decode the host would sample;
- ``decode_returns_ids_only``: admission refuses what would make a decode step
  sample on the host, and a host-sampled step that still reaches the runner is
  refused by name before the model is called.
"""

from __future__ import annotations

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from tests.spec.fake_spec_model import FakeSpecModel, make_fake_spec_model
from tests.spec.test_spec_platform_integration import (
    _run_hook,
    _speculative,
    _validate,
)
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.spec_admission import validate_spec_step_capabilities
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    ACCEPT_MODE_FUSED_SAMPLE,
    ACCEPT_MODE_LOGITS,
)

from . import sampled_sync_harness as sync_harness
from . import test_spec_device_mask_runner as mask_runner
from .sampled_target import SampledTarget

# region Penalties: spec_ids_carry_penalties

_DRAWS = {
    "supports_spec_decode": True,
    "spec_requirements": [],
    "supports_sample_on_device": True,
    "spec_ids_are_sampled": True,
}


class _RecordingTarget(SampledTarget):
    """An ``argmax_ids`` plan with narrow decode that records each call."""

    accept_modes = (ACCEPT_MODE_ARGMAX_IDS,)
    supports_narrow_decode = True
    model_capabilities = dict(_DRAWS)

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    def decode_forward(self, tokens, start_pos, spec_mode=None, **kwargs):
        self.calls.append({"spec_mode": spec_mode, **kwargs})
        return super().decode_forward(tokens, start_pos, spec_mode, **kwargs)


def _penalty_target(carries: bool) -> _RecordingTarget:
    caps = {**_DRAWS, "spec_ids_carry_penalties": carries}
    return type("PenaltyTarget", (_RecordingTarget,), {"model_capabilities": caps})()


def _device_sampled_runner(model):
    runner = sync_harness._runner(model)
    runner.sample_on_device_mode = "decode_only"
    runner.check_perform_device_sampling = lambda **_: True
    return runner


_PENALISED = {
    "presence": SamplingParams(temperature=0.0, presence_penalty=0.5),
    "frequency": SamplingParams(temperature=0.0, frequency_penalty=0.25),
    "repetition": SamplingParams(temperature=0.0, repetition_penalty=1.2),
    "sampled": SamplingParams(temperature=1.0, presence_penalty=0.5, seed=3),
}


@pytest.mark.parametrize("case", _PENALISED)
@pytest.mark.parametrize("carries", [True, False])
def test_a_penalised_request_speculates_only_with_the_capability_on_a_device_step(
    case, carries
):
    model = _penalty_target(carries)
    runner = _device_sampled_runner(model)
    sync_harness._add_request(runner, "p", _PENALISED[case])
    assert runner._request_is_speculable("p", device_sampled=True) is carries
    # A host-sampled step's ids are the argmax, which carries no penalty.
    assert runner._request_is_speculable("p", device_sampled=False) is False
    runner._publish_draft("p", [1, 2, 3], device_sampled=True)
    assert ("p" in runner._proposed_draft_token_ids) is carries
    runner._publish_draft("p", [1, 2, 3], device_sampled=False)
    assert "p" not in runner._proposed_draft_token_ids


@pytest.mark.parametrize("carries", [True, False])
def test_a_penalised_verify_samples_on_the_device_with_its_penalties(carries):
    """With the capability the step is a device-sampled ``argmax_ids`` verify
    whose ``sampling_params`` carry the row's penalties and whose
    ``prompt_tokens`` / ``output_tokens`` carry its history; without it the
    step is the ordinary decode."""
    model = _penalty_target(carries)
    runner = _device_sampled_runner(model)
    params = SamplingParams(
        temperature=0.0,
        presence_penalty=0.5,
        frequency_penalty=0.25,
        repetition_penalty=1.2,
    )
    sync_harness._add_request(runner, "p", params)
    model_input = sync_harness._build(runner, "p", drafts={"p": [1, 2, 3]})
    assert model_input.perform_device_sampling
    assert model_input.prompt_tokens is not None
    assert model_input.output_tokens is not None
    if not carries:
        assert model_input.spec_mode is None
        return
    assert model_input.spec_mode == ACCEPT_MODE_ARGMAX_IDS
    assert model_input.num_valid_drafts.tolist()[0] == 3
    TTAsyncDecodeController(runner).submit_decode(model_input, read_from_device=True)
    call = model.calls[-1]
    assert call["spec_mode"] == ACCEPT_MODE_ARGMAX_IDS
    sampling = call["sampling_params"]
    assert sampling.presence_penalty[0] == pytest.approx(0.5)
    assert sampling.frequency_penalty[0] == pytest.approx(0.25)
    assert sampling.repetition_penalty[0] == pytest.approx(1.2)
    assert torch.equal(call["prompt_tokens"], model_input.prompt_tokens)
    assert torch.equal(call["output_tokens"], model_input.output_tokens)


# endregion

# region Token masks on every step: spec_mask_every_step


def _every_step_target(every_step: bool, **capabilities):
    """``FusedMaskedTarget`` (``argmax_ids`` + ``fused_sample``, narrow decode,
    no ``logits``), with or without ``spec_mask_every_step``."""
    caps = {
        **mask_runner.MaskedTarget.model_capabilities,
        "spec_mask_every_step": every_step,
        **capabilities,
    }
    return type(
        "EveryStepTarget",
        (mask_runner.FusedMaskedTarget,),
        {"model_capabilities": caps},
    )()


_MASKED_CASES = ("structured", "allowed", "bad-words")


@pytest.mark.parametrize("case", _MASKED_CASES)
def test_a_draftless_step_with_a_masked_row_is_a_deferred_masked_verify(case):
    """No step carries a draft. Every one is still a token-masked ``argmax_ids``
    verify with deferred sampling and ``num_valid_drafts`` 0, and the output
    is the greedy chain under the control, one token per step."""
    model = _every_step_target(True)
    runner = mask_runner._runner(model)
    params = mask_runner._params(case, temperature=0.0)
    sync_harness._add_request(runner, "c", params)
    model_input = mask_runner._step(runner, "c")
    assert model_input.spec_mode == ACCEPT_MODE_ARGMAX_IDS
    assert model_input.defer_device_sampling
    assert model_input.perform_device_sampling
    assert model_input.spec_token_mask is not None or case == "structured"
    assert int(model_input.num_valid_drafts.sum()) == 0
    while len(sync_harness._output(runner, "c")) < 12:
        mask_runner._step(runner, "c")
    assert sync_harness._output(runner, "c")[:12] == mask_runner._controlled_greedy(
        params, 1, 12
    )
    assert model.plain_calls == 0
    assert model.verify_modes == [ACCEPT_MODE_ARGMAX_IDS] * len(model.masks)
    assert all(sum(valid) == 0 for valid in model.num_valid)


@pytest.mark.parametrize("case", _MASKED_CASES)
def test_without_the_capability_a_draftless_masked_row_decodes_plainly(case):
    model = _every_step_target(False)
    runner = mask_runner._runner(model)
    sync_harness._add_request(runner, "c", mask_runner._params(case, temperature=0.0))
    model_input = mask_runner._step(runner, "c")
    assert model_input.spec_mode is None
    assert not model_input.defer_device_sampling
    assert model.plain_calls == 1 and not model.verify_modes


def test_a_masked_and_a_drafted_row_share_one_masked_verify():
    model = _every_step_target(True)
    runner = mask_runner._runner(model)
    sync_harness._add_request(
        runner, "c", mask_runner._params("structured", temperature=0.0)
    )
    sync_harness._add_request(runner, "g", SamplingParams(temperature=0.0), 21)
    model_input = mask_runner._step(
        runner, "c", "g", drafts={"g": sync_harness._argmax_drafts(runner, "g")}
    )
    assert model_input.spec_mode == ACCEPT_MODE_ARGMAX_IDS
    assert model_input.defer_device_sampling
    assert model_input.num_valid_drafts.tolist()[:2] == [0, 3]
    assert model.plain_calls == 0


def test_a_step_without_a_masked_row_keeps_the_plans_own_shape():
    """Only a row the mask constrains forces the verify: a greedy row alone
    without drafts decodes plainly, and with drafts verifies in the plan's
    ``fused_sample`` mode."""
    model = _every_step_target(True)
    runner = mask_runner._runner(model)
    sync_harness._add_request(runner, "g", SamplingParams(temperature=0.0), 21)
    assert mask_runner._step(runner, "g").spec_mode is None
    drafted = mask_runner._step(
        runner, "g", drafts={"g": sync_harness._argmax_drafts(runner, "g")}
    )
    assert drafted.spec_mode == ACCEPT_MODE_FUSED_SAMPLE


def test_a_row_the_mask_cannot_certify_still_makes_the_step_plain():
    """A penalised neighbour (no ``spec_ids_carry_penalties``) is not in the
    draws, so the step stays the ordinary decode: admission refuses that
    pairing on a model that also declares ``decode_returns_ids_only``."""
    model = _every_step_target(True)
    runner = mask_runner._runner(model)
    sync_harness._add_request(
        runner, "c", mask_runner._params("allowed", temperature=0.0)
    )
    sync_harness._add_request(
        runner, "p", SamplingParams(temperature=0.0, presence_penalty=0.5), 21
    )
    assert mask_runner._step(runner, "c", "p").spec_mode is None
    assert model.plain_calls == 1


# endregion

# region The runtime guard: decode_returns_ids_only


def test_a_host_sampled_decode_is_refused_by_name_on_an_ids_only_model():
    """Without ``spec_mask_every_step`` the draftless structured step would be
    a host-sampled ordinary decode, which this model cannot answer."""
    model = _every_step_target(False, decode_returns_ids_only=True)
    runner = mask_runner._runner(model)
    sync_harness._add_request(
        runner, "c", mask_runner._params("structured", temperature=0.0)
    )
    with pytest.raises(RuntimeError, match="decode_returns_ids_only") as excinfo:
        sync_harness._build(runner, "c")
    assert "'c'" in str(excinfo.value) and "structured_outputs" in str(excinfo.value)
    assert model.plain_calls == 0


def test_an_ids_only_model_with_masks_on_every_step_is_never_sent_host_sampling():
    model = _every_step_target(True, decode_returns_ids_only=True)
    runner = mask_runner._runner(model)
    params = mask_runner._params("structured", temperature=0.0)
    sync_harness._add_request(runner, "c", params)
    while len(sync_harness._output(runner, "c")) < 6:
        mask_runner._step(runner, "c")
    assert sync_harness._output(runner, "c")[:6] == mask_runner._controlled_greedy(
        params, 1, 6
    )
    assert model.plain_calls == 0


# endregion

# region Admission

_MASK_LAUNCH = {
    **FakeSpecModel.model_capabilities,
    "supports_sample_on_device": True,
    "spec_ids_are_sampled": True,
    "supports_spec_device_mask": True,
}


def _launch(
    monkeypatch,
    vllm_config,
    *,
    modes=("argmax_ids",),
    mode="decode_only",
    **capabilities,
):
    if mode is not None:
        vllm_config.additional_config["tt"] = {"sample_on_device_mode": mode}
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        supports_narrow_decode=True,
        accept_modes=modes,
        model_capabilities={**_MASK_LAUNCH, **capabilities},
    )
    _run_hook(monkeypatch, _speculative(vllm_config), model)


def _refused(params, *fields):
    with pytest.raises(VLLMValidationError) as excinfo:
        _validate(params)
    message = str(excinfo.value)
    assert "decode_returns_ids_only" in message
    for field in fields:
        assert field in message
    return message


_GRAMMAR = StructuredOutputsParams(regex="[a-z]+")


def test_an_ids_only_model_without_masks_on_every_step_refuses_token_controls(
    monkeypatch, vllm_config
):
    _launch(monkeypatch, vllm_config, decode_returns_ids_only=True)
    _validate(SamplingParams(temperature=0.0))
    _validate(SamplingParams(temperature=1.0))
    _refused(
        SamplingParams(temperature=0.0, structured_outputs=_GRAMMAR),
        "structured_outputs",
    )
    _refused(
        SamplingParams(temperature=0.0, allowed_token_ids=[1, 2]), "allowed_token_ids"
    )
    _refused(SamplingParams(temperature=0.0, bad_words=["no"]), "bad_words")
    _refused(SamplingParams(temperature=0.0, min_tokens=3), "min_tokens")


@pytest.mark.parametrize(
    "controls",
    [
        {"structured_outputs": _GRAMMAR},
        {"allowed_token_ids": [1, 2]},
        {"bad_words": ["no"]},
        {"min_tokens": 3},
        {"bad_words": ["no"], "min_tokens": 3},
    ],
    ids=["structured", "allowed", "bad-words", "min-tokens", "bad-words-min-tokens"],
)
def test_masks_on_every_step_admit_each_token_control(
    monkeypatch, vllm_config, controls
):
    _launch(
        monkeypatch,
        vllm_config,
        decode_returns_ids_only=True,
        spec_mask_every_step=True,
    )
    _validate(SamplingParams(temperature=0.0, **controls))
    _validate(SamplingParams(temperature=0.7, **controls))


@pytest.mark.parametrize(
    "controls, fields",
    [
        (
            {"structured_outputs": _GRAMMAR, "allowed_token_ids": [1]},
            ("structured_outputs", "allowed_token_ids"),
        ),
        (
            {"structured_outputs": _GRAMMAR, "bad_words": ["no"]},
            ("structured_outputs", "bad_words"),
        ),
        (
            {"structured_outputs": _GRAMMAR, "min_tokens": 2},
            ("structured_outputs", "min_tokens"),
        ),
        ({"allowed_token_ids": [1], "min_tokens": 2}, ("allowed_token_ids",)),
        ({"allowed_token_ids": [1], "bad_words": ["no"]}, ("allowed_token_ids",)),
        ({"logprobs": 1}, ("logprobs",)),
        ({"presence_penalty": 0.5}, ("presence_penalty",)),
        ({"repetition_penalty": 1.1}, ("repetition_penalty",)),
    ],
    ids=[
        "grammar-allowlist",
        "grammar-bad-words",
        "grammar-min-tokens",
        "allowlist-min-tokens",
        "allowlist-bad-words",
        "logprobs",
        "presence",
        "repetition",
    ],
)
def test_masks_on_every_step_refuse_what_the_mask_cannot_certify(
    monkeypatch, vllm_config, controls, fields
):
    """A combination whose mask may allow no token, logprobs, and a penalty
    the draws do not carry would each turn a step into a host-sampled
    ordinary decode."""
    _launch(
        monkeypatch,
        vllm_config,
        decode_returns_ids_only=True,
        spec_mask_every_step=True,
    )
    with pytest.raises(VLLMValidationError) as excinfo:
        _validate(SamplingParams(temperature=0.0, **controls))
    for field in fields:
        assert field in str(excinfo.value)


def test_penalties_are_admitted_when_the_draws_carry_them(monkeypatch, vllm_config):
    _launch(
        monkeypatch,
        vllm_config,
        decode_returns_ids_only=True,
        spec_mask_every_step=True,
        spec_ids_carry_penalties=True,
    )
    _validate(
        SamplingParams(
            temperature=1.0,
            presence_penalty=0.5,
            frequency_penalty=0.2,
            repetition_penalty=1.1,
        )
    )
    _validate(SamplingParams(temperature=0.0, presence_penalty=0.5, min_tokens=2))


def test_an_unservable_top_k_is_refused_on_an_ids_only_model(monkeypatch, vllm_config):
    _launch(monkeypatch, vllm_config, decode_returns_ids_only=True, max_device_top_k=32)
    _validate(SamplingParams(temperature=0.0))
    _validate(SamplingParams(temperature=1.0, top_k=20))
    _refused(SamplingParams(temperature=1.0), "top_k")
    _refused(SamplingParams(temperature=1.0, top_k=64), "top_k")


def test_a_model_returning_logits_keeps_its_admission(monkeypatch, vllm_config):
    """``spec_mask_every_step`` alone, without ``decode_returns_ids_only``,
    refuses nothing new: the host can still sample such a model's steps."""
    _launch(monkeypatch, vllm_config, spec_mask_every_step=True)
    _validate(
        SamplingParams(
            temperature=0.0,
            structured_outputs=_GRAMMAR,
            allowed_token_ids=[1],
            presence_penalty=0.5,
        )
    )
    _validate(SamplingParams(temperature=1.0))


@pytest.mark.parametrize(
    "launch, error",
    [
        ({"mode": None}, "sample_on_device_mode"),
        (
            {"modes": (ACCEPT_MODE_ARGMAX_IDS, ACCEPT_MODE_LOGITS)},
            "'logits' accept mode",
        ),
    ],
    ids=["host-sampled-launch", "logits-plan"],
)
def test_an_ids_only_model_refuses_a_launch_that_samples_on_the_host(
    monkeypatch, vllm_config, launch, error
):
    with pytest.raises(ValueError, match=error):
        _launch(monkeypatch, vllm_config, decode_returns_ids_only=True, **launch)


@pytest.mark.parametrize(
    "capabilities, error",
    [
        ({"spec_mask_every_step": "yes"}, "is a bool"),
        ({"spec_ids_carry_penalties": True}, "spec_ids_are_sampled"),
        (
            {"spec_ids_are_sampled": True, "spec_mask_every_step": True},
            "supports_spec_device_mask",
        ),
        ({"decode_returns_ids_only": True}, "supports_sample_on_device"),
    ],
    ids=[
        "not-a-bool",
        "penalties-without-draws",
        "every-step-without-mask",
        "ids-only-without-device-sampling",
    ],
)
def test_each_capability_is_a_bool_with_its_prerequisite(capabilities, error):
    with pytest.raises(ValueError, match=error):
        validate_spec_step_capabilities(capabilities, "M")


def test_absent_capabilities_default_false():
    assert validate_spec_step_capabilities({}, "M") == {
        "spec_ids_carry_penalties": False,
        "spec_mask_every_step": False,
        "decode_returns_ids_only": False,
    }


# endregion
