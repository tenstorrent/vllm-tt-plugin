# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""``logit_bias`` and ``min_p`` on a speculating launch that declares them.

vLLM refuses both whenever speculation is configured. A model declaring
``spec_serves_logit_bias_min_p`` has them admitted, offered no drafts, and
decoded by ordinary steps through vLLM's own logits processors. The reference
arm is a runner that does not speculate, with those same processors.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

# vLLM first: see test_spec_platform_integration.py.
import vllm  # noqa: F401
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from tests.spec.fake_spec_model import FakeSpecModel, make_fake_spec_model
from vllm_tt_plugin.async_decode import TTAsyncDecodeController
from vllm_tt_plugin.config import get_tt_spec_serves_logit_bias_min_p
from vllm_tt_plugin.input_batch import InputBatch
from vllm_tt_plugin.model_runner import _build_host_logitsprocs

from . import sampled_sync_harness as harness
from .sampled_target import SAMPLED_VOCAB_SIZE, sampled_target, support
from .test_spec_platform_integration import _run_hook, _speculative

GREEDY = harness.GREEDY
FLOOR = -20.0

# region Admission


def _launch(monkeypatch, vllm_config, *, narrow=True, declared=True):
    capabilities = dict(FakeSpecModel.model_capabilities)
    if declared is not None:
        capabilities["spec_serves_logit_bias_min_p"] = declared
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        supports_narrow_decode=narrow,
        model_capabilities=capabilities,
    )
    _run_hook(monkeypatch, _speculative(vllm_config), model)
    return vllm_config


def _admit(vllm_config, params):
    """The two checks one request passes: vLLM's own, then the platform's."""
    from vllm_tt_plugin.platform import TTPlatform

    params._validate_spec_decode(vllm_config.speculative_config)
    TTPlatform.validate_request({"prompt_token_ids": [1, 2, 3]}, params)


REQUESTS = [
    {"temperature": 0.0, "logit_bias": {3: -100}},
    {"temperature": 1.0, "min_p": 0.2},
    {"temperature": 1.0, "min_p": 0.2, "logit_bias": {3: 1.0}, "logprobs": 1},
]
REQUEST_IDS = ["logit_bias", "min_p", "both"]


@pytest.mark.parametrize("kwargs", REQUESTS, ids=REQUEST_IDS)
def test_a_declaring_model_admits_them(monkeypatch, vllm_config, kwargs):
    _launch(monkeypatch, vllm_config)
    params = SamplingParams(**kwargs)
    _admit(vllm_config, params)
    # The neutral values vLLM's check saw were a copy's.
    assert params.min_p == kwargs.get("min_p", 0.0)
    assert params.logit_bias == kwargs.get("logit_bias")


@pytest.mark.parametrize("kwargs", REQUESTS, ids=REQUEST_IDS)
@pytest.mark.parametrize(
    "launch",
    [{"declared": None}, {"declared": False}, {"narrow": False}],
    ids=["undeclared", "declared-false", "every-step-verifies"],
)
def test_they_stay_refused_elsewhere(monkeypatch, vllm_config, kwargs, launch):
    """Without the declaration, or without an ordinary decode to serve them."""
    _launch(monkeypatch, vllm_config, **launch)
    assert get_tt_spec_serves_logit_bias_min_p(vllm_config) is False
    with pytest.raises(VLLMValidationError, match="logit_bias"):
        _admit(vllm_config, SamplingParams(**kwargs))


def test_another_engine_in_the_process_keeps_vllms_check(monkeypatch, vllm_config):
    """The wrapper is process-wide; what it admits is the requesting engine's."""
    from vllm_tt_plugin import platform

    _launch(monkeypatch, vllm_config)
    token = platform._tt_request_vllm_config.set(SimpleNamespace(additional_config={}))
    try:
        with pytest.raises(VLLMValidationError):
            SamplingParams(min_p=0.2)._validate_spec_decode(object())
    finally:
        platform._tt_request_vllm_config.reset(token)


def test_whatever_else_vllm_refuses_stays_refused(monkeypatch, vllm_config):
    """A later vLLM may check more here; only these two are taken out."""

    def upstream(self, speculative_config):
        if self.min_p or self.logit_bias or self.ignore_eos:
            raise VLLMValidationError("refused")

    monkeypatch.setattr(SamplingParams, "_validate_spec_decode", upstream)
    _launch(monkeypatch, vllm_config)
    SamplingParams(min_p=0.2, logit_bias={3: 1.0})._validate_spec_decode(object())
    with pytest.raises(VLLMValidationError):
        SamplingParams(min_p=0.2, ignore_eos=True)._validate_spec_decode(object())


def test_the_declaration_must_be_a_boolean(monkeypatch, vllm_config):
    with pytest.raises(ValueError, match="spec_serves_logit_bias_min_p"):
        _launch(monkeypatch, vllm_config, declared="yes")


# endregion Admission

# region Decoding


class _FiniteTarget(sampled_target(supports_narrow_decode=True)):
    """``SampledTarget`` with a floor instead of -inf, so a bias can lift a token."""

    def decode_forward(self, *args, **kwargs):
        out = super().decode_forward(*args, **kwargs)
        logits = out if kwargs.get("spec_mode") is None else out.logits
        if logits is not None:
            logits.clamp_(min=FLOOR)
        return out


def _runner(speculating=True):
    """A runner with the logits processors its launch builds."""
    runner = harness._runner(_FiniteTarget(), harness.DRAFT_LEN if speculating else 0)
    config = runner.vllm_config
    config.speculative_config = object() if speculating else None
    config.additional_config = {"_tt_spec_serves_logit_bias_min_p": speculating}
    runner._spec_serves_logit_bias_min_p = speculating
    runner.input_batch = InputBatch(
        max_num_reqs=harness.MAX_NUM_REQS,
        max_model_len=harness.MAX_MODEL_LEN,
        max_num_batched_tokens=harness.MAX_MODEL_LEN,
        vocab_size=SAMPLED_VOCAB_SIZE,
        block_sizes=[harness.BLOCK_SIZE],
        logitsprocs=_build_host_logitsprocs(config, ()),
    )
    return runner


def _step(runner, *req_ids, drafts=None):
    # The runner's state update does this before every step.
    runner.input_batch.refresh_logitsprocs()
    return harness._step(runner, *req_ids, drafts=drafts)


def _alone(params, count, first_token=1, speculating=False):
    runner = _runner(speculating)
    harness._add_request(runner, "r", params, first_token)
    while len(harness._output(runner, "r")) < count:
        _step(runner, "r")
    return harness._output(runner, "r")[:count]


@pytest.mark.parametrize(
    "params, speculable",
    [
        (SamplingParams(temperature=0.0, logit_bias={3: 1.0}), False),
        (SamplingParams(temperature=1.0, min_p=0.1), False),
        (SamplingParams(temperature=1.0), True),
        # vLLM resets min_p on a greedy request: nothing is left to apply.
        (SamplingParams(temperature=0.0, min_p=0.1), True),
        (SamplingParams(temperature=0.0, logit_bias={}), True),
    ],
)
def test_only_such_a_request_is_offered_no_drafts(params, speculable):
    runner = _runner()
    harness._add_request(runner, "r", params)
    for device_sampled in (False, True):
        assert runner._request_is_speculable("r", device_sampled) is speculable
        runner._publish_draft("r", [1, 2], device_sampled)
        assert ("r" in runner._proposed_draft_token_ids) is speculable


def test_the_async_preflight_expects_no_verify_with_such_a_row():
    """Its neighbor's retained proposal is dropped, so nothing needs a drain."""
    runner = _runner()
    harness._add_request(runner, "g", GREEDY, first_token=1)
    runner._pending_async_steps = [object()]
    runner._publish_draft("g", [1, 2], True)
    scheduled = SimpleNamespace(
        num_scheduled_tokens={"g": 1}, scheduled_spec_decode_tokens={}
    )
    controller = TTAsyncDecodeController(runner)
    assert controller._next_step_verifies(scheduled) is True

    params = SamplingParams(temperature=0.0, logit_bias={3: 1.0})
    harness._add_request(runner, "b", params, first_token=9)
    scheduled.num_scheduled_tokens["b"] = 1
    assert controller._next_step_verifies(scheduled) is False


def test_minus_100_on_the_argmax_changes_the_greedy_token():
    runner = _runner()
    argmax, second = support(5, harness.PROMPT_LEN - 1)[:2]
    params = SamplingParams(temperature=0.0, logit_bias={argmax: -100})
    harness._add_request(runner, "r", params, first_token=2)
    assert harness._tail(runner, "r") == (5, harness.PROMPT_LEN - 1)
    assert _step(runner, "r") == {"r": [second]}


def test_plus_100_forces_its_token_on_every_step():
    params = SamplingParams(temperature=1.0, logit_bias={17: 100}, ignore_eos=True)
    assert _alone(params, 12, speculating=True) == [17] * 12


def test_min_p_never_yields_a_token_below_its_threshold():
    """0.6 of the largest probability keeps 0.4 and 0.3, and drops 0.2 and 0.1."""
    params = SamplingParams(temperature=1.0, min_p=0.6, seed=7, ignore_eos=True)
    runner = _runner()
    harness._add_request(runner, "r", params)
    tail = harness._tail(runner, "r")
    while len(harness._output(runner, "r")) < 100:
        _step(runner, "r")
    ranks = harness._assert_in_support(tail, harness._output(runner, "r"))
    assert set(ranks) == {0, 1}


SERVED = {
    "logit_bias": {"temperature": 0.0, "logit_bias": {3: 5.0, 9: -100}},
    "min_p": {"temperature": 1.0, "min_p": 0.3, "seed": 5},
    "with-penalties": {
        "temperature": 0.9,
        "logit_bias": {3: 18.0},
        "min_p": 0.05,
        "seed": 6,
        "repetition_penalty": 1.2,
        "presence_penalty": 0.4,
    },
    "with-min-tokens": {
        "temperature": 0.0,
        "logit_bias": {4: 100},
        "min_tokens": 5,
        "stop_token_ids": [4],
    },
}


@pytest.mark.parametrize("name", list(SERVED))
def test_every_row_reads_as_on_a_launch_without_speculation(name):
    """The request, a greedy and a seeded neighbor, whose drafts are all right.

    The greedy neighbor speculates before the request joins, so its last commit
    is still unresolved then, and again once the request has left.
    """
    params = SamplingParams(ignore_eos=True, **SERVED[name])
    seeded = SamplingParams(temperature=1.0, seed=11, ignore_eos=True)
    runner = _runner()
    model = runner.model
    harness._add_request(runner, "g", GREEDY, first_token=21)
    _step(runner, "g", drafts={"g": harness._argmax_drafts(runner, "g")})
    assert len(harness._output(runner, "g")) == harness.DRAFT_LEN + 1
    verifies = len(model.verify_modes)

    harness._add_request(runner, "r", params, first_token=1)
    harness._add_request(runner, "s", seeded, first_token=9)
    for _ in range(16):
        drafts = {"g": harness._argmax_drafts(runner, "g")}
        committed = _step(runner, "g", "r", "s", drafts=drafts)
        assert {len(ids) for ids in committed.values()} == {1}
    assert len(model.verify_modes) == verifies

    assert harness._output(runner, "r") == _alone(params, 16)
    unbiased = {**SERVED[name], "logit_bias": None, "min_p": 0.0}
    without = SamplingParams(ignore_eos=True, **unbiased)
    assert harness._output(runner, "r") != _alone(without, 16)
    assert harness._output(runner, "s") == _alone(seeded, 16, first_token=9)

    runner.input_batch.condense(
        sorted((runner.input_batch.remove_request(r) for r in "rs"), reverse=True)
    )
    _step(runner, "g", drafts={"g": harness._argmax_drafts(runner, "g")})
    assert len(model.verify_modes) == verifies + 1
    greedy = harness._output(runner, "g")
    assert greedy == _alone(GREEDY, len(greedy), first_token=21)


def test_an_undeclared_launch_keeps_vllms_processors():
    """min_tokens alone, and custom processors refused, as vLLM does it."""
    config = _runner().vllm_config
    served = {type(p).__name__ for p in _build_host_logitsprocs(config, ()).all}
    assert {"MinPLogitsProcessor", "LogitBiasLogitsProcessor"} < served
    assert config.speculative_config is not None
    with pytest.raises(ValueError, match="speculative"):
        _build_host_logitsprocs(config, ("some.Processor",))

    config.additional_config = {}
    kept = [type(p).__name__ for p in _build_host_logitsprocs(config, ()).all]
    assert kept == ["MinTokensLogitsProcessor"]


# endregion Decoding
