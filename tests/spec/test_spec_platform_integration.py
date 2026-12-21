# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The platform hook admits speculation and publishes the resolved plan.

``tests/spec/test_spec_admission.py`` drives the admission function directly.
These tests drive ``TTPlatform.check_and_update_config``, so that deleting the
call site, storing the result under the wrong key, or resolving the plan before
the lane fold rewrites the concurrency all fail here.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier
from types import SimpleNamespace

import pytest

# vLLM's own bootstrap resolves the platform plugin, which imports plugin
# modules. Letting a plugin import trigger that bootstrap deadlocks the cycle
# on a half-built module, so let vLLM finish importing itself first.
import vllm  # noqa: F401
from vllm.exceptions import VLLMValidationError

from tests.spec.fake_spec_model import FakeSpecModel, make_fake_spec_model
from vllm_tt_plugin.config import (
    get_tt_output_tokens_per_step,
    get_tt_spec_plan,
    require_tt_spec_plan,
)


def _speculative(vllm_config, *, method="ngram", requested_k=7):
    vllm_config.speculative_config = SimpleNamespace(
        method=method, custom_method=None, num_speculative_tokens=requested_k
    )
    vllm_config.diffusion_config = None
    vllm_config.parallel_config.distributed_executor_backend = None
    return vllm_config


def _run_hook(monkeypatch, vllm_config, model_class):
    from vllm_tt_plugin.platform import TTPlatform

    with monkeypatch.context() as m:
        m.setattr(
            "vllm_tt_plugin.platform.register_tt_models",
            lambda *args, **kwargs: None,
        )
        m.setattr(
            "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs",
            lambda: ["TTDummyModel"],
        )
        m.setattr(
            "vllm.model_executor.model_loader.utils.get_model_architecture",
            lambda _model_config: (model_class, None),
        )
        TTPlatform.check_and_update_config(vllm_config)


def test_an_unspeculative_launch_publishes_no_plan(monkeypatch, vllm_config):
    vllm_config.diffusion_config = None
    vllm_config.parallel_config.distributed_executor_backend = None
    model = make_fake_spec_model()
    _run_hook(monkeypatch, vllm_config, model)
    assert get_tt_spec_plan(vllm_config) is None
    # Published, so a later reader can tell "no speculation" from "admission
    # never ran".
    assert require_tt_spec_plan(vllm_config) is None


def test_an_admissible_launch_is_admitted(monkeypatch, vllm_config):
    # The execution path exists now: the worker publishes draft token ids and
    # the runner drives the verify-then-propose loop, so a resolved plan is
    # served rather than refused.
    model = make_fake_spec_model(max_supported_num_seqs=4)
    _run_hook(monkeypatch, _speculative(vllm_config), model)
    plan = get_tt_spec_plan(vllm_config)
    assert plan is not None
    assert plan.effective_k == 7


def test_a_declaration_error_is_reported_before_the_unproposable_refusal(
    monkeypatch, vllm_config
):
    # Ordering matters: a model author must see their own mistake, not the
    # blanket refusal that no proposer drives their method.
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        model_capabilities={"supports_spec_decode": True, "spec_requirements": []},
    )
    with pytest.raises(ValueError) as excinfo:
        _run_hook(monkeypatch, _speculative(vllm_config, method="mtp"), model)
    assert "spec_requirements" in str(excinfo.value)
    assert "no proposer drives it" not in str(excinfo.value)


def test_a_model_refusal_reaches_the_operator_through_the_hook(
    monkeypatch, vllm_config
):
    model = make_fake_spec_model(max_supported_num_seqs=4)
    with pytest.raises(ValueError) as excinfo:
        _run_hook(monkeypatch, _speculative(vllm_config, requested_k=2), model)
    assert "[3, 7, 11]" in str(excinfo.value)


def test_speculation_does_not_turn_on_the_block_output_rail(monkeypatch, vllm_config):
    # The whole reason the plan is not stored as output_tokens_per_step: that
    # key selects a rail which neutralizes sampling controls.
    model = make_fake_spec_model(max_supported_num_seqs=4)
    _run_hook(monkeypatch, _speculative(vllm_config), model)
    assert get_tt_output_tokens_per_step(vllm_config) == 1


def test_a_block_output_model_cannot_also_speculate(monkeypatch, vllm_config):
    model = make_fake_spec_model(
        model_capabilities={
            "supports_spec_decode": True,
            "output_tokens_per_step": 64,
            "supports_prefix_caching": False,
        }
    )
    with pytest.raises(ValueError) as excinfo:
        _run_hook(monkeypatch, _speculative(vllm_config), model)
    message = str(excinfo.value)
    assert "output_tokens_per_step" in message
    assert "drop the speculative flags" in message


def test_the_plan_is_resolved_against_the_concurrency_the_lane_fold_leaves(
    monkeypatch, vllm_config
):
    # _convert_dp_to_lanes multiplies scheduler_config.max_num_seqs. Admission
    # must see the value that survives, or the two runs of the hook disagree.
    seen = []

    class _RecordingModel(make_fake_spec_model(max_supported_num_seqs=1024)):
        @classmethod
        def spec_plan(cls, config, max_num_seqs, requested_k):
            seen.append(max_num_seqs)
            return super().spec_plan(config, max_num_seqs, requested_k)

    vllm_config.scheduler_config.max_num_seqs = 4
    _run_hook(monkeypatch, _speculative(vllm_config), _RecordingModel)
    assert seen == [vllm_config.scheduler_config.max_num_seqs]


def test_a_reduced_draft_length_is_published_to_the_field_vllm_budgets_on(
    monkeypatch, vllm_config
):
    # vLLM's own Scheduler derives its lookahead slots from
    # num_speculative_tokens, so a reduction the model made has to reach it or
    # the scheduler reserves for a draft length the model will not verify.
    model = make_fake_spec_model(max_supported_num_seqs=4)
    _run_hook(monkeypatch, _speculative(vllm_config, requested_k=9), model)
    assert vllm_config.speculative_config.num_speculative_tokens == 7
    assert get_tt_spec_plan(vllm_config).effective_k == 7


def test_an_unreduced_draft_length_is_left_alone(monkeypatch, vllm_config):
    model = make_fake_spec_model(max_supported_num_seqs=4)
    _run_hook(monkeypatch, _speculative(vllm_config, requested_k=7), model)
    assert vllm_config.speculative_config.num_speculative_tokens == 7


def test_async_scheduling_cannot_speculate_for_an_undeclared_model(
    monkeypatch, vllm_config
):
    # The runner defers a speculative step now, so the refusal is no longer
    # about a missing accept walk: it is about the model. The deferred path
    # hands read_decode_output a [B, 1+K] verify whose committed length the
    # host decides after the forward, and holds the verify's hidden handle
    # across the readback until the next step's propose call. The decode
    # reload contract that supports_async_decode answers to covers neither,
    # because it was written for a decode committing one token per forward.
    # A model that does not declare async-decode support has async scheduling
    # cleared for it earlier, so the pair only arises for one that does.
    vllm_config.scheduler_config.async_scheduling = True
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        model_capabilities={
            **FakeSpecModel.model_capabilities,
            "supports_async_decode": True,
        },
    )
    with pytest.raises(ValueError) as excinfo:
        _run_hook(monkeypatch, _speculative(vllm_config), model)
    message = str(excinfo.value)
    assert "supports_async_spec_decode" in message
    assert "--no-async-scheduling" in message
    # Async scheduling stays on in the config: the launch fails instead of
    # quietly serving something the operator did not ask for.
    assert vllm_config.scheduler_config.async_scheduling is True


def test_async_scheduling_speculates_for_a_model_that_declares_it(
    monkeypatch, vllm_config
):
    # The admitted combination: the model declares that its readback and its
    # hidden handle serve a deferred verify, so the path is served and the plan
    # is resolved as it is on a synchronous launch.
    vllm_config.scheduler_config.async_scheduling = True
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        model_capabilities={
            **FakeSpecModel.model_capabilities,
            "supports_async_decode": True,
            "supports_async_spec_decode": True,
        },
    )
    _run_hook(monkeypatch, _speculative(vllm_config), model)
    assert vllm_config.scheduler_config.async_scheduling is True
    plan = get_tt_spec_plan(vllm_config)
    assert plan is not None
    assert plan.effective_k == 7


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize(
    "accept_modes", [("fused_sample",), ("argmax_ids", "fused_sample")]
)
def test_a_fused_sample_plan_is_served_synchronously_only(
    monkeypatch, vllm_config, async_scheduling, accept_modes
):
    # A fused_sample verify may commit past the drafts it was sent, and
    # asynchronous scheduling has already scheduled the next step from the
    # positions before that commit (test_spec_kv_lookahead's queued-step
    # regression). The runner asks for fused_sample whenever a plan offers it,
    # so offering argmax_ids beside it does not help. Both async declarations
    # are present, so only the accept mode refuses the asynchronous launch.
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        accept_modes=accept_modes,
        model_capabilities={
            **FakeSpecModel.model_capabilities,
            "supports_async_decode": True,
            "supports_async_spec_decode": True,
        },
    )
    launch = _speculative(vllm_config, requested_k=3)
    if not async_scheduling:
        _run_hook(monkeypatch, launch, model)
        assert get_tt_spec_plan(vllm_config).accept_modes == accept_modes
        return
    with pytest.raises(ValueError) as excinfo:
        _run_hook(monkeypatch, launch, model)
    message = str(excinfo.value)
    assert "'fused_sample'" in message and "--no-async-scheduling" in message
    assert vllm_config.scheduler_config.async_scheduling is True


def test_declaring_async_spec_decode_does_not_admit_async_decode_itself(
    monkeypatch, vllm_config
):
    # The two declarations answer different questions. supports_async_decode
    # says the model's ordinary decode can be submitted and read back as two
    # calls; supports_async_spec_decode says the same readback serves a verify
    # block and holds its hidden handle. A model declaring only the second one
    # still has async scheduling cleared, because the step it would defer
    # first is an ordinary one.
    vllm_config.scheduler_config.async_scheduling = True
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        model_capabilities={
            **FakeSpecModel.model_capabilities,
            "supports_async_spec_decode": True,
        },
    )
    _run_hook(monkeypatch, _speculative(vllm_config), model)
    assert vllm_config.scheduler_config.async_scheduling is False


def test_a_lane_launch_is_admitted_against_the_folded_concurrency(
    monkeypatch, vllm_config
):
    # One device launch verifies every lane's rows together, so the plan is
    # dimensioned against the folded total the lane fold leaves in
    # max_num_seqs, not against one lane's share of it.
    seen = []

    class _RecordingModel(make_fake_spec_model(max_supported_num_seqs=1024)):
        @classmethod
        def spec_plan(cls, config, max_num_seqs, requested_k):
            seen.append(max_num_seqs)
            return super().spec_plan(config, max_num_seqs, requested_k)

    vllm_config.additional_config = {"_tt_resolved_lane_count": 2}
    vllm_config.parallel_config.data_parallel_size = 1
    vllm_config.scheduler_config.max_num_seqs = 4
    _run_hook(monkeypatch, _speculative(vllm_config), _RecordingModel)
    assert seen == [4]
    assert get_tt_spec_plan(vllm_config) is not None


def test_the_rust_frontend_cannot_speculate(monkeypatch, vllm_config):
    # The Rust frontend serves HTTP outside Python, so per-request admission
    # in TTPlatform.validate_request never sees its requests.
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    model = make_fake_spec_model(max_supported_num_seqs=4)
    with pytest.raises(ValueError, match="Rust frontend"):
        _run_hook(monkeypatch, _speculative(vllm_config), model)


def test_the_rust_frontend_is_left_alone_when_nothing_speculates(
    monkeypatch, vllm_config
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    vllm_config.diffusion_config = None
    vllm_config.parallel_config.distributed_executor_backend = None
    _run_hook(monkeypatch, vllm_config, make_fake_spec_model())
    assert require_tt_spec_plan(vllm_config) is None


# region Per-request semantics


def _greedy_params():
    from vllm.sampling_params import SamplingParams

    return SamplingParams(temperature=0.0)


def _validate(params):
    from vllm_tt_plugin.platform import TTPlatform

    TTPlatform.validate_request({"prompt_token_ids": [1, 2, 3]}, params)


def _speculating_platform(
    monkeypatch,
    vllm_config,
    supports_narrow_decode=True,
    accept_modes=None,
    token_masks=False,
):
    """Run the hook so a spec plan is live, and return the platform.

    ``token_masks`` launches a model declaring ``supports_spec_device_mask``
    with a ``sample_on_device_mode``.
    """
    from vllm_tt_plugin.platform import TTPlatform

    knobs = {} if accept_modes is None else {"accept_modes": accept_modes}
    if token_masks:
        knobs["model_capabilities"] = {
            **FakeSpecModel.model_capabilities,
            "supports_sample_on_device": True,
            "spec_ids_are_sampled": True,
            "supports_spec_device_mask": True,
        }
        vllm_config.additional_config["tt"] = {"sample_on_device_mode": "decode_only"}
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        supports_narrow_decode=supports_narrow_decode,
        **knobs,
    )
    _run_hook(monkeypatch, _speculative(vllm_config), model)
    plan = get_tt_spec_plan(vllm_config)
    assert plan is not None
    assert plan.supports_narrow_decode is supports_narrow_decode
    return TTPlatform


def test_a_greedy_request_is_served_while_speculating(monkeypatch, vllm_config):
    _speculating_platform(monkeypatch, vllm_config)
    _validate(_greedy_params())


def _structured():
    from vllm.sampling_params import StructuredOutputsParams

    return StructuredOutputsParams(regex="[a-z]+")


# The controls only a logits walk applies. Each one is set on a greedy request,
# which the greedy walk would otherwise certify.
_LOGITS_ONLY_CONTROLS = [
    ("logprobs", lambda: 1),
    ("logprobs", lambda: 0),
    ("min_tokens", lambda: 4),
    ("bad_words", lambda: ["no"]),
    ("allowed_token_ids", lambda: [1, 2, 3]),
    ("structured_outputs", _structured),
]
_LOGITS_ONLY_IDS = [
    "logprobs",
    "logprobs-0",
    "min_tokens",
    "bad_words",
    "allowed_token_ids",
    "structured_outputs",
]


# Launches whose plan serves no logits: narrow decode, the accept modes, and
# whether the model declares supports_spec_device_mask on a launch that
# samples on the device. A launch with narrow decode admits a grammar whatever
# its mask
# (test_a_request_the_walk_cannot_certify_is_admitted_and_decoded_unspeculated).
_ID_MODE_LAUNCHES = [
    pytest.param(True, ("argmax_ids",), False, id="narrow"),
    pytest.param(False, ("argmax_ids",), False, id="verify-only"),
    pytest.param(True, ("fused_sample",), False, id="narrow-fused"),
    pytest.param(False, ("fused_sample",), False, id="verify-only-fused"),
    pytest.param(True, ("argmax_ids",), True, id="narrow-masked"),
    pytest.param(True, ("argmax_ids", "fused_sample"), True, id="narrow-fused-masked"),
    pytest.param(
        False, ("argmax_ids", "fused_sample"), True, id="verify-only-fused-masked"
    ),
    pytest.param(True, ("fused_sample",), True, id="narrow-fused-only-masked"),
]


@pytest.mark.parametrize("field, value", _LOGITS_ONLY_CONTROLS, ids=_LOGITS_ONLY_IDS)
@pytest.mark.parametrize("narrow, modes, token_masks", _ID_MODE_LAUNCHES)
def test_a_request_the_greedy_walk_cannot_serve_is_refused(
    monkeypatch, vllm_config, field, value, narrow, modes, token_masks
):
    """Answering greedily anyway would change what was asked for, silently.

    On a plan without ``logits`` (``argmax_ids`` or ``fused_sample`` only; a
    fused_sample plan is served synchronously, the fixture's default) the verify
    compares token ids and never sees logits, so it cannot arbitrate a token filter or a
    grammar, and it cannot produce logprobs. A verify would answer such a
    request without them, plausible and wrong, so admission refuses it. A
    grammar is the exception on a launch with narrow decode, which decodes such
    a request without speculation instead.

    ``min_p``, ``top_p`` and ``top_k`` are absent from this list because vLLM
    neutralises them itself on a greedy request, so they can only arrive
    alongside a temperature, which a later test covers.

    A launch whose ``argmax_ids`` verifies can carry a device token mask
    admits the four token controls (a masked verify applies them, and a step
    that cannot carry the mask runs as the ordinary decode). Logprobs stay
    refused there, and the controls stay refused without narrow decode (such
    a step would be a verify) or without ``argmax_ids``.
    """
    from vllm.sampling_params import SamplingParams

    _speculating_platform(
        monkeypatch,
        vllm_config,
        supports_narrow_decode=narrow,
        accept_modes=modes,
        token_masks=token_masks,
    )
    params = SamplingParams(temperature=0.0, **{field: value()})
    if (
        narrow
        and field != "logprobs"
        and (field == "structured_outputs" or (token_masks and "argmax_ids" in modes))
    ):
        _validate(params)  # must not raise
        return
    with pytest.raises(VLLMValidationError) as excinfo:
        _validate(params)
    message = str(excinfo.value)
    assert "cannot serve" in message
    assert field in message
    # Only a launch with narrow decode serves sampled requests, so only its
    # refusal may say so.
    assert ("ARE served" in message) is narrow


@pytest.mark.parametrize("modes", [("argmax_ids", "logits"), ("logits",)])
@pytest.mark.parametrize("field, value", _LOGITS_ONLY_CONTROLS, ids=_LOGITS_ONLY_IDS)
def test_a_model_serving_logits_admits_every_control_the_walk_applies(
    monkeypatch, vllm_config, modes, field, value
):
    """The logits walk applies these at every candidate column, as upstream does."""
    from vllm.sampling_params import SamplingParams

    _speculating_platform(monkeypatch, vllm_config, accept_modes=modes)
    _validate(SamplingParams(temperature=0.0, **{field: value()}))
    _validate(SamplingParams(temperature=0.8, seed=3, **{field: value()}))


@pytest.mark.parametrize("modes", [("argmax_ids",), ("argmax_ids", "logits")])
def test_logit_bias_stays_refused_whatever_the_model_serves(
    monkeypatch, vllm_config, modes
):
    """vLLM refuses it on a speculating launch first; this is the backstop.

    A request built past vLLM's own validation must not reach a walk that has
    no logit-bias step.
    """
    from vllm.sampling_params import SamplingParams

    _speculating_platform(monkeypatch, vllm_config, accept_modes=modes)
    params = SamplingParams(temperature=0.0)
    params.logit_bias = {3: 1.0}
    with pytest.raises(VLLMValidationError, match="logit_bias"):
        _validate(params)


@pytest.mark.parametrize(
    "modes", [("argmax_ids",), ("logits",), ("argmax_ids", "logits")]
)
def test_logprob_token_ids_are_refused_whatever_the_model_serves(
    monkeypatch, vllm_config, modes
):
    """Neither walk reads named-token logprobs, so a verify would drop them."""
    from vllm.sampling_params import SamplingParams

    _speculating_platform(monkeypatch, vllm_config, accept_modes=modes)
    with pytest.raises(VLLMValidationError, match="logprob_token_ids"):
        _validate(SamplingParams(temperature=0.0, logprob_token_ids=[3, 4]))


_SAMPLED = [
    ("temperature", 0.7),
    ("presence_penalty", 0.5),
    ("frequency_penalty", 0.5),
    ("repetition_penalty", 1.1),
]


def _sampled_params(field, value):
    from vllm.sampling_params import SamplingParams

    kwargs = {"temperature": 0.0} if field != "temperature" else {}
    kwargs[field] = value
    return SamplingParams(**kwargs)


@pytest.mark.parametrize(
    "accept_modes",
    [("argmax_ids",), ("fused_sample",)],
    ids=["argmax_ids", "fused_sample"],
)
@pytest.mark.parametrize(
    "field, value",
    [
        *_SAMPLED,
        pytest.param("structured_outputs", _structured(), id="structured_outputs"),
    ],
)
def test_a_request_the_walk_cannot_certify_is_admitted_and_decoded_unspeculated(
    monkeypatch, vllm_config, field, value, accept_modes
):
    """Sampling the walk cannot certify is served WITHOUT speculation.

    Refusing these made a speculating launch unusable for any sampled client:
    every prompt of r1_gpqa_diamond and mmlu_pro came back HTTP 400, because
    both send temperature=1.0. On a model that serves its own ordinary decode,
    every step such a request shares runs as that decode, which applies the
    full sampling the runner implements, so the request gets what it asked
    for at baseline speed (``_step_verifies``).

    A grammar is served the same way: the runner does not speculate a
    structured-output request on a model without ``logits`` either
    (``_request_is_argmax_certifiable``), and the ordinary decode applies its
    grammar bitmask.
    """
    # A fused_sample plan is served with synchronous scheduling only, the
    # fixture's default.
    _speculating_platform(monkeypatch, vllm_config, accept_modes=accept_modes)
    _validate(_sampled_params(field, value))  # must not raise


@pytest.mark.parametrize("field, value", _SAMPLED)
def test_a_sampled_request_is_refused_where_every_step_verifies(
    monkeypatch, vllm_config, field, value
):
    """Without narrow decode, a sampled request would be answered greedily.

    Such a model sends every decode step as a verify, and a verify in
    ``argmax_ids`` mode commits the target argmax on every row. The request
    would come back as greedy text with a 200, so it is refused instead.
    """
    _speculating_platform(
        monkeypatch,
        vllm_config,
        supports_narrow_decode=False,
        accept_modes=("argmax_ids",),
    )
    with pytest.raises(VLLMValidationError) as excinfo:
        _validate(_sampled_params(field, value))
    message = str(excinfo.value)
    assert f"{field}={value!r}" in message
    assert "supports_narrow_decode" in message


@pytest.mark.parametrize("modes", [("argmax_ids", "logits"), ("logits",)])
@pytest.mark.parametrize("field, value", _SAMPLED)
def test_a_sampled_request_is_admitted_where_every_step_verifies_logits(
    monkeypatch, vllm_config, modes, field, value
):
    """A verify in ``logits`` mode samples every row under its own params."""
    _speculating_platform(
        monkeypatch, vllm_config, supports_narrow_decode=False, accept_modes=modes
    )
    _validate(_sampled_params(field, value))  # must not raise


def test_a_greedy_request_is_served_where_every_step_verifies(monkeypatch, vllm_config):
    """min_p, top_p and top_k do not move a greedy request's argmax."""
    from vllm.sampling_params import SamplingParams

    _speculating_platform(monkeypatch, vllm_config, supports_narrow_decode=False)
    _validate(SamplingParams(temperature=0.0, top_p=0.5, top_k=4, min_p=0.1))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0.0},
        {"temperature": 1e-6},
        {"temperature": 1e-5},
        {"temperature": 0.7, "seed": 3},
        {"temperature": 0.0, "presence_penalty": -0.5},
        {"temperature": 0.0, "frequency_penalty": 0.5},
        {"temperature": 0.0, "repetition_penalty": 1.0},
        {"temperature": 0.0, "repetition_penalty": 0.9},
        {"temperature": 0.0, "top_p": 0.5, "top_k": 4, "min_p": 0.1},
    ],
)
def test_admission_refuses_exactly_what_the_runner_will_not_speculate(
    monkeypatch, vllm_config, kwargs
):
    """Two predicates over one request, read on two sides of a process boundary.

    Admission reads the request's ``SamplingParams`` in the front-end process.
    The runner reads the sets vLLM's ``InputBatch.add_request`` files the same
    request into, in the engine. Disagreement either way is a defect: a
    request admitted that the runner then verifies by argmax, or a greedy
    request refused for nothing. So the request goes through both, through a
    real ``InputBatch``.
    """
    from vllm.sampling_params import SamplingParams

    from vllm_tt_plugin.input_batch import InputBatch
    from vllm_tt_plugin.model_runner import TTModelRunner
    from vllm_tt_plugin.request_state import CachedRequestState

    params = SamplingParams(**kwargs)
    batch = InputBatch(
        max_num_reqs=1,
        max_model_len=16,
        vocab_size=64,
        block_sizes=[16],
    )
    batch.add_request(
        CachedRequestState(
            req_id="r0",
            prompt_token_ids=[1, 2, 3],
            mm_features=None,
            sampling_params=params,
            generator=None,
            block_ids=([0],),
            num_computed_tokens=3,
            output_token_ids=[],
        )
    )
    runner = object.__new__(TTModelRunner)
    runner.input_batch = batch
    speculable = TTModelRunner._request_is_speculable(runner, "r0")

    # The runner above holds no accept modes, so it judges as an argmax_ids
    # launch does.
    _speculating_platform(
        monkeypatch,
        vllm_config,
        supports_narrow_decode=False,
        accept_modes=("argmax_ids",),
    )
    try:
        _validate(params)
        admitted = True
    except VLLMValidationError:
        admitted = False

    assert admitted is speculable


def test_a_request_is_unrestricted_when_nothing_speculates(monkeypatch, vllm_config):
    """The gate is speculation's, not the backend's."""
    from vllm.sampling_params import SamplingParams

    vllm_config.diffusion_config = None
    vllm_config.parallel_config.distributed_executor_backend = None
    _run_hook(monkeypatch, vllm_config, make_fake_spec_model())
    assert get_tt_spec_plan(vllm_config) is None
    _validate(SamplingParams(temperature=0.9, presence_penalty=0.3))


class _ReachedModelInputValidation(Exception):
    """Stop the real input processor after platform admission."""


def _input_processor_for_launch(monkeypatch, vllm_config, launch):
    import vllm.v1.engine.input_processor as input_processor

    from vllm_tt_plugin.platform import TTPlatform

    vllm_config.diffusion_config = None
    vllm_config.parallel_config.distributed_executor_backend = None
    vllm_config.parallel_config.local_engines_only = False
    if launch != "ordinary":
        _speculative(vllm_config)
    # argmax_ids only, where the two speculating launches admit sampled
    # requests differently.
    model = make_fake_spec_model(
        max_supported_num_seqs=4,
        supports_narrow_decode=launch == "narrow",
        accept_modes=("argmax_ids",),
    )
    _run_hook(monkeypatch, vllm_config, model)
    monkeypatch.setattr(input_processor, "current_platform", TTPlatform)
    processor = object.__new__(input_processor.InputProcessor)
    processor.vllm_config = vllm_config
    processor._validate_params = lambda *_: None
    processor._validate_lora = lambda *_: None

    def reached_model_input_validation(*_):
        raise _ReachedModelInputValidation

    processor._validate_model_inputs = reached_model_input_validation
    return processor


def _process_until_admission(processor, params):
    try:
        processor.process_inputs(
            request_id="r0",
            prompt={"type": "token", "prompt_token_ids": [1, 2, 3]},
            params=params,
            supported_tasks=("generate",),
        )
    except _ReachedModelInputValidation:
        return
    raise AssertionError("InputProcessor did not reach model input validation")


@pytest.mark.parametrize(
    "launches",
    [
        ("narrow", "verify-only"),
        ("verify-only", "narrow"),
        ("ordinary", "verify-only"),
        ("verify-only", "ordinary"),
    ],
)
@pytest.mark.parametrize(
    "field,value", [*_SAMPLED, ("temperature", 0.0), ("logprobs", 1)]
)
def test_each_live_engine_uses_its_own_speculative_admission(
    monkeypatch, vllm_config, launches, field, value
):
    """A second engine must not change the first engine's request policy."""
    processors = [
        _input_processor_for_launch(monkeypatch, deepcopy(vllm_config), launch)
        for launch in launches
    ]
    for launch, processor in zip(launches, processors):
        params = _sampled_params(field, value)
        rejected = (
            launch == "verify-only" and (field, value) != ("temperature", 0.0)
        ) or (launch == "narrow" and field == "logprobs")
        if rejected:
            with pytest.raises(VLLMValidationError, match=field):
                _process_until_admission(processor, params)
        else:
            _process_until_admission(processor, params)

    # Each processor above raises after admission or at rejection. Direct
    # platform calls must still read the last engine after either exception.
    params = _sampled_params("temperature", 0.7)
    if launches[-1] == "verify-only":
        with pytest.raises(VLLMValidationError, match="temperature"):
            _validate(params)
    else:
        _validate(params)


def test_concurrent_engine_requests_keep_separate_admission(monkeypatch, vllm_config):
    processors = [
        _input_processor_for_launch(monkeypatch, deepcopy(vllm_config), launch)
        for launch in ("narrow", "verify-only")
    ]
    barrier = Barrier(2, timeout=5)
    for processor in processors:
        processor._validate_lora = lambda *_: barrier.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        accepted, rejected = [
            pool.submit(
                _process_until_admission, processor, _sampled_params("temperature", 0.7)
            )
            for processor in processors
        ]
        accepted.result(timeout=10)
        with pytest.raises(VLLMValidationError, match="temperature"):
            rejected.result(timeout=10)


def test_nested_engine_request_restores_outer_admission(monkeypatch, vllm_config):
    outer = _input_processor_for_launch(monkeypatch, deepcopy(vllm_config), "narrow")
    inner = _input_processor_for_launch(
        monkeypatch, deepcopy(vllm_config), "verify-only"
    )

    def validate_nested_request(*_):
        with pytest.raises(VLLMValidationError, match="temperature"):
            _process_until_admission(inner, _sampled_params("temperature", 0.7))

    outer._validate_lora = validate_nested_request
    _process_until_admission(outer, _sampled_params("temperature", 0.7))
    with pytest.raises(VLLMValidationError, match="temperature"):
        _validate(_sampled_params("temperature", 0.7))


# endregion Per-request semantics


class _FakeBatch:
    def __init__(self, random=(), presence=(), frequency=(), repetition=()):
        self.random_reqs = set(random)
        self.presence_penalties_reqs = set(presence)
        self.frequency_penalties_reqs = set(frequency)
        self.repetition_penalties_reqs = set(repetition)


def _speculable(**batch_kwargs):
    """Call the runner's gate without building a runner."""
    from vllm_tt_plugin.model_runner import TTModelRunner

    runner = object.__new__(TTModelRunner)
    runner.input_batch = _FakeBatch(**batch_kwargs)
    return TTModelRunner._request_is_speculable(runner, "r0")


def test_a_greedy_request_is_speculable():
    assert _speculable() is True


@pytest.mark.parametrize(
    "batch_kwargs",
    [
        {"random": ["r0"]},
        {"presence": ["r0"]},
        {"frequency": ["r0"]},
        {"repetition": ["r0"]},
    ],
    ids=["temperature", "presence", "frequency", "repetition"],
)
def test_sampling_the_walk_cannot_certify_is_not_speculable(batch_kwargs):
    """accept_greedy_drafts compares ids, so it can only certify argmax.

    Proposing for these and accepting on id equality would return greedy text
    for a request that asked to sample -- the silent failure the refusal was
    protecting against. Withholding the drafts keeps that protection without
    refusing the request.
    """
    assert _speculable(**batch_kwargs) is False


def test_another_request_being_sampled_does_not_block_this_one():
    """The gate is per request: a mixed batch still speculates where it can."""
    assert _speculable(random=["other"]) is True


def _publish(tokens, params=None, modes=None, **batch_kwargs):
    """Drive the single publish choke point every proposer goes through.

    ``params`` are the request's sampling params, and ``modes`` the accept
    modes of a launch that samples on the device and whose model declares
    ``supports_spec_device_mask``.
    """
    from vllm_tt_plugin.model_runner import TTModelRunner

    runner = object.__new__(TTModelRunner)
    runner.input_batch = _FakeBatch(**batch_kwargs)
    runner._proposed_draft_token_ids = {"r0": [9, 9]}  # a stale earlier offer
    if params is not None:
        runner.requests = {
            "r0": SimpleNamespace(sampling_params=params, output_token_ids=[])
        }
        runner.vocab_size = 64
    if modes is not None:
        runner.model = SimpleNamespace(
            model_capabilities={
                "spec_ids_are_sampled": True,
                "supports_spec_device_mask": True,
            }
        )
        runner._spec_accept_modes = modes
        runner._num_speculative_tokens = 3
        runner.sample_on_device_mode = "decode_only"
    TTModelRunner._publish_draft(runner, "r0", tokens, False)
    return runner._proposed_draft_token_ids


_MASKED = ("argmax_ids", "fused_sample")
_ALLOWLIST = {"allowed_token_ids": [1, 2]}


@pytest.mark.parametrize(
    "controls, modes, batch, published",
    [
        pytest.param(None, None, {}, True, id="greedy"),
        pytest.param(_ALLOWLIST, _MASKED, {}, True, id="allowlist-masked"),
        pytest.param(
            _ALLOWLIST, ("argmax_ids",), {}, True, id="allowlist-masked-argmax_ids"
        ),
        pytest.param(
            {"structured_outputs": _structured}, _MASKED, {}, True, id="grammar"
        ),
        pytest.param(
            {"min_tokens": 4, "stop_token_ids": [3]}, _MASKED, {}, True, id="min-tokens"
        ),
        pytest.param({"_bad_words_token_ids": [[5]]}, _MASKED, {}, True, id="bad-word"),
        pytest.param(
            {**_ALLOWLIST, "temperature": 0.7},
            _MASKED,
            {"random": ["r0"]},
            True,
            id="sampled-allowlist",
        ),
        pytest.param(_ALLOWLIST, None, {}, False, id="allowlist-without-mask"),
        pytest.param(
            _ALLOWLIST, ("fused_sample",), {}, False, id="allowlist-fused_sample-only"
        ),
        pytest.param(
            {**_ALLOWLIST, "logprobs": 1}, _MASKED, {}, False, id="allowlist-logprobs"
        ),
        pytest.param(
            _ALLOWLIST, _MASKED, {"presence": ["r0"]}, False, id="allowlist-penalty"
        ),
        pytest.param(
            {"structured_outputs": _structured, "_bad_words_token_ids": [[5]]},
            _MASKED,
            {},
            False,
            id="mask-may-allow-nothing",
        ),
    ],
)
def test_a_request_publishes_its_drafts_where_a_verify_certifies_it(
    controls, modes, batch, published
):
    """A greedy request publishes. A request with a token control a device
    token mask carries publishes on a launch whose ``argmax_ids`` verifies can
    carry one, beside ``fused_sample`` too, and sampled as well as greedy: the
    masked verify samples on the device. It publishes nothing without the
    capability or ``argmax_ids``, or where the mask cannot certify it.
    """
    from vllm.sampling_params import SamplingParams

    params = None
    if controls is not None:
        kwargs = {
            name: value() if callable(value) else value
            for name, value in controls.items()
            if not name.startswith("_")
        }
        params = SamplingParams(**{"temperature": 0.0, **kwargs})
        if "_bad_words_token_ids" in controls:
            # What ``update_from_tokenizer`` leaves; the test has no tokenizer.
            params._bad_words_token_ids = controls["_bad_words_token_ids"]
    expected = {"r0": [1, 2, 3]} if published else {}
    assert _publish([1, 2, 3], params, modes, **batch) == expected


def test_a_sampled_request_publishes_nothing_and_erases_the_stale_offer():
    """Both proposers route through here, so neither can bypass the gate.

    The erase matters as much as the withholding: this map is what the
    scheduler verifies next, so a stale entry would be verified against a
    token the request has already moved past.
    """
    assert _publish([1, 2, 3], random=["r0"]) == {}


def test_an_empty_offer_erases_the_stale_offer():
    assert _publish([]) == {}
