# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Requests of a model that hands the host no logits: admission.

Two launches answer with the model's greedy tokens: a model that declares
``greedy_tokens_only`` (one-hot logits on a host-sampled step) and a model
that schedules its own device steps (token ids only). For both,
``TTPlatform.validate_request`` refuses each request parameter that needs the
model's logits on the host, by the path's own wording, and accepts the
controls of the random draw, saying once a parameter in the log that they are
not applied. The ``greedy_tokens_only`` declaration itself is held here too:
stored at config time, and refused on launches that bypass request validation.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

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
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata

from vllm_tt_plugin.config import get_tt_greedy_tokens_only
from vllm_tt_plugin.host_sampler import create_host_sampler
from vllm_tt_plugin.logger import _log_once
from vllm_tt_plugin.platform import TTPlatform

MAX_MODEL_LEN = 256
LOCAL_MODEL_CONFIG = Path(__file__).parent.parent / "model_configs" / "qwen2"


class _GreedyModel:
    """Declares that it has no logits."""

    model_capabilities = {"greedy_tokens_only": True}


class _ScheduledModel:
    """Schedules its own device steps; a step returns nothing here."""

    model_capabilities = {"schedules_device_steps": True}

    def serve_step(self, arrivals, departures):
        raise NotImplementedError


class _PlainModel:
    """Declares nothing."""


# The two launches that answer with greedy tokens, and how each names itself.
GREEDY_PATHS = [
    pytest.param(
        _GreedyModel,
        "by a model that returns its greedy tokens and no logits",
        id="greedy_tokens_only",
    ),
    pytest.param(
        _ScheduledModel,
        "by a model that schedules its own device steps",
        id="model-scheduled",
    ),
]


@contextmanager
def _model_resolution(model_class: type):
    """Resolve the launch's architecture to ``model_class`` without a registry."""
    with (
        patch("vllm_tt_plugin.platform.TTPlatform._tt_vllm_config", None),
        patch("vllm_tt_plugin.platform.register_tt_models"),
        patch(
            "vllm_tt_plugin.platform._resolve_standard_dp_visible_device_groups",
            return_value=None,
        ),
        patch(
            "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs",
            return_value=["TTQwen2ForCausalLM"],
        ),
        patch(
            "vllm.model_executor.model_loader.utils.get_model_architecture",
            return_value=(model_class, None),
        ),
    ):
        yield


def _config(model_class: type = _GreedyModel) -> VllmConfig:
    """A launch of ``model_class`` as ``check_and_update_config`` leaves it."""
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    model_config.max_model_len = MAX_MODEL_LEN
    with _model_resolution(model_class):
        return VllmConfig(
            scheduler_config=SchedulerConfig(
                max_num_seqs=8,
                max_num_batched_tokens=MAX_MODEL_LEN,
                max_model_len=MAX_MODEL_LEN,
                enable_chunked_prefill=False,
                async_scheduling=False,
                is_encoder_decoder=model_config.is_encoder_decoder,
            ),
            model_config=model_config,
            cache_config=CacheConfig(
                block_size=16,
                gpu_memory_utilization=0.9,
                cache_dtype="auto",
                enable_prefix_caching=False,
            ),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )


@contextmanager
def _admitting(config: VllmConfig):
    """Make ``config`` the launch a direct ``validate_request`` is checked against."""
    with (
        patch.object(TTPlatform, "_tt_vllm_config", None),
        patch.object(TTPlatform, "_resolve_tt_admission_handle", return_value=config),
    ):
        yield


def _validate(config: VllmConfig, **params) -> None:
    with _admitting(config):
        TTPlatform.validate_request(
            {"prompt_token_ids": [1, 2]}, SamplingParams(max_tokens=4, **params)
        )


# What needs the model's logits on the host, and how the refusal names it.
REFUSED = [
    pytest.param({"logprobs": 2}, "logprobs=2", id="logprobs"),
    pytest.param({"logprobs": 0}, "logprobs=0", id="logprobs-of-the-token-alone"),
    pytest.param(
        {"logprob_token_ids": [5, 6]}, "logprob_token_ids", id="logprob_token_ids"
    ),
    pytest.param(
        {"structured_outputs": StructuredOutputsParams(regex="a+")},
        "structured_outputs",
        id="structured_outputs",
    ),
    pytest.param({"logit_bias": {5: 1.0}}, "logit_bias", id="logit_bias"),
    pytest.param({"bad_words": ["no"]}, "bad_words", id="bad_words"),
    pytest.param(
        {"allowed_token_ids": [5, 6]}, "allowed_token_ids", id="allowed_token_ids"
    ),
    pytest.param({"min_tokens": 2}, "min_tokens=2", id="min_tokens"),
    pytest.param(
        {"presence_penalty": 0.5}, "presence_penalty=0.5", id="presence_penalty"
    ),
    pytest.param(
        {"frequency_penalty": 0.5}, "frequency_penalty=0.5", id="frequency_penalty"
    ),
    pytest.param(
        {"repetition_penalty": 1.1},
        "repetition_penalty=1.1",
        id="repetition_penalty",
    ),
    pytest.param({"n": 2}, "n=2", id="n"),
]

# What only shapes the random draw around the greedy token.
SERVED_GREEDILY = [
    pytest.param({"temperature": 0.0}, id="greedy"),
    pytest.param({"temperature": 0.8}, id="temperature"),
    pytest.param({"temperature": 0.8, "top_p": 0.9}, id="top_p"),
    pytest.param({"temperature": 0.8, "top_k": 40}, id="top_k"),
    pytest.param({"temperature": 0.8, "min_p": 0.1}, id="min_p"),
    pytest.param({"temperature": 0.8, "seed": 3}, id="seed"),
    pytest.param(
        {"presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0},
        id="neutral-penalties",
    ),
]


class TestDeclaration:
    def test_the_declaration_is_stored_for_request_validation(self):
        assert get_tt_greedy_tokens_only(_config()) is True
        assert get_tt_greedy_tokens_only(_config(_PlainModel)) is False

    def test_a_non_boolean_declaration_is_refused(self):
        class Model:
            model_capabilities = {"greedy_tokens_only": "yes"}

        with pytest.raises(ValueError, match=r"greedy_tokens_only'\] as a bool"):
            _config(Model)

    def test_custom_logits_processors_are_refused_at_launch(self):
        config = _config(_PlainModel)
        config.model_config.logits_processors = ["pkg.mod:Processor"]
        with _model_resolution(_PlainModel):
            TTPlatform.check_and_update_config(config)

        with (
            _model_resolution(_GreedyModel),
            pytest.raises(ValueError, match="no logits for --logits-processors"),
        ):
            TTPlatform.check_and_update_config(config)

    def test_the_rust_frontend_is_refused_at_launch(self, monkeypatch):
        monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
        _config(_PlainModel)

        with pytest.raises(ValueError, match="requires the Python frontend"):
            _config()


@pytest.mark.parametrize(("model_class", "named_as"), GREEDY_PATHS)
class TestRequestValidation:
    @pytest.mark.parametrize(("params", "named"), REFUSED)
    def test_what_needs_the_models_logits_is_refused_by_name(
        self, model_class, named_as, params, named
    ):
        with pytest.raises(VLLMValidationError, match=f"{named_as}: .*{named}"):
            _validate(_config(model_class), **params)

    def test_every_refused_parameter_of_a_request_is_named(self, model_class, named_as):
        with pytest.raises(VLLMValidationError) as refusal:
            _validate(
                _config(model_class), logprobs=1, min_tokens=3, repetition_penalty=1.2
            )

        message = str(refusal.value)
        assert message.startswith(f"Not supported on tt {named_as}: ")
        assert "logprobs=1, min_tokens=3, repetition_penalty=1.2" in message

    @pytest.mark.parametrize("params", SERVED_GREEDILY)
    def test_the_controls_of_the_random_draw_are_accepted(
        self, model_class, named_as, params
    ):
        _validate(_config(model_class), **params)

    def test_prompt_logprobs_are_refused_as_for_every_model(
        self, model_class, named_as
    ):
        for config in (_config(model_class), _config(_PlainModel)):
            with pytest.raises(VLLMValidationError, match="prompt_logprobs on tt"):
                _validate(config, prompt_logprobs=1)


@pytest.mark.parametrize(("params", "named"), REFUSED)
def test_a_model_that_declares_neither_is_not_touched(params, named):
    config = _config(_PlainModel)

    _validate(config, **params)
    with _admitting(config):
        request = SamplingParams(max_tokens=4, **params)
        TTPlatform._reject_unsupported_greedy_only_request(request)
        TTPlatform._reject_unsupported_model_scheduled_request(request)


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    """The platform logger's warnings of one test, from an empty once-cache."""
    said: list[str] = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = lambda record: said.append(record.getMessage())
    platform_logger = logging.getLogger("vllm.tt.platform")
    platform_logger.addHandler(handler)
    _log_once.cache_clear()
    try:
        yield said
    finally:
        platform_logger.removeHandler(handler)
        _log_once.cache_clear()


# A sampled request's controls, and the parameters the log then names.
NOT_APPLIED = [
    pytest.param({"temperature": 0.8}, ["temperature"], id="temperature"),
    pytest.param(
        {"temperature": 0.8, "top_p": 0.9}, ["temperature", "top_p"], id="top_p"
    ),
    pytest.param(
        {"temperature": 0.8, "top_k": 40}, ["temperature", "top_k"], id="top_k"
    ),
    pytest.param(
        {"temperature": 0.8, "min_p": 0.1}, ["temperature", "min_p"], id="min_p"
    ),
    pytest.param({"temperature": 0.8, "seed": 3}, ["temperature", "seed"], id="seed"),
]


@pytest.mark.parametrize(("model_class", "named_as"), GREEDY_PATHS)
class TestTheLogSaysWhatIsNotApplied:
    @pytest.mark.parametrize(("params", "names"), NOT_APPLIED)
    def test_each_control_of_a_sampled_request_is_named(
        self, warnings, model_class, named_as, params, names
    ):
        _validate(_config(model_class), **params)

        assert len(warnings) == len(names)
        for line, name in zip(warnings, names, strict=True):
            assert line.startswith(
                f"A request's {name} is not applied on tt {named_as}"
            )
            assert "greedy tokens" in line

    def test_a_parameter_is_said_once_a_process_not_once_a_request(
        self, warnings, model_class, named_as
    ):
        config = _config(model_class)
        for temperature in (0.8, 0.9, 0.8, 1.3):
            _validate(config, temperature=temperature)
        _validate(config, temperature=0.7, top_p=0.5)
        _validate(config, temperature=0.7, top_p=0.6)

        assert [line.split(" is not applied")[0] for line in warnings] == [
            "A request's temperature",
            "A request's top_p",
        ]

    @pytest.mark.parametrize(
        "params",
        [
            pytest.param({"temperature": 0.0}, id="greedy"),
            pytest.param({"temperature": 0.0, "seed": 3}, id="greedy-with-a-seed"),
            pytest.param(
                {"temperature": 0.0, "top_p": 0.5, "top_k": 5},
                id="greedy-with-filters",
            ),
        ],
    )
    def test_a_greedy_request_says_nothing(
        self, warnings, model_class, named_as, params
    ):
        _validate(_config(model_class), **params)

        assert warnings == []

    def test_a_refused_request_says_nothing(self, warnings, model_class, named_as):
        with pytest.raises(VLLMValidationError):
            _validate(_config(model_class), temperature=0.8, logprobs=1)

        assert warnings == []


def test_a_model_that_declares_neither_applies_a_temperature_and_says_nothing(
    warnings,
):
    _validate(_config(_PlainModel), temperature=0.8, top_p=0.9, seed=3)

    assert warnings == []


@pytest.mark.parametrize(
    ("top_k", "top_p"),
    [(None, None), (5, None), (None, 0.5), (5, 0.5)],
    ids=["temperature", "top_k", "top_p", "top_k-top_p"],
)
def test_a_random_draw_from_one_hot_logits_is_the_greedy_token(top_k, top_p):
    """Why a sampled request needs no refusal: the draw cannot leave the token.

    A declaring model answers a host-sampled step with one-hot logits. Whatever
    the temperature and the top-k / top-p filters, all the probability stays on
    the model's token.
    """
    vocab, greedy = 64, torch.tensor([7, 41])
    logits = torch.full((2, vocab), -1e4)
    logits[torch.arange(2), greedy] = 1e4
    metadata = SamplingMetadata(
        temperature=torch.tensor([0.8, 1.5]),
        all_greedy=False,
        all_random=True,
        top_p=None if top_p is None else torch.full((2,), top_p),
        top_k=None if top_k is None else torch.full((2,), top_k),
        generators={},
        max_num_logprobs=None,
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=torch.zeros(2),
        presence_penalties=torch.zeros(2),
        repetition_penalties=torch.ones(2),
        output_token_ids=[[], []],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )
    sampler = create_host_sampler()

    for _ in range(20):
        output = sampler(logits=logits.clone(), sampling_metadata=metadata)
        assert output.sampled_token_ids.reshape(-1).tolist() == greedy.tolist()
