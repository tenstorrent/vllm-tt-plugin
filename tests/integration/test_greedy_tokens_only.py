# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""``greedy_tokens_only``: a model that has its greedy tokens and no logits.

The platform stores the declaration at config time and refuses the launches
that would bypass request validation; ``TTPlatform.validate_request`` refuses
each request parameter that needs the model's logits on the host and lets the
controls of the random draw through, which the host sampler answers with the
greedy token of the model's one-hot logits.
"""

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
from vllm_tt_plugin.platform import TTPlatform

MAX_MODEL_LEN = 256
LOCAL_MODEL_CONFIG = Path(__file__).parent.parent / "model_configs" / "qwen2"


class _GreedyModel:
    """Declares that it has no logits."""

    model_capabilities = {"greedy_tokens_only": True}


class _PlainModel:
    """Declares nothing."""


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


class TestRequestValidation:
    @pytest.mark.parametrize(("params", "named"), REFUSED)
    def test_what_needs_the_models_logits_is_refused_by_name(self, params, named):
        with pytest.raises(VLLMValidationError, match="no logits: .*" + named):
            _validate(_config(), **params)

    def test_every_refused_parameter_of_a_request_is_named(self):
        with pytest.raises(VLLMValidationError) as refusal:
            _validate(_config(), logprobs=1, min_tokens=3, repetition_penalty=1.2)

        message = str(refusal.value)
        assert "logprobs=1, min_tokens=3, repetition_penalty=1.2" in message

    @pytest.mark.parametrize("params", SERVED_GREEDILY)
    def test_the_controls_of_the_random_draw_are_accepted(self, params):
        _validate(_config(), **params)

    @pytest.mark.parametrize(("params", "named"), REFUSED)
    def test_a_model_that_does_not_declare_it_is_not_touched(self, params, named):
        config = _config(_PlainModel)

        _validate(config, **params)
        with _admitting(config):
            TTPlatform._reject_unsupported_greedy_only_request(
                SamplingParams(max_tokens=4, **params)
            )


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
