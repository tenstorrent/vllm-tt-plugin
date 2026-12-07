# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Tests for TT's model-runner feature refusals and custom speculator setup.

vLLM 0.34 removed the V1 model runner and ``custom_class`` as a built-in
speculative method; TT now registers ``custom_class`` as a custom speculator
and refuses engine and request options that ``TTModelRunner`` does not
implement.
"""

from types import SimpleNamespace

import pytest
import vllm  # noqa: F401


def test_model_owned_drafter_is_registered_as_custom_speculative_method():
    """``register_tt_speculative_methods`` registers ``MODEL_OWNED_DRAFT_METHOD``
    idempotently so ``SpeculativeConfig`` accepts it in vLLM 0.34+."""
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        get_custom_speculator_config_class,
        registered_speculative_methods,
    )

    from vllm_tt_plugin.spec_admission import (
        MODEL_OWNED_DRAFT_METHOD,
        MODEL_OWNED_DRAFT_SENTINEL,
        register_tt_speculative_methods,
    )

    register_tt_speculative_methods()
    register_tt_speculative_methods()

    assert MODEL_OWNED_DRAFT_METHOD in registered_speculative_methods()
    config_cls = get_custom_speculator_config_class(MODEL_OWNED_DRAFT_METHOD)
    assert config_cls is not None
    assert config_cls.base_method is None
    assert config_cls.speculator_class == MODEL_OWNED_DRAFT_SENTINEL


@pytest.mark.parametrize(
    ("path", "value", "option"),
    [
        ("model_config.enable_trace_replay", True, "--enable-trace-replay"),
        ("model_config.return_sampling_mask", True, "--return-sampling-mask"),
        ("watermark_config", object(), "--watermark-config"),
        (
            "attention_config.hisparse_config",
            object(),
            "attention_config.hisparse_config",
        ),
    ],
)
def test_options_tt_does_not_implement_under_v2_are_refused(path, value, option):
    """TTModelRunner implements none of these options, so none may pass."""
    from vllm_tt_plugin.platform import _refuse_unimplemented_v2_features

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            enable_trace_replay=False,
            return_sampling_mask=False,
        ),
        watermark_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    _refuse_unimplemented_v2_features(config)

    *parents, name = path.split(".")
    target = config
    for parent in parents:
        target = getattr(target, parent)
    setattr(target, name, value)
    with pytest.raises(ValueError, match=f"^{option} not supported on TT"):
        _refuse_unimplemented_v2_features(config)


@pytest.mark.parametrize(
    "request_field",
    [
        {"prompt_logprobs": 1},
        {"prompt_logprob_token_ids": [5, 6]},
        {"trace_decode_token_ids": [5]},
    ],
)
def test_a_request_for_a_scoring_or_replay_feature_is_refused(request_field):
    """TTModelRunner returns none of these fields, so the request is refused
    instead of answered without them."""
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams

    from vllm_tt_plugin.platform import TTPlatform

    (name,) = request_field
    with pytest.raises(VLLMValidationError, match=f"Not yet supporting {name}"):
        TTPlatform.validate_request(
            {"prompt_token_ids": [1, 2, 3]},
            SamplingParams(max_tokens=1, **request_field),
        )
