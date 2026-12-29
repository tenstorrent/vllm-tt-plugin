# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Admission and the runner's guard for a model whose decode returns ids only.

Admission cases run ``TTPlatform.check_and_update_config`` and
``validate_request``; ``test_spec_ids_only_engine.py`` serves the same
capabilities through a real ``TTScheduler`` and ``TTModelRunner``.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from tests.spec.fake_spec_model import FakeSpecModel, make_fake_spec_model
from vllm_tt_plugin.exceptions import VTTRuntimeError
from vllm_tt_plugin.platform import TTPlatform
from vllm_tt_plugin.spec_admission import (
    DecodeAdmission,
    refuse_host_sampled_decode,
    resolve_decode_admission,
)
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    ACCEPT_MODE_LOGITS,
)

# region Admission

IDS = {"decode_returns_ids_only": True}
MASKS = {**IDS, "spec_mask_every_step": True}
PENALTIES = {**MASKS, "spec_ids_carry_penalties": True}
TOP_K = {**IDS, "max_device_top_k": 32}
FULL_VOCAB = {**TOP_K, "supports_device_full_vocab_sampling": True}
G = StructuredOutputsParams(regex="[a-z]+")
SAMPLED = {"temperature": 1.0}

REFUSED = {
    "structured": (IDS, {"structured_outputs": G}, ["structured_outputs"]),
    "allowlist": (IDS, {"allowed_token_ids": [1, 2]}, ["allowed_token_ids"]),
    "bad-words": (IDS, {"bad_words": ["no"]}, ["bad_words"]),
    "min-tokens": (IDS, {"min_tokens": 3}, ["min_tokens"]),
    "masks-grammar-allowlist": (
        MASKS,
        {"structured_outputs": G, "allowed_token_ids": [1]},
        ["structured_outputs", "allowed_token_ids"],
    ),
    "masks-allowlist-bad-words": (
        MASKS,
        {"allowed_token_ids": [1], "bad_words": ["no"]},
        ["allowed_token_ids"],
    ),
    "masks-uncarried-penalty": (
        MASKS,
        {"presence_penalty": 0.5},
        ["presence_penalty"],
    ),
    "top-k-unset": (TOP_K, SAMPLED, ["top_k"]),
    "top-k-above-device": (TOP_K, {**SAMPLED, "top_k": 64}, ["top_k"]),
    "top-k-full-vocab": (FULL_VOCAB, {**SAMPLED, "top_k": 64}, ["top_k"]),
}
"""Launch capabilities, refused request controls, and fields the error names."""

ADMITTED = {
    "plain": (IDS, {}),
    "masks-structured": (MASKS, {"structured_outputs": G}),
    "masks-allowlist": (MASKS, {"allowed_token_ids": [1, 2]}),
    "masks-bad-words-min-tokens": (MASKS, {"bad_words": ["no"], "min_tokens": 3}),
    "carried-penalties": (PENALTIES, {"presence_penalty": 0.5, "min_tokens": 2}),
    "top-k-on-device": (TOP_K, {"top_k": 20}),
    "logits-model": (
        {"spec_mask_every_step": True},
        {"structured_outputs": G, "allowed_token_ids": [1], "presence_penalty": 0.5},
    ),
}
"""Launch capabilities and request controls admitted greedy and sampled."""

Launch = Callable[..., None]


def validate(params: SamplingParams) -> None:
    """Admit a three-token prompt with ``params`` through ``validate_request``."""
    TTPlatform.validate_request({"prompt_token_ids": [1, 2, 3]}, params)


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch, vllm_config: SimpleNamespace) -> Launch:
    """Run the platform hook for a narrow-decode speculating model.

    The returned callable takes the model's extra capabilities, ``modes``
    (the plan's accept modes) and ``tt`` (the launch's ``tt`` options,
    default ``sample_on_device_mode='decode_only'``).
    """

    def run(
        capabilities: dict[str, Any],
        modes: tuple[str, ...] = (ACCEPT_MODE_ARGMAX_IDS,),
        tt: dict[str, str] | None = None,
    ) -> None:
        on_device = {"sample_on_device_mode": "decode_only"}
        vllm_config.additional_config["tt"] = on_device if tt is None else tt
        caps = {
            **FakeSpecModel.model_capabilities,
            "supports_sample_on_device": True,
            "spec_ids_are_sampled": True,
            "supports_spec_device_mask": True,
            **capabilities,
        }
        model = make_fake_spec_model(
            max_supported_num_seqs=4,
            supports_narrow_decode=True,
            accept_modes=modes,
            model_capabilities=caps,
        )
        vllm_config.speculative_config = SimpleNamespace(
            method="ngram", custom_method=None, num_speculative_tokens=7
        )
        vllm_config.diffusion_config = None
        vllm_config.parallel_config.distributed_executor_backend = None
        resolve = "vllm.model_executor.model_loader.utils.get_model_architecture"
        with monkeypatch.context() as m:
            m.setattr("vllm_tt_plugin.platform.register_tt_models", lambda *_: None)
            m.setattr(
                "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs",
                lambda: ["TTDummyModel"],
            )
            m.setattr(resolve, lambda _model_config: (model, None))
            TTPlatform.check_and_update_config(vllm_config)

    return run


@pytest.mark.parametrize(
    "capabilities, controls, fields", REFUSED.values(), ids=REFUSED
)
def test_an_ids_only_launch_refuses_a_control_that_samples_on_the_host(
    launch: Launch,
    capabilities: dict[str, Any],
    controls: dict[str, Any],
    fields: list[str],
) -> None:
    """Each refused control would make some decode step host-sampled: a token
    control without masks on every step, a mask that may allow no token, a
    penalty the draws do not carry, or a ``top_k`` the device sampler cannot
    apply. The full-vocabulary sampler does not lift the ``top_k`` rule: the
    runner picks it per batch."""
    launch(capabilities)
    with pytest.raises(VLLMValidationError) as excinfo:
        validate(SamplingParams(**{"temperature": 0.0, **controls}))
    message = str(excinfo.value)
    assert "decode_returns_ids_only" in message
    assert all(field in message for field in fields)


@pytest.mark.parametrize("capabilities, controls", ADMITTED.values(), ids=ADMITTED)
def test_a_launch_admits_what_every_step_serves_on_the_device(
    launch: Launch, capabilities: dict[str, Any], controls: dict[str, Any]
) -> None:
    """Masks on every step make each token control a masked verify, carried
    penalties stay in the draws, and a model returning logits refuses nothing
    new."""
    launch(capabilities)
    validate(SamplingParams(temperature=0.0, **controls))
    validate(SamplingParams(temperature=0.7, **controls))


LAUNCHES = {
    "host-sampled-launch": ({"tt": {}}, "sample_on_device_mode"),
    "host-seeded-launch": (
        {"tt": {"sample_on_device_mode": "all", "seeded_sampling_policy": "host"}},
        "seeded_sampling_policy='host'",
    ),
    "logits-plan": (
        {"modes": (ACCEPT_MODE_ARGMAX_IDS, ACCEPT_MODE_LOGITS)},
        "'logits' accept",
    ),
}


@pytest.mark.parametrize("settings, error", LAUNCHES.values(), ids=LAUNCHES)
def test_an_ids_only_model_refuses_a_launch_that_samples_on_the_host(
    launch: Launch, settings: dict[str, Any], error: str
) -> None:
    """A launch that would host-sample a decode step fails at configuration."""
    with pytest.raises(ValueError, match=error):
        launch(IDS, **settings)


DECLARATIONS = {
    "not-a-bool": ({"spec_mask_every_step": "yes"}, "not a bool"),
    "penalties-without-draws": (
        {"spec_ids_carry_penalties": True},
        "spec_ids_are_sampled",
    ),
    "every-step-without-mask": (
        {"spec_ids_are_sampled": True, "spec_mask_every_step": True},
        "supports_spec_device_mask",
    ),
    "ids-only-without-device-sampling": (
        {"decode_returns_ids_only": True},
        "supports_sample_on_device",
    ),
    "absent-takes-defaults": ({}, None),
}


@pytest.mark.parametrize("capabilities, error", DECLARATIONS.values(), ids=DECLARATIONS)
def test_each_capability_is_a_bool_with_its_prerequisite(
    capabilities: dict[str, Any], error: str | None
) -> None:
    """A malformed declaration, or one without its prerequisite, raises; a
    model declaring nothing gets every default."""
    if error is None:
        assert resolve_decode_admission(capabilities, "M") == DecodeAdmission()
        return
    with pytest.raises(ValueError, match=error):
        resolve_decode_admission(capabilities, "M")


# endregion


# region The runner's guard


@pytest.mark.parametrize(
    "spec_mode, refused",
    [(None, True), (ACCEPT_MODE_LOGITS, True), (ACCEPT_MODE_ARGMAX_IDS, False)],
    ids=["plain-decode", "logits-verify", "argmax-ids-verify"],
)
def test_a_host_sampled_step_on_an_ids_only_model_is_refused_by_name(
    spec_mode: str | None, refused: bool
) -> None:
    """A step that would sample on the host raises before the model is called,
    naming each row and its host-only controls; an id-mode verify passes."""
    params = SamplingParams(temperature=0.0, structured_outputs=G)
    runner = SimpleNamespace(
        model=SimpleNamespace(model_capabilities=IDS),
        requests={"c": SimpleNamespace(sampling_params=params)},
    )
    if not refused:
        refuse_host_sampled_decode(runner, ["c"], spec_mode)
        return
    with pytest.raises(VTTRuntimeError, match="decode_returns_ids_only") as excinfo:
        refuse_host_sampled_decode(runner, ["c"], spec_mode)
    assert "'c'" in str(excinfo.value) and "structured_outputs" in str(excinfo.value)


# endregion
