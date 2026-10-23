# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Which models keep token-chunked prefill, and what is forced off."""

from types import SimpleNamespace

# vLLM's own bootstrap resolves the platform plugin, which imports this module.
# Letting the plugin module trigger that bootstrap deadlocks the cycle on a
# half-built module, so let vLLM finish importing itself first.
import vllm  # noqa: F401

from vllm_tt_plugin.platform import _apply_chunked_prefill_policy


def _model_class(name="TestModel", **model_capabilities):
    """A stand-in TT model class declaring the given capabilities."""
    return type(name, (), {"model_capabilities": model_capabilities})


def _vllm_config(
    *,
    model_type: str = "qwen4_exp",
    enable_chunked_prefill: bool = True,
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 16384,
    long_prefill_token_threshold: int = 512,
):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=enable_chunked_prefill,
            max_num_batched_tokens=max_num_batched_tokens,
            long_prefill_token_threshold=long_prefill_token_threshold,
            disable_chunked_mm_input=False,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type),
            max_model_len=max_model_len,
        ),
    )


def test_declaring_model_keeps_chunked_prefill_and_its_token_budget():
    # Not a Gemma4 model type: the declaration alone keeps chunked prefill.
    config = _vllm_config(model_type="qwen4_exp")

    _apply_chunked_prefill_policy(config, _model_class(supports_chunked_prefill=True))

    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.scheduler_config.max_num_batched_tokens == 2048
    assert config.scheduler_config.long_prefill_token_threshold == 512
    assert config.scheduler_config.disable_chunked_mm_input is True


def test_undeclared_model_loses_chunked_prefill_and_gets_a_full_prompt_budget():
    config = _vllm_config(model_type="llama")

    _apply_chunked_prefill_policy(config, _model_class())

    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.scheduler_config.max_num_batched_tokens == 16384


def test_model_without_model_capabilities_loses_chunked_prefill():
    config = _vllm_config(model_type="llama")

    _apply_chunked_prefill_policy(config, type("BareModel", (), {}))

    assert config.scheduler_config.enable_chunked_prefill is False


def test_declared_false_wins_over_the_legacy_model_type():
    config = _vllm_config(model_type="gemma4")

    _apply_chunked_prefill_policy(config, _model_class(supports_chunked_prefill=False))

    assert config.scheduler_config.enable_chunked_prefill is False


def test_unsplit_prefill_leaves_chunked_mm_input_enabled():
    # vLLM raises outright when this is set and one mm item is larger than
    # max_num_batched_tokens, e.g. a VL model pinned to a short max_model_len.
    # With prefill never split the flag is inert, so it must stay off.
    config = _vllm_config(
        model_type="qwen2_5_vl", max_num_batched_tokens=2048, max_model_len=2048
    )

    _apply_chunked_prefill_policy(config, _model_class())

    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.scheduler_config.disable_chunked_mm_input is False


def test_unsupported_model_zeroes_the_long_prefill_threshold():
    # The base scheduler applies this cap before it consults
    # enable_chunked_prefill, so leaving it set would still split a prefill.
    config = _vllm_config(model_type="llama", enable_chunked_prefill=False)

    _apply_chunked_prefill_policy(config, _model_class())

    assert config.scheduler_config.long_prefill_token_threshold == 0
    # Chunked prefill was already off, so the token budget is left alone.
    assert config.scheduler_config.max_num_batched_tokens == 2048


def test_token_budget_is_left_alone_when_it_already_covers_the_model_len():
    config = _vllm_config(model_type="llama", max_num_batched_tokens=32768)

    _apply_chunked_prefill_policy(config, _model_class())

    assert config.scheduler_config.max_num_batched_tokens == 32768


# Legacy fallback: tt-metal's Gemma4 class does not declare the capability yet,
# so an undeclared Gemma4 model type keeps chunked prefill as before.


def test_undeclared_gemma4_falls_back_to_the_legacy_allowlist():
    config = _vllm_config(model_type="gemma4")

    _apply_chunked_prefill_policy(config, _model_class("Gemma4ForCausalLM"))

    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.scheduler_config.max_num_batched_tokens == 2048
    assert config.scheduler_config.disable_chunked_mm_input is True


def test_undeclared_unified_gemma4_checkpoint_also_falls_back():
    config = _vllm_config(model_type="gemma4_unified")

    _apply_chunked_prefill_policy(config, _model_class("Gemma4ForCausalLM"))

    assert config.scheduler_config.enable_chunked_prefill is True
