# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Which models keep token-chunked prefill."""

from types import SimpleNamespace

# vLLM's own bootstrap resolves the platform plugin, which imports this module.
# Letting the plugin module trigger that bootstrap deadlocks the cycle on a
# half-built module, so let vLLM finish importing itself first.
import pytest
import vllm  # noqa: F401

from vllm_tt_plugin.platform import _apply_chunked_prefill_policy
from vllm_tt_plugin.scheduler import _effective_prefill_step_limit


class _FakeModel:
    """Stand-in for the resolved TT model class; the policy only reads its name."""


def _vllm_config(
    *,
    enable_chunked_prefill: bool = True,
    max_num_batched_tokens: int = 2048,
    max_model_len: int = 16384,
    long_prefill_token_threshold: int = 512,
    max_num_scheduled_tokens: int | None = None,
    max_num_seqs: int = 8,
):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=enable_chunked_prefill,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            long_prefill_token_threshold=long_prefill_token_threshold,
            disable_chunked_mm_input=False,
            max_num_seqs=max_num_seqs,
            # vLLM's own defaults for both.
            max_num_encoder_input_tokens=max_num_batched_tokens,
            encoder_cache_size=max_num_batched_tokens,
        ),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


def _apply(config, capabilities):
    _apply_chunked_prefill_policy(config, capabilities, _FakeModel)


def test_declared_support_keeps_chunked_prefill():
    config = _vllm_config(max_num_batched_tokens=3000)

    _apply(config, {"supports_chunked_prefill": True})

    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.scheduler_config.disable_chunked_mm_input is True

    # a model that takes an item's rows inside each chunk keeps the incoming value:
    # vLLM's default lets it cut items, an operator's --disable-chunked-mm-input
    # keeps every item whole
    for incoming in (False, True):
        config = _vllm_config(max_num_batched_tokens=3000)
        config.scheduler_config.disable_chunked_mm_input = incoming
        _apply(
            config,
            {
                "supports_chunked_prefill": True,
                "supports_chunked_multimodal_input": True,
            },
        )
        assert config.scheduler_config.enable_chunked_prefill is True
        assert config.scheduler_config.disable_chunked_mm_input is incoming

    for bad in (
        {"supports_chunked_multimodal_input": 1},
        {
            "supports_chunked_multimodal_input": True,
            "supports_multimodal_prefill_resume": False,
        },
    ):
        for chunked in (True, False):  # (checked with chunked prefill off too)
            with pytest.raises(ValueError, match="supports_chunked_multimodal_input"):
                _apply(_vllm_config(), {"supports_chunked_prefill": chunked, **bad})


def test_declared_support_leaves_the_scheduler_budget_alone():
    # Resume offsets are floored by the tt-metal generator, so the plugin
    # passes max_num_batched_tokens through. That includes vLLM's unset
    # 2048/8192 defaults: chunked prefill is on, so those *are* the split size.
    config = _vllm_config(
        max_num_batched_tokens=3000, long_prefill_token_threshold=1000
    )

    _apply(config, {"supports_chunked_prefill": True})

    assert config.scheduler_config.max_num_batched_tokens == 3000
    assert config.scheduler_config.long_prefill_token_threshold == 1000


def test_vllm_serve_default_budget_is_kept():
    config = _vllm_config(max_num_batched_tokens=2048, max_model_len=16384)

    _apply(config, {"supports_chunked_prefill": True})

    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.scheduler_config.max_num_batched_tokens == 2048


def test_llm_class_default_budget_is_kept():
    config = _vllm_config(max_num_batched_tokens=8192, max_model_len=16384)

    _apply(config, {"supports_chunked_prefill": True})

    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.scheduler_config.max_num_batched_tokens == 8192


@pytest.mark.parametrize(
    ("max_num_scheduled_tokens", "expected", "limit"),
    [
        (None, None, (16384, "max_num_batched_tokens")),
        (2048, 16384, (16384, "max_num_scheduled_tokens")),
        # vLLM also caps a request at max_num_batched_tokens, so a larger
        # max_num_scheduled_tokens does not raise the per-request limit.
        (32768, 32768, (16384, "max_num_batched_tokens")),
    ],
)
@pytest.mark.parametrize("was_enabled", [True, False])
def test_undeclared_model_loses_chunked_prefill_and_gets_a_full_prompt_budget(
    max_num_scheduled_tokens: int | None,
    expected: int | None,
    limit: tuple[int, str],
    was_enabled: bool,
) -> None:
    """Unsplit scheduling budgets cover a whole prompt regardless of initial flags."""
    config = _vllm_config(
        max_num_scheduled_tokens=max_num_scheduled_tokens,
        enable_chunked_prefill=was_enabled,
    )

    _apply(config, {"supports_prefix_caching": True})

    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.scheduler_config.max_num_batched_tokens == 16384
    assert config.scheduler_config.max_num_scheduled_tokens == expected
    assert config.scheduler_config.long_prefill_token_threshold == 0
    assert _effective_prefill_step_limit(config.scheduler_config) == limit


def test_model_without_any_capabilities_loses_chunked_prefill():
    config = _vllm_config()

    _apply(config, None)

    assert config.scheduler_config.enable_chunked_prefill is False


def test_unsplit_prefill_leaves_chunked_mm_input_enabled():
    # vLLM raises outright when this is set and one mm item is larger than
    # max_num_batched_tokens, e.g. a VL model pinned to a short max_model_len.
    # With prefill never split the flag is inert, so it must stay off.
    config = _vllm_config(max_num_batched_tokens=2048, max_model_len=2048)

    _apply(config, {"supports_prefix_caching": True})

    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.scheduler_config.disable_chunked_mm_input is False


def test_undeclared_model_zeroes_the_long_prefill_threshold():
    # The base scheduler applies this cap before it consults
    # enable_chunked_prefill, so leaving it set would still split a prefill.
    config = _vllm_config(enable_chunked_prefill=False)

    _apply(config, None)

    assert config.scheduler_config.long_prefill_token_threshold == 0
    assert config.scheduler_config.max_num_batched_tokens == 16384


def test_token_budget_is_left_alone_when_it_already_covers_the_model_len():
    config = _vllm_config(max_num_batched_tokens=32768)

    _apply(config, None)

    assert config.scheduler_config.max_num_batched_tokens == 32768


def test_declared_support_with_the_flag_off_falls_back_to_the_unsplit_policy():
    config = _vllm_config(enable_chunked_prefill=False)

    _apply(config, {"supports_chunked_prefill": True})

    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.scheduler_config.long_prefill_token_threshold == 0
    assert config.scheduler_config.disable_chunked_mm_input is False


def test_block_output_model_loses_chunked_prefill_even_when_declared():
    config = _vllm_config(max_num_batched_tokens=3000, max_model_len=16384)

    _apply(
        config,
        {"supports_chunked_prefill": True, "output_tokens_per_step": 256},
    )

    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.scheduler_config.max_num_batched_tokens == 16384
    assert config.scheduler_config.long_prefill_token_threshold == 0
    assert config.scheduler_config.disable_chunked_mm_input is False


@pytest.mark.parametrize("was_enabled", [True, False])
def test_unsplit_prefill_never_runs_out_of_encoder_budget(was_enabled):
    # Out of encoder budget or encoder cache, the base scheduler schedules only
    # the tokens before a multimodal item even with chunked prefill off. Sized
    # to all in-flight tokens, neither can bind.
    config = _vllm_config(
        enable_chunked_prefill=was_enabled,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        max_num_seqs=8,
    )

    _apply(config, None)

    sched = config.scheduler_config
    assert sched.max_num_encoder_input_tokens == 8 * 2048
    assert sched.encoder_cache_size == 8 * 2048


def test_split_prefill_keeps_the_encoder_budget():
    config = _vllm_config(max_num_batched_tokens=3000)

    _apply(config, {"supports_chunked_prefill": True})

    assert config.scheduler_config.max_num_encoder_input_tokens == 3000
    assert config.scheduler_config.encoder_cache_size == 3000
