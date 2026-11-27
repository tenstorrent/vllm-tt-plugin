# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""How declared model capabilities and the legacy name rules combine."""

import pytest

# vLLM's own bootstrap resolves the platform plugin, which imports the plugin.
# Let vLLM finish importing itself first.
import vllm  # noqa: F401  isort: skip

from vllm_tt_plugin import capabilities


def _model_class(name="TestModel", **model_capabilities):
    """A stand-in TT model class declaring the given capabilities."""
    return type(name, (), {"model_capabilities": model_capabilities})


@pytest.fixture(autouse=True)
def fresh_legacy_warnings(monkeypatch):
    monkeypatch.setattr(capabilities, "_warned_legacy", set())
    monkeypatch.delenv("TT_LLAMA_TEXT_VER", raising=False)
    monkeypatch.delenv("TT_QWEN3_TEXT_VER", raising=False)


@pytest.fixture
def warnings(monkeypatch):
    calls = []
    monkeypatch.setattr(
        capabilities.logger, "warning", lambda *args: calls.append(args)
    )
    return calls


def test_declared_capability_reads_the_declared_value():
    model_class = _model_class(supports_chunked_prefill=True, supports_tt_lane_dp=0)
    declared = capabilities.declared_capability

    assert declared(model_class, "supports_chunked_prefill") is True
    assert declared(model_class, "supports_tt_lane_dp") is False
    assert declared(model_class, "supports_topk_logprobs") is None


def test_declared_capability_is_none_without_model_capabilities():
    bare = type("BareModel", (), {})

    assert capabilities.declared_capability(bare, "supports_chunked_prefill") is None
    assert capabilities.declared_capability(None, "supports_chunked_prefill") is None


def test_declared_topk_logprobs_enables_any_model_type():
    model_class = _model_class(supports_topk_logprobs=True)

    assert capabilities.supports_topk_logprobs(model_class, "qwen4_exp")


def test_declared_false_disables_topk_logprobs_for_gpt_oss():
    model_class = _model_class(supports_topk_logprobs=False)

    assert not capabilities.supports_topk_logprobs(model_class, "gpt_oss")


def test_undeclared_topk_logprobs_falls_back_to_gpt_oss_model_type():
    assert capabilities.supports_topk_logprobs(_model_class(), "gpt_oss")
    assert not capabilities.supports_topk_logprobs(_model_class(), "llama")


def test_legacy_fallback_warns_once_per_class_and_capability(warnings):
    gpt_oss = _model_class("GptOssForCausalLM")

    capabilities.supports_topk_logprobs(gpt_oss, "gpt_oss")
    capabilities.supports_topk_logprobs(gpt_oss, "gpt_oss")
    capabilities.supports_tt_lane_dp(gpt_oss)

    assert len(warnings) == 2
    assert {call[2] for call in warnings} == {
        "supports_topk_logprobs",
        "supports_tt_lane_dp",
    }


def test_no_warning_when_declared_or_when_legacy_rule_disables(warnings):
    capabilities.supports_chunked_prefill(
        _model_class(supports_chunked_prefill=True), "gemma4"
    )
    capabilities.supports_chunked_prefill(_model_class(), "llama")

    assert warnings == []


def test_mrope_model_needs_request_rope_deltas_by_default():
    assert capabilities.needs_request_rope_deltas(_model_class(), uses_mrope=True)


def test_mrope_model_that_owns_its_deltas_needs_none():
    model_class = _model_class(supports_model_owned_rope_deltas=True)

    assert not capabilities.needs_request_rope_deltas(model_class, uses_mrope=True)


def test_non_mrope_model_needs_no_rope_deltas():
    assert not capabilities.needs_request_rope_deltas(_model_class(), uses_mrope=False)


def test_galaxy_env_var_needs_the_galaxy_version(monkeypatch):
    monkeypatch.setenv("TT_LLAMA_TEXT_VER", "tt_transformers")

    assert not capabilities.supports_tt_lane_dp(_model_class("LlamaForCausalLM"))


def test_prefill_occupied_slots_only_when_declared():
    accepts = capabilities.accepts_prefill_occupied_slots
    assert accepts(_model_class(accepts_prefill_occupied_slots=True)) is True
    assert accepts(_model_class(accepts_prefill_occupied_slots=False)) is False
    assert accepts(_model_class()) is False


def test_row_split_decision_only_when_declared():
    exposes = capabilities.exposes_row_split_decision
    assert exposes(_model_class(exposes_row_split_decision=True)) is True
    assert exposes(_model_class(exposes_row_split_decision=False)) is False
    assert exposes(_model_class()) is False
