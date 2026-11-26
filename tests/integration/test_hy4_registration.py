# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hy4-preview: the TT-prefixed HYV4 name resolves to the engine adapter."""

import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

import vllm_tt_plugin.platform as tt_platform

HY4_TARGET = (
    "models.experimental.hy4_preview.fused.serve.generator_vllm_engine:"
    "HYV4EngineForCausalLM"
)


def test_hy4_tt_architecture_resolves_to_the_tt_adapter(monkeypatch):
    from vllm.model_executor.models.registry import ModelRegistry

    monkeypatch.delenv("TT_MODEL_CLASS_OVERRIDES", raising=False)
    monkeypatch.delenv("TT_VLLM_BUILTIN_MODELS", raising=False)
    tt_platform.register_tt_models()

    entry = ModelRegistry.models["TTHYV4ForCausalLM"]
    assert f"{entry.module_name}:{entry.class_name}" == HY4_TARGET
    # The checkpoint's bare name stays upstream's: vLLM resolves it before the
    # platform prefixes the architecture, and the prefix selects the adapter.
    entry = ModelRegistry.models["HYV4ForCausalLM"]
    assert f"{entry.module_name}:{entry.class_name}" != HY4_TARGET


def test_an_operator_override_selects_another_hy4_class(monkeypatch):
    from vllm.model_executor.models.registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.delenv("TT_VLLM_BUILTIN_MODELS", raising=False)
    monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", "TTHYV4ForCausalLM=pkg.mod:Other")
    tt_platform.register_tt_models()

    entry = ModelRegistry.models["TTHYV4ForCausalLM"]
    assert f"{entry.module_name}:{entry.class_name}" == "pkg.mod:Other"
