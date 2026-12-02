# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hy4-preview: the TT-prefixed HYV4 name resolves to the device engine.

A launch that names no class gets the engine the plugin's serving loop
schedules; the older adapter stays selectable through the operator's override.
"""

import sys
import types

import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

import vllm_tt_plugin.platform as tt_platform
from tests.test_model_scheduled import _config
from vllm_tt_plugin.config import (
    TT_DEVICE_STEP_ENGINE_METHODS,
    TT_MODEL_SCHEDULED_WORKER_CLS,
    get_tt_schedules_device_steps,
)

SERVE = "models.experimental.hy4_preview.fused.serve"
HY4_TARGET = f"{SERVE}.generator_vllm_board:HYV4BoardEngine"
OLDER_TARGET = f"{SERVE}.generator_vllm_engine:HYV4EngineForCausalLM"


def _registered(arch: str) -> str:
    from vllm.model_executor.models.registry import ModelRegistry

    entry = ModelRegistry.models[arch]
    return f"{entry.module_name}:{entry.class_name}"


def _register_on_a_copy(monkeypatch, overrides: str | None) -> None:
    """Run the plugin's registration on a copy of the registry without Hy4."""
    from vllm.model_executor.models.registry import ModelRegistry

    models = dict(ModelRegistry.models)
    models.pop("TTHYV4ForCausalLM", None)
    monkeypatch.setattr(ModelRegistry, "models", models)
    monkeypatch.delenv("TT_VLLM_BUILTIN_MODELS", raising=False)
    if overrides is None:
        monkeypatch.delenv("TT_MODEL_CLASS_OVERRIDES", raising=False)
    else:
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", overrides)
    tt_platform.register_tt_models()


def test_hy4_tt_architecture_resolves_to_the_device_engine(monkeypatch):
    _register_on_a_copy(monkeypatch, None)

    assert _registered("TTHYV4ForCausalLM") == HY4_TARGET
    # The checkpoint's bare name stays upstream's: vLLM resolves it before the
    # platform prefixes the architecture, and the prefix selects the engine.
    assert _registered("HYV4ForCausalLM") not in (HY4_TARGET, OLDER_TARGET)


def test_an_operator_override_selects_the_older_adapter(monkeypatch):
    _register_on_a_copy(monkeypatch, f"TTHYV4ForCausalLM={OLDER_TARGET}")

    assert _registered("TTHYV4ForCausalLM") == OLDER_TARGET


def test_a_launch_without_an_override_is_served_by_the_loop(monkeypatch):
    """The declaration is read off the class the default registration names."""
    from vllm.model_executor.models.registry import ModelRegistry

    _register_on_a_copy(monkeypatch, None)
    # tt-metal is not on a host test's path: a module of the registered name
    # holds a stand-in class with the engine's declaration and its steps.
    module_name, class_name = HY4_TARGET.split(":")
    steps = {name: lambda self, *args: None for name in TT_DEVICE_STEP_ENGINE_METHODS}
    stand_in = types.ModuleType(module_name)
    stand_in.HYV4BoardEngine = type(
        class_name, (), {"model_capabilities": {"device_step_engine": True}, **steps}
    )
    monkeypatch.setitem(sys.modules, module_name, stand_in)

    model_class = ModelRegistry.models["TTHYV4ForCausalLM"].load_model_cls()
    config = _config(model_class)

    assert model_class is stand_in.HYV4BoardEngine
    assert get_tt_schedules_device_steps(config) is True
    assert config.parallel_config.worker_cls == TT_MODEL_SCHEDULED_WORKER_CLS
