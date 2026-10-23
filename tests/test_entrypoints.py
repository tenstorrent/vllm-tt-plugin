# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""The ``vllm.general_plugins`` / ``vllm.platform_plugins`` entry points."""

import sys
import types

import pytest

# vLLM's own bootstrap resolves the platform plugin, which imports the plugin.
# Let vLLM finish importing itself first.
import vllm  # noqa: F401  isort: skip
from transformers.models.auto import configuration_auto
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

from vllm_tt_plugin import entrypoints, model_registry


def test_register_runs_config_shims_before_models_and_parsers(monkeypatch):
    calls = []
    monkeypatch.setattr(
        entrypoints, "_register_tt_config_shims", lambda: calls.append("shims")
    )
    monkeypatch.setattr(
        model_registry, "register_tt_models_from_plugin", lambda: calls.append("models")
    )
    monkeypatch.setattr(
        entrypoints, "_register_tt_reasoning_parsers", lambda: calls.append("reasoning")
    )
    monkeypatch.setattr(
        entrypoints, "_register_tt_tool_parsers", lambda: calls.append("tools")
    )

    entrypoints.register()

    assert calls == ["shims", "models", "reasoning", "tools"]


def test_gemma4_parsers_are_registered_lazily(monkeypatch):
    registered = []

    def record(manager):
        return lambda name, module, cls: registered.append((manager, name, module, cls))

    monkeypatch.setattr(
        ReasoningParserManager, "register_lazy_module", record("reasoning")
    )
    monkeypatch.setattr(ToolParserManager, "register_lazy_module", record("tool"))

    entrypoints._register_tt_reasoning_parsers()
    entrypoints._register_tt_tool_parsers()

    assert registered == [
        (
            "reasoning",
            "gemma4",
            "vllm_tt_plugin.gemma4_reasoning_parser",
            "Gemma4ReasoningParser",
        ),
        ("tool", "gemma4", "vllm_tt_plugin.gemma4_tool_parser", "Gemma4ToolParser"),
    ]


# Config shims. The tests point the shim table at a fake module and give
# ``transformers`` a fake config mapping, so nothing global is registered.


@pytest.fixture
def config_mapping(monkeypatch):
    mapping = {"qwen3_5_moe": object()}
    monkeypatch.setattr(configuration_auto, "CONFIG_MAPPING", mapping)
    return mapping


@pytest.fixture
def shim_module(monkeypatch):
    module = types.ModuleType("tt_test_shim")
    module.calls = []
    module.register = lambda: module.calls.append("registered")
    monkeypatch.setitem(sys.modules, "tt_test_shim", module)
    return module


@pytest.fixture
def warnings(monkeypatch):
    calls = []
    monkeypatch.setattr(entrypoints.logger, "warning", lambda *args: calls.append(args))
    return calls


def test_shim_registers_an_unknown_model_type(monkeypatch, config_mapping, shim_module):
    monkeypatch.setattr(
        entrypoints, "_TT_CONFIG_SHIMS", {"qwen4_exp": "tt_test_shim:register"}
    )

    entrypoints._register_tt_config_shims()

    assert shim_module.calls == ["registered"]


def test_shim_is_skipped_once_transformers_knows_the_model_type(
    monkeypatch, config_mapping, shim_module
):
    config_mapping["qwen4_exp"] = object()
    monkeypatch.setattr(
        entrypoints, "_TT_CONFIG_SHIMS", {"qwen4_exp": "tt_test_shim:register"}
    )

    entrypoints._register_tt_config_shims()

    assert shim_module.calls == []


def test_shim_missing_from_tt_metal_is_skipped_quietly(
    monkeypatch, config_mapping, warnings
):
    monkeypatch.setattr(
        entrypoints,
        "_TT_CONFIG_SHIMS",
        {"qwen4_exp": "tt_no_such_package.tt.config:register"},
    )

    entrypoints._register_tt_config_shims()

    assert warnings == []


def test_shim_with_a_missing_dependency_warns_and_continues(
    monkeypatch, config_mapping, shim_module, warnings
):
    def register():
        import tt_no_such_dependency  # noqa: F401

    shim_module.register = register
    monkeypatch.setattr(
        entrypoints,
        "_TT_CONFIG_SHIMS",
        {"qwen4_exp": "tt_test_shim:register", "other": "tt_test_shim:register"},
    )

    entrypoints._register_tt_config_shims()

    assert [call[2] for call in warnings] == ["qwen4_exp", "other"]


def test_failing_shim_warns_and_later_shims_still_run(
    monkeypatch, config_mapping, shim_module, warnings
):
    broken = types.ModuleType("tt_broken_shim")
    broken.register = lambda: 1 / 0
    monkeypatch.setitem(sys.modules, "tt_broken_shim", broken)
    monkeypatch.setattr(
        entrypoints,
        "_TT_CONFIG_SHIMS",
        {"broken": "tt_broken_shim:register", "qwen4_exp": "tt_test_shim:register"},
    )

    entrypoints._register_tt_config_shims()

    assert len(warnings) == 1
    assert warnings[0][2] == "broken"
    assert shim_module.calls == ["registered"]


def test_qwen4_exp_shim_points_at_tt_metal_config():
    module_name, func_name = entrypoints._TT_CONFIG_SHIMS["qwen4_exp"].split(":")
    module = pytest.importorskip(module_name)

    assert callable(getattr(module, func_name))


# Platform entry point.


def test_platform_plugin_is_unavailable_without_ttnn(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", None)

    assert entrypoints.platform_plugin() is None


def test_platform_plugin_returns_tt_platform_with_ttnn(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))

    assert entrypoints.platform_plugin() == "vllm_tt_plugin.platform.TTPlatform"
