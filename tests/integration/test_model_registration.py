# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Model registration against vLLM's ``ModelRegistry`` and Transformers' ``AutoConfig``.

Covers the built-in map, ``TT_MODEL_CLASS_OVERRIDES`` precedence, and the
Kolibri-1 config type. Each test registers into copies of both registries.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

from vllm_tt_plugin import model_registry

if TYPE_CHECKING:
    from vllm.model_executor.models.registry import _ModelRegistry

_GEMMA4 = "models.demos.gemma4.tt.generator_vllm"


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> "_ModelRegistry":
    """vLLM's registry holding only upstream entries, restored after the test.

    Transformers' ``AutoConfig`` mapping is copied too, because registration
    adds the ``kolibri1`` config type. Registration env vars are unset.
    """
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models.registry import ModelRegistry

    upstream = {
        arch: entry
        for arch, entry in ModelRegistry.models.items()
        if getattr(entry, "module_name", "").startswith("vllm.")
    }
    monkeypatch.setattr(ModelRegistry, "models", upstream)
    monkeypatch.setattr(
        CONFIG_MAPPING, "_extra_content", dict(CONFIG_MAPPING._extra_content)
    )
    for env_var in (
        "TT_MODEL_CLASS_OVERRIDES",
        "TT_VLLM_BUILTIN_MODELS",
        "EXTRA_MODELS_DIR",
        "TT_LLAMA_TEXT_VER",
        "TT_QWEN3_TEXT_VER",
    ):
        monkeypatch.delenv(env_var, raising=False)
    return ModelRegistry


@dataclass(frozen=True)
class BuiltinCase:
    """A built-in registration: names served by the TT adapter, and not.

    Attributes
    ----------
    target
        ``module:Class`` of the TT adapter.
    tt_archs
        Architectures that must resolve to ``target``.
    upstream_archs
        Architectures that must keep upstream vLLM's class.
    """

    target: str
    tt_archs: tuple[str, ...]
    upstream_archs: tuple[str, ...] = ()


BUILTIN_CASES = {
    "glm53": BuiltinCase(
        target="models.demos.glm53_flash.tt.generator_vllm_stack:GLM53StackForCausalLM",
        tt_archs=("TTGlm5NextForConditionalGeneration", "TTGlm5NextForCausalLM"),
        # vLLM resolves the bare name before the platform prefixes it.
        upstream_archs=("Glm5NextForConditionalGeneration", "Glm5NextForCausalLM"),
    ),
    "kolibri1": BuiltinCase(
        target=(
            "models.autoports.aleph_alpha_kolibri_1_bf16.tt.generator_vllm"
            ":KolibriForCausalLM"
        ),
        # Upstream ships no Kolibri-1 class, so the bare name is the TT one too.
        tt_archs=("Kolibri1ForCausalLM", "TTKolibri1ForCausalLM"),
    ),
    "qwen36": BuiltinCase(
        target="models.demos.blackhole.qwen36.tt.qwen36_vllm:Qwen36ForCausalLM",
        tt_archs=("TTQwen3_5ForConditionalGeneration",),
    ),
}


@pytest.mark.parametrize("case", BUILTIN_CASES.values(), ids=BUILTIN_CASES.keys())
def test_builtin_architectures_resolve_to_the_tt_adapter(
    registry: "_ModelRegistry", case: BuiltinCase
):
    """Built-in names map to the TT adapter; upstream names stay upstream's."""
    model_registry.register_tt_models()

    for arch in case.tt_archs:
        assert model_registry._target_of(registry, arch) == case.target, (
            f"{arch} is not the TT adapter"
        )
    for arch in case.upstream_archs:
        assert model_registry._target_of(registry, arch) != case.target, (
            f"{arch} lost upstream's class"
        )


@pytest.mark.usefixtures("registry")
def test_kolibri1_config_type_is_loadable_by_autoconfig():
    """Transformers loads the ``kolibri1`` config type the plugin registers."""
    from transformers import AutoConfig, PretrainedConfig

    model_registry._register_kolibri1_hf_config()
    # Registering again must not raise (general plugins run in every process).
    model_registry._register_kolibri1_hf_config()

    config = AutoConfig.for_model(
        "kolibri1", num_hidden_layers=50, sliding_window=513, layer_types=["x"]
    )
    assert isinstance(config, PretrainedConfig)
    assert config.model_type == "kolibri1"
    assert (config.num_hidden_layers, config.sliding_window, config.layer_types) == (
        50,
        513,
        ["x"],
    ), "checkpoint fields must pass through verbatim to the TT adapter"


class TestModelClassOverrides:
    """``TT_MODEL_CLASS_OVERRIDES`` precedence over built-ins and upstream."""

    def test_applied_before_builtins(
        self, monkeypatch: pytest.MonkeyPatch, registry: "_ModelRegistry"
    ):
        """An override wins over the built-in target for the same architecture.

        It is registered first, and the built-ins register only if missing.
        """
        monkeypatch.setenv(
            "TT_MODEL_CLASS_OVERRIDES",
            f"TTGemma4ForCausalLM={_GEMMA4}:Gemma4MTPForCausalLM",
        )

        model_registry.register_tt_models()

        assert (
            model_registry._target_of(registry, "TTGemma4ForCausalLM")
            == f"{_GEMMA4}:Gemma4MTPForCausalLM"
        ), "the built-in target replaced the override"
        assert (
            model_registry._target_of(registry, "TTGemma4ForConditionalGeneration")
            == f"{_GEMMA4}:Gemma4ForCausalLM"
        ), "an architecture without an override lost its built-in target"

    def test_replaces_a_registered_architecture(
        self, monkeypatch: pytest.MonkeyPatch, registry: "_ModelRegistry"
    ):
        """An override set after the built-ins registered still replaces them.

        A process registers several times, so an override registered only if
        missing would be dropped.
        """
        model_registry.register_tt_models()
        target = f"{_GEMMA4}:Gemma4DFlashForCausalLM"
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", f"TTGemma4ForCausalLM={target}")

        model_registry.register_tt_models()

        assert model_registry._target_of(registry, "TTGemma4ForCausalLM") == target, (
            "the override was dropped for an existing architecture"
        )

    def test_registers_the_tt_prefixed_name(
        self, monkeypatch: pytest.MonkeyPatch, registry: "_ModelRegistry"
    ):
        """A bare-name override registers both names, replacing upstream's.

        ``check_and_update_config`` prefixes checkpoint architectures with
        ``TT`` before the registry lookup.
        """
        target = "pkg.mod:MyClass"
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", f"Gemma4ForCausalLM={target}")

        model_registry.register_tt_models()

        assert model_registry._target_of(registry, "TTGemma4ForCausalLM") == target, (
            "the TT-prefixed name, which vLLM resolves, was not overridden"
        )
        assert model_registry._target_of(registry, "Gemma4ForCausalLM") == target, (
            "upstream's bare entry was not replaced"
        )

    def test_kept_over_a_builtin_that_replaces_upstream(
        self, monkeypatch: pytest.MonkeyPatch, registry: "_ModelRegistry"
    ):
        """An override survives a built-in that replaces upstream's bare name.

        Kolibri-1's built-in replaces only upstream vLLM's bare-name entry.
        """
        monkeypatch.setenv(
            "TT_MODEL_CLASS_OVERRIDES", "Kolibri1ForCausalLM=pkg.mod:OperatorKolibri"
        )

        model_registry.register_tt_models()

        for arch in ("Kolibri1ForCausalLM", "TTKolibri1ForCausalLM"):
            assert model_registry._target_of(registry, arch) == (
                "pkg.mod:OperatorKolibri"
            ), f"the Kolibri-1 built-in replaced the override of {arch}"
