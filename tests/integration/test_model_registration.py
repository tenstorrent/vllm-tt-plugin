# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Model registration: built-in TT adapters and ``TT_MODEL_CLASS_OVERRIDES``.

``register_tt_models`` registers operator overrides first, then the built-in
map. These tests read the resulting ``ModelRegistry`` entries.
"""

from dataclasses import dataclass

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

from vllm_tt_plugin import model_registry
from vllm_tt_plugin.model_registry import VTTModelRegistryError


def _target(arch: str) -> str:
    """The ``module:Class`` target the registry holds for ``arch``."""
    from vllm.model_executor.models.registry import ModelRegistry

    entry = ModelRegistry.models[arch]
    return f"{entry.module_name}:{entry.class_name}"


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
    monkeypatch: pytest.MonkeyPatch, case: BuiltinCase
):
    """Built-in names map to the TT adapter; upstream names stay upstream's."""
    from vllm.model_executor.models.registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.delenv("TT_MODEL_CLASS_OVERRIDES", raising=False)
    monkeypatch.delenv("TT_VLLM_BUILTIN_MODELS", raising=False)

    model_registry.register_tt_models()

    for arch in case.tt_archs:
        assert _target(arch) == case.target, f"{arch} is not the TT adapter"
    for arch in case.upstream_archs:
        assert _target(arch) != case.target, f"{arch} lost upstream's class"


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
    """``TT_MODEL_CLASS_OVERRIDES`` parsing and its precedence over built-ins."""

    def test_unset_is_empty(self, monkeypatch: pytest.MonkeyPatch):
        """An unset variable yields no overrides."""
        monkeypatch.delenv("TT_MODEL_CLASS_OVERRIDES", raising=False)
        assert model_registry._parse_overrides() == {}

    def test_parse_multiple_entries(self, monkeypatch: pytest.MonkeyPatch):
        """Comma-separated entries parse; whitespace and empty entries are ignored."""
        monkeypatch.setenv(
            "TT_MODEL_CLASS_OVERRIDES",
            "ArchA=pkg.mod:ClassA , ArchB=other.mod:ClassB,",
        )
        assert model_registry._parse_overrides() == {
            "ArchA": "pkg.mod:ClassA",
            "ArchB": "other.mod:ClassB",
        }

    @pytest.mark.parametrize(
        "raw",
        [
            "ArchOnlyNoTarget",
            "Arch=missing.colon.Class",
            "=pkg.mod:Class",
        ],
        ids=["no-equals", "no-colon", "empty-arch"],
    )
    def test_malformed_entry_raises(self, monkeypatch: pytest.MonkeyPatch, raw: str):
        """An entry not of the form ``Arch=module:Class`` raises."""
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", raw)
        with pytest.raises(VTTModelRegistryError, match="TT_MODEL_CLASS_OVERRIDES"):
            model_registry._parse_overrides()

    def test_applied_before_builtins(self, monkeypatch: pytest.MonkeyPatch):
        """An override wins over the built-in target for the same architecture.

        It is registered first, and the built-ins register only if missing.
        """
        registered = self._record_registrations(monkeypatch, {}, setdefault=True)
        monkeypatch.setenv(
            "TT_MODEL_CLASS_OVERRIDES",
            "Gemma4ForCausalLM=models.demos.gemma4.tt.generator_vllm:Gemma4MTPForCausalLM",
        )

        model_registry.register_tt_models()

        assert (
            registered["Gemma4ForCausalLM"]
            == "models.demos.gemma4.tt.generator_vllm:Gemma4MTPForCausalLM"
        ), "the built-in target replaced the override"
        assert (
            registered["Gemma4ForConditionalGeneration"]
            == "models.demos.gemma4.tt.generator_vllm:Gemma4ForCausalLM"
        ), "an architecture without an override lost its built-in target"

    def test_replaces_an_architecture_already_registered(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """An override replaces an architecture already in the registry.

        The registry holds every architecture upstream vLLM ships, so an
        override registered only when the name is missing would be dropped.
        """
        registered = self._record_registrations(
            monkeypatch,
            {
                "TTGemma4ForCausalLM": (
                    "models.demos.gemma4.tt.generator_vllm:Gemma4ForCausalLM"
                )
            },
        )
        target = "models.demos.gemma4.tt.generator_vllm:Gemma4DFlashForCausalLM"
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", f"TTGemma4ForCausalLM={target}")

        model_registry.register_tt_models()

        assert registered["TTGemma4ForCausalLM"] == target, (
            "the override was dropped for an existing architecture"
        )

    def test_registers_the_tt_prefixed_name(self, monkeypatch: pytest.MonkeyPatch):
        """A bare-name override registers both the bare and ``TT`` names.

        ``check_and_update_config`` prefixes checkpoint architectures with
        ``TT`` before the registry lookup.
        """
        registered = self._record_registrations(monkeypatch, {})
        target = "pkg.mod:MyClass"
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", f"Gemma4ForCausalLM={target}")

        model_registry.register_tt_models()

        assert registered["TTGemma4ForCausalLM"] == target, (
            "the TT-prefixed name, which vLLM resolves, was not overridden"
        )
        assert registered["Gemma4ForCausalLM"] == target

    def test_kept_over_a_builtin_that_replaces_upstream(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """An override survives a built-in that replaces upstream's bare name.

        Kolibri-1's built-in replaces only upstream vLLM's bare-name entry.
        """
        from vllm.model_executor.models.registry import ModelRegistry

        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        monkeypatch.setenv(
            "TT_MODEL_CLASS_OVERRIDES", "Kolibri1ForCausalLM=pkg.mod:OperatorKolibri"
        )

        model_registry.register_tt_models()

        for arch in ("Kolibri1ForCausalLM", "TTKolibri1ForCausalLM"):
            assert _target(arch) == "pkg.mod:OperatorKolibri", (
                f"the Kolibri-1 built-in replaced the override of {arch}"
            )

    @staticmethod
    def _record_registrations(
        monkeypatch: pytest.MonkeyPatch,
        registered: dict[str, str],
        *,
        setdefault: bool = False,
    ) -> dict[str, str]:
        """Route ``ModelRegistry`` registration into ``registered``.

        ``setdefault=True`` keeps the first target per architecture; otherwise
        each registration replaces the previous one, as upstream does.
        """
        from vllm.model_executor.models.registry import ModelRegistry

        monkeypatch.setattr(
            ModelRegistry,
            "get_supported_archs",
            staticmethod(lambda: list(registered)),
        )
        register = registered.setdefault if setdefault else registered.__setitem__
        monkeypatch.setattr(
            ModelRegistry,
            "register_model",
            staticmethod(lambda arch, target: register(arch, target)),
        )
        return registered
