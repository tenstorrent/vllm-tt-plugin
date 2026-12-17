# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Model registration against vLLM's ``ModelRegistry`` and Transformers' ``AutoConfig``.

Covers the built-in map, the deprecated ``TT_*_TEXT_VER`` selectors,
``TT_MODEL_CLASS_OVERRIDES`` precedence, ``EXTRA_MODELS_DIR`` bundles, the
Kolibri-1 config type, and the ``tt.register_test_models`` option. Each test
registers into copies of both registries.
"""

import json
import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

from vllm_tt_plugin import model_registry, platform
from vllm_tt_plugin.logger import _log_once

if TYPE_CHECKING:
    from vllm.model_executor.models.registry import _ModelRegistry

_GEMMA4 = "models.demos.gemma4.tt.generator_vllm"
_COMPAT = "models.ttt_compat.tt.generator_vllm"
_GALAXY = "models.demos.llama3_70b_galaxy.tt.generator_vllm"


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
    CONFIG_MAPPING._extra_content.pop("kolibri1", None)
    for env_var in (
        "TT_MODEL_CLASS_OVERRIDES",
        "TT_VLLM_BUILTIN_MODELS",
        "EXTRA_MODELS_DIR",
        "TT_LLAMA_TEXT_VER",
        "TT_QWEN3_TEXT_VER",
    ):
        monkeypatch.delenv(env_var, raising=False)
    return ModelRegistry


@pytest.fixture
def logs(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Iterator[pytest.LogCaptureFixture]:
    """Captures ``model_registry`` records from INFO up, with a cleared once-cache."""
    monkeypatch.setattr(model_registry.logger, "handlers", [caplog.handler])
    monkeypatch.setattr(model_registry.logger, "propagate", False)
    caplog.set_level(logging.INFO, logger=model_registry.logger.name)
    _log_once.cache_clear()
    yield caplog
    _log_once.cache_clear()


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
    "command-r": BuiltinCase(
        target=f"{_COMPAT}:CohereForCausalLM",
        tt_archs=("TTCohereForCausalLM",),
        upstream_archs=("CohereForCausalLM",),
    ),
    "exaone-4.5": BuiltinCase(
        target=f"{_COMPAT}:Exaone4_5_ForConditionalGeneration",
        tt_archs=("TTExaone4_5_ForConditionalGeneration",),
        upstream_archs=("Exaone4_5_ForConditionalGeneration",),
    ),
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
        tt_archs=(
            "TTQwen3_5ForConditionalGeneration",
            "TTQwen3_5MoeForConditionalGeneration",
        ),
        upstream_archs=(
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
        ),
    ),
}


@pytest.mark.parametrize("case", BUILTIN_CASES.values(), ids=BUILTIN_CASES.keys())
def test_builtin_architectures_resolve_to_the_tt_adapter(
    registry: "_ModelRegistry", case: BuiltinCase
):
    """Built-in names map to the TT adapter; upstream names stay upstream's."""
    upstream = {name: registry.models[name] for name in case.upstream_archs}
    model_registry.register_tt_models()

    for arch in case.tt_archs:
        assert model_registry._target_of(registry, arch) == case.target, (
            f"{arch} is not the TT adapter"
        )
    for arch, entry in upstream.items():
        assert registry.models[arch] is entry, f"{arch} lost upstream's class"


@dataclass(frozen=True)
class SelectorCase:
    """A ``TT_*_TEXT_VER`` value and the class it selects.

    Attributes
    ----------
    env_var
        Selector environment variable.
    value
        Selector value; ``None`` leaves it unset.
    arch
        Architecture the selector registers.
    target
        ``module:Class`` the value selects.
    hint
        Text the deprecation warning must contain; ``None`` expects no warning.
    """

    env_var: str
    value: str | None
    arch: str
    target: str
    hint: str | None


def _selector_case(env_var: str, arch: str, value: str | None, target: str):
    """Builds a case; demo values hint the override, ``ttt_compat`` names hint unset."""
    if value is None:
        hint = None
    elif value in ("ttt_compat", "tt_transformers"):
        hint = f"Unset {env_var}"
    else:
        hint = f"TT_MODEL_CLASS_OVERRIDES={arch}={target}"
    return SelectorCase(env_var, value, arch, target, hint)


_LLAMA = ("TT_LLAMA_TEXT_VER", "TTLlamaForCausalLM")
_QWEN3 = ("TT_QWEN3_TEXT_VER", "TTQwen3ForCausalLM")
SELECTOR_CASES = {
    "llama-unset": _selector_case(*_LLAMA, None, f"{_COMPAT}:LlamaForCausalLM"),
    "llama-ttt_compat": _selector_case(
        *_LLAMA, "ttt_compat", f"{_COMPAT}:LlamaForCausalLM"
    ),
    "llama-tt_transformers": _selector_case(
        *_LLAMA, "tt_transformers", f"{_COMPAT}:LlamaForCausalLM"
    ),
    "llama-galaxy": _selector_case(
        *_LLAMA, "llama3_70b_galaxy", f"{_GALAXY}:LlamaForCausalLM"
    ),
    "llama-qb2": _selector_case(
        *_LLAMA,
        "llama31_8b_qb2",
        "models.demos.llama31_8b_qb2.tt.generator_vllm:LlamaForCausalLM",
    ),
    "qwen3-unset": _selector_case(*_QWEN3, None, f"{_COMPAT}:QwenForCausalLM"),
    "qwen3-galaxy": _selector_case(
        *_QWEN3, "qwen3_32b_galaxy", f"{_GALAXY}:QwenForCausalLM"
    ),
}


class TestTextVersionSelectors:
    """Deprecated ``TT_*_TEXT_VER`` values still select their class, with a warning."""

    @pytest.mark.parametrize("case", SELECTOR_CASES.values(), ids=SELECTOR_CASES.keys())
    def test_selects_the_class_and_warns_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
        registry: "_ModelRegistry",
        logs: pytest.LogCaptureFixture,
        case: SelectorCase,
    ):
        """Each value registers its class; a set value warns once per process."""
        if case.value is not None:
            monkeypatch.setenv(case.env_var, case.value)

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        assert model_registry._target_of(registry, case.arch) == case.target
        warnings = [
            record.getMessage()
            for record in logs.records
            if record.levelno == logging.WARNING and case.env_var in record.getMessage()
        ]
        if case.hint is None:
            assert warnings == []
        else:
            assert len(warnings) == 1, warnings
            assert case.hint in warnings[0]

    @pytest.mark.usefixtures("registry")
    def test_rejects_a_removed_value(self, monkeypatch: pytest.MonkeyPatch):
        """A value with no class, such as the removed ``llama2_70b``, raises."""
        monkeypatch.setenv("TT_LLAMA_TEXT_VER", "llama2_70b")

        with pytest.raises(model_registry.VTTModelRegistryError, match="llama2_70b"):
            model_registry.register_tt_models()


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

    def test_replaces_a_class_object_registration(
        self, monkeypatch: pytest.MonkeyPatch, registry: "_ModelRegistry"
    ):
        """An override replaces an architecture registered as a class object.

        vLLM accepts a class as well as a ``module:Class`` string; an earlier
        general plugin can register either.
        """
        import torch

        class EagerModel(torch.nn.Module):
            pass

        for arch in ("Gemma4ForCausalLM", "TTGemma4ForCausalLM"):
            registry.register_model(arch, EagerModel)
        target = "pkg.mod:MyClass"
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", f"Gemma4ForCausalLM={target}")

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        for arch in ("Gemma4ForCausalLM", "TTGemma4ForCausalLM"):
            assert model_registry._target_of(registry, arch) == target, (
                f"the override did not replace the class registered for {arch}"
            )

    def test_registers_the_tt_prefixed_name(
        self,
        monkeypatch: pytest.MonkeyPatch,
        registry: "_ModelRegistry",
        logs: pytest.LogCaptureFixture,
    ) -> None:
        """A bare-name override registers both names, replacing upstream's.

        ``check_and_update_config`` prefixes checkpoint architectures with
        ``TT`` before the registry lookup.
        """
        target = "pkg.mod:MyClass"
        monkeypatch.setenv("TT_MODEL_CLASS_OVERRIDES", f"Gemma4ForCausalLM={target}")

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        for name in ("Gemma4ForCausalLM", "TTGemma4ForCausalLM"):
            assert logs.text.count(f" {name} -> {target}") == 1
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


class TestBundles:
    """``EXTRA_MODELS_DIR`` bundles: registration, precedence, and skip warnings."""

    @pytest.fixture
    def bundles(
        self,
        registry: "_ModelRegistry",
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> Path:
        """An empty ``EXTRA_MODELS_DIR``; ``sys.path`` is restored after the test."""
        monkeypatch.setenv("EXTRA_MODELS_DIR", str(tmp_path))
        monkeypatch.setattr(sys, "path", list(sys.path))
        return tmp_path

    @pytest.mark.parametrize("arch", ["FooForCausalLM", "TTFooForCausalLM"])
    def test_registers_under_the_tt_prefixed_name(
        self,
        registry: "_ModelRegistry",
        bundles: Path,
        logs: pytest.LogCaptureFixture,
        arch: str,
    ):
        """A bundle registers as ``TTFooForCausalLM`` and is importable.

        Repeat calls keep one ``sys.path`` entry and one INFO line.
        """
        folder = self._write(
            bundles, "foo", f'{{"arch": "{arch}", "main_class": "foo_tt:Foo"}}'
        )

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        assert model_registry._target_of(registry, "TTFooForCausalLM") == "foo_tt:Foo"
        assert model_registry._target_of(registry, "FooForCausalLM") is None
        assert sys.path.count(str(folder)) == 1
        infos = [r for r in logs.records if "EXTRA_MODELS_DIR/foo" in r.getMessage()]
        assert len(infos) == 1, infos
        assert "hf_config" not in logs.text

    def test_bundle_only_kolibri(
        self,
        registry: "_ModelRegistry",
        bundles: Path,
        monkeypatch: pytest.MonkeyPatch,
        logs: pytest.LogCaptureFixture,
    ) -> None:
        """A bundle alone loads the checkpoint config and replaces upstream aliases."""
        from transformers import AutoConfig

        monkeypatch.setenv("TT_VLLM_BUILTIN_MODELS", "0")
        arch = "Kolibri1ForCausalLM"
        registry.register_model(arch, "vllm.example:Upstream")
        folder = self._write(
            bundles,
            "kolibri",
            '{"arch": "Kolibri1ForCausalLM", "main_class": "adapter:Kolibri", '
            '"hf_config": "kolibri1", "register_bare_arch": true}',
        )
        (folder / "config.json").write_text(
            '{"model_type": "kolibri1", "sliding_window": 513}'
        )

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        assert AutoConfig.from_pretrained(folder).sliding_window == 513
        for name in (arch, "TT" + arch):
            assert model_registry._target_of(registry, name) == "adapter:Kolibri"
            assert logs.text.count(f" {name} -> adapter:Kolibri") == 1

    def test_custom_config_survives_builtins_and_model_override(
        self, registry: "_ModelRegistry", bundles: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The bundle supplies the config even when the operator selects the adapter."""
        from transformers import AutoConfig

        monkeypatch.setenv(
            "TT_MODEL_CLASS_OVERRIDES", "Kolibri1ForCausalLM=other:Model"
        )
        folder = self._write(
            bundles,
            "custom",
            '{"arch": "Kolibri1ForCausalLM", "main_class": "adapter:Kolibri", '
            '"hf_config": "bundle_config:CustomConfig", "register_bare_arch": true}',
        )
        (folder / "bundle_config.py").write_text(
            "from transformers import PretrainedConfig\n"
            "class CustomConfig(PretrainedConfig):\n"
            "    model_type = 'kolibri1'\n"
        )
        monkeypatch.setitem(sys.modules, "bundle_config", None)
        del sys.modules["bundle_config"]

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        assert (
            type(AutoConfig.for_model("kolibri1"))
            is sys.modules["bundle_config"].CustomConfig
        )
        for name in ("Kolibri1ForCausalLM", "TTKolibri1ForCausalLM"):
            assert model_registry._target_of(registry, name) == "other:Model"

    @pytest.mark.parametrize(
        "spec",
        [
            None,
            {},
            " ",
            "missing_module:Config",
            "builtins:str",
            "transformers:PretrainedConfig",
        ],
    )
    def test_invalid_config_keeps_model(
        self,
        registry: "_ModelRegistry",
        bundles: Path,
        logs: pytest.LogCaptureFixture,
        spec: object,
    ) -> None:
        """Invalid config metadata warns once without dropping the adapter."""
        self._write(
            bundles,
            "foo",
            json.dumps({"arch": "Foo", "main_class": "foo:Foo", "hf_config": spec}),
        )
        model_registry.register_tt_models()
        model_registry.register_tt_models()
        assert model_registry._target_of(registry, "TTFoo") == "foo:Foo"
        warnings = [r for r in logs.records if "hf_config" in r.getMessage()]
        assert [r.levelno for r in warnings] == [logging.WARNING]

    def test_config_registration_error_keeps_model(
        self,
        registry: "_ModelRegistry",
        bundles: Path,
        monkeypatch: pytest.MonkeyPatch,
        logs: pytest.LogCaptureFixture,
    ) -> None:
        """Transformers rejecting a config leaves the model available."""
        from transformers import AutoConfig

        def reject(*args: object, **kwargs: object) -> None:
            """Simulate Transformers validation failure."""
            raise ValueError("invalid config class")

        monkeypatch.setenv("TT_VLLM_BUILTIN_MODELS", "0")
        monkeypatch.setattr(AutoConfig, "register", reject)
        self._write(
            bundles, "foo", '{"arch":"Foo","main_class":"foo:Foo","hf_config":"foo"}'
        )
        model_registry.register_tt_models()
        assert model_registry._target_of(registry, "TTFoo") == "foo:Foo"
        assert "invalid config class" in logs.text

    def test_wins_over_a_builtin(self, registry: "_ModelRegistry", bundles: Path):
        """A bundle registers before the built-ins, which register only if missing."""
        self._write(
            bundles, "qwen3", '{"arch": "Qwen3ForCausalLM", "main_class": "q_tt:Q"}'
        )

        model_registry.register_tt_models()

        assert model_registry._target_of(registry, "TTQwen3ForCausalLM") == "q_tt:Q"

    @pytest.mark.parametrize(
        "metadata",
        ["{not json", "[]", '{"arch": "FooForCausalLM"}'],
        ids=["unreadable", "non-object", "no-main-class"],
    )
    def test_skips_an_invalid_bundle_with_one_warning(
        self,
        registry: "_ModelRegistry",
        bundles: Path,
        logs: pytest.LogCaptureFixture,
        metadata: str,
    ):
        """Invalid metadata skips the bundle and warns once per process."""
        folder = self._write(bundles, "foo", metadata)

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        assert model_registry._target_of(registry, "TTFooForCausalLM") is None
        warnings = [r for r in logs.records if str(folder) in r.getMessage()]
        assert [r.levelno for r in warnings] == [logging.WARNING]

    @pytest.mark.parametrize("target", ["bad", ":Class", "pkg:", "pkg:C:D", "pkg: C"])
    def test_invalid_target_skips_bundle_before_registration(
        self,
        registry: "_ModelRegistry",
        bundles: Path,
        logs: pytest.LogCaptureFixture,
        target: str,
    ) -> None:
        """A malformed adapter leaves no config or aliases and later bundles load."""
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        folder = self._write(
            bundles,
            "bad",
            json.dumps(
                {
                    "arch": "Bad",
                    "main_class": target,
                    "hf_config": "bad_bundle",
                    "register_bare_arch": True,
                }
            ),
        )
        self._write(bundles, "good", '{"arch": "Good", "main_class": "pkg:Good"}')

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        assert str(folder) not in sys.path
        assert "bad_bundle" not in CONFIG_MAPPING
        assert {"Bad", "TTBad"}.isdisjoint(registry.models)
        assert model_registry._target_of(registry, "TTGood") == "pkg:Good"
        warnings = [r for r in logs.records if str(folder) in r.getMessage()]
        assert [r.levelno for r in warnings] == [logging.WARNING]
        assert f"main_class={target!r}" in warnings[0].getMessage()

    @pytest.mark.usefixtures("registry")
    def test_warns_once_for_a_missing_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        logs: pytest.LogCaptureFixture,
    ):
        """A missing ``EXTRA_MODELS_DIR`` is ignored with one warning."""
        base = tmp_path / "missing"
        monkeypatch.setenv("EXTRA_MODELS_DIR", str(base))

        model_registry.register_tt_models()
        model_registry.register_tt_models()

        warnings = [r for r in logs.records if str(base) in r.getMessage()]
        assert [r.levelno for r in warnings] == [logging.WARNING]

    @staticmethod
    def _write(base: Path, name: str, metadata: str) -> Path:
        """Creates bundle ``name`` under ``base`` with ``metadata`` as its JSON."""
        folder = base / name
        folder.mkdir()
        (folder / "vllm_metadata.json").write_text(metadata)
        return folder


@pytest.mark.parametrize("value", ["false", None], ids=["string", "null"])
def test_register_test_models_must_be_a_bool(
    monkeypatch: pytest.MonkeyPatch, value: object
):
    """A non-boolean ``tt.register_test_models`` raises before any registration.

    The string ``"false"`` is truthy, so accepting it would register test models.
    """
    calls: list[object] = []
    monkeypatch.setattr(platform, "register_tt_models", calls.append)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1
        ),
        lora_config=None,
        model_config=SimpleNamespace(max_logprobs=20, multimodal_config=None),
        structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
        speculative_config=None,
        additional_config={"tt": {"register_test_models": value}},
    )

    with pytest.raises(
        model_registry.VTTModelRegistryError, match="register_test_models"
    ):
        platform.TTPlatform._apply_check_and_update_config(config)

    assert calls == []
