# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""The model registry seam: which TT architectures get registered, and where."""

import json
import sys

import pytest

# vLLM's own bootstrap resolves the platform plugin, which imports the plugin.
# Let vLLM finish importing itself first.
import vllm  # noqa: F401  isort: skip
from vllm.model_executor.models import registry as vllm_registry

from vllm_tt_plugin import model_registry


class _FakeModelRegistry:
    def __init__(self, existing=None):
        self.models = dict(existing or {})

    def get_supported_archs(self):
        return list(self.models)

    def register_model(self, arch, target):
        self.models[arch] = target


@pytest.fixture
def registry(monkeypatch):
    fake = _FakeModelRegistry()
    monkeypatch.setattr(vllm_registry, "ModelRegistry", fake)
    for env_var in (
        "EXTRA_MODELS_DIR",
        "TT_VLLM_BUILTIN_MODELS",
        "TT_LLAMA_TEXT_VER",
        "TT_QWEN3_TEXT_VER",
        "TT_QWEN35_TEXT_VER",
    ):
        monkeypatch.delenv(env_var, raising=False)
    return fake


def test_builtin_map_registers_tt_prefixed_archs(registry):
    model_registry.register_tt_models()

    assert (
        registry.models["TTGptOssForCausalLM"]
        == "models.tt_transformers.tt.generator_vllm:GptOssForCausalLM"
    )
    assert (
        registry.models["TTQwen3_5ForConditionalGeneration"]
        == "models.demos.blackhole.qwen36.tt.qwen36_vllm:Qwen36ForCausalLM"
    )
    # Gemma4 also registers the plain HF names, see register_tt_models().
    gemma4 = "models.demos.gemma4.tt.generator_vllm:Gemma4ForCausalLM"
    assert registry.models["Gemma4ForCausalLM"] == gemma4
    assert registry.models["TTGemma4UnifiedForConditionalGeneration"] == gemma4
    assert "TTDummyNoOpModel" not in registry.models


def test_flash_next_registers_its_plain_and_tt_arch_names(registry):
    # Nested config like Gemma4: the plain HF name must resolve to the TT class.
    model_registry.register_tt_models()

    flash_next = (
        "models.demos.qwen38_flash_next.tt.qwen38_vllm:Qwen38FlashNextForCausalLM"
    )
    assert registry.models["Qwen4ExpForConditionalGeneration"] == flash_next
    assert registry.models["TTQwen4ExpForConditionalGeneration"] == flash_next


def test_galaxy_env_var_selects_the_galaxy_generator(registry, monkeypatch):
    monkeypatch.setenv("TT_LLAMA_TEXT_VER", "llama3_70b_galaxy")
    monkeypatch.setenv("TT_QWEN3_TEXT_VER", "qwen3_32b_galaxy")

    model_registry.register_tt_models()

    galaxy = "models.demos.llama3_70b_galaxy.tt.generator_vllm"
    assert registry.models["TTLlamaForCausalLM"] == f"{galaxy}:LlamaForCausalLM"
    assert registry.models["TTQwen3ForCausalLM"] == f"{galaxy}:QwenForCausalLM"


def test_unknown_model_version_is_rejected(registry, monkeypatch):
    monkeypatch.setenv("TT_LLAMA_TEXT_VER", "llama5")

    with pytest.raises(ValueError, match="Unsupported TT Llama version"):
        model_registry.register_tt_models()


def test_existing_registration_is_not_overwritten(registry):
    registry.models["TTGptOssForCausalLM"] = "custom.module:GptOss"

    model_registry.register_tt_models()
    model_registry.register_tt_models()

    assert registry.models["TTGptOssForCausalLM"] == "custom.module:GptOss"


def test_extra_models_dir_bundle_registers_without_builtins(
    registry, monkeypatch, tmp_path
):
    bundle = tmp_path / "flash_next"
    bundle.mkdir()
    (bundle / "vllm_metadata.json").write_text(
        json.dumps(
            {"arch": "Qwen4ExpForCausalLM", "main_class": "flash_next_vllm:Model"}
        )
    )
    (tmp_path / "incomplete").mkdir()
    (tmp_path / "incomplete" / "vllm_metadata.json").write_text("{}")
    monkeypatch.setenv("EXTRA_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("TT_VLLM_BUILTIN_MODELS", "0")
    monkeypatch.setattr(sys, "path", list(sys.path))

    model_registry.register_tt_models()

    assert registry.models == {
        "Qwen4ExpForCausalLM": "flash_next_vllm:Model",
        "TTQwen4ExpForCausalLM": "flash_next_vllm:Model",
    }
    assert str(bundle) in sys.path


def _write_bundle(base, arch, main_class):
    bundle = base / "bundle"
    bundle.mkdir()
    (bundle / "vllm_metadata.json").write_text(
        json.dumps({"arch": arch, "main_class": main_class})
    )


def test_extra_models_dir_bundle_takes_both_names_over_the_builtin(
    registry, monkeypatch, tmp_path
):
    # vLLM resolves the plain name first, so it must not stay on the built-in.
    _write_bundle(tmp_path, "Qwen4ExpForConditionalGeneration", "custom:FlashNext")
    monkeypatch.setenv("EXTRA_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))

    model_registry.register_tt_models()

    assert registry.models["Qwen4ExpForConditionalGeneration"] == "custom:FlashNext"
    assert registry.models["TTQwen4ExpForConditionalGeneration"] == "custom:FlashNext"


def test_extra_models_dir_bundle_keeps_the_upstream_vllm_model(
    registry, monkeypatch, tmp_path
):
    registry.models["LlamaForCausalLM"] = "vllm.upstream:LlamaForCausalLM"
    _write_bundle(tmp_path, "TTLlamaForCausalLM", "custom:Llama")
    monkeypatch.setenv("EXTRA_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("TT_VLLM_BUILTIN_MODELS", "0")
    monkeypatch.setattr(sys, "path", list(sys.path))

    model_registry.register_tt_models()

    assert registry.models == {
        "LlamaForCausalLM": "vllm.upstream:LlamaForCausalLM",
        "TTLlamaForCausalLM": "custom:Llama",
    }


def test_test_models_registered_only_when_asked(registry):
    model_registry.register_tt_models(register_test_models=True)

    assert "TTDummyNoOpModel" in registry.models


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], False),
        (["--additional-config", '{"tt": {"register_test_models": true}}'], True),
        (['--additional_config={"tt": {"register_test_models": true}}'], True),
        (["--additional-config", '{"tt": {"register_test_models": "yes"}}'], False),
        (["--additional-config", "not json"], False),
    ],
)
def test_plugin_entry_point_reads_test_models_flag_from_cli(
    monkeypatch, argv, expected
):
    calls = []
    monkeypatch.setattr(
        model_registry,
        "register_tt_models",
        lambda register_test_models: calls.append(register_test_models),
    )
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "model", *argv])

    model_registry.register_tt_models_from_plugin()

    assert calls == [expected]
