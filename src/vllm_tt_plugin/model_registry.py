# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Registers TT model classes with vLLM's ``ModelRegistry``.

``register_tt_models`` registers ``TT_MODEL_CLASS_OVERRIDES`` entries,
``EXTRA_MODELS_DIR`` bundles, and the built-in map, in that precedence.
``register_tt_models_from_plugin`` is the ``vllm.general_plugins`` entry point.
Entries are lazy ``module:Class`` strings. The platform imports this module,
so it imports the platform only inside the entry point.
"""

import json
import os
import sys
from collections.abc import Iterator
from typing import TYPE_CHECKING

from vllm_tt_plugin.exceptions import VTTValueError
from vllm_tt_plugin.logger import init_tt_logger

if TYPE_CHECKING:
    from vllm.model_executor.models.registry import _ModelRegistry

__all__ = [
    "VTTModelRegistryError",
    "register_tt_models",
    "register_tt_models_from_plugin",
    "register_tt_test_models",
]

logger = init_tt_logger(__name__)


class VTTModelRegistryError(VTTValueError):
    """Reports an invalid TT model registration setting or a missing registration."""


_DIFFUSION_GEMMA_TT_ARCHITECTURES = {
    "DiffusionGemmaForBlockDiffusion": "TTDiffusionGemmaForBlockDiffusion",
    "DiffusionGemmaForCausalLM": "TTDiffusionGemmaForCausalLM",
}
"""Checkpoint DiffusionGemma architectures mapped to their TT aliases."""

_TEXT_VERSION_TARGETS: dict[str, tuple[str, dict[str, str]]] = {
    "TT_LLAMA_TEXT_VER": (
        "TTLlamaForCausalLM",
        {
            "ttt_compat": "models.ttt_compat.tt.generator_vllm:LlamaForCausalLM",
            "llama3_70b_galaxy": (
                "models.demos.llama3_70b_galaxy.tt.generator_vllm:LlamaForCausalLM"
            ),
            "llama31_8b_qb2": (
                "models.demos.llama31_8b_qb2.tt.generator_vllm:LlamaForCausalLM"
            ),
        },
    ),
    "TT_QWEN3_TEXT_VER": (
        "TTQwen3ForCausalLM",
        {
            "ttt_compat": "models.ttt_compat.tt.generator_vllm:QwenForCausalLM",
            "qwen3_32b_galaxy": (
                "models.demos.llama3_70b_galaxy.tt.generator_vllm:QwenForCausalLM"
            ),
        },
    ),
}
"""Deprecated ``TT_*_TEXT_VER`` selectors: architecture and target per value."""


def register_tt_models_from_plugin() -> None:
    """Registers TT models and installs their runtime patches in this process.

    The ``vllm.general_plugins`` entry point; vLLM runs it in every process.

    Notes
    -----
    - Without ``ttnn`` it does nothing, so non-TT hosts keep upstream's
      DiffusionGemma.
    - Processes that run no platform hook (engine core, workers) still need
      the DiffusionGemma rewrite.
    """
    try:
        import ttnn  # noqa: F401
    except Exception:
        return
    from vllm_tt_plugin import platform as tt_platform

    register_tt_models(
        register_test_models=_should_pre_register_tt_test_models_from_cli()
    )
    tt_platform._install_diffusion_gemma_architecture_patch()
    tt_platform._install_torch_accelerator_cleanup_patch()


def register_tt_models(register_test_models: bool = False) -> None:
    """Registers TT model classes with vLLM's ``ModelRegistry``.

    Order: ``TT_MODEL_CLASS_OVERRIDES``, ``EXTRA_MODELS_DIR`` bundles,
    DiffusionGemma aliases, the built-in map (unless
    ``TT_VLLM_BUILTIN_MODELS`` disables it), then test models. Overrides
    replace existing entries; the rest register only if missing, so earlier
    steps win and repeat calls are no-ops.

    Parameters
    ----------
    register_test_models
        Also register the test models; its truth value is used.

    Raises
    ------
    VTTModelRegistryError
        A malformed override entry or an unknown ``TT_*_TEXT_VER`` value.

    Notes
    -----
    vLLM resolves the bare checkpoint architecture before the platform adds
    ``TT``, so some built-ins also take the bare name:

    - Gemma4: vLLM's fallback for its nested config fails; the text-only TT
      class serves all six names.
    - Kolibri-1: the bare name replaces vLLM's entry; its HF config type is
      registered first.
    - GLM-5.3-Flash: vLLM keeps the bare names; only ``TT`` names select TT.
    """
    from vllm.model_executor.models.registry import ModelRegistry

    for _arch, _target in _tt_model_class_overrides().items():
        # Unconditional: the registry already holds every upstream architecture.
        _tt_arch = _arch if _arch.startswith("TT") else "TT" + _arch
        for _name in dict.fromkeys((_tt_arch, _arch)):
            ModelRegistry.register_model(_name, _target)
        logger.info("Applied TT_MODEL_CLASS_OVERRIDES: %s -> %s", _tt_arch, _target)

    _register_models_from_extra_dir(ModelRegistry)

    _diffusion_gemma_target = (
        "models.experimental.diffusion_gemma.tt.generator_vllm:"
        "DiffusionGemmaForCausalLM"
    )
    for arch in (
        "DiffusionGemmaForCausalLM",
        *_DIFFUSION_GEMMA_TT_ARCHITECTURES.values(),
    ):
        _register_model_if_missing(ModelRegistry, arch, _diffusion_gemma_target)

    if not _builtin_models_enabled():
        if register_test_models:
            register_tt_test_models()
        return

    # Llama3.1/3.2 - Text
    _register_text_version(ModelRegistry, "TT_LLAMA_TEXT_VER")

    # Llama3.2 - Vision
    _register_model_if_missing(
        ModelRegistry,
        "TTMllamaForConditionalGeneration",
        "models.ttt_compat.tt.generator_vllm:MllamaForConditionalGeneration",
    )

    # Qwen2.5 - Text
    path_qwen_text = "models.ttt_compat.tt.generator_vllm:QwenForCausalLM"
    _register_model_if_missing(ModelRegistry, "TTQwen2ForCausalLM", path_qwen_text)

    # Qwen3 - Text
    _register_text_version(ModelRegistry, "TT_QWEN3_TEXT_VER")

    # Qwen3.5 - Text
    _register_model_if_missing(
        ModelRegistry,
        "TTQwen3_5ForConditionalGeneration",
        "models.demos.blackhole.qwen36.tt.qwen36_vllm:Qwen36ForCausalLM",
    )

    # Qwen2.5 - Vision
    _register_model_if_missing(
        ModelRegistry,
        "TTQwen2_5_VLForConditionalGeneration",
        "models.demos.qwen25_vl.tt.generator_vllm:Qwen2_5_VLForConditionalGeneration",
    )

    # Qwen3 - Vision
    _register_model_if_missing(
        ModelRegistry,
        "TTQwen3VLForConditionalGeneration",
        "models.demos.qwen3_vl.tt.generator_vllm:Qwen3VLForConditionalGeneration",
    )

    # Qwen3-ForcedAligner - word timestamps (pooling, token_classify)
    _register_model_if_missing(
        ModelRegistry,
        "TTQwen3ASRForcedAlignerForTokenClassification",
        "models.demos.audio.qwen3_asr.tt.generator_vllm:"
        "Qwen3ASRForcedAlignerForTokenClassification",
    )

    # Mistral - Text only
    _register_model_if_missing(
        ModelRegistry,
        "TTMistralForCausalLM",
        "models.ttt_compat.tt.generator_vllm:MistralForCausalLM",
    )

    # Mistral 3 - Multimodal (Vision + Text)
    _register_model_if_missing(
        ModelRegistry,
        "TTMistral3ForConditionalGeneration",
        "models.ttt_compat.tt.generator_vllm:Mistral3ForConditionalGeneration",
    )

    # Gemma3
    _register_model_if_missing(
        ModelRegistry,
        "TTGemma3ForConditionalGeneration",
        "models.ttt_compat.tt.generator_vllm:Gemma3ForConditionalGeneration",
    )

    # Gemma4: bare names too; see Notes.
    _gemma4_target = "models.demos.gemma4.tt.generator_vllm:Gemma4ForCausalLM"
    for arch in (
        "Gemma4ForCausalLM",
        "Gemma4ForConditionalGeneration",
        "Gemma4UnifiedForConditionalGeneration",
        "TTGemma4ForCausalLM",
        "TTGemma4ForConditionalGeneration",
        "TTGemma4UnifiedForConditionalGeneration",
    ):
        _register_model_if_missing(ModelRegistry, arch, _gemma4_target)

    # Kolibri-1: bare name replaces vLLM's; see Notes.
    _register_kolibri1_hf_config()
    _kolibri1_target = (
        "models.autoports.aleph_alpha_kolibri_1_bf16.tt.generator_vllm:"
        "KolibriForCausalLM"
    )
    _register_model_over_upstream(
        ModelRegistry, "Kolibri1ForCausalLM", _kolibri1_target
    )
    _register_model_if_missing(ModelRegistry, "TTKolibri1ForCausalLM", _kolibri1_target)

    # GLM-5.3-Flash: TT names only; see Notes.
    _glm53_target = (
        "models.demos.glm53_flash.tt.generator_vllm_stack:GLM53StackForCausalLM"
    )
    for arch in ("TTGlm5NextForConditionalGeneration", "TTGlm5NextForCausalLM"):
        _register_model_if_missing(ModelRegistry, arch, _glm53_target)

    # DeepseekV3
    _register_model_if_missing(
        ModelRegistry,
        "TTDeepseekV3ForCausalLM",
        "models.demos.deepseek_v3.tt.generator_vllm:DeepseekV3ForCausalLM",
    )

    # GPT-OSS
    _register_model_if_missing(
        ModelRegistry,
        "TTGptOssForCausalLM",
        "models.ttt_compat.tt.generator_vllm:GptOssForCausalLM",
    )

    if register_test_models:
        register_tt_test_models()


def register_tt_test_models() -> None:
    """Registers the non-production TT test models, each only if missing."""
    from vllm.model_executor.models.registry import ModelRegistry

    # Fake model for testing multi-process inference on T3000
    _register_model_if_missing(
        ModelRegistry,
        "TTDummyT3000MultiProcessModel",
        "models.vllm_test_utils.t3000_multiproc_test.test_model:DummyT3000MultiProcessModel",
    )

    # Fake model which does nothing, for measuring vLLM host overheads
    _register_model_if_missing(
        ModelRegistry,
        "TTDummyNoOpModel",
        "models.vllm_test_utils.no_op_test.test_model:DummyNoOpModel",
    )

    # Fake model implementing the speculative-decoding contract, host-only
    _register_model_if_missing(
        ModelRegistry,
        "TTDummySpecDecodeModel",
        "models.vllm_test_utils.spec_test.test_model:DummySpecDecodeModel",
    )

    # Fake model for testing multi-host inference on dual Galaxy
    _register_model_if_missing(
        ModelRegistry,
        "TTDummyDualGlxModel",
        "models.vllm_test_utils.dual_glx_ccl_test.test_model:DummyDualGlxModel",
    )


def _should_pre_register_tt_test_models_from_cli() -> bool:
    """Whether ``--additional-config`` in ``sys.argv`` sets ``tt.register_test_models``.

    Registration can run before ``VllmConfig`` exists, so the command line is read.
    True only for the JSON value ``true``; the last parsable flag wins.
    """
    argv = list(sys.argv[1:])

    def _parse_namespaced_config(raw: str) -> dict | None:
        try:
            parsed = json.loads(raw)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    cfg = None
    for i, arg in enumerate(argv):
        if "=" in arg:
            flag, value = arg.split("=", 1)
            if flag.replace("_", "-") == "--additional-config":
                cfg = _parse_namespaced_config(value) or cfg
        elif arg.replace("_", "-") == "--additional-config" and i + 1 < len(argv):
            cfg = _parse_namespaced_config(argv[i + 1]) or cfg

    tt_config = cfg.get("tt", {}) if cfg else {}
    return bool(
        isinstance(tt_config, dict) and tt_config.get("register_test_models") is True
    )


def _tt_model_class_overrides() -> dict[str, str]:
    """Parses ``TT_MODEL_CLASS_OVERRIDES`` into an architecture-to-target map.

    Entries are comma-separated ``Architecture=module.path:ClassName``; blank
    entries are ignored. Each override covers only the alias it names.

    Returns
    -------
    dict[str, str]
        Architecture as written to target; empty if unset. Last repeat wins.

    Raises
    ------
    VTTModelRegistryError
        An entry lacks ``=``, an architecture, or a ``:`` in the target.
    """
    raw = os.getenv("TT_MODEL_CLASS_OVERRIDES", "").strip()
    if not raw:
        return {}
    overrides: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        arch, sep, target = entry.partition("=")
        arch = arch.strip()
        target = target.strip()
        if not sep or not arch or ":" not in target:
            raise VTTModelRegistryError(
                f"TT_MODEL_CLASS_OVERRIDES entry {entry!r} is not of the form "
                "'Architecture=module.path:ClassName'"
            )
        overrides[arch] = target
    return overrides


def _iter_extra_model_bundles() -> Iterator[tuple[str, str, str]]:
    """Finds the model bundles under ``EXTRA_MODELS_DIR``.

    A bundle is a subdirectory whose ``vllm_metadata.json`` has ``arch`` and
    ``main_class``. Invalid paths and metadata are skipped with a warning.

    Yields
    ------
    tuple[str, str, str]
        ``(folder, arch, main_class)``, in folder-name order.
    """
    base = os.getenv("EXTRA_MODELS_DIR")
    if not base:
        return

    if not os.path.isdir(base):
        logger.warning("EXTRA_MODELS_DIR=%s is not a directory; ignoring.", base)
        return

    for name in sorted(os.listdir(base)):
        folder = os.path.join(base, name)
        if not os.path.isdir(folder):
            continue

        meta_path = os.path.join(folder, "vllm_metadata.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path) as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            logger.warning(
                "Skipping %s: cannot read vllm_metadata.json (%s)", folder, exc
            )
            continue

        arch = data.get("arch")
        main_class = data.get("main_class")
        if not arch or not main_class:
            logger.warning(
                "Skipping %s: vllm_metadata.json needs 'arch' and 'main_class'.",
                folder,
            )
            continue

        yield folder, arch, main_class


def _register_models_from_extra_dir(ModelRegistry: "_ModelRegistry") -> int:
    """Registers each ``EXTRA_MODELS_DIR`` bundle under its ``TT``-prefixed name.

    Appends each bundle folder to ``sys.path`` so vLLM can import the adapter;
    installed packages of the same name still win. Returns the bundle count,
    including already-registered ones.
    """
    count = 0

    for folder, arch, main_class in _iter_extra_model_bundles():
        if folder not in sys.path:
            sys.path.append(folder)

        tt_arch = arch if arch.startswith("TT") else "TT" + arch
        _register_model_if_missing(ModelRegistry, tt_arch, main_class)

        logger.info(
            "Registered TT model %s -> %s (from EXTRA_MODELS_DIR/%s)",
            tt_arch,
            main_class,
            os.path.basename(folder),
        )

        count += 1

    return count


def _builtin_models_enabled() -> bool:
    """Whether to register the built-in map; ``TT_VLLM_BUILTIN_MODELS=0`` disables it.

    ``false``, ``no``, and ``off`` also disable it, case-insensitively.
    """
    val = os.getenv("TT_VLLM_BUILTIN_MODELS")
    if val is None:
        return True
    return val.strip().lower() not in ("0", "false", "no", "off")


def _register_text_version(ModelRegistry: "_ModelRegistry", env_var: str) -> None:
    """Registers the built-in class a deprecated ``TT_*_TEXT_VER`` selects.

    Unset selects ``ttt_compat`` silently. ``ttt_compat`` or ``tt_transformers``
    selects it and warns to unset; a demo value selects the demo class and
    warns with the equivalent ``TT_MODEL_CLASS_OVERRIDES`` entry.

    Parameters
    ----------
    env_var
        A key of ``_TEXT_VERSION_TARGETS``.

    Raises
    ------
    VTTModelRegistryError
        The value has no registered class.
    """
    arch, targets = _TEXT_VERSION_TARGETS[env_var]

    version = os.getenv(env_var)

    if version is None:
        target = targets["ttt_compat"]

    elif version in ("ttt_compat", "tt_transformers"):
        target = targets["ttt_compat"]

        logger.warning_once(
            "%s is deprecated and will be removed in a future release; %s=%s "
            "selects the default ttt_compat class. Unset %s instead.",
            env_var,
            env_var,
            version,
            env_var,
        )

    elif version in targets:
        target = targets[version]

        logger.warning_once(
            "%s is deprecated and will be removed in a future release. Replace "
            "%s=%s with TT_MODEL_CLASS_OVERRIDES=%s=%s.",
            env_var,
            env_var,
            version,
            arch,
            target,
        )

    else:
        raise VTTModelRegistryError(
            f"Unsupported {env_var}={version!r}; pick one of {sorted(targets)}, "
            "or unset it and select a class with TT_MODEL_CLASS_OVERRIDES"
        )

    _register_model_if_missing(ModelRegistry, arch, target)


def _register_kolibri1_hf_config() -> None:
    """Makes ``model_type: kolibri1`` loadable by ``AutoConfig``.

    Transformers has no Kolibri-1 config; the TT adapter reads every field
    from ``config.json``, so a plain ``PretrainedConfig`` suffices.
    """
    from transformers import AutoConfig, PretrainedConfig

    class Kolibri1Config(PretrainedConfig):
        model_type = "kolibri1"

    AutoConfig.register("kolibri1", Kolibri1Config, exist_ok=True)


def _register_model_if_missing(
    ModelRegistry: "_ModelRegistry",
    model_arch: str,
    model_path: str,
) -> None:
    """Registers ``model_arch`` unless the registry already has it.

    Makes repeated registration a no-op and keeps earlier entries.
    """
    if model_arch not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(model_arch, model_path)


def _register_model_over_upstream(
    ModelRegistry: "_ModelRegistry", model_arch: str, model_path: str
) -> None:
    """Registers ``model_arch`` unless a non-vLLM entry already holds it.

    Replaces upstream vLLM's entry but keeps an override or bundle entry.
    """
    entry = ModelRegistry.models.get(model_arch)
    if entry is None or getattr(entry, "module_name", "").startswith("vllm."):
        ModelRegistry.register_model(model_arch, model_path)
