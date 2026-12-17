# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Registers TT model classes with vLLM's ``ModelRegistry``.

``register_tt_models`` registers ``TT_MODEL_CLASS_OVERRIDES`` entries,
``EXTRA_MODELS_DIR`` bundles, and the built-in map, in that precedence.
Entries are lazy ``module:Class`` strings. The platform, the worker, and
``vllm_tt_plugin.entrypoints`` call it; this module imports none of them.
"""

import functools
import importlib
import json
import os
import sys
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

from vllm_tt_plugin.exceptions import VTTValueError
from vllm_tt_plugin.logger import init_tt_logger

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.model_executor.models.registry import _ModelRegistry

__all__ = [
    "DIFFUSION_GEMMA_TT_ARCHITECTURES",
    "VTTModelRegistryError",
    "cli_requests_test_models",
    "register_tt_models",
]

logger = init_tt_logger(__name__)


class VTTModelRegistryError(VTTValueError):
    """Reports an invalid TT model registration setting or a missing registration."""


class _TextVersionSelector(NamedTuple):
    """A deprecated ``TT_*_TEXT_VER`` selector.

    Attributes
    ----------
    arch
        TT architecture the selector controls.
    targets
        ``module:Class`` target per accepted value; ``ttt_compat`` is the default.
    """

    arch: str
    targets: dict[str, str]


_COMPAT_MODULE = "models.ttt_compat.tt.generator_vllm"
_GALAXY_MODULE = "models.demos.llama3_70b_galaxy.tt.generator_vllm"
_QWEN36 = "models.demos.blackhole.qwen36.tt.qwen36_vllm:Qwen36ForCausalLM"
_GEMMA4 = "models.demos.gemma4.tt.generator_vllm:Gemma4ForCausalLM"
_GLM53 = "models.demos.glm53_flash.tt.generator_vllm_stack:GLM53StackForCausalLM"
_KOLIBRI1 = (
    "models.autoports.aleph_alpha_kolibri_1_bf16.tt.generator_vllm:KolibriForCausalLM"
)

DIFFUSION_GEMMA_TT_ARCHITECTURES = {
    "DiffusionGemmaForBlockDiffusion": "TTDiffusionGemmaForBlockDiffusion",
    "DiffusionGemmaForCausalLM": "TTDiffusionGemmaForCausalLM",
}
"""Checkpoint DiffusionGemma architectures mapped to their TT aliases."""

_DIFFUSION_GEMMA_MODELS = dict.fromkeys(
    ("DiffusionGemmaForCausalLM", *DIFFUSION_GEMMA_TT_ARCHITECTURES.values()),
    "models.experimental.diffusion_gemma.tt.generator_vllm:DiffusionGemmaForCausalLM",
)
"""DiffusionGemma names; registered even with the built-in map disabled."""

_TEXT_VERSION_SELECTORS = {
    "TT_LLAMA_TEXT_VER": _TextVersionSelector(
        "TTLlamaForCausalLM",
        {
            "ttt_compat": f"{_COMPAT_MODULE}:LlamaForCausalLM",
            "llama3_70b_galaxy": f"{_GALAXY_MODULE}:LlamaForCausalLM",
            "llama31_8b_qb2": (
                "models.demos.llama31_8b_qb2.tt.generator_vllm:LlamaForCausalLM"
            ),
        },
    ),
    "TT_QWEN3_TEXT_VER": _TextVersionSelector(
        "TTQwen3ForCausalLM",
        {
            "ttt_compat": f"{_COMPAT_MODULE}:QwenForCausalLM",
            "qwen3_32b_galaxy": f"{_GALAXY_MODULE}:QwenForCausalLM",
        },
    ),
}
"""Deprecated ``TT_*_TEXT_VER`` selectors by env var name."""

_BUILTIN_MODELS = {
    "TTCohereForCausalLM": f"{_COMPAT_MODULE}:CohereForCausalLM",
    "TTExaone4_5_ForConditionalGeneration": (
        f"{_COMPAT_MODULE}:Exaone4_5_ForConditionalGeneration"
    ),
    "TTMllamaForConditionalGeneration": (
        f"{_COMPAT_MODULE}:MllamaForConditionalGeneration"
    ),
    "TTQwen2ForCausalLM": f"{_COMPAT_MODULE}:QwenForCausalLM",
    "TTQwen3_5ForConditionalGeneration": _QWEN36,
    "TTQwen3_5MoeForConditionalGeneration": _QWEN36,
    "TTQwen2_5_VLForConditionalGeneration": (
        "models.demos.qwen25_vl.tt.generator_vllm:Qwen2_5_VLForConditionalGeneration"
    ),
    "TTQwen3VLForConditionalGeneration": (
        "models.demos.qwen3_vl.tt.generator_vllm:Qwen3VLForConditionalGeneration"
    ),
    "TTQwen3ASRForcedAlignerForTokenClassification": (
        "models.demos.audio.qwen3_asr.tt.generator_vllm:"
        "Qwen3ASRForcedAlignerForTokenClassification"
    ),
    "TTMistralForCausalLM": f"{_COMPAT_MODULE}:MistralForCausalLM",
    "TTMistral3ForConditionalGeneration": (
        f"{_COMPAT_MODULE}:Mistral3ForConditionalGeneration"
    ),
    "TTGemma3ForConditionalGeneration": (
        f"{_COMPAT_MODULE}:Gemma3ForConditionalGeneration"
    ),
    "Gemma4ForCausalLM": _GEMMA4,
    "Gemma4ForConditionalGeneration": _GEMMA4,
    "Gemma4UnifiedForConditionalGeneration": _GEMMA4,
    "TTGemma4ForCausalLM": _GEMMA4,
    "TTGemma4ForConditionalGeneration": _GEMMA4,
    "TTGemma4UnifiedForConditionalGeneration": _GEMMA4,
    "TTKolibri1ForCausalLM": _KOLIBRI1,
    "TTGlm5NextForConditionalGeneration": _GLM53,
    "TTGlm5NextForCausalLM": _GLM53,
    "TTDeepseekV3ForCausalLM": (
        "models.demos.deepseek_v3.tt.generator_vllm:DeepseekV3ForCausalLM"
    ),
    "TTHYV4ForCausalLM": (
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine:"
        "HYV4EngineForCausalLM"
    ),
    "TTGptOssForCausalLM": f"{_COMPAT_MODULE}:GptOssForCausalLM",
}
"""Built-in architectures and targets, each registered only if missing."""

_UPSTREAM_REPLACED_MODELS = {"Kolibri1ForCausalLM": _KOLIBRI1}
"""Built-ins that replace upstream vLLM's entry; see ``register_tt_models``."""

_TEST_MODELS = {
    "TTDummyT3000MultiProcessModel": (
        "models.vllm_test_utils.t3000_multiproc_test.test_model:"
        "DummyT3000MultiProcessModel"
    ),
    "TTDummyNoOpModel": "models.vllm_test_utils.no_op_test.test_model:DummyNoOpModel",
    "TTDummySpecDecodeModel": (
        "models.vllm_test_utils.spec_test.test_model:DummySpecDecodeModel"
    ),
    "TTDummyDualGlxModel": (
        "models.vllm_test_utils.dual_glx_ccl_test.test_model:DummyDualGlxModel"
    ),
}
"""Non-production test models: multi-process, no-op, spec-decode, dual Galaxy."""


def register_tt_models(register_test_models: bool = False) -> None:
    """Registers TT model classes with vLLM's ``ModelRegistry``.

    Order: ``TT_MODEL_CLASS_OVERRIDES``, ``EXTRA_MODELS_DIR`` bundles,
    DiffusionGemma aliases, the built-in map (unless
    ``TT_VLLM_BUILTIN_MODELS`` disables it), then test models. Overrides
    replace existing entries. Bundles can replace upstream bare names
    and supply a Transformers config over the built-in default. The built-in map is
    ``_TEXT_VERSION_SELECTORS``, ``_BUILTIN_MODELS``, and
    ``_UPSTREAM_REPLACED_MODELS``.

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

    - Gemma4: vLLM 0.34 has its own Gemma4 classes, so only the ``TT``
      names select the text-only TT class; the bare names apply only when
      vLLM lacks them.
    - Kolibri-1: the bare name replaces vLLM's entry; its HF config type is
      registered first.
    - GLM-5.3-Flash: vLLM keeps the bare names; only ``TT`` names select TT.
    """
    from vllm.model_executor.models.registry import ModelRegistry

    for arch, target in _parse_overrides().items():
        tt_arch = arch if arch.startswith("TT") else "TT" + arch
        for name in dict.fromkeys((tt_arch, arch)):
            if _target_of(ModelRegistry, name) == target:
                continue
            ModelRegistry.register_model(name, target)
            logger.info(
                "Registered TT model %s -> %s (from TT_MODEL_CLASS_OVERRIDES)",
                name,
                target,
            )

    builtins_enabled = _builtin_models_enabled()
    if builtins_enabled:
        _register_kolibri1_hf_config()

    _register_bundles(ModelRegistry)
    _register_missing(ModelRegistry, _DIFFUSION_GEMMA_MODELS)

    if builtins_enabled:
        for env_var in _TEXT_VERSION_SELECTORS:
            _register_text_version(ModelRegistry, env_var)

        _register_missing(ModelRegistry, _BUILTIN_MODELS)

        for arch, target in _UPSTREAM_REPLACED_MODELS.items():
            if _register_over_upstream(ModelRegistry, arch, target):
                logger.debug("Registered TT model %s -> %s", arch, target)
    else:
        _log_builtin_models_disabled()

    if register_test_models:
        _register_test_models()


def _register_test_models() -> None:
    """Registers the non-production TT test models, each only if missing."""
    from vllm.model_executor.models.registry import ModelRegistry

    _register_missing(ModelRegistry, _TEST_MODELS)


def cli_requests_test_models() -> bool:
    """Whether ``--additional-config`` in ``sys.argv`` sets ``tt.register_test_models``.

    Registration can run before ``VllmConfig`` exists, so the command line is read.
    True only for the JSON value ``true``; the last parsable flag wins.
    """
    argv = list(sys.argv[1:])

    def _parse_json_object(raw: str) -> dict | None:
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
                cfg = _parse_json_object(value) or cfg
        elif arg.replace("_", "-") == "--additional-config" and i + 1 < len(argv):
            cfg = _parse_json_object(argv[i + 1]) or cfg

    tt_config = cfg.get("tt", {}) if cfg else {}
    return bool(
        isinstance(tt_config, dict) and tt_config.get("register_test_models") is True
    )


def _parse_overrides() -> dict[str, str]:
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
                f"Invalid TT_MODEL_CLASS_OVERRIDES entry {entry!r}. "
                "Expected 'Architecture=module.path:ClassName'."
            )

        overrides[arch] = target

    return overrides


def _iter_bundles() -> Iterator[tuple[str, str, str, dict[str, object]]]:
    """Finds the model bundles under ``EXTRA_MODELS_DIR``.

    A bundle is a subdirectory whose ``vllm_metadata.json`` has ``arch`` and
    ``main_class``. Invalid paths and metadata are skipped with a warning.

    Yields
    ------
    tuple[str, str, str, dict[str, object]]
        Folder, architecture, adapter and metadata in folder-name order.
    """
    base = os.getenv("EXTRA_MODELS_DIR")
    if not base:
        return

    if not os.path.isdir(base):
        logger.warning_once("Skipping EXTRA_MODELS_DIR=%r. Expected a directory.", base)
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
            logger.warning_once(
                "Skipping bundle %s. Cannot read vllm_metadata.json (%s).", folder, exc
            )
            continue

        if not isinstance(data, dict):
            logger.warning_once(
                "Skipping bundle %s. Expected a JSON object in vllm_metadata.json.",
                folder,
            )
            continue

        arch = data.get("arch")
        main_class = data.get("main_class")
        if not isinstance(arch, str) or not arch.strip():
            logger.warning_once(
                "Skipping bundle %s. Invalid arch=%r. Expected a nonempty string.",
                folder,
                arch,
            )
            continue
        try:
            _split_bundle_target("main_class", main_class)
        except VTTModelRegistryError as exc:
            logger.warning_once("Skipping bundle %s. %s", folder, exc)
            continue

        yield folder, arch, main_class, data


def _split_bundle_target(field: str, target: object) -> tuple[str, str]:
    """Splits a bundle class reference without importing its module.

    Raises
    ------
    VTTModelRegistryError
        The field is not a dotted module path and class separated by one colon.
    """
    if isinstance(target, str):
        module, _, name = target.partition(":")
        if (
            name.isidentifier()
            and all(module.split("."))
            and not any(char.isspace() for char in module)
        ):
            return module, name
    raise VTTModelRegistryError(
        f"Invalid {field}={target!r}. Expected 'module.path:ClassName'."
    )


def _register_bundles(registry: "_ModelRegistry") -> int:
    """Registers TT adapters and optional bare names and Transformers configs.

    Appends each bundle folder to ``sys.path`` so vLLM can import the adapter;
    installed packages of the same name still win. Returns the bundle count,
    including already-registered ones.
    """
    count = 0

    for folder, arch, main_class, metadata in _iter_bundles():
        if folder not in sys.path:
            sys.path.append(folder)

        if "hf_config" in metadata:
            _register_bundle_config(folder, metadata["hf_config"])

        tt_arch = arch if arch.startswith("TT") else "TT" + arch
        changed: list[str] = []
        if (
            metadata.get("register_bare_arch") is True
            and arch != tt_arch
            and _register_over_upstream(registry, arch, main_class)
        ):
            changed.append(arch)

        if _register_if_missing(registry, tt_arch, main_class):
            changed.append(tt_arch)

        for name in changed:
            logger.info(
                "Registered TT model %s -> %s (from EXTRA_MODELS_DIR/%s)",
                name,
                main_class,
                os.path.basename(folder),
            )

        count += 1

    return count


def _register_bundle_config(folder: str, spec: object) -> None:
    """Registers a bundle's configuration with Transformers ``AutoConfig``.

    Parameters
    ----------
    folder
        Bundle directory already on ``sys.path``, used to identify warnings.
    spec
        Raw ``hf_config`` value from ``vllm_metadata.json``. A model type
        creates a plain ``PretrainedConfig`` subclass. A ``module:ConfigClass``
        reference imports a subclass and uses its nonempty ``model_type``.

    Notes
    -----
    Registration replaces any existing config for the same model type.
    Validation, import and registration failures produce one warning per
    distinct error and allow adapter registration to continue.
    """
    from transformers import AutoConfig

    try:
        config = _resolve_bundle_config(spec)
        AutoConfig.register(config.model_type, config, exist_ok=True)
    except VTTModelRegistryError as exc:
        logger.warning_once("Skipping hf_config in bundle %s. %s", folder, exc)
    except Exception as exc:
        logger.warning_once(
            "Skipping hf_config=%r in bundle %s (%s).", spec, folder, exc
        )


def _resolve_bundle_config(spec: object) -> type["PretrainedConfig"]:
    """Builds a plain config class or imports the bundle's config subclass.

    Raises
    ------
    VTTModelRegistryError
        The spec is invalid or the class lacks a usable model type.
    """
    from transformers import PretrainedConfig

    if not isinstance(spec, str) or not spec.strip():
        raise VTTModelRegistryError(
            f"Invalid hf_config={spec!r}. "
            "Expected a model type or 'module:ConfigClass'."
        )
    spec = spec.strip()
    if ":" not in spec:
        return type(f"{spec}Config", (PretrainedConfig,), {"model_type": spec})

    module, name = _split_bundle_target("hf_config", spec)
    config = getattr(importlib.import_module(module), name)
    if not isinstance(config, type) or not issubclass(config, PretrainedConfig):
        raise VTTModelRegistryError(
            f"Invalid hf_config={spec!r}. Expected a PretrainedConfig subclass."
        )
    if not isinstance(config.model_type, str) or not config.model_type.strip():
        raise VTTModelRegistryError(
            f"Invalid hf_config={spec!r}. Expected a nonempty model_type."
        )
    return config


def _builtin_models_enabled() -> bool:
    """Whether to register the built-in map; ``TT_VLLM_BUILTIN_MODELS=0`` disables it.

    ``false``, ``no``, and ``off`` also disable it, case-insensitively.
    """
    val = os.getenv("TT_VLLM_BUILTIN_MODELS")
    if val is None:
        return True
    return val.strip().lower() not in ("0", "false", "no", "off")


def _register_text_version(registry: "_ModelRegistry", env_var: str) -> None:
    """Registers the built-in class a deprecated ``TT_*_TEXT_VER`` selects.

    Unset selects ``ttt_compat`` silently. ``ttt_compat`` or ``tt_transformers``
    selects it and warns to unset; a demo value selects the demo class and
    warns with the equivalent ``TT_MODEL_CLASS_OVERRIDES`` entry.

    Parameters
    ----------
    env_var
        A key of ``_TEXT_VERSION_SELECTORS``.

    Raises
    ------
    VTTModelRegistryError
        The value has no registered class.
    """
    arch, targets = _TEXT_VERSION_SELECTORS[env_var]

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
            f"Invalid {env_var}={version!r}. Expected one of {sorted(targets)}. "
            "Alternatively, unset it and select a class with TT_MODEL_CLASS_OVERRIDES."
        )

    _register_missing(registry, {arch: target})


def _register_kolibri1_hf_config() -> None:
    """Makes ``model_type: kolibri1`` loadable by ``AutoConfig``.

    Transformers has no Kolibri-1 config; the TT adapter reads every field
    from ``config.json``, so a plain ``PretrainedConfig`` suffices.
    """
    from transformers import AutoConfig, PretrainedConfig

    class Kolibri1Config(PretrainedConfig):
        model_type = "kolibri1"

    AutoConfig.register("kolibri1", Kolibri1Config, exist_ok=True)


def _register_missing(registry: "_ModelRegistry", models: Mapping[str, str]) -> None:
    """Registers each missing architecture of ``models`` and logs it at DEBUG."""
    for arch, target in models.items():
        if _register_if_missing(registry, arch, target):
            logger.debug("Registered TT model %s -> %s", arch, target)


def _register_if_missing(registry: "_ModelRegistry", arch: str, target: str) -> bool:
    """Registers ``arch`` unless the registry already has it; returns whether it did.

    Makes repeated registration a no-op and keeps earlier entries.
    """
    if arch in registry.get_supported_archs():
        return False

    registry.register_model(arch, target)

    return True


def _register_over_upstream(registry: "_ModelRegistry", arch: str, target: str) -> bool:
    """Registers ``arch`` unless a non-vLLM entry holds it; returns whether it did.

    Replaces upstream vLLM's entry but keeps an override or bundle entry.
    """
    entry = registry.models.get(arch)
    if entry is not None and not getattr(entry, "module_name", "").startswith("vllm."):
        return False

    registry.register_model(arch, target)

    return True


def _target_of(registry: "_ModelRegistry", arch: str) -> str | None:
    """Returns the ``module:Class`` registered for ``arch``.

    None if ``arch`` is missing or registered as a class object, which has
    no import path.
    """
    entry = registry.models.get(arch)
    if not hasattr(entry, "module_name"):
        return None
    return f"{entry.module_name}:{entry.class_name}"


@functools.cache
def _log_builtin_models_disabled() -> None:
    """Logs, once per process, that ``TT_VLLM_BUILTIN_MODELS`` disabled the map."""
    logger.info(
        "TT_VLLM_BUILTIN_MODELS=%s: built-in TT models are not registered.",
        os.getenv("TT_VLLM_BUILTIN_MODELS"),
    )
