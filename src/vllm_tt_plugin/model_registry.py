# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Registers TT model classes with vLLM's ``ModelRegistry``.

``register_tt_models`` registers, in precedence order, operator overrides from
``TT_MODEL_CLASS_OVERRIDES``, bundles under ``EXTRA_MODELS_DIR``, and the
built-in map; ``TT_VLLM_BUILTIN_MODELS=0`` disables the built-in map.
``register_tt_models_from_plugin`` is the ``vllm.general_plugins`` entry point,
and ``register_tt_test_models`` adds the non-production test models.

Registration is lazy: each entry is a ``module:Class`` string that vLLM imports
only when it resolves the architecture. This module never imports
``vllm_tt_plugin.platform`` at import time, because the platform imports it;
the general-plugin entry point imports the platform's runtime patches when it
runs.
"""

import json
import os
import sys

from vllm_tt_plugin.exceptions import VTTValueError
from vllm_tt_plugin.logger import init_tt_logger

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
"""Deprecated ``TT_*_TEXT_VER`` selectors: the TT architecture each controls,
and the ``module:Class`` target registered for each accepted value."""


def register_tt_models_from_plugin() -> None:
    """Entry point used by ``vllm.general_plugins``."""
    # vLLM loads general plugins on EVERY platform; only act when this host
    # can actually serve TT models (the same probe platform_plugin() uses).
    # Upstream owns the bare DiffusionGemma architecture, and rewriting it on
    # a CUDA box (or a TT box whose ttnn install is broken) would redirect
    # upstream serving into an unimportable tt-metal target.
    try:
        import ttnn  # noqa: F401
    except Exception:
        return
    from vllm_tt_plugin import platform as tt_platform

    register_tt_models(
        register_test_models=_should_pre_register_tt_test_models_from_cli()
    )
    # The rewrite must travel with registration: every process that can build
    # a ModelConfig (engine core, workers, the registry subprocess) also loads
    # general plugins, and without the rewrite upstream's DiffusionGemma
    # MODELS_CONFIG_MAP hook fires there before any platform hook runs.
    tt_platform._install_diffusion_gemma_architecture_patch()
    tt_platform._install_torch_accelerator_cleanup_patch()


def register_tt_models(register_test_models=False) -> None:
    from vllm.model_executor.models.registry import ModelRegistry

    # Operator overrides register FIRST: an explicit per-launch
    # TT_MODEL_CLASS_OVERRIDES entry is the most specific intent and wins over
    # bundles and built-ins via the if-missing precedence below.
    for _arch, _target in _tt_model_class_overrides().items():
        # UNCONDITIONAL: ModelRegistry already holds every architecture upstream
        # vLLM ships (362 in vLLM 0.26.0), so if-missing would discard the
        # override with no diagnostic. Upstream permits re-registration. The
        # TT-prefixed form is the one vLLM resolves (see the parser docstring);
        # register the bare form too so nothing depends on which one ran first.
        _tt_arch = _arch if _arch.startswith("TT") else "TT" + _arch
        for _name in dict.fromkeys((_tt_arch, _arch)):
            ModelRegistry.register_model(_name, _target)
        logger.info("Applied TT_MODEL_CLASS_OVERRIDES: %s -> %s", _tt_arch, _target)

    # Dynamic hook: register any bundles dropped under EXTRA_MODELS_DIR. Runs
    # before the built-ins so a distributed bundle can supply a model without
    # touching this file.
    _register_models_from_extra_dir(ModelRegistry)

    # DiffusionGemma aliases register regardless of the builtin-map switch:
    # they are the counterpart of the always-installed checkpoint-architecture
    # rewrite, and skipping them would turn a bundles-only launch into an
    # unactionable "TTDiffusionGemmaForBlockDiffusion is not supported" error
    # naming an architecture the operator never configured. if-missing keeps
    # an EXTRA_MODELS_DIR bundle registered above authoritative.
    _diffusion_gemma_target = (
        "models.experimental.diffusion_gemma.tt.generator_vllm:"
        "DiffusionGemmaForCausalLM"
    )
    for arch in (
        "DiffusionGemmaForCausalLM",
        *_DIFFUSION_GEMMA_TT_ARCHITECTURES.values(),
    ):
        _register_model_if_missing(ModelRegistry, arch, _diffusion_gemma_target)

    # Built-in map. Kept for compatibility; disable with TT_VLLM_BUILTIN_MODELS=0.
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

    # Gemma4 — text-only TT bridge.
    #
    # Gemma4 isn't in vLLM's upstream registry, so without an entry here
    # the upstream architecture resolver falls back to
    # ``TransformersMultiModalForCausalLM`` (because ``hf_config !=
    # hf_text_config`` for Gemma4's nested config — see
    # ``ModelConfig._get_transformers_backend_cls``) and crashes on the
    # ``_processor_factory`` assertion in the multimodal registry. The
    # plugin's later ``TT``-prefix logic runs after that resolution, so
    # it can't help.
    #
    # We register the plain HF arch names directly so upstream resolution
    # finds our class. Since ``Gemma4ForCausalLM`` (the TT class) does not
    # use ``SupportsMultiModal``, vLLM's ``_model_info.supports_multimodal``
    # is False, ``multimodal_config`` is not populated, and the request
    # path stays text-only — which matches what the TT model implements.
    # The ``TT``-prefixed aliases satisfy the plugin's later validation
    # in ``check_and_update_config`` so no override is needed.
    #
    # The 12B checkpoint is the "unified" multimodal variant: its config
    # declares ``architectures: ['Gemma4UnifiedForConditionalGeneration']``
    # with ``model_type: gemma4_unified`` and nested text/vision/audio
    # configs. Without the unified arch registered, the same nested-config
    # fallback resolves it to ``TransformersMultiModalForCausalLM``. We map
    # the unified arch (and its ``TT`` alias) to the same text-only TT class
    # so text-only inference runs on the unified checkpoint.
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

    # Kolibri-1 (Aleph Alpha) model-local autoport, TP4 on Blackhole QB2.
    # The checkpoint's ``model_type: kolibri1`` has no Transformers config
    # class and no auto_map, so vLLM's config load fails before any
    # architecture lookup unless the type is registered in every process
    # (general plugins run in all of them). Upstream resolves the HF name
    # before the TT platform prefixes it, so both spellings are registered.
    # vLLM maps the bare name to its Transformers backend.
    _register_kolibri1_hf_config()
    _kolibri1_target = (
        "models.autoports.aleph_alpha_kolibri_1_bf16.tt.generator_vllm:"
        "KolibriForCausalLM"
    )
    _register_model_over_upstream(
        ModelRegistry, "Kolibri1ForCausalLM", _kolibri1_target
    )
    _register_model_if_missing(ModelRegistry, "TTKolibri1ForCausalLM", _kolibri1_target)

    # GLM-5.3-Flash (tt-metal models/demos/glm53_flash): the persistent-stack
    # adapter over the 32 chips of a Blackhole Galaxy. The checkpoint's
    # architecture is Glm5NextForConditionalGeneration (transformers >= 5.16,
    # model_type glm5_next). vLLM registers the bare Glm5Next names itself and
    # resolves the checkpoint's before the platform prefixes it, so the
    # TT-prefixed names are the ones that select the tt-metal adapter.
    _glm53_target = (
        "models.demos.glm53_flash.tt.generator_vllm_stack:GLM53StackForCausalLM"
    )
    for arch in ("TTGlm5NextForConditionalGeneration", "TTGlm5NextForCausalLM"):
        _register_model_if_missing(ModelRegistry, arch, _glm53_target)

    # DiffusionGemma registers above the builtin-map switch: one complete
    # 256-token canvas per model step. Upstream owns the bare
    # DiffusionGemmaForBlockDiffusion registration; the plugin registers the
    # TT aliases plus the bare DiffusionGemmaForCausalLM name (which exists
    # nowhere upstream), and the early HF-config patch maps both supported
    # checkpoint names to the TT aliases before ModelConfig inspects the
    # registry.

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

    # Optionally register test models if explicitly enabled
    if register_test_models:
        register_tt_test_models()


def register_tt_test_models():
    """Register non-production TT models which are only used for testing."""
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

    # The same, implementing the speculative-decoding contract: the only way to
    # exercise the plugin's speculative path against a real engine, scheduler
    # and worker, and the instrument for measuring what a speculative step
    # costs on the host with no device work under it.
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
    """Return True iff CLI TT config enables TT test models.

    `TTPlatform.pre_register_and_update()` runs before `VllmConfig` is
    constructed, but ModelConfig may inspect architectures early.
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
    """Parse ``TT_MODEL_CLASS_OVERRIDES`` into an {architecture: target} map.

    Format: comma-separated ``Arch=module.path:Class`` entries, e.g.::

        TT_MODEL_CLASS_OVERRIDES = \
            "TTGemma4ForCausalLM=models.demos.gemma4.tt:Gemma4MTPForCausalLM"

    Generic serving-class selection for ANY architecture. Architecture names are
    normalised to the ``TT``-prefixed form, which is the name vLLM actually
    resolves: ``check_and_update_config`` rewrites every checkpoint architecture
    in place with a ``TT`` prefix before registry lookup, so an override keyed on
    the bare name would never be consulted. Either form may be written here.

    Two caveats an operator needs. The override must name the architecture the
    CHECKPOINT resolves to: several aliases can share one target (the built-in
    map registers six names for Gemma4 alone), and overriding one alias leaves
    the others on the default class. And the override is registered
    UNCONDITIONALLY, ahead of bundles and built-ins, so it is authoritative for
    the process -- registering it if-missing silently discarded every override
    naming an architecture upstream vLLM already ships, which is most of them
    (vllm-tt-plugin#118.3).

    Model-specific selection envs are deliberately not added per model type --
    behaviour keyed on model identity is against this repo's gating contract.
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


def _iter_extra_model_bundles():
    """Yield ``(folder, arch, main_class)`` for each bundle under ``EXTRA_MODELS_DIR``.

    ``EXTRA_MODELS_DIR`` is a directory of self-contained per-model bundle
    folders. Each folder holds a ``vllm_metadata.json`` (``arch`` = HF
    architecture name, ``main_class`` = ``"module:Class"`` implementing the vLLM
    generator adapter) plus the adapter class and its dependencies. Any
    distribution tool (e.g. tt-kernel) can drop a bundle folder here and have it
    registered with no source edit to this plugin. Malformed / incomplete folders
    are skipped with a warning.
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


def _register_models_from_extra_dir(ModelRegistry) -> int:
    """Register every model found under ``EXTRA_MODELS_DIR``; return the count.

    Registration is lazy (a ``"module:Class"`` string resolved by vLLM later), so
    a bundle folder that carries its own adapter module must stay importable when
    that resolution happens. We ``append`` the folder to ``sys.path`` (never
    ``insert(0)``, so an installed package of the same name always wins and
    nothing is shadowed); built-in adapters given as a full dotted path resolve
    normally and need no path entry. The arch is registered under the plugin's
    ``TT``-prefixed convention (mirroring ``check_and_update_config``).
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
    """Whether to register the built-in (hard-coded) TT model map.

    Defaults to enabled for backward compatibility. Set
    ``TT_VLLM_BUILTIN_MODELS=0`` to rely solely on ``EXTRA_MODELS_DIR`` (the
    intended end-state once all models ship as bundles). Any of 0/false/no/off
    disables it.
    """
    val = os.getenv("TT_VLLM_BUILTIN_MODELS")
    if val is None:
        return True
    return val.strip().lower() not in ("0", "false", "no", "off")


def _register_text_version(ModelRegistry, env_var: str) -> None:
    """Registers the built-in class a deprecated ``TT_*_TEXT_VER`` selects.

    Unset, the selector registers the ``ttt_compat`` class silently. Set to
    ``ttt_compat`` or the older alias ``tt_transformers``, it registers the same
    class and warns to unset it. Set to a demo value, it registers that demo's
    class and warns with the equivalent ``TT_MODEL_CLASS_OVERRIDES`` entry. The
    selector will be removed in a future release.

    Parameters
    ----------
    ModelRegistry
        vLLM's model registry; the architecture is registered if missing.
    env_var
        A key of ``_TEXT_VERSION_TARGETS``.

    Raises
    ------
    VTTModelRegistryError
        The selector names a value with no registered class.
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
    """Make ``model_type: kolibri1`` loadable by ``AutoConfig``.

    Aleph-Alpha/Kolibri-1 ships only a vLLM plugin upstream; Transformers has
    no config class for it. A plain ``PretrainedConfig`` is enough: every
    field the TT adapter reads (layer_types, sliding_window, head counts,
    max_position_embeddings) comes verbatim from the checkpoint's config.json.
    """
    from transformers import AutoConfig, PretrainedConfig

    class Kolibri1Config(PretrainedConfig):
        model_type = "kolibri1"

    AutoConfig.register("kolibri1", Kolibri1Config, exist_ok=True)


def _register_model_if_missing(ModelRegistry, model_arch: str, model_path: str) -> None:
    """Register `model_arch` only if not already registered.

    This keeps TT model registration idempotent across multiple call sites
    (e.g. APIServer pre-register, TT worker import, and platform config hook).
    """
    if model_arch not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(model_arch, model_path)


def _register_model_over_upstream(
    ModelRegistry, model_arch: str, model_path: str
) -> None:
    """Register `model_arch` in place of vLLM's own entry for it.

    An entry from ``TT_MODEL_CLASS_OVERRIDES`` or ``EXTRA_MODELS_DIR`` is
    registered earlier and stays, as `_register_model_if_missing` keeps it.
    """
    entry = ModelRegistry.models.get(model_arch)
    if entry is None or getattr(entry, "module_name", "").startswith("vllm."):
        ModelRegistry.register_model(model_arch, model_path)
