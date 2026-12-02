# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import importlib

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

# Config shims for HF ``model_type`` values the pinned ``transformers`` does not
# know yet, as ``model_type -> "module:function"``. The function registers the
# model's config classes with ``AutoConfig``. It is only imported while
# ``transformers`` lacks the model type, so upgrading ``transformers`` retires
# the shim without an edit here.
_TT_CONFIG_SHIMS = {
    # Qwen3.8 Flash-Next
    "qwen4_exp": (
        "models.demos.qwen38_flash_next.tt.qwen4_exp_config:register_qwen4_exp_config"
    ),
}


def register() -> None:
    """Register TT config shims, models and parsers in every vLLM process."""
    from vllm_tt_plugin.frontend_load import announce
    from vllm_tt_plugin.model_registry import register_tt_models_from_plugin

    # First in the API server, before it starts the engine: the engine inherits
    # where the API server counts its requests in flight.
    announce()
    _register_tt_config_shims()
    register_tt_models_from_plugin()
    _register_tt_reasoning_parsers()
    _register_tt_tool_parsers()


def _register_tt_config_shims() -> None:
    """Register config classes for TT-served model types ``transformers`` lacks.

    vLLM reads a model's config through ``transformers.AutoConfig``, which fails
    on an unknown ``model_type`` before any TT code runs. Registering the shim in
    every process lets vLLM load the config without upgrading ``transformers``.
    A shim that is missing from the installed tt-metal, or fails, is skipped so
    every other model keeps loading; only its own model type stays unknown.
    """
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    for model_type, target in _TT_CONFIG_SHIMS.items():
        if model_type in CONFIG_MAPPING:
            continue

        module_name, func_name = target.split(":")
        try:
            getattr(importlib.import_module(module_name), func_name)()
        except ModuleNotFoundError as exc:
            if exc.name is None or not (
                module_name == exc.name or module_name.startswith(exc.name + ".")
            ):
                _warn_config_shim_failed(model_type, target, exc)
                continue
            logger.debug(
                "Config shim for model_type=%s is not in this tt-metal (%s); skipping.",
                model_type,
                exc,
            )
            continue
        except Exception as exc:
            _warn_config_shim_failed(model_type, target, exc)
            continue

        logger.debug("Registered config shim for model_type=%s", model_type)


def _warn_config_shim_failed(model_type: str, target: str, exc: Exception) -> None:
    logger.warning(
        "Config shim %s for model_type=%s failed (%s: %s); models of this type "
        "will not load.",
        target,
        model_type,
        type(exc).__name__,
        exc,
    )


def _register_tt_reasoning_parsers() -> None:
    """Register reasoning parsers for TT-served models that aren't upstream.

    Kept in the plugin (rather than patched into ``vllm.reasoning``) so it
    carries over unchanged when switching to upstream vLLM. Registered lazily so
    the parser module is only imported when ``--reasoning-parser`` selects it.
    """
    from vllm.reasoning import ReasoningParserManager

    ReasoningParserManager.register_lazy_module(
        "gemma4",
        "vllm_tt_plugin.gemma4_reasoning_parser",
        "Gemma4ReasoningParser",
    )


def _register_tt_tool_parsers() -> None:
    """Register tool-call parsers for TT-served models that aren't upstream.

    Kept in the plugin (rather than patched into ``vllm.tool_parsers``) so it
    carries over unchanged when switching to upstream vLLM. Registered lazily so
    the parser module is only imported when ``--tool-call-parser`` selects it.
    """
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

    ToolParserManager.register_lazy_module(
        "gemma4",
        "vllm_tt_plugin.gemma4_tool_parser",
        "Gemma4ToolParser",
    )


def platform_plugin() -> str | None:
    """Return the TT platform class when TT runtime libraries are present."""
    try:
        import ttnn  # noqa: F401
    except Exception as exc:
        logger.debug("TT plugin platform is not available because: %s", exc)
        return None

    logger.debug("Confirmed TT plugin platform is available because ttnn is found.")
    return "vllm_tt_plugin.platform.TTPlatform"
