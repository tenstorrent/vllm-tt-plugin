# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Activates TT model/parser registration and optional TT platform discovery.

vLLM invokes ``register`` and ``platform_plugin`` through package entry points.
Model and parser registration imports are deferred until activation so importing
this module does not initialize vLLM or load model-output parsers.
"""

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)


def register() -> None:
    """Registers TT models and missing model-output parsers in this vLLM process."""
    from vllm_tt_plugin.parsers.registration import register_parsers

    _activate_models()
    _apply_detok_prime_tail()
    _apply_harm_cache()
    register_parsers()


def _apply_detok_prime_tail() -> None:
    """VLLM_DETOK_PRIME_TAIL=N (default off): prime the API server's detokenizer
    with the last N prompt ids only (see detok_tail)."""
    try:
        from vllm_tt_plugin.detok_tail import apply

        apply(logger)
    except Exception as exc:  # never block serving on this optimisation
        logger.warning("VLLM_DETOK_PRIME_TAIL not applied: %s", exc)


def _apply_harm_cache() -> None:
    """VLLM_HARM_CACHE=1 (default off): cache the API server's Harmony render
    per message (see harm_cache)."""
    try:
        from vllm_tt_plugin.harm_cache import apply

        apply(logger)
    except Exception as exc:  # never block serving on this optimisation
        logger.warning("VLLM_HARM_CACHE not applied: %s", exc)


def platform_plugin() -> str | None:
    """Return the TT platform class when TT runtime libraries are present."""
    try:
        import ttnn  # noqa: F401
    except Exception as exc:
        logger.debug("TT plugin platform is not available because: %s", exc)
        return None

    logger.debug("Confirmed TT plugin platform is available because ttnn is found.")
    return "vllm_tt_plugin.platform.TTPlatform"


def _activate_models() -> None:
    """Registers TT models and installs their runtime patches in this process.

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
    from vllm_tt_plugin import model_registry, spec_admission
    from vllm_tt_plugin import platform as tt_platform

    model_registry.register_tt_models(
        register_test_models=model_registry.cli_requests_test_models()
    )
    spec_admission.register_tt_speculative_methods()
    tt_platform._install_diffusion_gemma_architecture_patch()
    tt_platform._install_torch_accelerator_cleanup_patch()
