# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)


def register() -> None:
    """Register TT models in every vLLM process."""
    from vllm_tt_plugin.model_registry import register_tt_models_from_plugin

    register_tt_models_from_plugin()
    _register_tt_reasoning_parsers()
    _register_tt_tool_parsers()
    _install_prestream_validation()
    _install_dsv41_literal_text()
    _install_hostpath()
    _install_tier_pin()


# Parsers for TT-served models that upstream vLLM lacks. Registered lazily and
# only while the name is free, so a future upstream parser wins.
_TT_REASONING_PARSERS = {
    "kolibri1": (
        "vllm_tt_plugin.kolibri1_reasoning_parser",
        "Kolibri1ReasoningParser",
    ),
    # DSML parser with strict call boundaries; opt-in by name, see the module.
    "deepseek_v41_rel10": (
        "vllm_tt_plugin.deepseek_v41_rel10_parser",
        "DeepSeekV41Rel10ParserReasoningAdapter",
    ),
}
# Kolibri 1 shares the Hermes `<tool_call>...</tool_call>` format.
_TT_TOOL_PARSERS = {
    "kolibri1": ("vllm.tool_parsers.hermes_tool_parser", "Hermes2ProToolParser"),
    "deepseek_v41_rel10": (
        "vllm_tt_plugin.deepseek_v41_rel10_parser",
        "DeepSeekV41Rel10ParserToolAdapter",
    ),
}


def _install_hostpath() -> None:
    """rf-dram host-path trims on the long-prompt time to first token (vllm_tt_plugin.hostpath; each off unless its DSV41_HP_* flag is 1)."""
    from vllm_tt_plugin import hostpath

    hostpath.install()


def _install_tier_pin() -> None:
    """DSV41_TIER=1 (default off): a top-level ``prompt_cache_retention`` of a chat / completion request becomes the pin hint ``vllm_xargs.tt_pin`` (API-server processes only)."""
    import multiprocessing

    if multiprocessing.current_process().name.startswith(("EngineCore", "VllmWorker", "Worker", "DPEngineCore")):
        return
    from vllm_tt_plugin import tier_gate

    tier_gate.install_retention_mirror()


def _install_prestream_validation() -> None:
    """Make a refused streaming request an HTTP error instead of one SSE error event.

    API-server processes only.
    """
    import multiprocessing

    name = multiprocessing.current_process().name
    if name.startswith(("EngineCore", "VllmWorker", "Worker", "DPEngineCore")):
        return
    from vllm_tt_plugin import prestream, tool_arg_typing, tool_result_validation

    if prestream.enabled():
        prestream.install()
    # Installed after prestream, so the tool-result check wraps outermost (it refuses
    # before the engine call).
    tool_result_validation.install()
    tool_arg_typing.install()


def _install_dsv41_literal_text() -> None:
    """1214 prompt encoding for tokenizer-mode deepseek_v41.

    Opt-in with DSV41_PARSER_LITERAL_TEXT=1.
    """
    from vllm_tt_plugin import deepseek_v41_literal_text

    if deepseek_v41_literal_text.enabled():
        deepseek_v41_literal_text.install()


def _register_tt_reasoning_parsers() -> None:
    try:
        from vllm.reasoning import ReasoningParserManager
    except Exception as exc:  # pragma: no cover - vLLM without reasoning support
        logger.debug("Skipping TT reasoning parser registration: %s", exc)
        return
    registered = set(ReasoningParserManager.list_registered())
    for name, (module_path, class_name) in _TT_REASONING_PARSERS.items():
        if name in registered:
            continue
        ReasoningParserManager.register_lazy_module(name, module_path, class_name)


def _register_tt_tool_parsers() -> None:
    try:
        from vllm.tool_parsers import ToolParserManager
    except Exception as exc:  # pragma: no cover - vLLM without tool parsers
        logger.debug("Skipping TT tool parser registration: %s", exc)
        return
    registered = set(ToolParserManager.list_registered())
    for name, (module_path, class_name) in _TT_TOOL_PARSERS.items():
        if name in registered:
            continue
        ToolParserManager.register_lazy_module(name, module_path, class_name)


def platform_plugin() -> str | None:
    """Return the TT platform class when TT runtime libraries are present."""
    try:
        import ttnn  # noqa: F401
    except Exception as exc:
        logger.debug("TT plugin platform is not available because: %s", exc)
        return None

    logger.debug("Confirmed TT plugin platform is available because ttnn is found.")
    return "vllm_tt_plugin.platform.TTPlatform"
