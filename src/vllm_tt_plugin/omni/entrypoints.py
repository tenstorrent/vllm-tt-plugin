# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)


def omni_platform_plugin() -> str | None:
    """Return the TT Omni platform class when TT runtime libraries are present."""
    try:
        import ttnn  # noqa: F401
    except Exception as exc:
        logger.debug("TT Omni platform is not available because: %s", exc)
        return None
    return "vllm_tt_plugin.omni.platform.TTOmniPlatform"


def register() -> None:
    """Register the TT stage models and bring-up pipelines with vLLM-Omni.

    vLLM-Omni validates a stage's architecture against ``OmniModelRegistry``, not
    vLLM's ``ModelRegistry``, and loads this general plugin before it does.
    """
    try:
        import ttnn  # noqa: F401
    except Exception:
        return
    from vllm_omni.model_executor.models.registry import OmniModelRegistry

    from vllm_tt_plugin.omni.pipelines import register_tt_pipelines
    from vllm_tt_plugin.platform import (
        TT_QWEN3_TTS_CODE2WAV_ARCH,
        TT_QWEN3_TTS_CODE2WAV_TARGET,
        TT_QWEN3_TTS_TALKER_ARCH,
        TT_QWEN3_TTS_TALKER_TARGET,
    )

    OmniModelRegistry.register_model(
        TT_QWEN3_TTS_TALKER_ARCH, TT_QWEN3_TTS_TALKER_TARGET
    )
    OmniModelRegistry.register_model(
        TT_QWEN3_TTS_CODE2WAV_ARCH, TT_QWEN3_TTS_CODE2WAV_TARGET
    )
    OmniModelRegistry.register_model(
        "TTQwen3ASRForConditionalGeneration",
        "models.demos.audio.qwen3_asr.tt.generator_vllm:Qwen3ASRForConditionalGeneration",
    )
    OmniModelRegistry.register_model(
        "TTQwen3ASRForcedAlignerForTokenClassification",
        "models.demos.audio.qwen3_asr.tt.generator_vllm:"
        "Qwen3ASRForcedAlignerForTokenClassification",
    )
    # Stage 1 with speaker data, chosen by the forced-aligner config `architecture:`.
    for arch in ("TTQwen3ForcedAlignerDiarizer", "Qwen3ForcedAlignerDiarizer"):
        OmniModelRegistry.register_model(
            arch,
            "models.demos.audio.qwen3_asr.tt.generator_vllm:Qwen3ForcedAlignerDiarizer",
        )
    from vllm_tt_plugin.platform import (
        COHERE_ASR_V2_ARCHS,
        COHERE_ASR_V2_TARGET,
        register_cohere_asr_v2_hf_config,
    )

    if register_cohere_asr_v2_hf_config():
        for arch in COHERE_ASR_V2_ARCHS:
            OmniModelRegistry.register_model(arch, COHERE_ASR_V2_TARGET)
    register_tt_pipelines()

    from vllm_tt_plugin.omni.diarization import install as install_diarization

    install_diarization()
