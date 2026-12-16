# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""vLLM-Omni pipelines the TT plugin registers.

vLLM-Omni serves only a model that resolves to a registered pipeline, and it
registers none for a plain text LLM. ``tt_llm`` is one autoregressive stage whose
output is text, so any TT-served LLM runs under ``vllm serve --omni`` when its
deploy config selects ``pipeline: tt_llm``. The stage's architecture is the TT
architecture of the model's own, ``TT`` plus its Hugging Face architecture, as
``TTPlatform`` names it: vLLM-Omni resolves a stage's ``model_arch`` before the
platform renames the config's architectures.

The stage declares no native Model Runner V2 data plane: the TT stage runners use
Omni's scheduler-side transport (see :mod:`vllm_tt_plugin.omni.model_runner`).
"""

from transformers import PretrainedConfig
from vllm_omni.config.pipeline_registry import register_pipeline
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

TT_LLM_PIPELINE = "tt_llm"


def tt_llm_pipeline(hf_config: PretrainedConfig | None) -> PipelineConfig:
    """Return the single-stage text pipeline for the model ``hf_config`` describes.

    Parameters
    ----------
    hf_config : PretrainedConfig or None
        The served model's Hugging Face config. Its first architecture, with
        the ``TT`` prefix when it lacks one, becomes the pipeline's and the
        stage's architecture.

    Returns
    -------
    PipelineConfig
        One ``LLM_AR`` stage that owns the tokenizer, detokenizes, and is the
        final output, of type text.

    Raises
    ------
    ValueError
        ``hf_config`` is missing or names no architecture.

    Examples
    --------
    >>> from transformers import PretrainedConfig
    >>> config = PretrainedConfig(architectures=["LlamaForCausalLM"])
    >>> pipeline = tt_llm_pipeline(config)
    >>> pipeline.model_type, pipeline.model_arch, len(pipeline.stages)
    ('tt_llm', 'TTLlamaForCausalLM', 1)
    """
    architectures = list(getattr(hf_config, "architectures", None) or [])
    if not architectures:
        raise ValueError(
            f"pipeline {TT_LLM_PIPELINE!r} takes its architecture from the model's "
            f"Hugging Face config, which names none (config: {type(hf_config)})"
        )
    arch = architectures[0]
    if not arch.startswith("TT"):
        arch = "TT" + arch
    return PipelineConfig(
        model_type=TT_LLM_PIPELINE,
        model_arch=arch,
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="llm",
                execution_type=StageExecutionType.LLM_AR,
                input_sources=(),
                owns_tokenizer=True,
                final_output=True,
                final_output_type="text",
                engine_output_type="text",
                model_arch=arch,
                sampling_constraints={"detokenize": True},
            ),
        ),
    )


def register_tt_pipelines() -> None:
    """Register the TT pipelines with vLLM-Omni's pipeline registry.

    Notes
    -----
    Mutates vLLM-Omni's process-global ``OMNI_PIPELINES``. Registering again
    replaces the entry with the same resolver.
    """
    register_pipeline(tt_llm_pipeline, model_type=TT_LLM_PIPELINE)
