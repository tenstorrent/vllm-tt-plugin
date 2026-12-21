# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""vLLM-Omni pipelines the TT plugin registers.

vLLM-Omni serves only a model that resolves to a registered pipeline, and it
registers none for a plain text LLM. ``TT_LLM`` is one autoregressive stage whose
output is text, so any TT-served LLM runs under ``vllm serve --omni`` when its
deploy config selects ``pipeline: tt_llm``.

The stage names no architecture of its own. vLLM-Omni then takes the
checkpoint's architectures, as plain ``vllm serve`` does: vLLM validates the
upstream class (a TT model class is not a vLLM text-generation model, so naming
it here fails ``--runner generate``), and ``TTPlatform`` renames the
architectures to their TT ones afterwards.

The stage declares no native Model Runner V2 data plane: the TT stage runners use
Omni's scheduler-side transport (see :mod:`vllm_tt_plugin.omni.model_runner`).
"""

from vllm_omni.config import pipeline_registry
from vllm_omni.config.pipeline_registry import register_pipeline
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

TT_LLM_PIPELINE = "tt_llm"
"""The ``pipeline:`` name a deploy config selects ``TT_LLM`` with."""

TT_LLM = PipelineConfig(
    model_type=TT_LLM_PIPELINE,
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
            sampling_constraints={"detokenize": True},
        ),
    ),
)
"""One ``LLM_AR`` stage that owns the tokenizer, detokenizes, and is the final
output, of type text. Its ``model_arch`` is unset, so the stage runs the
checkpoint's architecture renamed by ``TTPlatform``."""


def register_tt_pipelines() -> None:
    """Register the TT pipelines with vLLM-Omni's pipeline registry.

    Notes
    -----
    Mutates vLLM-Omni's process-global ``OMNI_PIPELINES``. A repeat call leaves
    an existing ``tt_llm`` entry as it is: both plugin groups call this in the
    API server, and vLLM-Omni warns when an entry is replaced.

    Examples
    --------
    >>> from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    >>> register_tt_pipelines()
    >>> OMNI_PIPELINES["tt_llm"] is TT_LLM
    True
    """
    if pipeline_registry.OMNI_PIPELINES.get(TT_LLM_PIPELINE) is TT_LLM:
        return
    register_pipeline(TT_LLM)
