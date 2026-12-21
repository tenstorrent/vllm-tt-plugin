# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The runner for a TT autoregressive vLLM-Omni stage.

``TTModelRunner`` does the work; :class:`TTOmniARModelRunner` adds the two edges
Omni has:

* In: a new request's ``additional_information`` arrives serialized. It is decoded
  to the plain dict the stage model reads from ``stage_inputs``.
* Out: the stage frames the model published (``stage_outputs``) become Omni's
  per-row ``multimodal_outputs`` and ``inter_stage_outputs``, flattened to Omni's
  wire format by :func:`omni_frame`. Omni's scheduler sends them on to the next
  stage, which unflattens them, or to the client when this stage is the last. A
  stage that publishes no frames, such as a text LLM, returns vLLM's output as is.

The stage runs on Omni's Model Runner V2 configuration with the scheduler-side
("legacy") transport: Omni's scheduler moves payloads between stages, and this
runner opens no connector. A pipeline that declares
``supports_native_mrv2_data_plane`` expects the runner to move them, which this
runner does not, so it is refused.

Synchronous scheduling only: under async scheduling a published output is still
amended after it is returned, which a converted copy would not see.
"""

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
)

from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.stage_outputs import get_tt_stage_outputs


def omni_frame(data: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one stage frame into one row of Omni's stage output.

    Parameters
    ----------
    data : Mapping[str, Any]
        The frame's ``TTStageFrame.data``: Omni's nested stage payload, such as
        ``{"codes": {"audio": codes}, "meta": {"codec_frame_valid": flag}}``,
        with host tensors as leaves. The keys are the ones the next stage, or
        Omni's client output, reads.

    Returns
    -------
    dict[str, Any]
        The payload flattened to Omni's dotted keys, for example
        ``{"codes.audio": codes, "meta.codec_frame_valid": flag}``.

    Raises
    ------
    TypeError
        ``data`` is not a mapping, so it names no payload keys.
    """
    if not isinstance(data, Mapping):
        raise TypeError(
            "a TT vLLM-Omni AR stage frame is Omni's nested stage payload, a "
            f"mapping of keys to host tensors; got {type(data).__name__}"
        )
    return flatten_payload(data)


def to_omni_output(output: ModelRunnerOutput) -> OmniModelRunnerOutput:
    """Return the same step output with the published frames laid out by row.

    Parameters
    ----------
    output : ModelRunnerOutput
        A synchronous step output from ``TTModelRunner``. It is not modified.

    Returns
    -------
    OmniModelRunnerOutput
        A copy carrying every ``ModelRunnerOutput`` field. When the step
        published stage frames, ``multimodal_outputs`` and
        ``inter_stage_outputs`` hold one flattened payload per row, ``None`` for
        rows that completed no frame.

    Raises
    ------
    NotImplementedError
        ``output`` is an async output, which the stage's configuration excludes.
    """
    if isinstance(output, AsyncModelRunnerOutput):
        raise NotImplementedError(
            "a TT vLLM-Omni AR stage runs with async_scheduling off; "
            "got an async output"
        )
    converted = OmniModelRunnerOutput(
        **{
            field.name: getattr(output, field.name)
            for field in fields(ModelRunnerOutput)
        }
    )
    frames = get_tt_stage_outputs(output)
    if frames:
        # Omni reads row i as the output of req_ids[i].
        index = {req_id: i for i, req_id in enumerate(output.req_ids)}
        rows: list[dict[str, Any] | None] = [None] * len(output.req_ids)
        for req_id, frame in frames.items():
            rows[index[req_id]] = omni_frame(frame.data)
        converted.multimodal_outputs = rows
        converted.inter_stage_outputs = list(rows)
    return converted


def validate_omni_stage_config(vllm_config: Any, stage: str) -> None:
    """Refuse a stage configuration the TT Omni runners cannot serve.

    Parameters
    ----------
    vllm_config : VllmConfig
        The stage's resolved config.
    stage : str
        ``"AR"`` or ``"generation"``, for the error message.

    Raises
    ------
    ValueError
        The pipeline declares Omni's native Model Runner V2 data plane, or the
        stage schedules asynchronously.
    """
    if getattr(vllm_config.model_config, "supports_native_mrv2_data_plane", False):
        raise ValueError(
            f"a TT vLLM-Omni {stage} stage uses Omni's scheduler-side transport; "
            "its pipeline must not declare supports_native_mrv2_data_plane"
        )
    if vllm_config.scheduler_config.async_scheduling:
        raise ValueError(
            f"a TT vLLM-Omni {stage} stage needs `async_scheduling: false` in its "
            "deploy config"
        )


class TTOmniARModelRunner(OmniConnectorModelRunnerMixin, TTModelRunner):
    """``TTModelRunner`` for an autoregressive vLLM-Omni stage.

    Omni's connector check requires ``OmniConnectorModelRunnerMixin``; with the
    scheduler-side transport the runner opens no connector itself.
    """

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        """Validate the stage configuration, then build ``TTModelRunner``.

        Raises
        ------
        ValueError
            See :func:`validate_omni_stage_config`.
        """
        validate_omni_stage_config(vllm_config, "AR")
        super().__init__(vllm_config, *args, **kwargs)

    def execute_model(self, scheduler_output: Any) -> OmniModelRunnerOutput | None:
        """Run the step and return its output in Omni's layout."""
        output = super().execute_model(scheduler_output)
        return None if output is None else to_omni_output(output)

    def sample_tokens(self, grammar_output: Any) -> OmniModelRunnerOutput | None:
        """Sample the step and return its output in Omni's layout."""
        output = super().sample_tokens(grammar_output)
        return None if output is None else to_omni_output(output)

    def _update_states(self, scheduler_output: Any) -> Any:
        """Decode new requests' stage inputs and drop out-of-vocabulary stop ids.

        Notes
        -----
        Mutates each new request's ``additional_information`` and the private
        ``_all_stop_token_ids`` of its sampling params before ``TTModelRunner``
        reads them. A stage's stop ids include the tokenizer's end-of-text, which
        can lie past a codec vocabulary, while vLLM's ``min_tokens`` processor
        indexes the logits with every stop id; an id the logits do not have is
        never sampled, so dropping it changes no result.
        """
        vocab = self.model_config.get_vocab_size()
        for new_req_data in scheduler_output.scheduled_new_reqs:
            info = getattr(new_req_data, "additional_information", None)
            if info is not None and not isinstance(info, dict):
                new_req_data.additional_information = (
                    deserialize_additional_information(info)
                )
            params = new_req_data.sampling_params
            if params is not None:
                params._all_stop_token_ids = {
                    token for token in params.all_stop_token_ids if token < vocab
                }
        return super()._update_states(scheduler_output)
