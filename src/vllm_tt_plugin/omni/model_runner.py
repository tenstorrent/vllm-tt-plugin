# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The runner for a TT autoregressive vLLM-Omni stage.

``TTModelRunner`` does the work; this adds the two edges Omni has:

  * In: a new request's ``additional_information`` arrives serialized. It is decoded
    to the plain dict the stage model reads from ``stage_inputs``.
  * Out: the frames the model published (``stage_outputs``) become Omni's per-row
    ``multimodal_outputs`` and ``inter_stage_outputs``, in the shape vLLM-Omni's
    Qwen3-TTS talker emits, flattened to tensor values as Omni's wire format requires:
    ``{"codes.audio": [1, 16], "meta.codec_frame_valid": [1]}``. Omni's scheduler
    sends them on to the next stage, which unflattens them, or to the client when this
    stage is the last.

Synchronous scheduling only: under async scheduling a published output is still
amended after it is returned, which a converted copy would not see.
"""

from dataclasses import fields
import os
import threading

import numpy as np
import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
)

from vllm_tt_plugin.config import get_tt_config
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.stage_outputs import get_tt_stage_outputs

logger = init_tt_logger(__name__)


def omni_frame(data) -> dict:
    """One completed frame as one row of Omni's stage output."""
    return flatten_payload(
        {
            "codes": {"audio": torch.as_tensor(data, dtype=torch.long).reshape(1, -1)},
            # One flag per codes row, as Omni concatenates both along dim 0.
            "meta": {"codec_frame_valid": torch.ones(1, dtype=torch.int8)},
        }
    )


def to_omni_output(output: ModelRunnerOutput) -> OmniModelRunnerOutput:
    """The same step output with the published frames laid out by row."""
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
        rows = [None] * len(output.req_ids)
        for req_id, frame in frames.items():
            rows[output.req_id_to_index[req_id]] = omni_frame(frame.data)
        converted.multimodal_outputs = rows
        converted.inter_stage_outputs = list(rows)
    return converted


class TTOmniARModelRunner(OmniConnectorModelRunnerMixin, TTModelRunner):
    def __init__(self, vllm_config, *args, **kwargs):
        if getattr(vllm_config.model_config, "use_v2_model_runner", False):
            raise ValueError(
                "a TT vLLM-Omni stage needs `model_runner: v1` in its deploy config"
            )
        if vllm_config.scheduler_config.async_scheduling:
            raise ValueError(
                "a TT vLLM-Omni AR stage needs `async_scheduling: false` in its "
                "deploy config"
            )
        super().__init__(vllm_config, *args, **kwargs)
        tt_cfg = get_tt_config(vllm_config) or {}
        self._forced_aligner_model: str | None = (
            tt_cfg.get("forced_aligner_model")
            or os.environ.get("TT_FORCED_ALIGNER_MODEL")
            or None
        )
        self._forced_aligner_max_seq_len: int = int(
            tt_cfg.get(
                "forced_aligner_max_seq_len",
                os.environ.get("TT_FORCED_ALIGNER_MAX_SEQ_LEN", "2048"),
            )
        )
        self.aligner = None
        self._device_lock = threading.Lock()

    def load_model(self) -> None:
        super().load_model()
        if self._forced_aligner_model:
            from huggingface_hub import snapshot_download
            from models.demos.audio.qwen3_asr.tt.forced_aligner import (
                Qwen3ForcedAligner,
            )

            snap_dir = (
                self._forced_aligner_model
                if os.path.isdir(self._forced_aligner_model)
                else snapshot_download(self._forced_aligner_model)
            )
            logger.info(
                "Loading co-resident Qwen3ForcedAligner on shared mesh_device "
                "(snap_dir=%s, max_seq_len=%d)",
                snap_dir,
                self._forced_aligner_max_seq_len,
            )
            self.aligner = Qwen3ForcedAligner.build(
                self.mesh_device,
                max_seq_len=self._forced_aligner_max_seq_len,
                snap_dir=snap_dir,
            )

    def warmup_model(self) -> None:
        # Warm the co-resident aligner BEFORE ASR captures decode traces so no
        # new aligner programs/buffers are allocated while traces are live.
        if self.aligner is not None:
            logger.info("Warming co-resident Qwen3ForcedAligner prefill shapes")
            self.aligner.warmup()
        super().warmup_model()

    def align_timestamps(
        self,
        input_ids: list[int],
        mel_bytes: bytes,
        mel_shape: list[int],
    ) -> dict:
        if self.aligner is None:
            raise RuntimeError(
                "In-process forced aligner is not loaded in the stage 0 worker"
            )
        ids = torch.tensor(input_ids, dtype=torch.long)
        mel = torch.from_numpy(
            np.frombuffer(mel_bytes, dtype=np.float32)
            .reshape(tuple(mel_shape))
            .copy()
        )
        with self._device_lock:
            # An async decode step may still have a readback in flight between
            # two engine steps; finish it before the aligner uses the same
            # command queue, or the two readbacks get mixed up.
            async_decode = getattr(self, "async_decode", None)
            if async_decode is not None:
                async_decode.wait_for_all_pending_async_steps()
            ts_logits = self.aligner.timestamp_logits(ids, mel)
        bin_indices = ts_logits.argmax(dim=-1).tolist()
        return {
            "bin_indices": bin_indices,
            "classify_num": int(self.aligner.classify_num),
            "timestamp_segment_time": float(self.aligner.timestamp_segment_time),
        }

    def shutdown(self) -> None:
        if getattr(self, "aligner", None) is not None:
            try:
                self.aligner.close()
            except Exception:
                logger.exception("Failed to release co-resident aligner")
            self.aligner = None
        super().shutdown()

    def _update_states(self, scheduler_output):
        vocab = self.model_config.get_vocab_size()
        for new_req_data in scheduler_output.scheduled_new_reqs:
            info = getattr(new_req_data, "additional_information", None)
            if info is not None and not isinstance(info, dict):
                entries = getattr(info, "entries", None)
                if entries and "ct2_mel_shm" in entries and len(entries) == 3:
                    e_shm = entries["ct2_mel_shm"]
                    e_off = entries["ct2_mel_off"]
                    e_len = entries["ct2_mel_len"]
                    new_req_data.additional_information = {
                        "ct2_mel_shm": e_shm.scalar_data if e_shm.scalar_data is not None else e_shm.list_data[0],
                        "ct2_mel_off": e_off.scalar_data if e_off.scalar_data is not None else e_off.list_data[0],
                        "ct2_mel_len": e_len.scalar_data if e_len.scalar_data is not None else e_len.list_data[0],
                    }
                else:
                    new_req_data.additional_information = (
                        deserialize_additional_information(info)
                    )
            params = new_req_data.sampling_params
            if params is not None:
                stop_ids = params.all_stop_token_ids
                if stop_ids and any(token >= vocab for token in stop_ids):
                    params._all_stop_token_ids = {
                        token for token in stop_ids if token < vocab
                    }
        return super()._update_states(scheduler_output)

    def execute_model(self, scheduler_output):
        with self._device_lock:
            output = super().execute_model(scheduler_output)
        return None if output is None else to_omni_output(output)

    def sample_tokens(self, grammar_output):
        with self._device_lock:
            output = super().sample_tokens(grammar_output)
        return None if output is None else to_omni_output(output)
