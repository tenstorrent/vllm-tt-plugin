# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Stage payloads shared by the vLLM-Omni glue tests."""

import torch


def codec_frame(codes: list[int]) -> dict:
    """Return one codec frame as a stage model publishes it in ``TTStageFrame.data``.

    Parameters
    ----------
    codes : list[int]
        One frame's codebook ids.

    Returns
    -------
    dict
        vLLM-Omni's nested payload for a talker frame, as its Qwen3-TTS talker
        emits it: ``codes.audio`` of shape ``[1, len(codes)]`` (int64) and one
        ``meta.codec_frame_valid`` flag per codes row (int8).
    """
    return {
        "codes": {"audio": torch.tensor([codes], dtype=torch.long)},
        "meta": {"codec_frame_valid": torch.ones(1, dtype=torch.int8)},
    }
