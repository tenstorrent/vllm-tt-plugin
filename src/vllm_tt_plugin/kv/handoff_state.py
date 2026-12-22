# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# ruff: noqa: E501
"""GDN state import: TT per-card bf16 snapshot -> one vLLM mamba state slot of one GPU rank.

TT (per card c, per GDN layer): rec [nv/tt_cards, A, B] bf16 (A, B = d_k, d_v when layout.rec_axes == "kv") and K=4
conv rows [4, 1, qkv_dim_tt] bf16, channels [q_local | k_local | v_local].
vLLM (per rank r of tp): ssm [nv/tp, d_v, d_k] (bf16 or fp32), conv [state_len, conv_dim/tp] ("SD", the default
layout) or [conv_dim/tp, state_len] ("DS"); a prefill leaves the live kernel-1 rows in slots 0..kernel-2, oldest
first (causal_conv1d_fn writes them there), and further slots are speculative scratch, zeroed here.
"""

from __future__ import annotations

import numpy as np
import torch

from vllm_tt_plugin.kv.handoff import HandoffLayout


def gpu_ssm_from_tt(
    recs: list[torch.Tensor], lay: HandoffLayout, tp: int, rank: int
) -> torch.Tensor:
    """recs[c]: [nv_local, A, B] bf16 (any device). Returns [nv/tp, d_v, d_k] bf16 for this rank."""
    want = lay.gpu_vheads(tp, rank)
    src = {}
    for c, rec in enumerate(recs):
        for h in range(lay.nv_local):
            src[lay.gdn_hf_vhead(c, h)] = (c, h)
    out = torch.stack([recs[src[v][0]][src[v][1]] for v in want])
    if lay.rec_axes == "kv":  # TT [dk, dv] -> vLLM [dv, dk]
        out = out.transpose(-1, -2)
    return out.contiguous()


def gpu_conv_from_tt(
    convs: list[torch.Tensor], lay: HandoffLayout, tp: int, rank: int
) -> torch.Tensor:
    """convs[c]: [tt_conv_rows, 1, qkv_dim_tt] (or [rows, qkv_dim_tt]) bf16. Returns [kernel-1, conv_dim/tp] for this
    rank, rows oldest first, channels [q_r | k_r | v_r]."""
    kd, vd = lay.conv_channels()
    qk_l = kd // lay.tt_cards
    rows = [
        cv.reshape(lay.tt_conv_rows, -1)[list(lay.conv_rows)] for cv in convs
    ]  # [3, qkv_tt] per card
    q = torch.cat([r[:, :qk_l] for r in rows], dim=1)
    k = torch.cat([r[:, qk_l : 2 * qk_l] for r in rows], dim=1)
    # v channels follow the value-head map
    vh = {}
    for c, r in enumerate(rows):
        for h in range(lay.nv_local):
            vh[lay.gdn_hf_vhead(c, h)] = r[
                :, 2 * qk_l + h * lay.gdn_dv : 2 * qk_l + (h + 1) * lay.gdn_dv
            ]
    kd_r = kd // tp
    q_r = q[:, rank * kd_r : (rank + 1) * kd_r]
    k_r = k[:, rank * kd_r : (rank + 1) * kd_r]
    v_r = torch.cat([vh[v] for v in lay.gpu_vheads(tp, rank)], dim=1)
    return torch.cat([q_r, k_r, v_r], dim=1).contiguous()


def write_state_slot(
    ssm: torch.Tensor,
    conv: torch.Tensor,
    slot: int,
    ssm_new: torch.Tensor,
    conv_rows_new: torch.Tensor,
    conv_layout: str,
) -> None:
    """Write one request's state into slot ``slot`` of a layer's (conv, ssm) tensors (vLLM's ``layer.kv_cache``)."""
    ssm[slot].copy_(ssm_new.to(ssm.dtype), non_blocking=True)
    k1 = conv_rows_new.shape[0]
    if conv_layout == "DS":  # [dim, state_len]
        conv[slot, :, :k1].copy_(
            conv_rows_new.transpose(0, 1).to(conv.dtype), non_blocking=True
        )
        conv[slot, :, k1:].zero_()
    else:  # SD: [state_len, dim]
        conv[slot, :k1].copy_(conv_rows_new.to(conv.dtype), non_blocking=True)
        conv[slot, k1:].zero_()


# ----------------------------------------------------------------------------------------------------------------
# Inverse (GPU state -> TT snapshot bytes): used by tests to fabricate TT dumps from a vLLM run, and as the
# executable statement of the mapping in docs/pd-handoff.md.
# ----------------------------------------------------------------------------------------------------------------


def tt_from_gpu(
    ssm_full: torch.Tensor,
    conv_full: torch.Tensor,
    lay: HandoffLayout,
    filler_row: torch.Tensor | None = None,
):
    """ssm_full [nv, d_v, d_k], conv_full [kernel-1, conv_dim] ([q_all|k_all|v_all], TP=1 view) ->
    (recs[c] [nv_local, A, B], convs[c] [tt_conv_rows, 1, qkv_tt]) as TT would hold them under ``lay``. Rows of the
    TT conv snapshot not in ``lay.conv_rows`` get ``filler_row`` (default: a recognisable constant)."""
    kd, vd = lay.conv_channels()
    qk_l = kd // lay.tt_cards
    recs, convs = [], []
    for c in range(lay.tt_cards):
        hs = [lay.gdn_hf_vhead(c, h) for h in range(lay.nv_local)]
        r = ssm_full[hs]
        if lay.rec_axes == "kv":
            r = r.transpose(-1, -2)
        recs.append(r.contiguous())
        q = conv_full[:, c * qk_l : (c + 1) * qk_l]
        k = conv_full[:, kd + c * qk_l : kd + (c + 1) * qk_l]
        v = torch.cat(
            [
                conv_full[:, 2 * kd + v * lay.gdn_dv : 2 * kd + (v + 1) * lay.gdn_dv]
                for v in hs
            ],
            dim=1,
        )
        live = torch.cat([q, k, v], dim=1)
        rows = torch.empty(
            (lay.tt_conv_rows, live.shape[1]), dtype=live.dtype, device=live.device
        )
        rows[:] = filler_row if filler_row is not None else -3.0
        for i, rsel in enumerate(lay.conv_rows):
            rows[rsel] = live[i]
        convs.append(rows.reshape(lay.tt_conv_rows, 1, -1).contiguous())
    return recs, convs


def np_bf16_bytes(t: torch.Tensor) -> bytes:
    return (
        t.detach()
        .to("cpu", torch.bfloat16)
        .contiguous()
        .view(torch.uint16)
        .numpy()
        .tobytes()
    )


def bf16_from_bytes(buf, shape) -> torch.Tensor:
    a = np.frombuffer(memoryview(buf), dtype=np.uint16).reshape(shape)
    return torch.from_numpy(a.copy()).view(torch.bfloat16)
