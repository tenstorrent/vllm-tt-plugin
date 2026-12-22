# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""CPU tests for the raw handoff consumer's KV/state conversion helpers."""

import numpy as np
import pytest
import torch

from vllm_tt_plugin.kv import handoff as wire
from vllm_tt_plugin.kv import handoff_bfp as B
from vllm_tt_plugin.kv import handoff_sources as sources
from vllm_tt_plugin.kv import handoff_state as S
from vllm_tt_plugin.kv.handoff import HandoffLayout


def test_tile_constants_and_slicing():
    assert B.TILE_BYTES == {"bfp8_b": 1088, "bfp4_b": 576}
    assert B.k8b4_content_bytes(256) == 256 + 128 + 16
    slices = B.frame_slices(
        fmt="bfp8_b",
        tt_block=2048,
        block_id=0,
        head_dim=256,
        nkv_local=2,
        local_heads={1: 3},
        t_lo=10,
        t_hi=80,
    )
    assert len(slices) == 1
    off, nbytes, tok0, gh = slices[0]
    rows_per_head = 2048 // 32
    n_tc = 256 // 32
    tb = B.TILE_BYTES["bfp8_b"]
    assert tok0 == 0
    assert off == rows_per_head * n_tc * tb
    assert nbytes == 3 * n_tc * tb
    assert gh == 3
    assert (
        B.frame_slices(
            fmt="bfp4_b",
            tt_block=2048,
            block_id=1,
            head_dim=256,
            nkv_local=2,
            local_heads={0: 0},
            t_lo=0,
            t_hi=2048,
        )
        == []
    )


def test_unpack_tiles_and_reference_frame():
    # One 32x32 tile with zero exponents/codes decodes to zeros.
    words = np.zeros(16 + 256, dtype=np.uint32)
    out = B.unpack_tiles(words, 32, 32, "bfp8_b")
    assert out.shape == (32, 32) and np.all(out == 0)
    frame_words = np.zeros(8 * (16 + 256), dtype=np.uint32)
    cache = np.zeros((1, 1, 32, 512), dtype=np.uint8)
    B.reference_frame_to_paged(
        frame_words,
        "bfp8_b",
        tt_block=32,
        block_id=0,
        nkv_local=1,
        head_dim=256,
        local_heads={0: 0},
        kv=0,
        cache=cache,
        block_table=[0],
        block_size=32,
        t_lo=0,
        t_hi=32,
    )
    assert np.all(cache == 0)
    with pytest.raises(ValueError):
        B.unpack_tiles(np.zeros(1, dtype=np.uint32), 32, 32, "bfp8_b")


def test_int4_reference_roundtrip():
    x = torch.randn(4, 64)
    packed, bits = B.int4_reference(x)
    assert packed.shape == (4, 32) and packed.dtype == torch.uint8
    y = B.int4_dequant(packed, bits)
    assert y.shape == x.shape
    # Quantisation is lossy but should stay close for a random row.
    assert (y - x).abs().mean() < 0.5


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_handoff_state_roundtrip(tp):
    lay = HandoffLayout()
    torch.manual_seed(0)
    nv, dv, dk = 48, 128, 128
    kd, vd = lay.conv_channels()
    ssm = torch.randn(nv, dv, dk, dtype=torch.bfloat16)
    conv = torch.randn(3, kd + kd + vd, dtype=torch.bfloat16)
    recs, convs = S.tt_from_gpu(ssm, conv, lay)
    ssm_parts, q_parts, k_parts, v_parts = [], [], [], []
    for rank in range(tp):
        got_ssm = S.gpu_ssm_from_tt(recs, lay, tp, rank)
        assert tuple(got_ssm.shape) == (nv // tp, dv, dk)
        ssm_parts.append(got_ssm)
        got_conv = S.gpu_conv_from_tt(convs, lay, tp, rank)
        q_parts.append(got_conv[:, : kd // tp])
        k_parts.append(got_conv[:, kd // tp : 2 * kd // tp])
        v_parts.append(got_conv[:, 2 * kd // tp :])
    assert torch.equal(torch.cat(ssm_parts, dim=0), ssm)
    assert torch.equal(torch.cat(q_parts, dim=1), conv[:, :kd])
    assert torch.equal(torch.cat(k_parts, dim=1), conv[:, kd : 2 * kd])
    assert torch.equal(torch.cat(v_parts, dim=1), conv[:, 2 * kd :])


def test_write_state_slot_layouts():
    ssm = torch.zeros(2, 4, 8)
    conv = torch.zeros(2, 3, 4)  # SD: [slot, state_len, dim]
    ssm_new = torch.ones(4, 8)
    rows = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    S.write_state_slot(ssm, conv, 1, ssm_new, rows, "SD")
    assert torch.equal(ssm[1], torch.ones(4, 8))
    assert torch.equal(conv[1], rows)
    conv2 = torch.zeros(2, 4, 4)  # DS: [slot, dim, state_len]
    S.write_state_slot(ssm, conv2, 1, ssm_new, rows, "DS")
    assert torch.equal(conv2[1, :, :3], rows.T)
    assert torch.equal(conv2[1, :, 3:], torch.zeros(4, 1))


def test_dir_source_reads_recorded_stream(tmp_path):
    manifest = {
        "v": 1,
        "wire_minor": 0,
        "req_id": "h1",
        "model": "m",
        "token_ids": [1, 2],
        "n_tokens": 2,
        "prefix_tokens": 0,
        "tt_block": 2048,
        "cards": 1,
        "kv": {
            "layers": 1,
            "nkv_per_card": 1,
            "head_dim": 256,
            "k_fmt": "bfp8_b",
            "v_fmt": "bfp4_b",
        },
        "gdn": None,
        "mtp_tail": None,
        "layout_version": 1,
        "hash": "xxh64",
    }
    frames = [
        (wire.KV_BLOCK, {"block": 0, "card": 0, "layer": 0, "which": "k"}, b"k"),
        (wire.KV_BLOCK, {"block": 0, "card": 0, "layer": 0, "which": "v"}, b"v"),
    ]
    with open(tmp_path / "h1.pdw", "wb") as f:
        wire.write_stream(f, manifest, frames)
    src = sources.DirSource(str(tmp_path))
    r = src.poll("h1")
    assert r is not None and r.manifest == manifest
    assert bytes(r.frame("kv/0/0/0/k")) == b"k"
    assert r.has("kv/0/0/0/v")
    assert not r.has("gdn/0/0/rec")
    src.release("h1")
    assert src.poll("h1") is not None
    src.close()
