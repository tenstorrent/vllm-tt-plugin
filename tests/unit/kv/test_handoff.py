# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Unit tests for the vendor-neutral raw handoff wire format and layout."""

import io

import pytest

from vllm_tt_plugin.kv import handoff


def _manifest(**over):
    m = {
        "v": 1,
        "wire_minor": 1,
        "req_id": "req-1",
        "model": "test-model",
        "token_ids": [1, 2, 3, 4],
        "n_tokens": 4,
        "prefix_tokens": 0,
        "tt_block": 2048,
        "cards": 2,
        "kv": {
            "layers": 1,
            "nkv_per_card": 1,
            "head_dim": 256,
            "k_fmt": "bfp8_b",
            "v_fmt": "bfp4_b",
        },
        "gdn": {"layers": 1, "state_dtype": "bf16", "conv_rows": 4, "state_pos": 4},
        "mtp_tail": None,
        "layout_version": 1,
        "hash": "xxh64",
    }
    m.update(over)
    return m


def _frames(manifest):
    out = []
    for card in range(manifest["cards"]):
        for which in ("k", "v"):
            out.append(
                (
                    handoff.KV_BLOCK,
                    {"block": 0, "card": card, "layer": 0, "which": which},
                    b"kv-" + bytes([card]) + which.encode(),
                )
            )
        for part in ("rec", "conv"):
            out.append(
                (
                    handoff.GDN_STATE,
                    {"card": card, "layer": 0, "part": part},
                    b"gdn-" + bytes([card]) + part.encode(),
                )
            )
    if manifest.get("mtp_kv"):
        for card in range(manifest["cards"]):
            for which in ("k", "v"):
                out.append(
                    (
                        handoff.MTP_KV,
                        {"block": 0, "card": card, "which": which},
                        b"mtp-" + bytes([card]) + which.encode(),
                    )
                )
    return out


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"", "ef46db3751d8e999"),
        (b"hello", "26c7827d889f6da3"),
        (b"a" * 32, "856e843298f99ad7"),
        (b"0123456789abcdef" * 8, "3792a6a1d3eb50e7"),
    ],
)
def test_xxh64_known_vectors(data, expected):
    """The pure fallback and the C extension agree with XXH64 seed 0."""
    assert handoff.xxh64_hex(data) == expected
    assert f"{handoff._xxh64_py(data):016x}" == expected


def test_xxh64_fallback_matches_extension_on_long_data():
    data = bytes(range(256)) * 5
    if handoff._xxhash is not None:
        assert (
            f"{handoff._xxh64_py(data):016x}" == handoff._xxhash.xxh64(data).hexdigest()
        )


def test_stream_roundtrip_and_expected_keys():
    m = _manifest(
        mtp_kv={
            "layers": 1,
            "nkv_per_card": 1,
            "head_dim": 256,
            "k_fmt": "bfp8_b",
            "v_fmt": "bfp4_b",
            "blocks": [],
        }
    )
    frames = _frames(m)
    buf = io.BytesIO()
    handoff.write_stream(buf, m, frames)
    buf.seek(0)
    got_m, got_frames, end = handoff.read_stream_end(buf)
    assert got_m == m
    assert end["ok"] is True and end["blocks"] == 1 and end["kv_frames"] == 4
    assert end["mtp_kv_blocks"] == [0]
    keys = {handoff.frame_key(k, h) for k, h, _ in got_frames}
    assert keys == handoff.expected_keys(m, end)
    assert "kv/0/0/0/k" in keys and "gdn/1/0/conv" in keys
    assert "mtp_kv/0/1/v" in keys
    assert handoff.mtp_kv_blocks(m, end) == [0]


def test_checksum_mismatch_fails_closed():
    m = _manifest(gdn=None)
    raw = bytearray(handoff.encode_json_frame(handoff.MANIFEST, m))
    frame = bytearray(
        b"".join(
            handoff.data_frame_parts(
                handoff.KV_BLOCK,
                {"block": 0, "card": 0, "layer": 0, "which": "k"},
                b"payload",
            )
        )
    )
    frame[-1] ^= 0xFF
    raw += frame
    raw += handoff.encode_json_frame(
        handoff.END, {"blocks": 1, "kv_frames": 1, "frames": 1, "ok": True}
    )
    with pytest.raises(handoff.WireError, match="xxh64 mismatch"):
        handoff.read_stream(io.BytesIO(raw))


def test_frame_key_rejects_unknown_kind():
    with pytest.raises(handoff.WireError):
        handoff.frame_key(99, {})


def test_layout_defaults_and_validation():
    layout = handoff.HandoffLayout()
    layout.validate()
    assert layout.nkv_local == 2 and layout.nv_local == 24
    assert layout.kv_hf_heads() == [0, 1, 2, 3]
    assert layout.gdn_hf_vheads() == list(range(48))
    assert layout.conv_channels() == (16 * 128, 48 * 128)
    assert layout.kv_local_heads_for_card(1, tp=4, rank=2) == {0: 0}
    assert layout.gpu_kv_heads(tp=4, rank=3) == [3]
    assert layout.gpu_vheads(tp=4, rank=1) == list(range(12, 24))

    with pytest.raises(ValueError):
        handoff.HandoffLayout(kv_heads=3).validate()
    with pytest.raises(ValueError):
        handoff.HandoffLayout(conv_rows=(0, 1)).validate()
    with pytest.raises(ValueError):
        handoff.HandoffLayout(rec_axes="bad").validate()
    with pytest.raises(ValueError):
        handoff.HandoffLayout.from_config({"unknown": 1})
