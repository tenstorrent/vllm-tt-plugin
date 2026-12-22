# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Vendor-neutral raw KV handoff contract for TT prefill to non-TT decode.

This module is the ttnn-free contract between a Tenstorrent prefill producer
and a decode consumer that is not a Tenstorrent server (for example a CUDA
vLLM engine). It carries the wire format and the layout descriptor; it does
not open devices or depend on ``ttnn``.

The production deployment that uses it is documented in ``tt-stack-pub``
(``docs/pd-handoff.md``). The same frames and layout are proposed for the
heterogeneous path in ``tenstorrent/vllm-tt-plugin``; the existing TT-to-TT
``NixlConnector`` path in :mod:`vllm_tt_plugin.kv` is unchanged.

Wire format
-----------
One TCP stream per request, little-endian, length-prefixed frames::

    u32 kind | u64 payload_len | payload

Sender -> receiver (v1):

* ``MANIFEST`` (1): JSON describing the request, blocks, KV/GDN layout.
* ``KV_BLOCK`` (2): JSON header + ``\\n`` + raw packed TT tile stream for one
  block, one cache (``k`` or ``v``), one layer, one card.
* ``GDN_STATE`` (3): JSON header + ``\\n`` + raw bf16 recurrent or convolution
  state for one layer and card.
* ``MTP_TAIL`` (4): JSON header + ``\\n`` + raw bf16 hidden states ``[T, H]``.
* ``END`` (5): JSON ``{"blocks", "kv_frames", "frames", "ok"}``.
* ``ERROR`` (6): JSON ``{"error": "..."}`` in either direction.

Receiver -> sender (same framing; a sender must read them):

* ``RESUME`` (7): JSON ``{"req_id", "have": [frame keys]}``, the reply to every
  ``MANIFEST``. The sender skips frames in ``have``.
* ``DONE`` (8): JSON ``{"req_id", "ok", "missing": [frame keys]}``, the reply
  to ``END``.

v1.1 is additive; the manifest says ``"wire_minor": 1`` and carries
``"mtp_kv"`` only when the request asked for it, so a v1 receiver never sees
the new kind:

* ``MTP_KV`` (9): JSON header + ``\\n`` + raw packed tile stream of one block
  of the MTP draft layer's KV on one card. Row ``p`` of block ``b`` is position
  ``b * tt_block + p`` in vLLM's drafter convention: the MTP layer's K/V of
  ``(h_p, tok_{p+1})`` with RoPE at position ``p``. The blocks sent are listed
  in ``END`` as ``mtp_kv_blocks``.

Every data-frame header carries ``xxh64``: the lowercase 16-hex-digit XXH64
(seed 0) of the raw bytes after the header newline. A frame key identifies a
data frame for resume: ``kv/<block>/<card>/<layer>/<k|v>``,
``gdn/<card>/<layer>/<rec|conv>``, ``mtp``, or ``mtp_kv/<block>/<card>/<k|v>``.
"""

from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass, field
from typing import Any

try:  # pragma: no cover - the production environments have the C extension
    import xxhash as _xxhash
except ImportError:  # pragma: no cover - pure-Python fallback for host tests
    _xxhash = None

MANIFEST, KV_BLOCK, GDN_STATE, MTP_TAIL, END, ERROR, RESUME, DONE, MTP_KV = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
)
KIND_NAMES = {
    MANIFEST: "MANIFEST",
    KV_BLOCK: "KV_BLOCK",
    GDN_STATE: "GDN_STATE",
    MTP_TAIL: "MTP_TAIL",
    END: "END",
    ERROR: "ERROR",
    RESUME: "RESUME",
    DONE: "DONE",
    MTP_KV: "MTP_KV",
}
DATA_KINDS = (KV_BLOCK, GDN_STATE, MTP_TAIL, MTP_KV)
HDR = struct.Struct("<IQ")  # kind, payload length
MAX_JSON = (
    1 << 20
)  # a manifest with 1M token ids is ~7 MB; control frames above this are refused
MAX_JSON_MANIFEST = 64 << 20
TT_BLOCK = 2048
WIRE_VERSION = 1
WIRE_MINOR = 1
LAYOUT_VERSION = 1

#: Bytes per 32x32 tile for the packed TT formats in a raw handoff.
TILE_BYTES = {"bfp8_b": 1088, "bfp4_b": 576, "bf16": 2048}


class WireError(Exception):
    """A handoff stream is malformed, truncated, or fails its checksum."""


# ---------------------------------------------------------------------------
# XXH64
# ---------------------------------------------------------------------------

_P1 = 11400714785074694791
_P2 = 14029467366897019727
_P3 = 1609587929392839161
_P4 = 9650029242287828579
_P5 = 2870177450012600261
_MASK64 = (1 << 64) - 1


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _MASK64


def _xxh_round(acc: int, value: int) -> int:
    acc = (acc + value * _P2) & _MASK64
    acc = _rotl64(acc, 31)
    return (acc * _P1) & _MASK64


def _xxh_merge(acc: int, value: int) -> int:
    acc ^= _xxh_round(0, value)
    return (acc * _P1 + _P4) & _MASK64


def _xxh64_py(data: bytes, seed: int = 0) -> int:
    """Pure-Python XXH64 (seed 0) used only when the C extension is absent."""
    data = bytes(data)
    n = len(data)
    i = 0
    if n >= 32:
        v1 = (seed + _P1 + _P2) & _MASK64
        v2 = (seed + _P2) & _MASK64
        v3 = seed & _MASK64
        v4 = (seed - _P1) & _MASK64
        while i + 32 <= n:
            v1 = _xxh_round(v1, int.from_bytes(data[i : i + 8], "little"))
            v2 = _xxh_round(v2, int.from_bytes(data[i + 8 : i + 16], "little"))
            v3 = _xxh_round(v3, int.from_bytes(data[i + 16 : i + 24], "little"))
            v4 = _xxh_round(v4, int.from_bytes(data[i + 24 : i + 32], "little"))
            i += 32
        h = (
            _rotl64(v1, 1) + _rotl64(v2, 7) + _rotl64(v3, 12) + _rotl64(v4, 18)
        ) & _MASK64
        h = _xxh_merge(h, v1)
        h = _xxh_merge(h, v2)
        h = _xxh_merge(h, v3)
        h = _xxh_merge(h, v4)
    else:
        h = (seed + _P5) & _MASK64
    h = (h + n) & _MASK64
    while i + 8 <= n:
        k1 = _xxh_round(0, int.from_bytes(data[i : i + 8], "little"))
        h ^= k1
        h = (_rotl64(h, 27) * _P1 + _P4) & _MASK64
        i += 8
    if i + 4 <= n:
        h ^= (int.from_bytes(data[i : i + 4], "little") * _P1) & _MASK64
        h = (_rotl64(h, 23) * _P2 + _P3) & _MASK64
        i += 4
    while i < n:
        h ^= (data[i] * _P5) & _MASK64
        h = (_rotl64(h, 11) * _P1) & _MASK64
        i += 1
    h ^= h >> 33
    h = (h * _P2) & _MASK64
    h ^= h >> 29
    h = (h * _P3) & _MASK64
    h ^= h >> 32
    return h & _MASK64


def xxh64_hex(buf: Any) -> str:
    """Lowercase 16-hex-digit XXH64 (seed 0) of a bytes-like object."""
    if _xxhash is not None:
        return _xxhash.xxh64(buf).hexdigest()
    return f"{_xxh64_py(bytes(buf)):016x}"


# ---------------------------------------------------------------------------
# Frame helpers
# ---------------------------------------------------------------------------


def frame_key(kind: int, h: dict) -> str:
    """Stable key of a data frame, used for RESUME/DONE and completeness."""
    if kind == KV_BLOCK:
        return f"kv/{int(h['block'])}/{int(h['card'])}/{int(h['layer'])}/{h['which']}"
    if kind == GDN_STATE:
        return f"gdn/{int(h['card'])}/{int(h['layer'])}/{h['part']}"
    if kind == MTP_TAIL:
        return "mtp"
    if kind == MTP_KV:
        return f"mtp_kv/{int(h['block'])}/{int(h['card'])}/{h['which']}"
    raise WireError(f"kind {kind} has no frame key")


def mtp_kv_blocks(manifest: dict, end: dict | None = None) -> list[int]:
    """MTP_KV blocks of a complete handoff.

    Uses ``END["mtp_kv_blocks"]`` once END is known, otherwise the manifest's
    announced ``mtp_kv.blocks`` (which may be empty). Returns ``[]`` when the
    manifest has no ``mtp_kv``.
    """
    if not manifest.get("mtp_kv"):
        return []
    if end is not None and "mtp_kv_blocks" in end:
        return [int(b) for b in end["mtp_kv_blocks"]]
    return [int(b) for b in (manifest["mtp_kv"].get("blocks") or [])]


def expected_keys(manifest: dict, end: dict | None = None) -> set[str]:
    """Every data-frame key a complete handoff for ``manifest`` carries.

    KV blocks are absolute TT block ids ``b`` (tokens
    ``[b * tt_block, (b + 1) * tt_block)``) covering
    ``[prefix_tokens, n_tokens)``. GDN state is per card and layer. The MTP
    tail is present iff ``manifest["mtp_tail"]``. v1.1 MTP_KV frames cover
    every card and ``{k, v}`` of the blocks in ``END["mtp_kv_blocks"]``.
    """
    keys: set[str] = set()
    bs = int(manifest["tt_block"])
    n, p = int(manifest["n_tokens"]), int(manifest.get("prefix_tokens", 0))
    cards = int(manifest["cards"])
    kv, gdn = manifest.get("kv"), manifest.get("gdn")
    if kv and n > p:
        for b in range(p // bs, -(-n // bs)):
            for c in range(cards):
                for layer in range(int(kv["layers"])):
                    for which in ("k", "v"):
                        keys.add(f"kv/{b}/{c}/{layer}/{which}")
    if gdn:
        for c in range(cards):
            for layer in range(int(gdn["layers"])):
                for part in ("rec", "conv"):
                    keys.add(f"gdn/{c}/{layer}/{part}")
    if manifest.get("mtp_tail"):
        keys.add("mtp")
    for b in mtp_kv_blocks(manifest, end):
        for c in range(cards):
            for which in ("k", "v"):
                keys.add(f"mtp_kv/{b}/{c}/{which}")
    return keys


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def encode_json_frame(kind: int, obj: dict) -> bytes:
    """Encode a JSON-only frame (MANIFEST, END, ERROR, RESUME, DONE)."""
    payload = json.dumps(obj, separators=(",", ":")).encode()
    return HDR.pack(kind, len(payload)) + payload


def data_frame_parts(kind: int, header: dict, raw: Any) -> list:
    """Return ``[frame header + JSON header line, raw]`` for sendmsg.

    ``header`` gets its ``xxh64`` filled in when absent.
    """
    mv = memoryview(raw).cast("B")
    if "xxh64" not in header:
        header = dict(header, xxh64=xxh64_hex(mv))
    hj = json.dumps(header, separators=(",", ":")).encode() + b"\n"
    return [HDR.pack(kind, len(hj) + mv.nbytes) + hj, mv]


def sendall_parts(sock: socket.socket, parts: list) -> None:
    """Send ``parts`` with sendmsg, handling partial writes without copying."""
    views = [memoryview(p).cast("B") for p in parts if len(p)]
    while views:
        n = sock.sendmsg(views[:64])
        while n:
            if n >= views[0].nbytes:
                n -= views[0].nbytes
                views.pop(0)
            else:
                views[0] = views[0][n:]
                n = 0


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def recv_exact_into(sock: socket.socket, mv: memoryview) -> None:
    """Fill ``mv`` from ``sock`` or raise on a closed peer."""
    got, n = 0, mv.nbytes
    while got < n:
        r = sock.recv_into(mv[got:], min(n - got, 8 << 20))
        if r == 0:
            raise ConnectionError("peer closed mid-frame")
        got += r


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``sock``."""
    b = bytearray(n)
    recv_exact_into(sock, memoryview(b))
    return bytes(b)


def recv_frame_header(sock: socket.socket) -> tuple[int, int] | None:
    """Return ``(kind, len)`` or ``None`` on a clean EOF at a frame boundary."""
    b = bytearray(HDR.size)
    mv = memoryview(b)
    got = 0
    while got < HDR.size:
        r = sock.recv_into(mv[got:])
        if r == 0:
            if got == 0:
                return None
            raise ConnectionError("peer closed inside a frame header")
        got += r
    return HDR.unpack(b)


def recv_json(sock: socket.socket, n: int, kind: int) -> dict:
    """Read and decode a JSON frame payload of ``n`` bytes."""
    lim = MAX_JSON_MANIFEST if kind == MANIFEST else MAX_JSON
    if n > lim:
        raise WireError(f"{KIND_NAMES.get(kind, kind)} JSON of {n} B exceeds {lim}")
    return json.loads(recv_exact(sock, n))


def recv_data_header(sock: socket.socket, n: int) -> tuple[dict, bytes, int]:
    """Read the JSON header line of a data frame.

    Returns ``(header, raw_bytes_already_read, header_line_length)``.
    """
    buf = bytearray()
    while True:
        want = min(512, n - len(buf))
        if want <= 0:
            raise WireError("data frame without a header newline")
        chunk = sock.recv(want)
        if not chunk:
            raise ConnectionError("peer closed inside a data header")
        i = chunk.find(b"\n")
        if i >= 0:
            buf += chunk[: i + 1]
            return json.loads(bytes(buf[:-1])), chunk[i + 1 :], len(buf)
        buf += chunk
        if len(buf) > 65536:
            raise WireError("data header too long")


def read_stream(f) -> tuple[dict, list[tuple[int, dict, bytes]]]:
    """Parse a recorded wire stream: ``(manifest, [(kind, header, raw), ...])``.

    Hashes are verified. This is the format of recorded fixtures: the exact
    bytes a sender puts on the socket, MANIFEST first and END last.
    Receiver-to-sender frames never appear in a recording.
    """
    manifest, frames, _ = read_stream_end(f)
    return manifest, frames


def read_stream_end(f) -> tuple[dict, list[tuple[int, dict, bytes]], dict | None]:
    """Like :func:`read_stream`, also returning the END object (or ``None``)."""
    manifest, frames, end = None, [], None
    while True:
        hb = f.read(HDR.size)
        if not hb:
            break
        if len(hb) != HDR.size:
            raise WireError("truncated frame header")
        kind, n = HDR.unpack(hb)
        payload = f.read(n)
        if len(payload) != n:
            raise WireError("truncated frame")
        if kind == MANIFEST:
            manifest = json.loads(payload)
        elif kind in DATA_KINDS:
            i = payload.index(b"\n")
            h = json.loads(payload[:i])
            raw = payload[i + 1 :]
            if xxh64_hex(raw) != h["xxh64"]:
                raise WireError(f"xxh64 mismatch in {frame_key(kind, h)}")
            frames.append((kind, h, raw))
        elif kind == END:
            end = json.loads(payload)
            break
        elif kind == ERROR:
            raise WireError(f"stream carries ERROR: {payload[:200]!r}")
    if manifest is None:
        raise WireError("stream has no MANIFEST")
    return manifest, frames, end


def write_stream(f, manifest: dict, frames) -> int:
    """Write a recorded stream (the inverse of :func:`read_stream`).

    ``frames`` is an iterable of ``(kind, header, raw)``. Returns bytes
    written.
    """
    n = 0
    b = encode_json_frame(MANIFEST, manifest)
    f.write(b)
    n += len(b)
    cnt = kv = 0
    blocks: set[int] = set()
    mtp_blocks: set[int] = set()
    for kind, h, raw in frames:
        for part in data_frame_parts(kind, h, raw):
            f.write(part)
            n += len(part)
        cnt += 1
        if kind == KV_BLOCK:
            kv += 1
            blocks.add(int(h["block"]))
        elif kind == MTP_KV:
            mtp_blocks.add(int(h["block"]))
    end = {"blocks": len(blocks), "kv_frames": kv, "frames": cnt, "ok": True}
    if manifest.get("mtp_kv"):
        end["mtp_kv_blocks"] = sorted(mtp_blocks)
    b = encode_json_frame(END, end)
    f.write(b)
    return n + len(b)


# ---------------------------------------------------------------------------
# Layout descriptor
# ---------------------------------------------------------------------------


@dataclass
class HandoffLayout:
    """TT-to-GPU geometry and state mapping for a raw handoff.

    Defaults describe Qwen3.8-27B (4 KV heads over 2 cards, 48 GDN value heads,
    ``d_k = d_v = 128``, conv kernel 4). A different checkpoint or TT sharding
    can override every field from configuration; the consumer validates it.

    Attributes
    ----------
    tt_cards, kv_heads, head_dim
        TT card count, total full-attention KV heads and head dimension.
    gdn_k_heads, gdn_v_heads, gdn_dk, gdn_dv, conv_kernel, tt_conv_rows
        Gated DeltaNet geometry; ``tt_conv_rows`` is TT's stored conv row count.
    kv_head_map, gdn_vhead_map
        Optional explicit ``{"<card>,<local head>": <HF head>}`` maps. ``None``
        means contiguous heads per card.
    conv_rows
        Which TT conv rows are the GPU's ``kernel - 1`` live rows, oldest first.
    conv_split
        Per-card channel order of a TT conv row; only ``"qkv"`` is supported.
    rec_axes
        Axis order of TT's per-head recurrent state: ``"kv"`` means
        ``[d_k, d_v]`` (transposed on import to vLLM's ``[d_v, d_k]``);
        ``"vk"`` means already ``[d_v, d_k]``.
    """

    tt_cards: int = 2
    kv_heads: int = 4
    head_dim: int = 256
    gdn_k_heads: int = 16
    gdn_v_heads: int = 48
    gdn_dk: int = 128
    gdn_dv: int = 128
    conv_kernel: int = 4
    tt_conv_rows: int = 4
    kv_head_map: dict | None = None
    gdn_vhead_map: dict | None = None
    conv_rows: tuple = (1, 2, 3)
    conv_split: str = "qkv"
    rec_axes: str = "kv"
    plant: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, d: dict | None, **geom: Any) -> HandoffLayout:
        """Build and validate a layout, overriding fields from ``d``."""
        kw = dict(geom)
        for k, v in (d or {}).items():
            if k not in cls.__dataclass_fields__:
                raise ValueError(f"unknown handoff layout field {k!r}")
            kw[k] = tuple(v) if k == "conv_rows" else v
        layout = cls(**kw)
        layout.validate()
        return layout

    def validate(self) -> None:
        """Raise ``ValueError`` on an inconsistent geometry or map."""
        if (
            self.tt_cards <= 0
            or self.kv_heads % self.tt_cards
            or self.gdn_v_heads % self.tt_cards
            or self.gdn_k_heads % self.tt_cards
        ):
            raise ValueError("TT card count must divide the head counts")
        if len(self.conv_rows) != self.conv_kernel - 1 or not all(
            0 <= r < self.tt_conv_rows for r in self.conv_rows
        ):
            raise ValueError(
                f"conv_rows {self.conv_rows} must pick {self.conv_kernel - 1} "
                f"of {self.tt_conv_rows}"
            )
        if self.conv_split not in ("qkv",):
            raise ValueError(f"conv_split {self.conv_split!r} not supported")
        if self.rec_axes not in ("kv", "vk"):
            raise ValueError(f"rec_axes {self.rec_axes!r}")
        if sorted(self.kv_hf_heads()) != list(range(self.kv_heads)):
            raise ValueError("kv_head_map is not a permutation")
        if sorted(self.gdn_hf_vheads()) != list(range(self.gdn_v_heads)):
            raise ValueError("gdn_vhead_map is not a permutation")

    @property
    def nkv_local(self) -> int:
        """KV heads held by each TT card."""
        return self.kv_heads // self.tt_cards

    @property
    def nv_local(self) -> int:
        """GDN value heads held by each TT card."""
        return self.gdn_v_heads // self.tt_cards

    def kv_hf_head(self, card: int, h: int) -> int:
        """HF KV head index for local KV head ``h`` on ``card``."""
        if self.kv_head_map is None:
            return card * self.nkv_local + h
        return int(self.kv_head_map[f"{card},{h}"])

    def kv_hf_heads(self) -> list[int]:
        """All HF KV head indices in transfer order."""
        return [
            self.kv_hf_head(c, h)
            for c in range(self.tt_cards)
            for h in range(self.nkv_local)
        ]

    def gdn_hf_vhead(self, card: int, h: int) -> int:
        """HF GDN value head index for local head ``h`` on ``card``."""
        if self.gdn_vhead_map is None:
            return card * self.nv_local + h
        return int(self.gdn_vhead_map[f"{card},{h}"])

    def gdn_hf_vheads(self) -> list[int]:
        """All HF GDN value head indices in transfer order."""
        return [
            self.gdn_hf_vhead(c, h)
            for c in range(self.tt_cards)
            for h in range(self.nv_local)
        ]

    def gpu_kv_heads(self, tp: int, rank: int) -> list[int]:
        """HF KV heads held by GPU rank ``rank`` of ``tp``.

        Contiguous across ranks, or replicated when ``tp > kv_heads``.
        """
        if tp <= self.kv_heads:
            n = self.kv_heads // tp
            return list(range(rank * n, (rank + 1) * n))
        return [rank * self.kv_heads // tp]

    def kv_local_heads_for_card(self, card: int, tp: int, rank: int) -> dict[int, int]:
        """Map TT local KV head -> GPU local head for this rank."""
        mine = self.gpu_kv_heads(tp, rank)
        out = {}
        for h in range(self.nkv_local):
            hf = self.kv_hf_head(card, h)
            if hf in mine:
                out[h] = mine.index(hf)
        return out

    def gpu_vheads(self, tp: int, rank: int) -> list[int]:
        """HF GDN value heads held by GPU rank ``rank`` of ``tp``."""
        n = self.gdn_v_heads // tp
        return list(range(rank * n, (rank + 1) * n))

    def conv_channels(self) -> tuple[int, int]:
        """``(key_dim, value_dim)`` of the GDN conv state."""
        return (
            self.gdn_k_heads * self.gdn_dk,
            self.gdn_v_heads * self.gdn_dv,
        )
