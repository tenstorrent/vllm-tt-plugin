# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# ruff: noqa: E501
"""Packed TT bfp8_b/bfp4_b tile conversion for a raw handoff consumer.

This is the GPU-side conversion used by a non-TT decode consumer. The CPU
reference below is exact and needs no GPU; the Triton kernels are imported
lazily when a CUDA device is available.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments can still use the reference
    triton = None
    tl = None

FMT_W = {"bfp8_b": 7, "bfp4_b": 3}
TILE_WORDS = {"bfp8_b": 16 + 256, "bfp4_b": 16 + 128}
TILE_BYTES = {f: 4 * w for f, w in TILE_WORDS.items()}


@dataclass
class Slice:
    """A contiguous run of tile rows of one packed frame that belong to one GPU-local head.

    src_byte: byte offset of the first tile of the run inside the device source buffer.
    n_tile_rows: tile rows in the run (32 tokens each).
    tok0: absolute request token index of row 0 of the run.
    head: GPU-local KV head index (H axis of the destination).
    dst_off: element (= byte, fp8) offset of the destination layer view's storage from the base pointer.
    kv: 0 for K (columns [0, hd)), 1 for V (columns [hd, 2 hd)).
    """

    src_byte: int
    n_tile_rows: int
    tok0: int
    head: int
    dst_off: int
    kv: int


if triton is not None:

    @triton.jit
    def _bfp_to_fp8_paged_kernel(
        src_ptr,  # int32 words
        desc_ptr,  # int64 [n_slices, 6]: src_word, n_tile_rows, tok0, head, dst_off, kv
        table_ptr,  # int32 block table (allocator block ids)
        dst_ptr,  # uint8 base
        scale,  # fp32 k_scale or v_scale (the cache stores value / scale)
        t_lo,
        t_hi,
        s_blk,
        s_head,
        s_tok,
        s_col,
        BLOCK_SIZE: tl.constexpr,  # manager block (tokens per block-table entry)
        KBS: tl.constexpr,  # kernel block (tokens per row of the view's block axis)
        HEAD_DIM: tl.constexpr,
        W: tl.constexpr,
        TILE_W: tl.constexpr,
    ):
        sid = tl.program_id(0)
        tr = tl.program_id(1)
        tc = tl.program_id(2)
        d = desc_ptr + sid * 6
        src_word = tl.load(d + 0)
        n_rows = tl.load(d + 1)
        if tr >= n_rows:
            return
        tok0 = tl.load(d + 2)
        head = tl.load(d + 3)
        dst_off = tl.load(d + 4)
        kv = tl.load(d + 5)

        n_tc: tl.constexpr = HEAD_DIM // 32
        tile = src_ptr + src_word + (tr * n_tc + tc) * TILE_W

        i = tl.arange(0, 32)[:, None]  # row in tile
        j = tl.arange(0, 32)[None, :]  # col in tile
        face = (i // 16) * 2 + (j // 16)
        r = i % 16
        c = j % 16
        # shared exponent byte
        eidx = face * 16 + r
        ew = tl.load(tile + eidx // 4).to(tl.uint32, bitcast=True)
        e = ((ew >> ((eidx % 4) * 8).to(tl.uint32)) & 0xFF).to(tl.int32)
        # sign-magnitude code
        BITS: tl.constexpr = W + 1
        PER: tl.constexpr = 32 // BITS
        cidx = face * 256 + r * 16 + c
        cw = tl.load(tile + 16 + cidx // PER).to(tl.uint32, bitcast=True)
        code = ((cw >> ((cidx % PER) * BITS).to(tl.uint32)) & ((1 << BITS) - 1)).to(
            tl.int32
        )
        mag = (code & ((1 << W) - 1)).to(tl.float32)
        neg = ((code >> W) & 1) != 0
        # value = mag * 2^(e - 127 - (W - 1)), exact: one normal power of two when e - (W - 1) >= 1, else two steps
        # (a subnormal result, which fp8 rounds to +-0 anyway)
        se = e - (W - 1)
        p_hi = (tl.maximum(se, 1) << 23).to(tl.float32, bitcast=True)
        p_lo = (tl.maximum(e, 1) << 23).to(tl.float32, bitcast=True) * (
            1.0 / (1 << (W - 1))
        )
        p2 = tl.where(se >= 1, p_hi, tl.where(e >= 1, p_lo, 0.0))
        # magnitude only: Triton's unary minus is 0 - x, which loses -0, so the sign goes straight into the fp8 byte
        a = tl.math.div_rn(mag * p2, scale)
        sign = neg.to(tl.int32)
        au = a.to(tl.uint32, bitcast=True)
        ex = ((au >> 23) & 0xFF).to(tl.int32) - 127
        m = au & 0x7FFFFF
        # normal path (|a| >= 2^-6)
        m3 = (m >> 20).to(tl.int32)
        rem = m & 0xFFFFF
        up = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))
        m3 = m3 + up.to(tl.int32)
        ex_n = tl.where(m3 == 8, ex + 1, ex)
        m3 = tl.where(m3 == 8, 0, m3)
        code_n = ((ex_n + 7) << 3) | m3
        # subnormal path (|a| < 2^-6): units of 2^-9
        f = a * 512.0
        fl = tl.floor(f)
        fr = f - fl
        q = fl.to(tl.int32)
        q = q + ((fr > 0.5) | ((fr == 0.5) & ((q & 1) == 1))).to(tl.int32)
        code_s = q  # q == 8 is exactly the smallest normal (0x08)
        code8 = tl.where(ex >= -6, code_n, code_s)
        code8 = tl.where(a >= 448.0, 0x7E, code8)
        code8 = tl.minimum(code8, 0x7E)
        out = (code8 | (sign << 7)).to(tl.uint8)

        tok = tok0 + tr * 32 + i  # [32, 1]
        ok = (tok >= t_lo) & (tok < t_hi)
        mblk = tl.load(table_ptr + tok // BLOCK_SIZE, mask=ok, other=0).to(tl.int64)
        blk = mblk * (BLOCK_SIZE // KBS) + ((tok % BLOCK_SIZE) // KBS).to(tl.int64)
        off = (tok % KBS).to(tl.int64)
        col = (kv * HEAD_DIM + tc * 32 + j).to(tl.int64)
        addr = dst_off + blk * s_blk + head * s_head + off * s_tok + col * s_col
        tl.store(dst_ptr + addr, out, mask=ok & (j < 32))


def launch_bfp_to_fp8_paged(
    src_words: torch.Tensor,
    slices: list[Slice],
    fmt: str,
    block_table: torch.Tensor,
    dst_base: torch.Tensor,
    strides: tuple[int, int, int, int],
    block_size: int,
    head_dim: int,
    t_lo: int,
    t_hi: int,
    scale: float = 1.0,
    kernel_block: int | None = None,
) -> None:
    """Decode every slice into the paged fp8 cache. ``src_words``: int32 CUDA tensor; ``dst_base``: uint8 CUDA tensor
    whose data_ptr the slices' ``dst_off`` are relative to; ``strides``: (block, head, token, col) in bytes of the
    destination layer views (all layers must share them)."""
    if not slices:
        return
    assert triton is not None, "Triton is required for the GPU path"
    W = FMT_W[fmt]
    desc = torch.tensor(
        [
            [s.src_byte // 4, s.n_tile_rows, s.tok0, s.head, s.dst_off, s.kv]
            for s in slices
        ],
        dtype=torch.int64,
        device=src_words.device,
    )
    max_rows = max(s.n_tile_rows for s in slices)
    grid = (len(slices), max_rows, head_dim // 32)
    _bfp_to_fp8_paged_kernel[grid](
        src_words,
        desc,
        block_table,
        dst_base,
        float(scale),
        t_lo,
        t_hi,
        *strides,
        BLOCK_SIZE=block_size,
        KBS=kernel_block or block_size,
        HEAD_DIM=head_dim,
        W=W,
        TILE_W=TILE_WORDS[fmt],
        num_warps=4,
    )


# ----------------------------------------------------------------------------------------------------------------
# kv4: TT bfp tiles -> vLLM 0.32 int4_per_token_head paged KV (RTXOPT_KV4 / --kv-cache-dtype int4_per_token_head)
# ----------------------------------------------------------------------------------------------------------------
# vLLM's INT4 per-token-head cache (vllm/v1/attention/ops/int4_per_token_head.py, TRITON_ATTN backend) stores, per
# (kernel block, kv head, slot), a content row of 2 * (head_dim / 2 + 4) bytes: [K nibbles | K scale | V nibbles |
# V scale]. Write path (reshape_and_cache_int4): x (bf16) -> single RHT = unnormalised Walsh-Hadamard H_D of
# (x * d1), d1 = deterministic +-1 signs (seed 0x9E3779B9) -> bf16 -> asymmetric 4-bit per row: scale =
# max((max - min) / 15, 1e-6), zp = round(-min / scale) in [0, 15], q = clamp(round(x / scale + zp), 0, 15), byte i =
# q[2i] | q[2i+1] << 4, scale stored as fp32 with its low 4 mantissa bits replaced by zp. The read path dequantises
# (q - zp) * scale and undoes the RHT on the attention output, so a correct import only has to write the same bytes.
# The kernel below does that straight from TT's bfp8_b / bfp4_b tiles: the 8 tile columns of one 32-token tile row
# give the full 256-wide rows, the RHT runs as two bf16 tensor-core dots against H's even / odd columns (fp32
# accumulation; hadacore's summation order differs, so a few rows can land one bf16 ulp apart before quantisation),
# and K and V are written independently (each side has its own scale), so the K and V passes stay separate.

KV4_PAD = 4  # fp32 scale bytes after each side's packed nibbles


def kv4_content_bytes(head_dim: int) -> int:
    return 2 * (head_dim // 2 + KV4_PAD)


def rht_signs(d: int) -> torch.Tensor:
    """vLLM 0.32 int4_per_token_head._get_rht_signs(d, 0) (CPU float32 +-1)."""
    try:
        from vllm.v1.attention.ops.int4_per_token_head import _get_rht_signs

        return _get_rht_signs(d, 0, torch.device("cpu")).float().cpu()
    except Exception:  # noqa: BLE001 - CPU-only / no vLLM: the same generator, seed and draw
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0x9E3779B9)
        return 2.0 * torch.bernoulli(torch.full((d,), 0.5), generator=gen) - 1.0


def hadamard(d: int) -> torch.Tensor:
    """Unnormalised Sylvester H_d (float32), H @ H = d I, symmetric (= vLLM's fast_hadamard_transform matrix)."""
    H = torch.ones(1, 1)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


_KV4_CONST: dict = {}


def _kv4_consts(
    head_dim: int, device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (head_dim, str(device))
    if key not in _KV4_CONST:
        H = hadamard(head_dim)
        _KV4_CONST[key] = (
            H[:, 0::2].contiguous().to(device=device, dtype=torch.bfloat16),
            H[:, 1::2].contiguous().to(device=device, dtype=torch.bfloat16),
            rht_signs(head_dim).to(device=device, dtype=torch.float32),
        )
    return _KV4_CONST[key]


def int4_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference of vLLM's int4 write for rows x [T, D] (float32 values the cache is written with, i.e. already
    divided by the layer scale): -> (packed uint8 [T, D/2], scale-with-zp int32 bits [T])."""
    D = x.shape[-1]
    s = rht_signs(D)
    xb = (x.float().to(torch.bfloat16).float() * s).to(torch.bfloat16).double()
    y = (xb @ hadamard(D).double()).float().to(torch.bfloat16).float()
    lo, hi = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True)
    sc = ((hi - lo) / 15.0).clamp_min(1e-6)
    rnd = lambda t: torch.where(t >= 0, torch.trunc(t + 0.5), torch.trunc(t - 0.5))  # noqa: E731 - Triton's int cast
    zp = rnd(-lo / sc).clamp(0, 15)
    q = rnd(y * (1.0 / sc) + zp).clamp(0, 15).to(torch.int32)
    packed = (q[:, 0::2] & 0xF) | ((q[:, 1::2] & 0xF) << 4)
    bits = (sc.view(torch.int32) & -16) | zp.to(torch.int32)
    return packed.to(torch.uint8), bits.view(-1)


def int4_dequant(packed: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """What vLLM's read path sees, back in the model frame: (q - zp) * scale, inverse RHT. -> float32 [T, D]."""
    D = packed.shape[-1] * 2
    q = torch.empty(packed.shape[0], D, dtype=torch.float32)
    q[:, 0::2] = (packed & 0xF).float()
    q[:, 1::2] = (packed >> 4).float()
    zp = (bits & 0xF).float()[:, None]
    sc = (bits & -16).view(torch.float32)[:, None]
    y = (q - zp) * sc
    return (y @ hadamard(D)) * rht_signs(D) / D


if triton is not None:

    @triton.jit
    def _bfp_to_int4_paged_kernel(
        src_ptr,
        desc_ptr,
        table_ptr,
        dst_ptr,
        hlo_ptr,
        hhi_ptr,
        sgn_ptr,
        scale,
        t_lo,
        t_hi,
        s_blk,
        s_head,
        s_tok,
        s_col,
        BLOCK_SIZE: tl.constexpr,
        KBS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        W: tl.constexpr,
        TILE_W: tl.constexpr,
        DOT_BF16: tl.constexpr,
    ):
        sid = tl.program_id(0)
        tr = tl.program_id(1)
        d = desc_ptr + sid * 6
        src_word = tl.load(d + 0)
        n_rows = tl.load(d + 1)
        if tr >= n_rows:
            return
        tok0 = tl.load(d + 2)
        head = tl.load(d + 3)
        dst_off = tl.load(d + 4)
        kv = tl.load(d + 5)
        n_tc: tl.constexpr = HEAD_DIM // 32
        HALF: tl.constexpr = HEAD_DIM // 2
        i = tl.arange(0, 32)[:, None]
        j = tl.arange(0, 32)[None, :]
        face = (i // 16) * 2 + (j // 16)
        r = i % 16
        c = j % 16
        eidx = face * 16 + r
        BITS: tl.constexpr = W + 1
        PER: tl.constexpr = 32 // BITS
        cidx = face * 256 + r * 16 + c
        kr = tl.arange(0, 32)[:, None]
        hc = tl.arange(0, HALF)[None, :]
        acc_e = tl.zeros((32, HALF), dtype=tl.float32)
        acc_o = tl.zeros((32, HALF), dtype=tl.float32)
        for tc in range(n_tc):
            tile = src_ptr + src_word + (tr * n_tc + tc) * TILE_W
            ew = tl.load(tile + eidx // 4).to(tl.uint32, bitcast=True)
            e = ((ew >> ((eidx % 4) * 8).to(tl.uint32)) & 0xFF).to(tl.int32)
            cw = tl.load(tile + 16 + cidx // PER).to(tl.uint32, bitcast=True)
            code = ((cw >> ((cidx % PER) * BITS).to(tl.uint32)) & ((1 << BITS) - 1)).to(
                tl.int32
            )
            mag = (code & ((1 << W) - 1)).to(tl.float32)
            neg = ((code >> W) & 1) != 0
            se = e - (W - 1)
            p_hi = (tl.maximum(se, 1) << 23).to(tl.float32, bitcast=True)
            p_lo = (tl.maximum(e, 1) << 23).to(tl.float32, bitcast=True) * (
                1.0 / (1 << (W - 1))
            )
            p2 = tl.where(se >= 1, p_hi, tl.where(e >= 1, p_lo, 0.0))
            a = tl.math.div_rn(mag * p2, scale)
            x = (
                tl.where(neg, -a, a).to(tl.bfloat16).to(tl.float32)
            )  # the bf16 key/value vLLM would write
            sg = tl.load(sgn_ptr + tc * 32 + j)
            hrow = (tc * 32 + kr) * HALF + hc
            if DOT_BF16:
                xb = (x * sg).to(tl.bfloat16)
                acc_e += tl.dot(xb, tl.load(hlo_ptr + hrow), out_dtype=tl.float32)
                acc_o += tl.dot(xb, tl.load(hhi_ptr + hrow), out_dtype=tl.float32)
            else:  # Triton interpreter (numpy has no bf16): same values in fp32, exact products, IEEE fp32 sums
                xf = x * sg
                acc_e += tl.dot(
                    xf, tl.load(hlo_ptr + hrow).to(tl.float32), input_precision="ieee"
                )
                acc_o += tl.dot(
                    xf, tl.load(hhi_ptr + hrow).to(tl.float32), input_precision="ieee"
                )
        ye = acc_e.to(tl.bfloat16).to(tl.float32)
        yo = acc_o.to(tl.bfloat16).to(tl.float32)
        mn = tl.minimum(tl.min(ye, axis=1), tl.min(yo, axis=1))[:, None]
        mx = tl.maximum(tl.max(ye, axis=1), tl.max(yo, axis=1))[:, None]
        sc = tl.maximum((mx - mn) / 15.0, 1e-6)
        z = -mn / sc
        zp = tl.clamp(
            tl.where(z >= 0, (z + 0.5).to(tl.int32), (z - 0.5).to(tl.int32)).to(
                tl.float32
            ),
            0.0,
            15.0,
        )
        inv = 1.0 / sc
        se_ = ye * inv + zp
        so_ = yo * inv + zp
        qe = tl.clamp(
            tl.where(se_ >= 0, (se_ + 0.5).to(tl.int32), (se_ - 0.5).to(tl.int32)).to(
                tl.float32
            ),
            0.0,
            15.0,
        )
        qo = tl.clamp(
            tl.where(so_ >= 0, (so_ + 0.5).to(tl.int32), (so_ - 0.5).to(tl.int32)).to(
                tl.float32
            ),
            0.0,
            15.0,
        )
        packed = ((qe.to(tl.int32) & 0xF) | ((qo.to(tl.int32) & 0xF) << 4)).to(tl.uint8)
        bits = ((sc.to(tl.int32, bitcast=True) & -16) | (zp.to(tl.int32) & 0xF)).to(
            tl.uint32, bitcast=True
        )

        tok = tok0 + tr * 32 + i  # [32, 1]
        ok = (tok >= t_lo) & (tok < t_hi)
        mblk = tl.load(table_ptr + tok // BLOCK_SIZE, mask=ok, other=0).to(tl.int64)
        blk = mblk * (BLOCK_SIZE // KBS) + ((tok % BLOCK_SIZE) // KBS).to(tl.int64)
        off = (tok % KBS).to(tl.int64)
        row = dst_off + blk * s_blk + head * s_head + off * s_tok
        cb = (kv * (HALF + 4)).to(tl.int64)
        tl.store(dst_ptr + row + (cb + hc) * s_col, packed, mask=ok & (hc < HALF))
        bb = tl.arange(0, 4)[None, :]
        sbytes = ((bits >> (bb * 8).to(tl.uint32)) & 0xFF).to(tl.uint8)
        tl.store(dst_ptr + row + (cb + HALF + bb) * s_col, sbytes, mask=ok & (bb < 4))


def launch_bfp_to_int4_paged(
    src_words: torch.Tensor,
    slices: list[Slice],
    fmt: str,
    block_table: torch.Tensor,
    dst_base: torch.Tensor,
    strides: tuple[int, int, int, int],
    block_size: int,
    head_dim: int,
    t_lo: int,
    t_hi: int,
    scale: float = 1.0,
    kernel_block: int | None = None,
) -> None:
    """Like launch_bfp_to_fp8_paged, into vLLM's int4_per_token_head layer views (uint8, content
    kv4_content_bytes(head_dim)); Slice.kv selects the K (0) or V (1) half of the content row."""
    if not slices:
        return
    assert triton is not None, "Triton is required for the GPU path"
    W = FMT_W[fmt]
    hlo, hhi, sgn = _kv4_consts(head_dim, src_words.device)
    desc = torch.tensor(
        [
            [s.src_byte // 4, s.n_tile_rows, s.tok0, s.head, s.dst_off, s.kv]
            for s in slices
        ],
        dtype=torch.int64,
        device=src_words.device,
    )
    max_rows = max(s.n_tile_rows for s in slices)
    _bfp_to_int4_paged_kernel[(len(slices), max_rows)](
        src_words,
        desc,
        block_table,
        dst_base,
        hlo,
        hhi,
        sgn,
        float(scale),
        t_lo,
        t_hi,
        *strides,
        BLOCK_SIZE=block_size,
        KBS=kernel_block or block_size,
        HEAD_DIM=head_dim,
        W=W,
        TILE_W=TILE_WORDS[fmt],
        DOT_BF16=src_words.device.type == "cuda",
        num_warps=4,
    )


# ----------------------------------------------------------------------------------------------------------------
# Frame slicing: which bytes of a TT frame a GPU rank needs
# ----------------------------------------------------------------------------------------------------------------


def frame_slices(
    *,
    fmt: str,
    tt_block: int,
    block_id: int,
    head_dim: int,
    nkv_local: int,
    local_heads: dict[int, int],
    t_lo: int,
    t_hi: int,
) -> list[tuple[int, int, int, int]]:
    """For one packed frame (block ``block_id`` of one card): [(byte_off, n_bytes, tok0, gpu_head), ...] covering the
    tile rows of each TT-local head in ``local_heads`` (tt_local_head -> gpu_local_head) that intersect [t_lo, t_hi).

    Tiles are row-major over [nkv_local * tt_block, head_dim], so one head's run of tile rows is contiguous."""
    tb = TILE_BYTES[fmt]
    n_tc = head_dim // 32
    rows_per_head = tt_block // 32
    base_tok = block_id * tt_block
    lo = max(t_lo, base_tok) - base_tok
    hi = min(t_hi, base_tok + tt_block) - base_tok
    if hi <= lo:
        return []
    r0, r1 = lo // 32, -(-hi // 32)
    out = []
    for th, gh in sorted(local_heads.items()):
        first = th * rows_per_head + r0
        out.append((first * n_tc * tb, (r1 - r0) * n_tc * tb, base_tok + r0 * 32, gh))
    return out


# ----------------------------------------------------------------------------------------------------------------
# CPU reference
# ----------------------------------------------------------------------------------------------------------------


def unpack_tiles(words, R: int, C: int, fmt: str):
    """CPU inverse of the packed tile stream: [R, C] float32 from uint32 words."""
    W = FMT_W[fmt]
    bits = W + 1
    per = 32 // bits
    tr, tc = R // 32, C // 32
    if R % 32 or C % 32:
        raise ValueError(f"[{R}, {C}] is not tile aligned")
    words = np.ascontiguousarray(words, dtype=np.uint32)
    tile_words = 16 + 1024 // per
    if words.size != tr * tc * tile_words:
        raise ValueError(
            f"{words.size} words, want {tr * tc * tile_words} for [{R}, {C}] {fmt}"
        )
    t = words.reshape(tr, tc, tile_words)
    exps = t[..., :16].copy().view(np.uint8).reshape(tr, tc, 2, 2, 16)
    mw = t[..., 16:]
    shifts = np.arange(per, dtype=np.uint32) * bits
    codes = ((mw[..., None] >> shifts) & ((1 << bits) - 1)).reshape(
        tr, tc, 2, 2, 16, 16
    )
    mag = (codes & ((1 << W) - 1)).astype(np.float32)
    sign = np.where((codes >> W) & 1, np.float32(-1.0), np.float32(1.0))
    scale = np.ldexp(np.float32(1.0), exps.astype(np.int32) - 127 - (W - 1)).astype(
        np.float32
    )[..., None]
    v = sign * mag * scale
    return np.ascontiguousarray(v.transpose(0, 2, 4, 1, 3, 5)).reshape(R, C)


def fp8_reference(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """float32 -> e4m3fn bytes the way vLLM's cache write does it (x / scale, saturate, RNE)."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) / scale
    t = t.clamp(-448.0, 448.0)
    return t.to(torch.float8_e4m3fn).view(torch.uint8).numpy()


def reference_frame_to_paged(
    words: np.ndarray,
    fmt: str,
    *,
    tt_block: int,
    block_id: int,
    nkv_local: int,
    head_dim: int,
    local_heads: dict[int, int],
    kv: int,
    cache: np.ndarray,
    block_table: list[int],
    block_size: int,
    t_lo: int,
    t_hi: int,
    scale: float = 1.0,
    kernel_block: int | None = None,
) -> None:
    """CPU reference for one frame into ``cache`` (uint8 [num_blocks, H, block_size, 2 * head_dim], in place)."""
    m = unpack_tiles(words, nkv_local * tt_block, head_dim, fmt).reshape(
        nkv_local, tt_block, head_dim
    )
    q = fp8_reference(m, scale)
    for th, gh in local_heads.items():
        for t in range(
            max(t_lo, block_id * tt_block), min(t_hi, (block_id + 1) * tt_block)
        ):
            kb = kernel_block or block_size
            b = (
                block_table[t // block_size] * (block_size // kb)
                + (t % block_size) // kb
            )
            cache[b, gh, t % kb, kv * head_dim : (kv + 1) * head_dim] = q[
                th, t - block_id * tt_block
            ]


# ----------------------------------------------------------------------------------------------------------------
# k8b4: TT bfp tiles -> the RTXOPT_K8V4=bfp4 cache (rtxopt/k8v4.py): per (kernel block, kv head, slot) a content row
# [K e4m3, D] [V nibbles, D/2] [V group exponents, D/16] on vLLM's int4_per_token_head views (TRITON_ATTN).
# K (bfp8_b) goes through _bfp_to_fp8_paged_kernel unchanged (kv=0 -> columns [0, D)). V (bfp4_b) is a pure byte
# re-layout: TT's shared exponent of (face, row) is the exponent of 16 consecutive head dims of one token, exactly
# the k8b4 group, and TT's sign-magnitude nibbles (element 0 in the low bits) are the k8b4 nibbles. No arithmetic.
# ----------------------------------------------------------------------------------------------------------------


def k8b4_content_bytes(head_dim: int) -> int:
    return head_dim + head_dim // 2 + head_dim // 16


if triton is not None:

    @triton.jit
    def _bfp4_to_k8b4_v_kernel(
        src_ptr,
        desc_ptr,
        table_ptr,
        dst_ptr,
        t_lo,
        t_hi,
        s_blk,
        s_head,
        s_tok,
        s_col,
        BLOCK_SIZE: tl.constexpr,
        KBS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_W: tl.constexpr,
    ):
        sid = tl.program_id(0)
        tr = tl.program_id(1)
        tc = tl.program_id(2)
        d = desc_ptr + sid * 6
        src_word = tl.load(d + 0)
        n_rows = tl.load(d + 1)
        if tr >= n_rows:
            return
        tok0 = tl.load(d + 2)
        head = tl.load(d + 3)
        dst_off = tl.load(d + 4)
        n_tc: tl.constexpr = HEAD_DIM // 32
        tile = (src_ptr + src_word + (tr * n_tc + tc) * TILE_W).to(
            tl.pointer_type(tl.uint8)
        )
        i = tl.arange(0, 32)[:, None]  # token row in the tile
        f = tl.arange(0, 2)[None, :]  # face column (16 head dims each)
        face = (i // 16) * 2 + f  # [32, 2]
        tok = tok0 + tr * 32 + i
        ok = (tok >= t_lo) & (tok < t_hi)
        mblk = tl.load(table_ptr + tok // BLOCK_SIZE, mask=ok, other=0).to(tl.int64)
        blk = mblk * (BLOCK_SIZE // KBS) + ((tok % BLOCK_SIZE) // KBS).to(tl.int64)
        row = dst_off + blk * s_blk + head * s_head + (tok % KBS).to(tl.int64) * s_tok
        g = tc * 2 + f  # k8b4 exponent group
        e = tl.load(tile + face * 16 + i % 16)
        tl.store(
            dst_ptr + row + (HEAD_DIM + HEAD_DIM // 2 + g).to(tl.int64) * s_col,
            e,
            mask=ok & (f < 2),
        )
        b = tl.arange(0, 8)[None, None, :]
        src = 64 + face[:, :, None] * 128 + (i % 16)[:, :, None] * 8 + b
        nib = tl.load(tile + src)
        col = (HEAD_DIM + g[:, :, None] * 8 + b).to(tl.int64)
        tl.store(
            dst_ptr + row[:, :, None] + col * s_col, nib, mask=ok[:, :, None] & (b < 8)
        )


def launch_bfp_to_k8b4_paged(
    src_words: torch.Tensor,
    slices: list[Slice],
    fmt: str,
    block_table: torch.Tensor,
    dst_base: torch.Tensor,
    strides: tuple[int, int, int, int],
    block_size: int,
    head_dim: int,
    t_lo: int,
    t_hi: int,
    scale: float = 1.0,
    kernel_block: int | None = None,
) -> None:
    """Like launch_bfp_to_fp8_paged, into the k8b4 content (k8b4_content_bytes). K slices (kv 0): bfp -> e4m3 at
    columns [0, D) via the fp8 kernel. V slices (kv 1): bfp4_b only, byte re-layout; scale must be 1.0 (the k8b4
    cache stores TT's V values as they are)."""
    if not slices:
        return
    ks = [s for s in slices if s.kv == 0]
    vs = [s for s in slices if s.kv == 1]
    if ks:
        if (
            scale != 1.0
        ):  # the k8b4 readers (rtxopt/k8v4.py) apply no K scale (review 2026-11-09 LOW)
            raise NotImplementedError(f"k8b4 K import needs k_scale 1.0 (got {scale})")
        launch_bfp_to_fp8_paged(
            src_words,
            ks,
            fmt,
            block_table,
            dst_base,
            strides,
            block_size,
            head_dim,
            t_lo,
            t_hi,
            scale,
            kernel_block=kernel_block,
        )
    if vs:
        if fmt != "bfp4_b" or scale != 1.0:
            raise NotImplementedError(
                f"k8b4 V import needs bfp4_b at v_scale 1.0 (got {fmt}, {scale})"
            )
        desc = torch.tensor(
            [
                [s.src_byte // 4, s.n_tile_rows, s.tok0, s.head, s.dst_off, 1]
                for s in vs
            ],
            dtype=torch.int64,
            device=src_words.device,
        )
        grid = (len(vs), max(s.n_tile_rows for s in vs), head_dim // 32)
        _bfp4_to_k8b4_v_kernel[grid](
            src_words,
            desc,
            block_table,
            dst_base,
            t_lo,
            t_hi,
            *strides,
            BLOCK_SIZE=block_size,
            KBS=kernel_block or block_size,
            HEAD_DIM=head_dim,
            TILE_W=TILE_WORDS[fmt],
            num_warps=4,
        )
