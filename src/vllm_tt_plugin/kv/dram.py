# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Where each vLLM KV layer's blocks are in TT card DRAM, for NIXL.

With ``NixlConnector`` on TT, NIXL moves KV between the DRAM of two servers'
cards directly, through a dma-buf of each DRAM bank. ``kv_dram_layout`` turns a
model's ``KVLayout`` into the byte ranges to move: per layer name, one
``DramRegion`` per DRAM bank of each shard of each part, and the banks that
hold them. A range is named by its card, N of ``/dev/tenstorrent/N``, and by
``(bank_id << 32) | offset`` within the bank.

ttnn stores an interleaved DRAM tensor one page per slot and deals the pages
round-robin over a chip's DRAM banks: page ``i`` is in bank ``i % 8``, at
``(i // 8)`` pages past the tensor's buffer address plus the bank's base
address. When one block of a part is a multiple of 8 pages on a chip, every
block starts in bank 0, so block ``b`` is one byte range in each bank, ``b``
such ranges past the first block's.

Principal entry points: ``kv_dram_layout``, ``DramRegion``, ``KVDramLayout``
and ``card_by_device``. This module only reads the layout
(``vllm_tt_plugin.kv.layout``) and ttnn's cluster facts: each chip's DRAM bank
table and the cluster descriptor. It does not export dma-bufs, register memory
with NIXL or move KV.
"""

import math
from typing import Any, NamedTuple

import ttnn
import yaml

from vllm_tt_plugin.kv.layout import KVLayout, KVPart

# NIXL's Tenstorrent build numbers a chip's banks 0 to 7, which are ttnn's
# bank IDs only when all 8 are in use.
_DRAM_BANKS = 8
# DRAM bank coordinates in bank-ID order (0..7) on the 1D bank grid.
_DRAM_BANK_COORDS = [(bank, 0) for bank in range(_DRAM_BANKS)]
# Bytes of a bank NIXL's Tenstorrent build maps; the top 16 MiB of the bank's
# 4 GiB window is not DRAM.
_NIXL_BANK_BYTES = 0xFF000000


class DramRegion(NamedTuple):
    """One shard's byte range in one DRAM bank, as a NIXL transfer names it.

    Block ``b`` of the region is the ``block_bytes`` bytes at
    ``addr + b * block_stride``.

    Attributes
    ----------
    card
        N of ``/dev/tenstorrent/N``.
    addr
        ``(bank_id << 32) | offset`` of the region's block 0 in the bank.
    block_bytes
        Bytes of one block in the region.
    block_stride
        Bytes from one block to the next in the bank: the shard's whole block
        in that bank, more than ``block_bytes`` when ``parts`` splits a shard.
    """

    card: int
    addr: int
    block_bytes: int
    block_stride: int


class KVDramLayout(NamedTuple):
    """Where the model's KV is in card DRAM.

    Attributes
    ----------
    regions
        Per layer name, the layer's regions in transfer order (see
        ``kv_dram_layout``).
    banks
        ``(bank_id << 32, bank_size, card)`` of every bank that holds a region,
        each once, in order of first use. NIXL registers whole banks, each
        through its dma-buf.
    mesh_by_card
        Per PCIe card N, the open ``ttnn.MeshDevice`` owning that card's
        tensors, passed to ``DramBankDmabuf(mesh_device, device_id, bank_id)``.
    region_stripes
        Per layer name, one physical striping descriptor tuple per region in
        ``regions[name]``: ``("interleaved", layout_tag, page_bytes)`` for
        interleaved tensors, or ``("nd_round_robin_1d", layout_tag,
        shard_bytes, block_shape, shard_shape, page_bytes)`` for ND-sharded
        tensors, where ``layout_tag`` is ``("row_major",)`` or
        ``("tile", (tile_h, tile_w))``. Peers must match so identical byte
        counts cannot hide incompatible bank-to-page or within-page ordering.
    """

    regions: dict[str, list[DramRegion]]
    banks: list[tuple[int, int, int]]
    mesh_by_card: dict[int, Any] | None = None
    region_stripes: dict[str, list[tuple[Any, ...]]] | None = None


def kv_dram_layout(
    layout: KVLayout, num_blocks: int, parts: int | None = None
) -> KVDramLayout:
    """The DRAM regions of each layer's KV, and the banks that hold them.

    Parameters
    ----------
    layout
        The model's KV transfer layout. Every part's tensor must be DRAM
        interleaved or DRAM ``NdShardSpec`` with ``ROUND_ROBIN_1D`` across all
        8 DRAM banks, and every shard held by one chip.
    num_blocks
        vLLM's KV block count; every region must hold that many blocks.
    parts
        How many equal parts to list a KV part in, over all its shards.
        ``None`` lists one per shard. A server with fewer chips than the other
        server of a transfer sets it to the other's shard count: with
        ``parts=2``, a 1-chip server lists each per-bank range as two halves,
        the bytes that each chip of a 2-chip server holds in that bank. It must
        be a positive multiple of each part's shard count.

    Returns
    -------
    KVDramLayout
        Per layer name, the regions in this order: the layout's parts in
        order; in a part, its shards in order; in a shard, its ``parts``
        subparts in order; in a subpart, the chip's banks in bank-table order.
        A server with more chips lists the same bytes in the same order when
        the KV heads are split over the chips in order.

    Raises
    ------
    ValueError
        With the layer name and the offending values, when a part's tensor is
        not DRAM interleaved or DRAM ``NdShardSpec`` (``ROUND_ROBIN_1D`` over
        all 8 banks); its ``block_bytes`` is not a whole number of pages (or
        ND shards); its units per block do not divide over 8 banks, or into
        ``parts`` subparts of whole units in each bank; ``parts`` is not a
        positive multiple of its shard count; a shard is on several chips; a
        chip does not use exactly 8 DRAM banks or is not a PCIe card of this
        host; or ``num_blocks`` blocks do not fit a bank, or end past the
        0xFF000000 bytes NIXL maps of one.

    Notes
    -----
    A shard copied to several chips is refused: a pull reads one remote range
    into one local range, so a copy has no single range on each side to pair.

    ``get_device_ids()`` lists a mesh's devices in row-major order, the order
    of ``KVPart.shards`` indices. A mesh tensor has the same buffer address on
    every chip.
    """
    cards = card_by_device()
    regions: dict[str, list[DramRegion]] = {}
    region_stripes: dict[str, list[tuple[Any, ...]]] = {}
    banks: dict[tuple[int, int], tuple[int, int, int]] = {}
    mesh_by_card: dict[int, Any] = {}
    for name, layer_parts in layout.layers.items():
        regions[name] = []
        region_stripes[name] = []
        for part in layer_parts:
            subparts, block_stride, stripe_tag = _block_in_bank(
                name, part, parts, num_blocks
            )
            block_bytes = block_stride // subparts
            mesh_device = part.tensor.device()
            device_ids = mesh_device.get_device_ids()
            address = part.tensor.buffer_address()
            for shard in part.shards:
                device_id, card, table = _shard_chip(name, shard, device_ids, cards)
                mesh_by_card.setdefault(card, mesh_device)
                for bank in table:
                    start = address + bank["base_addr"]
                    end = start + num_blocks * block_stride
                    limit = min(bank["bank_size"], _NIXL_BANK_BYTES)
                    if end > limit:
                        raise ValueError(
                            f"Layer {name}: {num_blocks} blocks of {block_stride} "
                            f"bytes from {start:#x} end at {end:#x}, past "
                            f"{limit:#x} in DRAM bank {bank['bank_id']} of "
                            f"device {device_id}."
                        )
                    banks.setdefault(
                        (card, bank["bank_id"]),
                        (bank["bank_id"] << 32, bank["bank_size"], card),
                    )
                part_regions = [
                    DramRegion(
                        card,
                        (bank["bank_id"] << 32)
                        | (address + bank["base_addr"] + subpart * block_bytes),
                        block_bytes,
                        block_stride,
                    )
                    for subpart in range(subparts)
                    for bank in table
                ]
                regions[name] += part_regions
                region_stripes[name] += [stripe_tag] * len(part_regions)
    return KVDramLayout(regions, list(banks.values()), mesh_by_card, region_stripes)


def _grid_coords(grid: Any, orientation: Any) -> list[tuple[int, int]]:
    """Core coordinates of a ``CoreRangeSet`` in ``orientation`` order."""
    row_major = orientation == ttnn.ShardOrientation.ROW_MAJOR
    coords: list[tuple[int, int]] = []
    for core_range in grid.ranges():
        x0, y0 = core_range.start.x, core_range.start.y
        x1, y1 = core_range.end.x, core_range.end.y
        if row_major:
            coords.extend((x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1))
        else:
            coords.extend((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))
    return coords


def _layout_tag(name: str, tensor: Any) -> tuple[Any, ...]:
    """Canonical physical page-layout tag: ``("row_major",)`` or ``("tile", (h, w))``.

    Included in ``KVDramLayout.region_stripes`` so a ``ROW_MAJOR_LAYOUT`` and a
    ``TILE_LAYOUT`` tensor with identical shard shape and byte size (for
    example bf16 ``(1, 1, 32, 1024)`` = 32 x 2048 B in both layouts) cannot
    match at handshake.
    """
    layout = getattr(tensor, "layout", None)
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return ("row_major",)
    if layout == ttnn.TILE_LAYOUT:
        get_tile = getattr(tensor, "get_tile", None)
        if callable(get_tile):
            tile_h, tile_w = (int(d) for d in get_tile().tile_shape)
        else:
            tile_h, tile_w = 32, 32
        return ("tile", (tile_h, tile_w))
    raise ValueError(
        f"Layer {name}: tensor layout {layout!r} is neither "
        "ROW_MAJOR_LAYOUT nor TILE_LAYOUT."
    )


def _nd_page_shapes(
    name: str,
    tensor: Any,
    shape: tuple[int, ...],
    shard_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[Any, ...]]:
    """Convert ``shape`` and ``shard_shape`` to page units matching tt-metal.

    tt-metal's ``BufferDistributionSpec::from_shard_spec`` converts both shapes
    to pages before counting ND shards:

    - For ``ROW_MAJOR_LAYOUT``, one page is one full row (``shape[-1]``
      elements). A shard narrower than the row collapses to 1 page along the
      last axis in tt-metal, which produces fewer ND shards than element-wise
      division; reject ``shard_shape[-1] != shape[-1]``.
    - For ``TILE_LAYOUT``, one page is one tile of ``tile_shape`` (default
      ``(32, 32)``). Both shapes must have rank >= 2 and be divisible by the
      tile height and width.
    """
    layout_tag = _layout_tag(name, tensor)
    if layout_tag[0] == "row_major":
        if shard_shape[-1] != shape[-1]:
            raise ValueError(
                f"Layer {name}: ROW_MAJOR NdShardSpec shard_shape {shard_shape} "
                f"does not span the full row width {shape[-1]} of tensor shape "
                f"{shape}, so tt-metal's page-based ND shard count differs from "
                "element division."
            )
        return (*shape[:-1], 1), (*shard_shape[:-1], 1), layout_tag
    _, (tile_h, tile_w) = layout_tag
    if len(shape) < 2:
        raise ValueError(
            f"Layer {name}: TILE_LAYOUT NdShardSpec requires rank >= 2, "
            f"got shape {shape}."
        )
    if (
        shape[-2] % tile_h
        or shape[-1] % tile_w
        or shard_shape[-2] % tile_h
        or shard_shape[-1] % tile_w
    ):
        raise ValueError(
            f"Layer {name}: TILE_LAYOUT tensor shape {shape} and "
            f"NdShardSpec shard_shape {shard_shape} must be divisible by "
            f"tile shape {(tile_h, tile_w)}."
        )
    tensor_pages = (*shape[:-2], shape[-2] // tile_h, shape[-1] // tile_w)
    shard_pages = (
        *shard_shape[:-2],
        shard_shape[-2] // tile_h,
        shard_shape[-1] // tile_w,
    )
    return tensor_pages, shard_pages, layout_tag


def _nd_shard_bytes(
    name: str, part: KVPart, nd_spec: Any, num_blocks: int
) -> tuple[int, tuple[int, ...], tuple[int, ...], int, Any]:
    """Shard size and per-block geometry for ``ROUND_ROBIN_1D`` over 8 DRAM banks.

    Verifies that every physical shard lies wholly inside one outer-dimension
    slice (``shard_shape[0] == 1``), shard counts match tt-metal's page-based
    ``BufferDistributionSpec``, each logical block consists of a whole number
    of complete outer-dimension slices (so no shard or bank range mixes
    neighboring logical blocks), and ``num_blocks`` logical blocks fit inside
    ``tensor.shape[0]``.

    Returns
    -------
    tuple[int, tuple[int, ...], tuple[int, ...], int]
        ``(shard_bytes, block_shape, shard_shape, page_size)`` where
        ``block_shape`` is the per-chip shape of one logical block
        ``(slices_per_block, *tensor.shape[1:])``.

    Raises
    ------
    ValueError
        When the strategy is not ``ROUND_ROBIN_1D``, the grid does not cover
        DRAM banks 0 to 7 in order, the tensor layout is unsupported, the
        tensor shape is not divisible by the shard shape (in elements and
        pages), a shard spans multiple dim-0 slices, ``part.block_bytes`` is
        not a whole multiple of complete dim-0 slices, ``num_blocks`` exceeds
        the tensor's dim-0 capacity, or pages do not match the shard page
        volume.
    """
    if nd_spec.shard_distribution_strategy != (
        ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
    ):
        raise ValueError(
            f"Layer {name}: NdShardSpec distribution strategy "
            f"{nd_spec.shard_distribution_strategy} is not ROUND_ROBIN_1D, so "
            "shards are not dealt round-robin over the DRAM banks."
        )
    coords = _grid_coords(nd_spec.grid, nd_spec.orientation)
    if coords != _DRAM_BANK_COORDS:
        raise ValueError(
            f"Layer {name}: NdShardSpec grid {coords} does not cover all "
            f"{_DRAM_BANKS} DRAM banks {_DRAM_BANK_COORDS} in bank order."
        )
    tensor = part.tensor
    shape = tuple(int(d) for d in tensor.shape)
    shard_shape = tuple(int(s) for s in nd_spec.shard_shape)
    if (
        not shape
        or len(shape) != len(shard_shape)
        or any(s <= 0 or dim % s for dim, s in zip(shape, shard_shape))
    ):
        raise ValueError(
            f"Layer {name}: tensor shape {shape} is not evenly divisible by "
            f"NdShardSpec shard_shape {shard_shape}."
        )
    if shard_shape[0] != 1:
        raise ValueError(
            f"Layer {name}: NdShardSpec shard_shape {shard_shape} has "
            f"shard_shape[0]={shard_shape[0]} != 1, so one shard can span "
            "multiple logical blocks."
        )
    tensor_pages, shard_pages, layout_tag = _nd_page_shapes(
        name, tensor, shape, shard_shape
    )
    if any(tp % sp for tp, sp in zip(tensor_pages, shard_pages)):
        raise ValueError(
            f"Layer {name}: tensor page shape {tensor_pages} is not evenly "
            f"divisible by NdShardSpec shard page shape {shard_pages}."
        )
    inner_shards = math.prod(
        tp // sp for tp, sp in zip(tensor_pages[1:], shard_pages[1:])
    )
    total_shards = tensor_pages[0] * inner_shards
    expected_pages_per_shard = math.prod(shard_pages)
    num_pages = int(tensor.buffer_num_pages())
    pages_per_shard, rest = divmod(num_pages, total_shards)
    if rest or pages_per_shard != expected_pages_per_shard:
        raise ValueError(
            f"Layer {name}: {num_pages} buffer pages over {total_shards} ND "
            f"shards do not match shard page volume {expected_pages_per_shard} "
            f"(shard page shape {shard_pages})."
        )
    page_size = int(tensor.buffer_aligned_page_size())
    shard_bytes = pages_per_shard * page_size
    shards_per_block, b_rest = divmod(part.block_bytes, shard_bytes)
    if b_rest or shards_per_block <= 0:
        raise ValueError(
            f"Layer {name}: a block of {part.block_bytes} bytes is not a whole "
            f"number of {shard_bytes}-byte ND shards."
        )
    if shards_per_block % inner_shards:
        raise ValueError(
            f"Layer {name}: a block of {shards_per_block} ND shards is not a "
            f"whole multiple of the {inner_shards} shards per dim-0 slice, so "
            "logical blocks do not align with dim-0 slices."
        )
    slices_per_block = shards_per_block // inner_shards
    if num_blocks * slices_per_block > shape[0]:
        raise ValueError(
            f"Layer {name}: {num_blocks} blocks of {slices_per_block} dim-0 "
            f"slices require {num_blocks * slices_per_block} slices, exceeding "
            f"tensor shape[0]={shape[0]}."
        )
    block_shape = (slices_per_block, *shape[1:])
    return shard_bytes, block_shape, shard_shape, page_size, layout_tag


def _block_in_bank(
    name: str, part: KVPart, parts: int | None, num_blocks: int
) -> tuple[int, int, tuple[Any, ...]]:
    """Subparts per shard, bytes of a block in a bank, and physical stripe tag.

    Raises
    ------
    ValueError
        When the tensor is neither DRAM interleaved nor DRAM ``NdShardSpec``
        (``ROUND_ROBIN_1D`` over all 8 banks with block-contained shards), or a
        block or ``parts`` does not divide into whole pages (or shards) in each
        bank.
    """
    config = part.tensor.memory_config()
    nd_spec = getattr(config, "nd_shard_spec", None)
    if config.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError(
            f"Layer {name}: a {config.buffer_type} {config.memory_layout} tensor "
            "is not DRAM interleaved or DRAM ND-sharded, so its pages are not "
            "dealt over the DRAM banks."
        )
    if config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        unit_name = "pages"
        unit_bytes = part.tensor.buffer_aligned_page_size()
        layout_tag = _layout_tag(name, part.tensor)
        stripe_tag: tuple[Any, ...] = ("interleaved", layout_tag, int(unit_bytes))
    elif nd_spec is not None and config.memory_layout == (
        ttnn.TensorMemoryLayout.ND_SHARDED
    ):
        unit_name = "ND shards"
        unit_bytes, block_shape, shard_shape, page_size, layout_tag = _nd_shard_bytes(
            name, part, nd_spec, num_blocks
        )
        stripe_tag = (
            "nd_round_robin_1d",
            layout_tag,
            int(unit_bytes),
            block_shape,
            shard_shape,
            page_size,
        )
    else:
        raise ValueError(
            f"Layer {name}: a {config.buffer_type} {config.memory_layout} tensor "
            "is not DRAM interleaved or DRAM ND-sharded, so its pages are not "
            "dealt over the DRAM banks."
        )
    units, rest = divmod(part.block_bytes, unit_bytes)
    if rest:
        raise ValueError(
            f"Layer {name}: a block of {part.block_bytes} bytes is not a whole "
            f"number of {unit_bytes}-byte {unit_name}."
        )
    if units % _DRAM_BANKS:
        raise ValueError(
            f"Layer {name}: a block of {units} {unit_name} does not divide over "
            f"{_DRAM_BANKS} DRAM banks, so it is not one byte range in each bank."
        )
    shards = len(part.shards)
    subparts = 1
    if parts is not None:
        if parts <= 0 or parts % shards:
            raise ValueError(
                f"Layer {name}: parts={parts} is not a positive multiple of the "
                f"part's {shards} shards."
            )
        subparts = parts // shards
    if units % (_DRAM_BANKS * subparts):
        raise ValueError(
            f"Layer {name}: parts={parts} splits a block of {units} {unit_name} "
            f"into {subparts} subparts, which are not whole {unit_name} in each "
            f"of {_DRAM_BANKS} DRAM banks."
        )
    return subparts, units // _DRAM_BANKS * unit_bytes, stripe_tag


def _shard_chip(
    name: str,
    shard: tuple[int, ...],
    device_ids: list[int],
    cards: dict[int, int],
) -> tuple[int, int, list[dict[str, int]]]:
    """The device ID, card and DRAM bank table of the one chip holding ``shard``.

    Raises
    ------
    ValueError
        When the shard is on several chips, or its chip does not use exactly
        8 DRAM banks or is not a PCIe card of this host.
    """
    if len(shard) != 1:
        raise ValueError(
            f"Layer {name}: a shard copied to mesh devices {list(shard)} has no "
            "single DRAM range to pull from or into; NIXL transfers need each "
            "shard on one chip."
        )
    device_id = device_ids[shard[0]]
    table = ttnn.cluster.get_dram_bank_table(device_id)
    if len(table) != _DRAM_BANKS:
        raise ValueError(
            f"Layer {name}: device {device_id} has {len(table)} DRAM banks in "
            f"use; NIXL numbers a chip's banks 0 to 7, which are ttnn's bank IDs "
            f"only when all {_DRAM_BANKS} are in use."
        )
    if device_id not in cards:
        raise ValueError(
            f"Layer {name}: device {device_id} is not a PCIe card of this host "
            f"(cards by device: {cards}), so NIXL cannot reach its DRAM."
        )
    return device_id, cards[device_id], table


def card_by_device() -> dict[int, int]:
    """N of ``/dev/tenstorrent/N`` for each ttnn device ID of this process.

    The two differ: ttnn numbers the cards it may open from 0, in PCI address
    order. ttnn's cluster descriptor lists the card of each device that has
    one; a chip reached through another chip has none.
    """
    with open(ttnn.cluster.serialize_cluster_descriptor()) as f:
        descriptor = yaml.load(f, Loader=yaml.BaseLoader)
    return {
        int(device_id): int(card)
        for entry in descriptor.get("chips_with_mmio", [])
        for device_id, card in entry.items()
    }
