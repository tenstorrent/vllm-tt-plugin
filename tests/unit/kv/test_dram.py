# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""KV in DRAM banks: the byte ranges NIXL moves for each layer.

``Dram`` stores each fake cache in simulated DRAM banks by ttnn's interleave
rule, independently of ``vllm_tt_plugin.kv.dram``. The tests read every region
back through its NIXL address and compare it with the pages the rule put there.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import ttnn

from tests.support.kv_cache import (
    BANK_SIZE,
    BANKS,
    TILE_BYTES,
    Cluster,
    FakeKVCache,
    fake_cluster,
)
from vllm_tt_plugin.kv.dram import DramRegion, kv_dram_layout
from vllm_tt_plugin.kv.layout import KVLayout, KVPart

BLOCKS = 4
LAYER = "model.layers.0.self_attn"


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Cluster:
    """Devices 0 to 3 on cards 10 to 13, each with 8 banks at distinct bases."""
    return fake_cluster(monkeypatch, tmp_path)


class Dram:
    """Each card's DRAM banks as 64 KiB of bytes, written the way ttnn does."""

    def __init__(self, cluster: Cluster):
        self.cluster = cluster
        self.banks: dict[tuple[int, int], np.ndarray] = {}

    def store(self, cache: FakeKVCache) -> None:
        """Write each chip's buffer page by page into its card's banks.

        Page ``i`` goes to bank ``i % 8``, ``i // 8`` pages past the buffer
        address plus the bank's base address (tt-metal ``Buffer::page_address``).
        """
        for chip, device_id in enumerate(cache.device_ids):
            card = self.cluster.cards[device_id]
            table = self.cluster.banks[device_id]
            for i, page in enumerate(cache.chips[chip].reshape(-1, TILE_BYTES)):
                bank = table[i % BANKS]
                at = cache.address + bank["base_addr"] + i // BANKS * TILE_BYTES
                memory = self.banks.setdefault(
                    (card, bank["bank_id"]), np.zeros(1 << 16, dtype=np.uint8)
                )
                memory[at : at + TILE_BYTES] = page

    def read(self, region: DramRegion, block: int) -> bytes:
        """Block ``block`` of ``region``, from where NIXL reads it."""
        bank, offset = region.addr >> 32, region.addr & 0xFFFFFFFF
        at = offset + block * region.block_stride
        return self.banks[region.card, bank][at : at + region.block_bytes].tobytes()


def _cache(heads: int, chips: int, address: int = 0x1000, seed: int = 0) -> FakeKVCache:
    """A ``[BLOCKS, heads, 64, 128]`` cache of random bytes: 8 pages a head."""
    cache = FakeKVCache(
        blocks=BLOCKS,
        heads=heads,
        chips=chips,
        block_size=64,
        head_dim=128,
        address=address,
    )
    rng = np.random.default_rng(seed)
    for buffer in cache.chips:
        buffer[:] = rng.integers(0, 256, buffer.size, dtype=np.uint8)
    return cache


def _split(cache: FakeKVCache) -> KVPart:
    """``cache`` as a part with one shard per chip."""
    shards = tuple((chip,) for chip in range(len(cache.chips)))
    return KVPart(cache, cache.block_bytes, shards)


def _pages_in_bank(block: np.ndarray, bank: int) -> bytes:
    """The pages of one block on one chip that ttnn puts in ``bank``, in order."""
    return block.reshape(-1, TILE_BYTES)[bank::BANKS].tobytes()


class TestRegions:
    def test_a_regions_block_is_that_blocks_pages_in_one_bank(self, cluster):
        """Regions go part by part, shard by shard, bank by bank.

        Mesh index 0 is device 2, so the shards are not in device ID order.
        """
        k = _cache(heads=2, chips=2, address=0x1000, seed=0)
        v = _cache(heads=2, chips=2, address=0x9000, seed=1)
        k.device_ids = v.device_ids = [2, 1]
        dram = Dram(cluster)
        dram.store(k)
        dram.store(v)

        layout = kv_dram_layout(KVLayout({LAYER: (_split(k), _split(v))}), BLOCKS)

        for block in range(BLOCKS):
            assert [dram.read(region, block) for region in layout.regions[LAYER]] == [
                _pages_in_bank(cache.blocks_on(chip)[block], bank)
                for cache in (k, v)
                for chip in range(2)
                for bank in range(BANKS)
            ]

    def test_one_chip_in_two_parts_reads_what_two_chips_hold(self, cluster):
        """A 1-chip server with ``parts=2`` lists, region for region, the bytes
        of a 2-chip server whose chips hold the first and the second half of
        the heads."""
        one = _cache(heads=4, chips=1, address=0x2000)
        two = _cache(heads=2, chips=2, address=0x5000)
        two.device_ids = [1, 2]
        halves = one.blocks_on(0).reshape(BLOCKS, 2, -1)
        for chip in range(2):
            two.blocks_on(chip)[:] = halves[:, chip]
        dram = Dram(cluster)
        dram.store(one)
        dram.store(two)

        sender = kv_dram_layout(KVLayout({LAYER: (_split(one),)}), BLOCKS, parts=2)
        receiver = kv_dram_layout(KVLayout({LAYER: (_split(two),)}), BLOCKS)

        for block in range(BLOCKS):
            held = [
                _pages_in_bank(halves[block, half], bank)
                for half in range(2)
                for bank in range(BANKS)
            ]
            assert [dram.read(r, block) for r in sender.regions[LAYER]] == held
            assert [dram.read(r, block) for r in receiver.regions[LAYER]] == held

    def test_every_bank_that_holds_a_region_is_listed_once(self, cluster):
        names = [LAYER, "model.layers.1.self_attn"]
        caches = [_cache(heads=2, chips=2) for _ in range(4)]
        for cache in caches:
            cache.device_ids = [3, 0]
        layout = KVLayout(
            {
                name: (_split(caches[2 * i]), _split(caches[2 * i + 1]))
                for i, name in enumerate(names)
            }
        )

        banks = kv_dram_layout(layout, BLOCKS).banks

        assert banks == [
            (bank << 32, BANK_SIZE, card) for card in (13, 10) for bank in range(BANKS)
        ]


class TestRefusals:
    """KV that NIXL cannot move as one range per bank is refused."""

    def test_a_shard_copied_to_several_chips_is_refused(self, cluster):
        cache = _cache(heads=2, chips=2)
        layout = KVLayout({LAYER: (KVPart(cache, cache.block_bytes, ((0, 1),)),)})
        with pytest.raises(ValueError, match=f"{LAYER}.*copied"):
            kv_dram_layout(layout, BLOCKS)

    def test_a_chip_without_all_8_dram_banks_is_refused(self, cluster):
        # P100a and Bin6 Galaxy chips use 7 banks.
        cluster.banks[1].pop()
        cache = _cache(heads=2, chips=2)
        with pytest.raises(ValueError, match=f"{LAYER}.*device 1 has 7 DRAM banks"):
            kv_dram_layout(KVLayout({LAYER: (_split(cache),)}), BLOCKS)

    def test_a_device_that_is_not_a_pcie_card_of_this_host_is_refused(self, cluster):
        del cluster.cards[1]
        cache = _cache(heads=2, chips=2)
        with pytest.raises(ValueError, match=f"{LAYER}.*device 1 is not a PCIe"):
            kv_dram_layout(KVLayout({LAYER: (_split(cache),)}), BLOCKS)

    def test_a_block_that_is_not_whole_pages_is_refused(self, cluster):
        cache = _cache(heads=2, chips=1)
        cache.buffer_aligned_page_size = lambda: 2048
        with pytest.raises(ValueError, match=f"{LAYER}.*17408.*2048"):
            kv_dram_layout(KVLayout({LAYER: (_split(cache),)}), BLOCKS)

    def test_a_block_whose_pages_do_not_divide_over_the_banks_is_refused(self, cluster):
        cache = FakeKVCache(blocks=BLOCKS, heads=1, chips=1, head_dim=128)
        with pytest.raises(ValueError, match=f"{LAYER}.*4 pages.*8 DRAM banks"):
            kv_dram_layout(KVLayout({LAYER: (_split(cache),)}), BLOCKS)

    @pytest.mark.parametrize(
        "bank_size",
        [
            pytest.param(0x100000, id="bank_size"),
            # A bank larger than the 0xFF000000 bytes NIXL maps of one.
            pytest.param(1 << 32, id="nixl_bank_window"),
        ],
    )
    def test_blocks_past_the_end_of_a_bank_are_refused(self, cluster, bank_size):
        end = min(bank_size, 0xFF000000)
        cache = _cache(heads=2, chips=1)
        for bank in cluster.banks[0]:
            bank["bank_size"] = bank_size
        layout = KVLayout({LAYER: (_split(cache),)})
        # Bank 7 has the highest base address: its range ends exactly at ``end``.
        per_bank = BLOCKS * cache.block_bytes // BANKS
        cache.address = end - cluster.banks[0][7]["base_addr"] - per_bank
        kv_dram_layout(layout, BLOCKS)

        cache.address += 1
        with pytest.raises(ValueError, match=f"{LAYER}.*bank 7 of device 0"):
            kv_dram_layout(layout, BLOCKS)

    @pytest.mark.parametrize(
        ("buffer_type", "memory_layout"),
        [
            pytest.param("L1", "INTERLEAVED", id="l1"),
            pytest.param("DRAM", "HEIGHT_SHARDED", id="dram_sharded"),
        ],
    )
    def test_a_tensor_that_is_not_dram_interleaved_is_refused(
        self, cluster, buffer_type, memory_layout
    ):
        cache = _cache(heads=2, chips=1)
        cache.memory_config = lambda: SimpleNamespace(
            buffer_type=getattr(ttnn.BufferType, buffer_type),
            memory_layout=getattr(ttnn.TensorMemoryLayout, memory_layout),
        )
        with pytest.raises(ValueError, match=f"{LAYER}.*not DRAM interleaved"):
            kv_dram_layout(KVLayout({LAYER: (_split(cache),)}), BLOCKS)

    @pytest.mark.parametrize("parts", [3, 1, 0])
    def test_parts_that_are_not_a_multiple_of_the_shards_are_refused(
        self, cluster, parts
    ):
        cache = _cache(heads=2, chips=2)
        with pytest.raises(ValueError, match=f"{LAYER}.*parts={parts}.*2 shards"):
            kv_dram_layout(KVLayout({LAYER: (_split(cache),)}), BLOCKS, parts=parts)

    def test_parts_that_split_a_page_in_a_bank_are_refused(self, cluster):
        # 16 pages a block, 2 in each bank: 4 parts would take half a page each.
        cache = _cache(heads=2, chips=1)
        with pytest.raises(ValueError, match=f"{LAYER}.*parts=4.*16 pages"):
            kv_dram_layout(KVLayout({LAYER: (_split(cache),)}), BLOCKS, parts=4)


class FakeNdShardedCache:
    """A DRAM ``NdShardSpec(ROUND_ROBIN_1D)`` pool tensor, e.g. Hy4 latent or index."""

    def __init__(
        self,
        *,
        frames: int,
        layers: int,
        width: int,
        page_size: int,
        pages_per_shard: int,
        chips: int = 1,
        address: int = 0,
        shard_rows: int = 32,
        bank_count: int = BANKS,
        strategy=None,
        buffer_type=None,
        memory_layout=None,
        layout=None,
    ) -> None:
        self.frames = frames
        self.layers = layers
        self.shape = (frames * layers, 1, shard_rows * BANKS, width)
        self.shard_shape = (1, 1, shard_rows, width)
        self._page_size = page_size
        self._pages_per_shard = pages_per_shard
        self.layout = (
            (
                ttnn.ROW_MAJOR_LAYOUT
                if pages_per_shard == shard_rows
                else ttnn.TILE_LAYOUT
            )
            if layout is None
            else layout
        )
        self.shard_bytes = pages_per_shard * page_size
        self.block_bytes = BANKS * layers * self.shard_bytes
        self.chips = [
            np.zeros(frames * self.block_bytes, dtype=np.uint8) for _ in range(chips)
        ]
        self.address = address
        self.device_ids = list(range(chips))
        self._bank_count = bank_count
        self._strategy = (
            ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
            if strategy is None
            else strategy
        )
        self._buffer_type = ttnn.BufferType.DRAM if buffer_type is None else buffer_type
        self._memory_layout = (
            ttnn.TensorMemoryLayout.ND_SHARDED
            if memory_layout is None
            else memory_layout
        )

    def device(self) -> SimpleNamespace:
        return SimpleNamespace(
            get_num_devices=lambda: len(self.chips),
            get_device_ids=lambda: self.device_ids,
        )

    def buffer_address(self) -> int:
        return self.address

    def buffer_aligned_page_size(self) -> int:
        return self._page_size

    def buffer_num_pages(self) -> int:
        return self.frames * self.layers * BANKS * self._pages_per_shard

    def memory_config(self) -> SimpleNamespace:
        grid = ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0))
                for b in range(self._bank_count)
            ]
        )
        spec = ttnn.NdShardSpec(
            shard_shape=self.shard_shape,
            grid=grid,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=self._strategy,
        )
        return SimpleNamespace(
            buffer_type=self._buffer_type,
            memory_layout=self._memory_layout,
            nd_shard_spec=spec,
        )


class TestNdShardedDram:
    """Hy4-style DRAM ``NdShardSpec(ROUND_ROBIN_1D)`` latent and index tensors."""

    def test_hy4_latent_and_index_nd_sharded_regions_match_exact_shard_bytes(
        self, cluster
    ):
        # Hy4-preview exact sizes:
        # latent: 78 layers, ROW_MAJOR 704 B page, 32-row shard (22,528 B/shard)
        # index:  21 layers, TILE 1,088 B page, 4-tile shard (4,352 B/shard)
        frames = 2
        latent = FakeNdShardedCache(
            frames=frames,
            layers=78,
            width=656,
            page_size=704,
            pages_per_shard=32,
            chips=2,
            address=0x10000,
        )
        index = FakeNdShardedCache(
            frames=frames,
            layers=21,
            width=128,
            page_size=1088,
            pages_per_shard=4,
            chips=2,
            address=0x1000000,
        )
        shards = ((0,), (1,))
        pool_name = "model.hy4.kv_pool"
        layout = KVLayout(
            {
                pool_name: (
                    KVPart(latent, latent.block_bytes, shards),
                    KVPart(index, index.block_bytes, shards),
                )
            }
        )

        dram_layout = kv_dram_layout(layout, num_blocks=frames)

        regions = dram_layout.regions[pool_name]
        assert len(regions) == 2 * 2 * BANKS
        latent_regions = regions[: 2 * BANKS]
        index_regions = regions[2 * BANKS :]
        assert all(
            r.block_bytes == 78 * 22_528 and r.block_stride == 78 * 22_528
            for r in latent_regions
        )
        assert all(
            r.block_bytes == 21 * 4_352 and r.block_stride == 21 * 4_352
            for r in index_regions
        )
        assert set(dram_layout.mesh_by_card) == {10, 11}

    def test_nd_sharded_round_robin_reads_match_bank_shard_placement(self, cluster):
        """Each region's block reads the exact shards dealt round-robin to its bank."""
        frames = 2
        index = FakeNdShardedCache(
            frames=frames,
            layers=2,
            width=128,
            page_size=64,
            pages_per_shard=4,
            chips=1,
            address=0x1000,
        )
        rng = np.random.default_rng(7)
        index.chips[0][:] = rng.integers(0, 256, index.chips[0].size, dtype=np.uint8)
        # Deal shards round-robin over the 8 DRAM banks as ttnn does.
        shard_bytes = index.shard_bytes
        dram = Dram(cluster)
        card = cluster.cards[0]
        table = cluster.banks[0]
        for s, shard in enumerate(index.chips[0].reshape(-1, shard_bytes)):
            bank = table[s % BANKS]
            at = index.address + bank["base_addr"] + (s // BANKS) * shard_bytes
            mem = dram.banks.setdefault(
                (card, bank["bank_id"]), np.zeros(1 << 16, dtype=np.uint8)
            )
            mem[at : at + shard_bytes] = shard

        layout = KVLayout(
            {"model.hy4.kv_pool": (KVPart(index, index.block_bytes, ((0,),)),)}
        )
        dram_layout = kv_dram_layout(layout, num_blocks=frames)

        for frame in range(frames):
            frame_shards = index.chips[0].reshape(frames, -1, shard_bytes)[frame]
            assert [
                dram.read(region, frame)
                for region in dram_layout.regions["model.hy4.kv_pool"]
            ] == [frame_shards[bank::BANKS].tobytes() for bank in range(BANKS)]

    def test_nd_sharded_refuses_non_round_robin_strategy(self, cluster):
        cache = FakeNdShardedCache(
            frames=2,
            layers=2,
            width=128,
            page_size=1088,
            pages_per_shard=4,
            strategy=ttnn.ShardDistributionStrategy.GRID_2D,
        )
        with pytest.raises(ValueError, match="ROUND_ROBIN_1D"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, cache.block_bytes, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_refuses_fewer_than_8_banks_in_grid(self, cluster):
        cache = FakeNdShardedCache(
            frames=2,
            layers=2,
            width=128,
            page_size=1088,
            pages_per_shard=4,
            bank_count=7,
        )
        with pytest.raises(ValueError, match="does not cover all 8 DRAM banks"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, cache.block_bytes, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_refuses_block_not_multiple_of_8_shards(self, cluster):
        cache = FakeNdShardedCache(
            frames=2,
            layers=1,
            width=128,
            page_size=1088,
            pages_per_shard=4,
        )
        # 4 shards per dim-0 slice: 1 slice = 4 shards (dim-0 aligned, not /8 banks).
        cache.shape = (2, 1, 128, 128)
        cache.buffer_num_pages = lambda: 2 * 4 * 4
        with pytest.raises(ValueError, match="ND shards.*8 DRAM banks"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, 4 * cache.shard_bytes, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_refuses_non_dram_buffer(self, cluster):
        cache = FakeNdShardedCache(
            frames=2,
            layers=2,
            width=128,
            page_size=1088,
            pages_per_shard=4,
            buffer_type=ttnn.BufferType.L1,
        )
        with pytest.raises(ValueError, match="not DRAM interleaved or DRAM ND-sharded"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, cache.block_bytes, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_refuses_shard_spanning_multiple_logical_blocks(self, cluster):
        """A shard with shard_shape[0] > 1 mixes two logical blocks in one bank."""
        cache = FakeNdShardedCache(
            frames=2,
            layers=1,
            width=32,
            page_size=2048,
            pages_per_shard=2,
        )
        cache.shape = (2, 16, 32, 32)
        cache.shard_shape = (2, 1, 32, 32)
        cache.buffer_num_pages = lambda: 32
        with pytest.raises(ValueError, match="shard_shape\\[0\\]=2 != 1"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, 16 * 2048, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_refuses_block_not_aligned_to_dim0_slices(self, cluster):
        """Each logical block must cover a whole number of complete dim-0 slices."""
        cache = FakeNdShardedCache(
            frames=2,
            layers=1,
            width=128,
            page_size=1088,
            pages_per_shard=4,
        )
        # 16 inner shards per dim-0 slice, but block_bytes claims only 8 shards.
        cache.shape = (2, 2, 256, 128)
        cache.buffer_num_pages = lambda: 2 * 16 * 4
        with pytest.raises(ValueError, match="shards per dim-0 slice"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, 8 * cache.shard_bytes, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_refuses_num_blocks_exceeding_tensor_dim0(self, cluster):
        cache = FakeNdShardedCache(
            frames=2,
            layers=2,
            width=128,
            page_size=1088,
            pages_per_shard=4,
        )
        with pytest.raises(ValueError, match="exceeding tensor shape\\[0\\]=4"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, cache.block_bytes, ((0,),)),)}),
                num_blocks=3,
            )

    def test_nd_sharded_refuses_row_major_shard_narrower_than_row(self, cluster):
        """ROW_MAJOR pages span full rows, so shard_shape[-1] < shape[-1] fails."""
        cache = FakeNdShardedCache(
            frames=2,
            layers=1,
            width=656,
            page_size=704,
            pages_per_shard=32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        # 4 rows-per-shard groups x 2 width halves = 8 element shards, but
        # tt-metal counts only 4 page shards because ROW_MAJOR collapses width.
        cache.shape = (2, 1, 128, 656)
        cache.shard_shape = (1, 1, 32, 328)
        cache.buffer_num_pages = lambda: 2 * 128
        with pytest.raises(ValueError, match="full row width 656"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, 128 * 704, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_refuses_page_volume_mismatch(self, cluster):
        """buffer_num_pages must match total_shards * shard page volume."""
        cache = FakeNdShardedCache(
            frames=2,
            layers=1,
            width=128,
            page_size=1088,
            pages_per_shard=4,
            layout=ttnn.TILE_LAYOUT,
        )
        # TILE (32, 32) shard (1, 1, 32, 128) has 4 pages/shard, not 8.
        cache.buffer_num_pages = lambda: 2 * BANKS * 8
        with pytest.raises(ValueError, match="shard page volume 4"):
            kv_dram_layout(
                KVLayout({LAYER: (KVPart(cache, cache.block_bytes, ((0,),)),)}),
                num_blocks=2,
            )

    def test_nd_sharded_distinguishes_row_major_and_tile_with_identical_shard_bytes(
        self, cluster
    ):
        """bf16 (1, 1, 32, 1024) has 32 x 2048 B = 65,536 B in both ROW_MAJOR
        and TILE layouts; region_stripes must include layout and tile shape."""
        rm = FakeNdShardedCache(
            frames=2,
            layers=1,
            width=1024,
            page_size=2048,
            pages_per_shard=32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        tiled = FakeNdShardedCache(
            frames=2,
            layers=1,
            width=1024,
            page_size=2048,
            pages_per_shard=32,
            layout=ttnn.TILE_LAYOUT,
        )
        rm_layout = kv_dram_layout(
            KVLayout({LAYER: (KVPart(rm, rm.block_bytes, ((0,),)),)}), num_blocks=2
        )
        tile_layout = kv_dram_layout(
            KVLayout({LAYER: (KVPart(tiled, tiled.block_bytes, ((0,),)),)}),
            num_blocks=2,
        )
        assert rm_layout.regions[LAYER] == tile_layout.regions[LAYER]
        assert rm_layout.region_stripes[LAYER] != tile_layout.region_stripes[LAYER]
        assert rm_layout.region_stripes[LAYER][0][1] == ("row_major",)
        assert tile_layout.region_stripes[LAYER][0][1] == ("tile", (32, 32))
        assert (
            len(
                sorted(
                    set(
                        rm_layout.region_stripes[LAYER]
                        + tile_layout.region_stripes[LAYER]
                    )
                )
            )
            == 2
        )
