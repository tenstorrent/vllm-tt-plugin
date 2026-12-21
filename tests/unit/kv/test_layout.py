# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""KV transfer layouts: the default one and the one a model declares."""

import importlib.util
import sys
import types
from collections.abc import Callable

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)

from tests.support.kv_cache import TILE_BYTES, FakeKVCache
from vllm_tt_plugin.kv import layout as kv_layout
from vllm_tt_plugin.kv.layout import (
    KVPart,
    default_kv_layout,
    kv_transfer_layout,
    parse_layer_index,
)

BLOCKS, BLOCK_SIZE, HEAD_DIM = 6, 32, 32


def _cache(heads: int, chips: int) -> FakeKVCache:
    """A ``[BLOCKS, heads, BLOCK_SIZE, HEAD_DIM]`` bfloat8_b cache on ``chips``."""
    return FakeKVCache(
        blocks=BLOCKS,
        heads=heads,
        chips=chips,
        block_size=BLOCK_SIZE,
        head_dim=HEAD_DIM,
    )


def _config(names: list[str], num_kv_heads: int) -> KVCacheConfig:
    """One KV cache group of ``names`` that share a spec matching ``_cache``."""
    spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=num_kv_heads,
        head_size=HEAD_DIM,
        dtype=torch.float32,
    )
    return KVCacheConfig(
        num_blocks=BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(names, spec)],
    )


@pytest.mark.parametrize(
    ("name", "index"),
    [
        pytest.param("model.layers.3.self_attn", 3, id="model"),
        pytest.param("model.language_model.layers.12.self_attn", 12, id="nested"),
        pytest.param("layers.5", 5, id="bare"),
        pytest.param("model.mtp_layers.0.self_attn", None, id="inside_a_component"),
        pytest.param("model.layers.5x.self_attn", None, id="not_a_number"),
        pytest.param("model.self_attn", None, id="no_layers"),
    ],
)
def test_a_layer_index_follows_a_whole_layers_component(
    name: str, index: int | None
) -> None:
    """Only a ``layers.<index>`` component of the dotted name gives the index."""
    if index is None:
        with pytest.raises(ValueError, match="layers.<index>"):
            parse_layer_index(name)
    else:
        assert parse_layer_index(name) == index


class TestDefaultLayout:
    """The layout derived from a ``[k, v]`` pair per attention layer."""

    def test_heads_split_over_the_chips_are_one_shard_per_chip(self) -> None:
        """Each chip holds its own heads, so each chip is a shard."""
        k, v = _cache(heads=2, chips=4), _cache(heads=2, chips=4)
        layout = default_kv_layout([[k, v]], _config(["model.layers.0.attn"], 8))

        part_k, part_v = layout.layers["model.layers.0.attn"]
        assert part_k.shards == ((0,), (1,), (2,), (3,))
        assert part_k.block_bytes == 2 * TILE_BYTES
        assert layout.block_bytes("model.layers.0.attn") == 2 * 4 * 2 * TILE_BYTES

    def test_heads_copied_to_every_chip_are_one_shard_on_all(self) -> None:
        """Every chip holds all heads, so one shard lives on all chips."""
        k, v = _cache(heads=8, chips=4), _cache(heads=8, chips=4)
        layout = default_kv_layout([[k, v]], _config(["model.layers.0.attn"], 8))

        part_k, _ = layout.layers["model.layers.0.attn"]
        assert part_k.shards == ((0, 1, 2, 3),)
        assert layout.block_bytes("model.layers.0.attn") == 2 * 8 * TILE_BYTES

    def test_a_partial_split_must_be_declared_by_the_model(self) -> None:
        """8 heads split 4 ways and copied 2 ways on 8 chips are refused."""
        k, v = _cache(heads=2, chips=8), _cache(heads=2, chips=8)
        with pytest.raises(ValueError, match="get_kv_transfer_layout"):
            default_kv_layout([[k, v]], _config(["model.layers.0.attn"], 8))

    @pytest.mark.parametrize(
        ("shape", "found"),
        [
            pytest.param(
                (BLOCKS + 1, 2, BLOCK_SIZE, HEAD_DIM), "num_blocks=7", id="blocks"
            ),
            pytest.param(
                (BLOCKS, 2, 2 * BLOCK_SIZE, HEAD_DIM), "block_size=64", id="block_size"
            ),
            pytest.param(
                (BLOCKS, 2, BLOCK_SIZE, 2 * HEAD_DIM), "head_size=64", id="head_size"
            ),
            pytest.param((BLOCKS, 2, BLOCK_SIZE * HEAD_DIM), "not", id="not_4d"),
        ],
    )
    def test_a_cache_the_kv_cache_config_does_not_describe_is_refused(
        self, shape: tuple[int, ...], found: str
    ) -> None:
        """Block ``b`` of the cache must be vLLM's block ``b``.

        That holds only when the cache has ``num_blocks`` blocks of the spec's
        ``block_size`` tokens of ``head_size`` values per head.
        """
        k, v = _cache(heads=2, chips=4), _cache(heads=2, chips=4)
        k.shape = shape
        with pytest.raises(ValueError, match=f"{found}.*get_kv_transfer_layout"):
            default_kv_layout([[k, v]], _config(["model.layers.0.attn"], 8))

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param(lambda k, v: [k], id="one_cache_in_a_list"),
            pytest.param(lambda k, v: k, id="a_bare_cache"),
            pytest.param(lambda k, v: [k, v, k], id="three_caches"),
        ],
    )
    def test_an_entry_that_is_not_a_k_v_pair_is_refused(
        self, entry: Callable[[FakeKVCache, FakeKVCache], object]
    ) -> None:
        """A layer's entry must hold exactly a K cache and a V cache."""
        k, v = _cache(heads=2, chips=4), _cache(heads=2, chips=4)
        with pytest.raises(ValueError, match="not a \\[k, v\\] pair"):
            default_kv_layout([entry(k, v)], _config(["model.layers.0.attn"], 8))

    @pytest.mark.parametrize(
        "names",
        [
            pytest.param(
                ["model.layers.0.self_attn", "model.layers.0.cross_attn"],
                id="one_index_twice",
            ),
            pytest.param(
                ["model.layers.0.self_attn", "model.mtp_layers.0.self_attn"],
                id="layers_inside_another_name",
            ),
        ],
    )
    def test_names_that_do_not_index_every_entry_once_are_refused(
        self, names: list[str]
    ) -> None:
        """Two layer names never map to one ``[k, v]`` entry.

        Otherwise both names would transfer the same caches, and one entry
        would never be transferred.
        """
        caches = [[_cache(heads=2, chips=4), _cache(heads=2, chips=4)] for _ in names]
        with pytest.raises(ValueError, match="get_kv_transfer_layout"):
            default_kv_layout(caches, _config(names, 8))


class TestDeclaredLayout:
    """The layout a model returns from ``get_kv_transfer_layout``."""

    def test_a_model_declares_extra_parts_and_layers(self) -> None:
        """An MLA latent copied to all chips, and an MTP drafter's own layer."""
        latent = _cache(heads=1, chips=2)
        drafter_k, drafter_v = _cache(heads=1, chips=2), _cache(heads=1, chips=2)
        names = ["model.layers.0.attn", "drafter.layers.0.attn"]

        class Model:
            def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
                return {
                    names[0]: [(latent, latent.block_bytes, [[0, 1]])],
                    names[1]: [
                        (drafter_k, drafter_k.block_bytes, [[0], [1]]),
                        (drafter_v, drafter_v.block_bytes, [[0], [1]]),
                    ],
                }

        layout = kv_transfer_layout(Model(), None, _config(names, 2))

        assert layout.layers[names[0]] == (KVPart(latent, TILE_BYTES, ((0, 1),)),)
        assert layout.block_bytes(names[1]) == 4 * TILE_BYTES

    def test_a_declared_layout_covers_every_layer(self) -> None:
        """A layer of ``kv_cache_config`` missing from the layout is refused."""

        class Model:
            def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
                return {}

        with pytest.raises(ValueError, match="does not describe layers"):
            kv_transfer_layout(Model(), None, _config(["model.layers.0.attn"], 2))

    def test_a_declared_layout_with_unknown_layers_is_refused(self) -> None:
        """An extra layer name absent from ``kv_cache_config`` is refused."""

        class Model:
            def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
                return {
                    "model.layers.0.attn": [(None, TILE_BYTES, [[0]])],
                    "model.layers.99.attn": [(None, TILE_BYTES, [[0]])],
                }

        with pytest.raises(ValueError, match="unknown layers.*model.layers.99.attn"):
            kv_transfer_layout(Model(), None, _config(["model.layers.0.attn"], 2))

    def test_a_kv_shared_sink_layer_may_declare_empty_parts(self) -> None:
        """A KV-shared sink layer may return ``()`` so connectors transfer only
        its source layer."""
        names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
        source = _cache(1, 1)

        class Model:
            def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
                return {
                    names[0]: [(source, source.block_bytes, [[0]])],
                    names[1]: (),
                }

        layout = kv_transfer_layout(Model(), None, _config(names, 2))

        assert layout.block_bytes(names[0]) == source.block_bytes
        assert layout.layers[names[1]] == ()
        assert layout.block_bytes(names[1]) == 0

    def test_a_declared_layout_with_all_empty_layers_is_refused(self) -> None:
        """A layout where every layer declares ``()`` would transfer no KV."""

        class Model:
            def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
                return {"model.layers.0.attn": ()}

        with pytest.raises(ValueError, match="no part holding any layer"):
            kv_transfer_layout(Model(), None, _config(["model.layers.0.attn"], 2))

    @pytest.mark.parametrize(
        ("parts", "found"),
        [
            pytest.param([(None, 0, [[0]])], "empty part", id="no_bytes"),
            pytest.param([(None, TILE_BYTES, [])], "empty part", id="no_shard"),
            pytest.param([(None, TILE_BYTES, [[]])], "empty part", id="no_device"),
        ],
    )
    def test_a_declared_layer_without_bytes_to_transfer_is_refused(
        self, parts: list[tuple], found: str
    ) -> None:
        """A part that describes zero bytes or zero shards is refused."""

        class Model:
            def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
                return {"model.layers.0.attn": parts}

        with pytest.raises(ValueError, match=f"model.layers.0.attn.*{found}"):
            kv_transfer_layout(Model(), None, _config(["model.layers.0.attn"], 2))


def test_importing_the_module_needs_no_ttnn_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model test suites import the plugin with their own partial ttnn stubs."""
    monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))
    spec = importlib.util.spec_from_file_location("kv_layout_copy", kv_layout.__file__)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
