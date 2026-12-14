# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""When a launch can send KV chunk by chunk."""

from types import SimpleNamespace

import pytest

from vllm_tt_plugin.kv.push import chunked_push_obstacle


def _launch(block_size: int, alignment: int | None = None, groups: int = 1):
    """The two configs ``chunked_push_obstacle`` reads; ``alignment`` of
    ``None`` leaves the scheduler's default, 128."""
    tt = {} if alignment is None else {"prefill_chunk_alignment": alignment}
    vllm_config = SimpleNamespace(
        additional_config={"tt": tt},
        cache_config=SimpleNamespace(block_size=block_size),
    )
    return vllm_config, SimpleNamespace(kv_cache_groups=["attention"] * groups)


@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_a_block_size_that_divides_the_chunk_alignment_is_no_obstacle(block_size):
    # Every chunk but a prompt's last ends on a multiple of 128 tokens, which
    # is then the end of a block.
    assert chunked_push_obstacle(*_launch(block_size)) is None


@pytest.mark.parametrize(
    ("block_size", "alignment"),
    [(96, None), (256, None), (64, 0), (64, 96)],
    ids=["not a divisor", "larger block", "alignment off", "other alignment"],
)
def test_a_chunk_that_can_end_inside_a_block_is_an_obstacle(block_size, alignment):
    obstacle = chunked_push_obstacle(*_launch(block_size, alignment))

    assert f"block size {block_size}" in obstacle
    assert "prefill_chunk_alignment" in obstacle


def test_more_than_one_kv_cache_group_is_an_obstacle():
    assert chunked_push_obstacle(*_launch(64, groups=2)) == "2 KV cache groups"
