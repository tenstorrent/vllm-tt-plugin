# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""``TT_PREFILL_WAIT_FOR_GRID=1``: a partial prefill whose leftover chunk cannot
reach the alignment grid waits a step instead of taking a block-aligned sliver.

Unset (the default) or ``0``, the scheduler ends the chunk on a KV block exactly
as before.
"""

import pytest

from tests.test_prefill_chunk_alignment import _request, _scheduler

# (computed, budget) -> the f6fe76b chunk: ends on a KV block short of the grid.
CASES = [((157, 50), 35), ((192, 50), 0), ((1024, 32), 0), ((1024, 100), 64)]


@pytest.mark.parametrize("value", [None, "0", ""])
@pytest.mark.parametrize("case,expected", CASES)
def test_default_off_ends_on_a_kv_block(monkeypatch, value, case, expected):
    if value is None:
        monkeypatch.delenv("TT_PREFILL_WAIT_FOR_GRID", raising=False)
    else:
        monkeypatch.setenv("TT_PREFILL_WAIT_FOR_GRID", value)
    computed, budget = case
    s = _scheduler(alignment=256)
    assert s._mamba_block_aligned_split(_request(32612, computed), budget) == expected


@pytest.mark.parametrize("case", [c for c, _ in CASES])
def test_opted_in_partial_chunk_waits_for_a_full_step(monkeypatch, case):
    monkeypatch.setenv("TT_PREFILL_WAIT_FOR_GRID", "1")
    computed, budget = case
    s = _scheduler(alignment=256)
    assert s._mamba_block_aligned_split(_request(32612, computed), budget) == 0


def test_opted_in_still_progresses_when_a_full_step_cannot_reach_the_grid(
    monkeypatch,
):
    monkeypatch.setenv("TT_PREFILL_WAIT_FOR_GRID", "1")
    s = _scheduler(alignment=256)
    monkeypatch.setattr(s, "_full_step_prefill_cap", lambda: 100)
    assert s._mamba_block_aligned_split(_request(32612, 1024), 100) == 64


def test_opted_in_leaves_on_grid_and_final_chunks_alone(monkeypatch):
    monkeypatch.setenv("TT_PREFILL_WAIT_FOR_GRID", "1")
    s = _scheduler(alignment=256)
    assert s._mamba_block_aligned_split(_request(32612, 1024), 300) == 256
    assert s._mamba_block_aligned_split(_request(1100, 1024), 76) == 76
