# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import pytest
import torch

from vllm_tt_plugin.exceptions import VTTRuntimeError
from vllm_tt_plugin.structured_output import (
    check_decode_structured_rows,
    reorder_grammar_bitmask,
)


def test_check_decode_structured_rows_requires_every_submitted_row():
    with pytest.raises(VTTRuntimeError, match="absent.*req-1"):
        check_decode_structured_rows(
            {"req-0", "req-1"},
            ["req-0", None],
        )


def test_reorder_grammar_bitmask_uses_forward_row_order():
    bitmask = torch.tensor(
        [
            [10, 11],
            [20, 21],
            [30, 31],
            [40, 41],
        ],
        dtype=torch.int32,
    )

    reordered = reorder_grammar_bitmask(
        bitmask=bitmask,
        bitmask_req_ids=["req-0", "req-1", "req-2", "req-3"],
        row_req_ids=["req-1", "req-3"],
        num_rows=2,
    )

    assert torch.equal(
        reordered,
        torch.tensor(
            [
                [20, 21],
                [40, 41],
            ],
            dtype=torch.int32,
        ),
    )


def test_reorder_grammar_bitmask_ignores_requests_absent_from_the_forward():
    """A structured request the forward did not run must not claim a row."""
    bitmask = torch.tensor(
        [
            [10, 11],
            [20, 21],
        ],
        dtype=torch.int32,
    )

    reordered = reorder_grammar_bitmask(
        bitmask=bitmask,
        bitmask_req_ids=["req-0", "req-1"],
        row_req_ids=["req-1", "req-9"],
        num_rows=2,
    )

    assert torch.equal(
        reordered,
        torch.tensor(
            [
                [20, 21],
                [-1, -1],
            ],
            dtype=torch.int32,
        ),
    )


def test_reorder_grammar_bitmask_leaves_uncovered_rows_all_allowed():
    """Decode pads to the wire batch size, so rows can outnumber requests."""
    bitmask = torch.tensor([[10, 11]], dtype=torch.int32)

    reordered = reorder_grammar_bitmask(
        bitmask=bitmask,
        bitmask_req_ids=["req-0"],
        row_req_ids=["req-0"],
        num_rows=3,
    )

    assert torch.equal(
        reordered,
        torch.tensor([[10, 11], [-1, -1], [-1, -1]], dtype=torch.int32),
    )


def test_reorder_grammar_bitmask_handles_forward_narrower_than_batch():
    """A prefill build can drop rows, so a request's persistent batch index can
    exceed the forward's row count."""
    bitmask = torch.tensor([[10, 11]], dtype=torch.int32)

    # Persistent batch req-0..req-3; the forward kept only req-0 and req-2.
    reordered = reorder_grammar_bitmask(
        bitmask=bitmask,
        bitmask_req_ids=["req-2"],
        row_req_ids=["req-0", "req-2"],
        num_rows=2,
    )

    assert torch.equal(
        reordered,
        torch.tensor([[-1, -1], [10, 11]], dtype=torch.int32),
    )


def test_reorder_grammar_bitmask_rejects_missing_local_structured_row():
    bitmask = torch.tensor([[10, 11]], dtype=torch.int32)

    with pytest.raises(VTTRuntimeError, match="missing TT batch request IDs.*req-1"):
        reorder_grammar_bitmask(
            bitmask=bitmask,
            bitmask_req_ids=["req-0"],
            row_req_ids=["req-0", "req-1"],
            num_rows=2,
            required_req_ids={"req-0", "req-1"},
        )


def test_reorder_grammar_bitmask_reads_the_first_row_of_each_block():
    # A speculating launch gives each structured request a block of
    # num_speculative_tokens + 1 rows; row 0 is the committed-output grammar.
    bitmask = torch.tensor([[10], [11], [12], [20], [21], [22]], dtype=torch.int32)

    reordered = reorder_grammar_bitmask(
        bitmask=bitmask,
        bitmask_req_ids=["req-0", "req-1"],
        row_req_ids=["req-1", "req-0"],
        num_rows=2,
        mask_stride=3,
    )

    assert reordered[:, 0].tolist() == [20, 10]
    with pytest.raises(VTTRuntimeError, match="rows per request=2"):
        reorder_grammar_bitmask(
            bitmask=bitmask,
            bitmask_req_ids=["req-0", "req-1"],
            row_req_ids=["req-1", "req-0"],
            num_rows=2,
            mask_stride=2,
        )
