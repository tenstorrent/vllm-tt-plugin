# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Checks the structured-output helpers on plain tensors and request records.

``reorder_grammar_bitmask`` and ``unpack_spec_grammar_bitmask`` copy whole mask
rows and never read their bits, so each source row holds distinct marker values.
``-1`` is an all-allowed row.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from vllm_tt_plugin.exceptions import VTTRuntimeError
from vllm_tt_plugin.structured_output import (
    check_decode_structured_rows,
    get_scheduled_structured_req_ids,
    has_unseen_grammar,
    reorder_grammar_bitmask,
    unpack_spec_grammar_bitmask,
)


def _mask(*rows: list[int]) -> torch.Tensor:
    """Build an int32 mask from marker rows."""
    return torch.tensor(rows, dtype=torch.int32)


class TestScheduledRequests:
    """Checks which requests a step schedules with a grammar."""

    def test_returns_only_scheduled_requests_with_a_grammar(self) -> None:
        """Plain, pooling, unscheduled and unknown requests are left out."""

        def request(structured: bool) -> SimpleNamespace:
            """Build a cached request with or without a JSON grammar."""
            grammar = StructuredOutputsParams(json={"type": "object"})
            return SimpleNamespace(
                sampling_params=SamplingParams(
                    structured_outputs=grammar if structured else None
                )
            )

        requests = {
            "json": request(structured=True),
            "plain": request(structured=False),
            "pooling": SimpleNamespace(sampling_params=None),
            "idle": request(structured=True),
        }
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"json": 1, "plain": 1, "pooling": 1, "gone": 1}
        )

        assert get_scheduled_structured_req_ids(requests, scheduler_output) == {"json"}

    def test_decode_rejects_a_structured_request_without_a_row(self) -> None:
        """Every scheduled structured request must have a decode row."""
        with pytest.raises(VTTRuntimeError, match="absent.*req-1"):
            check_decode_structured_rows({"req-0", "req-1"}, ["req-0", None])

    @pytest.mark.parametrize(
        ("pending", "structured", "expected"),
        [
            (True, False, True),
            (True, True, False),
            (False, False, False),
            (False, True, False),
        ],
        ids=["unseen", "seen", "no-grammar", "grammar-not-pending"],
    )
    def test_an_unseen_grammar_is_pending_without_a_structured_request(
        self, pending: bool, structured: bool, expected: bool
    ) -> None:
        """Only vLLM's pending flag without a visible grammar is unseen."""
        grammar = StructuredOutputsParams(json={"type": "object"})
        requests = {
            "a": SimpleNamespace(
                sampling_params=SamplingParams(
                    structured_outputs=grammar if structured else None
                )
            )
        }
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"a": 1}, pending_structured_output_tokens=pending
        )

        assert has_unseen_grammar(requests, scheduler_output) is expected


class TestReorder:
    """Checks ``reorder_grammar_bitmask``: one mask row per TT row."""

    def test_rows_follow_the_tt_row_order(self) -> None:
        """Each TT row gets the mask row of its request."""
        reordered = reorder_grammar_bitmask(
            bitmask=_mask([10, 11], [20, 21], [30, 31], [40, 41]),
            bitmask_req_ids=["req-0", "req-1", "req-2", "req-3"],
            row_req_ids=["req-1", "req-3"],
            num_rows=2,
        )

        assert reordered.tolist() == [[20, 21], [40, 41]]

    def test_a_row_without_a_mask_allows_every_token(self) -> None:
        """Rows of plain requests and padding rows stay ``-1``."""
        reordered = reorder_grammar_bitmask(
            bitmask=_mask([10, 11]),
            bitmask_req_ids=["req-0"],
            row_req_ids=["req-0", "plain"],
            num_rows=3,
        )

        assert reordered.tolist() == [[10, 11], [-1, -1], [-1, -1]]

    def test_masks_of_requests_without_a_row_are_ignored(self) -> None:
        """A request the step did not submit does not claim a row."""
        reordered = reorder_grammar_bitmask(
            bitmask=_mask([10, 11], [20, 21]),
            bitmask_req_ids=["req-0", "req-1"],
            row_req_ids=["req-1", "req-9"],
            num_rows=2,
        )

        assert reordered.tolist() == [[20, 21], [-1, -1]]

    def test_strict_mode_maps_only_required_requests(self) -> None:
        """A prefill that drops rows keeps them all-allowed in strict mode."""
        reordered = reorder_grammar_bitmask(
            bitmask=_mask([10, 11], [20, 21]),
            bitmask_req_ids=["req-0", "req-2"],
            row_req_ids=["req-0", "req-2"],
            num_rows=2,
            required_req_ids={"req-2"},
        )

        assert reordered.tolist() == [[-1, -1], [20, 21]]

    def test_strict_mode_rejects_a_required_request_without_a_mask(self) -> None:
        """A submitted structured row must not sample without its grammar."""
        with pytest.raises(
            VTTRuntimeError, match="missing TT batch request IDs.*req-1"
        ):
            reorder_grammar_bitmask(
                bitmask=_mask([10, 11]),
                bitmask_req_ids=["req-0"],
                row_req_ids=["req-0", "req-1"],
                num_rows=2,
                required_req_ids={"req-0", "req-1"},
            )

    def test_reads_the_first_row_of_each_block(self) -> None:
        """On a speculating launch only each block's committed-output row counts."""
        reordered = reorder_grammar_bitmask(
            bitmask=_mask([10], [11], [12], [20], [21], [22]),
            bitmask_req_ids=["req-0", "req-1"],
            row_req_ids=["req-1", "req-0"],
            num_rows=2,
            mask_stride=3,
        )

        assert reordered[:, 0].tolist() == [20, 10]

    def test_rejects_a_block_layout_mismatch(self) -> None:
        """Rows that are not ``mask_stride`` per request cannot be located."""
        with pytest.raises(VTTRuntimeError, match="rows per request=2"):
            reorder_grammar_bitmask(
                bitmask=_mask([10], [11], [12], [20], [21], [22]),
                bitmask_req_ids=["req-0", "req-1"],
                row_req_ids=["req-1", "req-0"],
                num_rows=2,
                mask_stride=2,
            )


class TestUnpackSpec:
    """Checks ``unpack_spec_grammar_bitmask`` on a speculating launch's blocks."""

    def test_blocks_unpack_per_row_and_per_column(self) -> None:
        """Columns copy a request's filled rows; the rest stay all-allowed.

        ``plain`` is scheduled without a grammar, and ``c`` has a block but no
        row. ``b`` filled one row of its block.
        """
        bitmask = torch.arange(1, 10, dtype=torch.int32).unsqueeze(1).repeat(1, 2)
        layout = dict(
            bitmask=bitmask,
            bitmask_req_ids=["a", "b", "c"],
            filled_rows={"a": 3, "plain": 1, "b": 1, "c": 3},
            row_req_ids=["b", "plain", "a"],
            num_rows=4,
            mask_stride=3,
        )

        per_column = unpack_spec_grammar_bitmask(**layout, width=4)
        first_rows = unpack_spec_grammar_bitmask(**layout, width=None)

        assert per_column[:, :, 0].tolist() == [
            [4, -1, -1, -1],
            [-1, -1, -1, -1],
            [1, 2, 3, -1],
            [-1, -1, -1, -1],
        ]
        assert first_rows[:, 0].tolist() == [4, -1, 1, -1]

    def test_rejects_a_block_layout_mismatch(self) -> None:
        """A wrong row count would shift the mask of every later request."""
        with pytest.raises(VTTRuntimeError, match="has 7 rows"):
            unpack_spec_grammar_bitmask(
                bitmask=torch.zeros(7, 1, dtype=torch.int32),
                bitmask_req_ids=["a", "b", "c"],
                filled_rows={"a": 3, "b": 1, "c": 3},
                row_req_ids=["a"],
                num_rows=1,
                width=None,
                mask_stride=3,
            )

    def test_strict_mode_rejects_a_required_request_without_a_block(self) -> None:
        """A submitted structured row must not sample without its grammar."""
        with pytest.raises(VTTRuntimeError, match="missing TT batch request IDs.*'b'"):
            unpack_spec_grammar_bitmask(
                bitmask=torch.zeros(3, 1, dtype=torch.int32),
                bitmask_req_ids=["a"],
                filled_rows={"a": 1, "b": 1},
                row_req_ids=["a", "b"],
                num_rows=2,
                width=None,
                mask_stride=3,
                required_req_ids={"a", "b"},
            )
