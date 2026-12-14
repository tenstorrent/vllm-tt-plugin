# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks that each grammar mask row reaches the decode row of its request.

vLLM orders mask rows by structured request; the runner reorders them into the
submitted TT rows when ``sample_tokens`` delivers the grammar. Rows without a
structured request stay all-allowed (``-1``). Under async scheduling a request
can finish while its step is in flight; its row then has no mask and samples
unrestricted, and vLLM drops the token.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

from tests.support.device_grammar import (
    VOCAB_WORDS,
    deferred_decode_input,
    deferred_submission,
    grammar,
    live_grammar,
    model_input,
    request_state,
    sync_forward,
)
from tests.support.lane import plan as lane_plan
from vllm_tt_plugin.async_decode import (
    AsyncTTModelRunnerOutput,
    TTAsyncDecodeController,
)
from vllm_tt_plugin.exceptions import VTTRuntimeError
from vllm_tt_plugin.input_batch import TTLaneInputBatch
from vllm_tt_plugin.model_input import TTModelInput
from vllm_tt_plugin.model_runner import TTModelRunner


class TestReorder:
    """Checks ``TTModelRunner._grammar_bitmask_for_input`` for each batch layout."""

    def test_no_grammar_gives_no_mask(self) -> None:
        """A step without grammar output and without structured rows has no mask."""
        result = TTModelRunner._grammar_bitmask_for_input(
            SimpleNamespace(), None, model_input()
        )

        assert result is None

    def test_structured_forward_requires_grammar(self) -> None:
        """A forward with a structured row fails without grammar output."""
        structured_input = model_input(structured_output_req_ids=frozenset({"req-0"}))

        with pytest.raises(VTTRuntimeError, match="grammar output is absent.*req-0"):
            TTModelRunner._grammar_bitmask_for_input(
                SimpleNamespace(), None, structured_input
            )

    def test_lane_layout_uses_the_submitted_rows(self) -> None:
        """Lane mode maps rows from the input snapshot, not live lane state."""
        runner = SimpleNamespace(
            lane_batch=SimpleNamespace(
                slot_grammar_bitmask=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    AssertionError(
                        "sample-time mapping must not read mutable lane state"
                    )
                )
            )
        )
        lane_grammar = GrammarOutput(
            structured_output_request_ids=["req-1"],
            grammar_bitmask=np.array([[7, 8]], dtype=np.int32),
        )
        lane_input = model_input(
            input_tokens=torch.zeros((3, 1), dtype=torch.int32),
            row_req_ids=None,
            grammar_row_req_ids=("req-0", None, "req-1"),
            structured_output_req_ids=frozenset({"req-1"}),
        )

        result = TTModelRunner._grammar_bitmask_for_input(
            runner, lane_grammar, lane_input
        )

        assert result.tolist() == [[-1, -1], [-1, -1], [7, 8]]

    def test_lane_build_maps_masks_to_sparse_rows(self) -> None:
        """A two-lane build records each row's request; masks follow those rows.

        Row 0 is empty and row 2 holds a plain request, so both stay all-allowed.
        """
        batch = TTLaneInputBatch(
            num_lanes=2,
            per_lane=2,
            max_model_len=256,
            vocab_size=64,
            block_sizes=[16],
        )
        requests = {
            "structured-a": request_state("structured-a", structured=True),
            "plain": request_state("plain"),
            "structured-b": request_state("structured-b", structured=True),
        }
        rows = {"structured-a": 1, "plain": 2, "structured-b": 3}
        for req_id, row in rows.items():
            batch.add_request_to_row(requests[req_id], row)
        scheduler_output = SchedulerOutput.make_empty()
        scheduler_output.num_scheduled_tokens = dict.fromkeys(rows, 1)
        scheduler_output.total_num_scheduled_tokens = len(rows)
        runner = SimpleNamespace(
            max_num_blocks_per_req=16,
            _block_tables_per_layer=lambda _: None,
            check_perform_device_sampling=lambda **_: True,
            _decode_layout_changed_since_last_decode=False,
            model_config=SimpleNamespace(is_multimodal_model=False),
            requests=requests,
            _num_speculative_tokens=0,
        )
        for name in (
            "_spec_decode_rows",
            "_decode_device_sampled",
            "_reset_spec_state_for_prefill",
            "_spec_grammar_rows_per_request",
        ):
            setattr(runner, name, partial(getattr(TTModelRunner, name), runner))
        lane_input = batch.build_model_input(
            runner,
            scheduler_output,
            None,
            lane_plan(rows, is_decode=True, capacity=4, num_lanes=2),
        )
        lane_grammar = GrammarOutput(
            structured_output_request_ids=["structured-b", "structured-a"],
            grammar_bitmask=np.array([[30, 31], [10, 11]], dtype=np.int32),
        )

        result = TTModelRunner._grammar_bitmask_for_input(
            SimpleNamespace(), lane_grammar, lane_input
        )

        assert lane_input.grammar_row_req_ids == (
            None,
            "structured-a",
            "plain",
            "structured-b",
        )
        assert result.tolist() == [[-1, -1], [10, 11], [-1, -1], [30, 31]]

    def test_front_packed_layout_follows_the_forward_rows(self) -> None:
        """A prefill build that drops rows maps masks to the forward's rows.

        The persistent batch holds ``req-0`` .. ``req-3``; the forward kept
        ``req-0`` and ``req-2``. A reorder over the persistent batch would put
        ``req-2`` past the end of the two-row mask.
        """
        filtered_grammar = GrammarOutput(
            structured_output_request_ids=["req-1", "req-2"],
            grammar_bitmask=np.array([[1, 2], [5, 6]], dtype=np.int32),
        )
        filtered_input = model_input(
            input_tokens=torch.zeros((2, 8), dtype=torch.int32),
            row_req_ids=["req-0", "req-2"],
            structured_output_req_ids=frozenset({"req-2"}),
        )

        result = TTModelRunner._grammar_bitmask_for_input(
            SimpleNamespace(), filtered_grammar, filtered_input
        )

        assert result.shape == (2, VOCAB_WORDS)
        assert torch.all(result[0] == -1)
        assert result[1].tolist() == [5, 6]


class TestAttach:
    """Checks how the reordered mask is attached to the step."""

    def test_no_mask_keeps_the_input(self) -> None:
        """Without a mask, ``_apply_grammar_to_input`` returns the same input."""
        runner = SimpleNamespace(_grammar_bitmask_for_input=lambda *_a, **_k: None)
        unmasked_input = model_input()

        result = TTModelRunner._apply_grammar_to_input(runner, unmasked_input, None)

        assert result is unmasked_input

    def test_mask_replaces_the_input_bitmask(self) -> None:
        """A mask is attached as the single element of ``grammar_bitmask``."""
        bitmask = torch.tensor([[1, 2]], dtype=torch.int32)
        runner = SimpleNamespace(_grammar_bitmask_for_input=lambda *_a, **_k: bitmask)
        unmasked_input = model_input()

        result = TTModelRunner._apply_grammar_to_input(
            runner, unmasked_input, grammar(1)
        )

        assert result is not unmasked_input
        assert len(result.grammar_bitmask) == 1
        assert torch.equal(result.grammar_bitmask[0], bitmask)


class TestFinishedInFlight:
    """Checks rows of requests that finished while their step was in flight."""

    @pytest.mark.parametrize(
        ("structured", "async_grammar", "expected"),
        [
            (("stale", "active"), True, [[-1, -1], [7, 8]]),
            (("stale",), False, None),
        ],
        ids=["one-stale", "all-stale"],
    )
    def test_async_decode_leaves_stale_rows_unmasked(
        self,
        structured: tuple[str, ...],
        async_grammar: bool,
        expected: list[list[int]] | None,
    ) -> None:
        """``_finish_async_decode`` allows grammar rows missing for stale requests."""
        calls: list[torch.Tensor] = []
        wrapper = SimpleNamespace(set_grammar_bitmask=calls.append)
        runner = SimpleNamespace()
        runner._grammar_bitmask_for_input = partial(
            TTModelRunner._grammar_bitmask_for_input, runner
        )
        stale_input = model_input(
            input_tokens=torch.zeros((len(structured), 1), dtype=torch.int32),
            row_req_ids=list(structured),
            structured_output_req_ids=frozenset(structured),
        )
        active_grammar = GrammarOutput(
            structured_output_request_ids=["active"],
            grammar_bitmask=np.array([[7, 8]], dtype=np.int32),
        )

        result = TTModelRunner._finish_async_decode(
            runner,
            active_grammar if async_grammar else None,
            wrapper=wrapper,
            model_input=stale_input,
        )

        assert result is wrapper
        assert [mask.tolist() for mask in calls] == (
            [] if expected is None else [expected]
        )

    @pytest.mark.parametrize(
        "sample",
        ["front-packed", "lane"],
    )
    @pytest.mark.parametrize(
        ("structured", "grammar_output", "expected_bitmask"),
        [
            (("req-done", "req-live"), live_grammar(), [[-1, -1], [7, 8], [-1, -1]]),
            (("req-done",), None, None),
        ],
        ids=["one-finished", "all-finished"],
    )
    def test_deferred_sample_leaves_finished_rows_unmasked(
        self,
        sample: str,
        structured: tuple[str, ...],
        grammar_output: GrammarOutput | None,
        expected_bitmask: list[list[int]] | None,
    ) -> None:
        """The model samples a finished request's row unmasked, once."""
        deferred_input = deferred_decode_input(structured, plain=("req-plain",))
        runner = _grammar_runner(
            requests={
                req_id: request_state(req_id)
                for req_id in deferred_input.row_req_ids
                if req_id != "req-done"
            },
            defer_state_apply_and_build_runner_output=(
                lambda sampled, _logprobs, **_kwargs: sampled
            ),
        )
        received, controller = _wire_deferred_sampler(
            runner, num_rows=len(deferred_input.row_req_ids)
        )

        _SAMPLERS[sample](runner, deferred_input, grammar_output)

        assert controller.device_grammar_sample_count == 1
        if expected_bitmask is None:
            assert received == [None]
        else:
            assert [mask.tolist() for mask in received] == [expected_bitmask]

    @pytest.mark.parametrize(
        ("async_scheduling", "defer_device_sampling"),
        [(False, True), (True, False)],
        ids=["sync-deferred", "async-not-deferred"],
    )
    def test_other_steps_require_every_row(
        self, async_scheduling: bool, defer_device_sampling: bool
    ) -> None:
        """Only async deferred steps may miss grammar rows."""
        deferred_input = replace(
            deferred_decode_input(("req-done", "req-live")),
            defer_device_sampling=defer_device_sampling,
        )

        with pytest.raises(VTTRuntimeError, match="missing TT batch request IDs"):
            TTModelRunner._apply_grammar_to_input(
                _grammar_runner(async_scheduling=async_scheduling),
                deferred_input,
                live_grammar(),
            )


def _grammar_runner(
    *, async_scheduling: bool = True, **attributes: object
) -> SimpleNamespace:
    """Build a runner whose grammar reorder is the real method."""
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        **attributes,
    )
    runner._grammar_bitmask_for_input = partial(
        TTModelRunner._grammar_bitmask_for_input, runner
    )
    return runner


def _wire_deferred_sampler(
    runner: SimpleNamespace, num_rows: int
) -> tuple[list[torch.Tensor | None], TTAsyncDecodeController]:
    """Give ``runner`` the real async deferred-sample tail.

    Returns
    -------
    tuple[list[torch.Tensor | None], TTAsyncDecodeController]
        The masks the model's ``sample_deferred_decode`` receives, in call
        order, and the controller that calls it.
    """
    received: list[torch.Tensor | None] = []

    def sample_deferred_decode(
        _tt_out: object,
        *,
        sampling_params: object,
        grammar_bitmask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Record the mask and return one zero token per row."""
        received.append(grammar_bitmask)
        return torch.zeros((num_rows, 1), dtype=torch.int32)

    runner.model = SimpleNamespace(sample_deferred_decode=sample_deferred_decode)
    runner.async_decode_scheduling = True
    runner.trace_mode = "none"
    runner._steady_decode_lock = Lock()
    runner._pending_async_steps = deque()
    runner._pending_async_overlap_ok = deque()
    runner._completed_decode_steps = deque()
    runner._build_runner_output = partial(TTModelRunner._build_runner_output, runner)
    runner._tt_committed_width = lambda _tokens: 1
    runner._apply_grammar_to_input = partial(
        TTModelRunner._apply_grammar_to_input, runner
    )
    runner._poison_device_grammar = partial(
        TTModelRunner._poison_device_grammar, runner
    )
    controller = TTAsyncDecodeController(runner)
    runner.async_decode = SimpleNamespace(
        can_attempt_steady_decode_from_scheduler=lambda _output: False,
        must_drain_pending_async_steps=lambda *_args: False,
        wait_for_all_pending_async_steps=lambda: None,
        complete_deferred_device_sampling=controller.complete_deferred_device_sampling,
    )
    return received, controller


def _sample_front_packed(
    runner: SimpleNamespace,
    deferred_input: TTModelInput,
    grammar_output: GrammarOutput | None,
) -> None:
    """Run ``execute_model`` and ``sample_tokens`` for a non-DP deferred decode."""
    num_rows = len(deferred_input.row_req_ids)
    runner.input_batch = SimpleNamespace(
        req_ids=list(deferred_input.row_req_ids), num_reqs=num_rows
    )
    runner._pending_samples = deque()
    runner._num_speculative_tokens = 0
    runner.build_model_input = lambda _scheduler_output, _grammar: deferred_input
    runner._forward_with_model_input = lambda received_input: replace(
        sync_forward(received_input),
        perform_device_sampling=True,
        decode_submission=deferred_submission(num_rows),
    )
    runner._get_output_tokens = lambda **kwargs: ([kwargs["tt_out"]], [None])
    runner._finish_front_packed_sync = partial(
        TTModelRunner._finish_front_packed_sync, runner
    )
    runner._sample_sync_forward = partial(TTModelRunner._sample_sync_forward, runner)

    assert TTModelRunner.execute_model(runner, SimpleNamespace()) is None
    output = TTModelRunner.sample_tokens(runner, grammar_output)
    if isinstance(output, AsyncTTModelRunnerOutput):
        output.get_output()


def _sample_lane(
    runner: SimpleNamespace,
    deferred_input: TTModelInput,
    grammar_output: GrammarOutput | None,
) -> None:
    """Run the lane-DP sample tail for a deferred decode."""
    num_rows = len(deferred_input.row_req_ids)
    runner.lane_batch = SimpleNamespace(
        extract_output=lambda _runner, tt_out, *_args, **_kwargs: (tt_out, None)
    )
    output = TTModelRunner._finish_lane_sync(
        runner,
        grammar_output,
        tt_out=None,
        tt_log_probs=None,
        model_input=deferred_input,
        scheduled_rows=list(range(num_rows)),
        is_decode=True,
        decode_submission=deferred_submission(num_rows),
    )
    if isinstance(output, AsyncTTModelRunnerOutput):
        output.get_output()


_SAMPLERS: dict[
    str, Callable[[SimpleNamespace, TTModelInput, GrammarOutput | None], None]
] = {"front-packed": _sample_front_packed, "lane": _sample_lane}
"""Deferred-sample drivers by batch layout."""
