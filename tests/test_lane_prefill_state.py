# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Lane prefill state across async completion and scheduler omission."""

import threading
from collections import deque
from types import MethodType, SimpleNamespace

import pytest
import torch
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput

from tests.test_block_scheduler import _request, _scheduler
from tests.test_lane_input_batch import (
    BLOCK,
    MAX_MODEL_LEN,
    VOCAB,
    _lane_batch,
    _make_logitsprocs,
    _make_req,
    _plan,
    _without_speculation,
)
from tests.test_lane_scheduler import _make_coordinator
from vllm_tt_plugin.async_decode import (
    CompletedDecodeStep,
    DeferredDecodeOutput,
    TTAsyncDecodeController,
)
from vllm_tt_plugin.input_batch import TTLaneInputBatch
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.scheduler import TTSchedulingMode


def _runner(batch, requests):
    runner = _without_speculation(
        SimpleNamespace(
            input_batch=batch,
            requests=requests,
            model_config=SimpleNamespace(
                max_model_len=256,
                is_multimodal_model=False,
                logits_processors=None,
            ),
            scheduler_config=SimpleNamespace(async_scheduling=True),
            max_num_blocks_per_req=16,
            _block_tables_per_layer=lambda _: None,
            check_perform_device_sampling=lambda **_: True,
            _decode_layout_changed_since_last_decode=False,
            _is_adaptive_block_output=False,
            _output_tokens_per_step=1,
            model=SimpleNamespace(
                model_capabilities={"supports_async_decode": True},
                decode_input_update_contract=1,
            ),
            trace_mode="decode_only",
            async_decode_scheduling=True,
            _steady_decode_lock=threading.Lock(),
            _pending_async_steps=deque(),
            _pending_async_overlap_ok=deque(),
            _completed_decode_steps=deque(),
        )
    )
    for name in ("_tt_committed_width", "_apply_sampled_tokens_to_state"):
        setattr(runner, name, MethodType(getattr(TTModelRunner, name), runner))
    return runner


def _output(req_ids, token_ids):
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: row for row, req_id in enumerate(req_ids)},
        sampled_token_ids=token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


class _CompletedDeviceOutput(DeferredDecodeOutput):
    """Complete a submitted decode without executing a device kernel."""

    def __init__(self, controller, completed):
        self.controller = controller
        self.completed = completed
        self._completion_event = threading.Event()
        self._init_deferred()

    def _get_output_impl(self):
        self.controller.enqueue_completed_decode_step(self.completed)
        return self.completed.runner_output


def test_omitted_decoder_keeps_blocks_after_pending_completion():
    scheduler = _scheduler(output_width=1, async_scheduling=True, max_num_seqs=2)
    scheduler.add_request(_request(8, request_id="continuing"))
    scheduler.add_request(_request(2, request_id="omitted"))
    req_ids = ["continuing", "omitted"]
    coordinator = _make_coordinator([scheduler], per_lane_max=2)
    batch = _lane_batch(1, 2, with_custom=False)
    requests = {}
    runner = _runner(batch, requests)
    controller = TTAsyncDecodeController(runner)

    prefill = scheduler.schedule()
    prefill_plan = coordinator._build_step_plan([prefill], prefill, False)
    batch.apply_step_plan(prefill, prefill_plan, requests, {})
    runner._apply_sampled_tokens_to_state(
        torch.tensor([[4], [4]], dtype=torch.int32), req_ids=req_ids
    )
    scheduler.update_from_output(prefill, _output(req_ids, [[4], [4]]))
    controller.note_prefill_submitted()

    scheduler.set_forced_mode(TTSchedulingMode.DECODE_ONLY)
    first = scheduler.schedule()
    first_plan = coordinator._build_step_plan([first], first, True)
    batch.apply_step_plan(first, first_plan, requests, {})
    first_input = batch.build_model_input(runner, first, None, first_plan)
    steady = controller.can_use_steady_decode_fast_path(first_input)
    first_reload = controller.plan_decode_reload(first_input)
    assert first_reload.reload_inputs
    assert not steady
    controller.commit_decode_submission(first_input, first_reload)
    completed = CompletedDecodeStep(
        sampled_token_ids=torch.tensor([[5], [6]], dtype=torch.int32),
        logprobs=None,
        context=controller.capture_submitted_step_context(req_ids),
        completion_time_ns=0,
        runner_output=_output(req_ids, [[5], [6]]),
        model_input=first_input,
    )
    controller.register_pending_async_step(
        _CompletedDeviceOutput(controller, completed), steady=steady, overlap_ok=steady
    )

    # vLLM omits the request whose pending token reaches max_tokens before
    # receiving that token. The request still owns its physical row and KV.
    second = scheduler.schedule()
    assert second.num_scheduled_tokens == {"continuing": 1}
    assert not second.finished_req_ids
    assert not second.preempted_req_ids
    second_plan = coordinator._build_step_plan([second], second, True)
    candidate = controller.can_attempt_steady_lane_decode_from_scheduler(
        second, decode_layout_changed=second_plan.decode_layout_changed
    )
    assert controller.must_drain_pending_async_steps(candidate, second)
    controller.wait_for_all_pending_async_steps()
    assert not batch.apply_step_plan(second, second_plan, requests, {})
    controller.apply_completed_decode_steps_before_build(second)

    omitted_row = batch.req_id_to_index["omitted"]
    assert batch.num_computed_tokens_cpu[omitted_row] == 32
    assert batch.num_tokens[omitted_row] == 34
    second_input = batch.build_model_input(runner, second, None, second_plan)
    assert second_input.input_positions[omitted_row] == 33
    assert second_input.input_tokens[omitted_row, 0] == 6
    for before, after in zip(
        first_input.block_tables_per_group, second_input.block_tables_per_group
    ):
        torch.testing.assert_close(after[omitted_row], before[omitted_row])
        assert after[omitted_row, 0] != 0
    second_reload = controller.plan_decode_reload(second_input)
    assert not second_reload.reload_inputs
    assert not second_reload.reload_page_table


@pytest.mark.parametrize("output,computed", [([], 4), ([8, 9, 10, 11], 10)])
def test_prefill_completion_and_row_reuse_update_decode_inputs(output, computed):
    batch = TTLaneInputBatch(
        num_lanes=1,
        per_lane=2,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN * 2,
        vocab_size=VOCAB,
        block_sizes=[BLOCK, BLOCK],
        kernel_block_sizes=[BLOCK, BLOCK],
        logitsprocs=_make_logitsprocs(2, with_custom=False),
    )
    decoding = _make_req("decoding", [1, 2, 3], [4], {"temperature": 0.0})
    decoding.block_ids = ([3], [13])
    prefilling = _make_req("prefilling", list(range(8)), output, {"temperature": 0.0})
    prefilling.block_ids = ([5], [15])
    prefilling.num_computed_tokens = computed
    requests = {"decoding": decoding, "prefilling": prefilling}
    batch.add_request_to_row(decoding, 0)
    batch.add_request_to_row(prefilling, 1)
    runner = _runner(batch, requests)
    controller = TTAsyncDecodeController(runner)
    decode = SchedulerOutput.make_empty()
    decode.num_scheduled_tokens = {"decoding": 1}
    decode.total_num_scheduled_tokens = 1
    plan = _plan({"decoding": 0}, is_decode=True, capacity=2)

    batch.note_prefill_completed([1], torch.tensor([True]))
    controller.note_prefill_submitted()
    model_input = batch.build_model_input(runner, decode, None, plan)
    assert model_input.input_positions.tolist() == [3, -1]
    assert model_input.input_tokens.tolist() == [[4], [0]]
    for table in model_input.block_tables_per_group:
        assert not table[1].any()
    reload_plan = controller.plan_decode_reload(model_input)
    assert reload_plan.reload_inputs
    controller.commit_decode_submission(model_input, reload_plan)

    # The final prefill produces an output before a scheduler refresh. An
    # omitted request must join decode despite its old computed-token snapshot.
    batch.note_prefill_completed([1], torch.tensor([False]))
    runner._apply_sampled_tokens_to_state(
        torch.tensor([[12]], dtype=torch.int32), req_ids=["prefilling"]
    )
    controller.note_prefill_submitted()
    assert batch.num_computed_tokens_cpu[1] == computed
    model_input = batch.build_model_input(runner, decode, None, plan)
    assert model_input.input_positions[1] == 8 + len(output)
    assert model_input.input_tokens[1, 0] == 12
    for table, block in zip(model_input.block_tables_per_group, [5, 15]):
        assert table[1, 0] == block
    assert controller.plan_decode_reload(model_input).reload_inputs

    # Both ownership transitions must replace the prior owner's prefill state.
    for replacement_computed, expected_position in [(4, -1), (8, 8)]:
        batch.remove_request(batch.req_ids[1])
        replacement = _make_req(
            "replacement", list(range(8)), [12], {"temperature": 0.0}
        )
        replacement.num_computed_tokens = replacement_computed
        replacement.block_ids = ([7], [17])
        requests["replacement"] = replacement
        batch.add_request_to_row(replacement, 1)
        model_input = batch.build_model_input(runner, decode, None, plan)
        assert model_input.input_positions[1] == expected_position
        for table, block in zip(model_input.block_tables_per_group, [7, 17]):
            if expected_position == -1:
                assert not table[1].any()
            else:
                assert table[1, 0] == block


def test_lane_runner_finishes_prefill_before_omitted_decode():
    batch = _lane_batch(1, 2, with_custom=False)
    decoding = _make_req("decoding", [1, 2, 3], [4], {"temperature": 0.0})
    prefilling = _make_req("prefilling", list(range(8)), [], {"temperature": 0.0})
    decoding.block_ids = ([3],)
    prefilling.block_ids = ([5],)
    prefilling.num_computed_tokens = 0
    requests = {"decoding": decoding, "prefilling": prefilling}
    batch.add_request_to_row(decoding, 0)
    batch.add_request_to_row(prefilling, 1)
    runner = _runner(batch, requests)
    runner.lane_batch = batch
    runner.request_specific_rope = False
    runner.encoder_cache = {}
    runner.kv_caches = object()
    runner._pending_samples = deque()
    runner._finish_lane_sync = lambda *args, **kwargs: None
    runner.submit_prefill = MethodType(TTModelRunner.submit_prefill, runner)
    runner.async_decode = TTAsyncDecodeController(runner)
    prefill_calls = []

    def prefill_forward(**kwargs):
        prefill_calls.append(kwargs)
        return torch.tensor([12], dtype=torch.int32)

    runner.model.prefill_forward = prefill_forward
    decode = SchedulerOutput.make_empty()
    decode.num_scheduled_tokens = {"decoding": 1}
    decode.total_num_scheduled_tokens = 1
    decode_plan = _plan({"decoding": 0}, is_decode=True, capacity=2)
    for computed, expected_position in [(0, -1), (4, 7)]:
        resident = batch.build_model_input(runner, decode, None, decode_plan)
        runner.async_decode.commit_decode_submission(
            resident, runner.async_decode.plan_decode_reload(resident)
        )
        prefill = SchedulerOutput.make_empty()
        prefill.num_scheduled_tokens = {"prefilling": 4}
        prefill.total_num_scheduled_tokens = 4
        cached = CachedRequestData.make_empty()
        cached.req_ids = ["prefilling"]
        cached.num_computed_tokens = [computed]
        cached.new_block_ids = [None]
        prefill.scheduled_cached_reqs = cached
        prefill._tt_step_state = SimpleNamespace(
            plan=_plan({"prefilling": 1}, capacity=2)
        )

        TTModelRunner._execute_lane_step(runner, prefill)

        assert prefill_calls[-1]["start_pos"].tolist() == [computed]
        assert prefill_calls[-1]["prompt_lens"].tolist() == [computed + 4]
        assert prefill_calls[-1]["empty_slots"] == [1]
        omitted = batch.build_model_input(runner, decode, None, decode_plan)
        assert omitted.input_positions[1] == expected_position
        assert runner.async_decode.plan_decode_reload(omitted).reload_inputs
        assert bool(omitted.block_tables_per_group[0][1].any()) == (computed == 4)
    assert len(prefill_calls) == 2
