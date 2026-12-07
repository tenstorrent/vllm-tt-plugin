# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Check lane prefill state across completion, scheduler omission, and row reuse.

Real scheduling, input construction, runner submission, and reload planning run
on host tensors. Only the device model and its completed output are substituted;
the root fixtures restore platform state after constructing the scheduler.
"""

import threading
from collections import deque
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.support.lane import plan as _plan
from tests.support.platform import LOCAL_MODEL_CONFIG, stub_model_resolution
from vllm_tt_plugin.async_decode import (
    CompletedDecodeStep,
    DeferredDecodeOutput,
    TTAsyncDecodeController,
)
from vllm_tt_plugin.input_batch import TTLaneInputBatch
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.request_state import CachedRequestState
from vllm_tt_plugin.scheduler import TTScheduler, TTSchedulingMode

BLOCK = 16
MAX_MODEL_LEN = 256
VOCAB = 64


def _runner(
    batch: TTLaneInputBatch, requests: dict[str, CachedRequestState]
) -> SimpleNamespace:
    """Bind real runner operations to host-only state for two fixed lane slots."""
    runner = SimpleNamespace(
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
        _num_speculative_tokens=0,
        supports_prefill_next_token_ids=False,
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
    for name in (
        "_tt_committed_width",
        "_apply_sampled_tokens_to_state",
        "_spec_decode_rows",
        "_decode_device_sampled",
        "_reset_spec_state_for_prefill",
        "_spec_grammar_rows_per_request",
    ):
        setattr(runner, name, MethodType(getattr(TTModelRunner, name), runner))
    return runner


def _output(req_ids: list[str], token_ids: list[list[int]]) -> ModelRunnerOutput:
    """Return a completed output in the supplied request order."""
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

    def __init__(
        self, controller: TTAsyncDecodeController, completed: CompletedDecodeStep
    ) -> None:
        """Keep the host completion unpublished until the controller drains it."""
        self.controller = controller
        self.completed = completed
        self._completion_event = threading.Event()
        self._init_deferred()

    def _get_output_impl(self) -> ModelRunnerOutput:
        """Publish the completion to the controller when readback is requested."""
        self.controller.enqueue_completed_decode_step(self.completed)
        assert self.completed.runner_output is not None
        return self.completed.runner_output


def test_omitted_decoder_keeps_blocks_after_pending_completion() -> None:
    """Preserve an omitted decoder's KV tables after its pending token completes."""
    scheduler = _scheduler()
    for req_id, max_tokens in [("continuing", 8), ("omitted", 2)]:
        sampling_params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        sampling_params.update_from_generation_config({}, eos_token_id=2)
        scheduler.add_request(
            Request(
                request_id=req_id,
                prompt_token_ids=[1] * 32,
                sampling_params=sampling_params,
                pooling_params=None,
            )
        )
    req_ids = ["continuing", "omitted"]
    batch = _lane_batch()
    requests: dict[str, CachedRequestState] = {}
    runner = _runner(batch, requests)
    controller = TTAsyncDecodeController(runner)

    prefill = scheduler.schedule()
    prefill_plan = _plan({"continuing": 0, "omitted": 1}, capacity=2)
    batch.apply_step_plan(prefill, prefill_plan, requests, {})
    runner._apply_sampled_tokens_to_state(
        torch.tensor([[4], [4]], dtype=torch.int32), req_ids=req_ids
    )
    scheduler.update_from_output(prefill, _output(req_ids, [[4], [4]]))
    controller.note_prefill_submitted()

    scheduler.set_forced_mode(TTSchedulingMode.DECODE_ONLY)
    first = scheduler.schedule()
    first_plan = _plan({"continuing": 0, "omitted": 1}, is_decode=True, capacity=2)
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
    second_plan = _plan({"continuing": 0}, is_decode=True, capacity=2)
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


@pytest.mark.parametrize(
    "output,computed",
    [
        pytest.param([], 4, id="partial-prompt"),
        pytest.param([8, 9, 10, 11], 10, id="replay"),
    ],
)
def test_prefill_completion_and_row_reuse_update_decode_inputs(
    output: list[int], computed: int
) -> None:
    """Keep partial rows inactive, activate completed rows, and reset reused rows."""
    batch = _lane_batch(groups=2)
    decoding = _cached_request("decoding", [1, 2, 3], [4])
    decoding.block_ids = ([3], [13])
    prefilling = _cached_request("prefilling", list(range(8)), output)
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
        replacement = _cached_request("replacement", list(range(8)), [12])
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


def test_lane_runner_finishes_prefill_before_omitted_decode() -> None:
    """Publish final prefill completion and invalidate decode residency together."""
    batch = _lane_batch()
    decoding = _cached_request("decoding", [1, 2, 3], [4])
    prefilling = _cached_request("prefilling", list(range(8)), [])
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
    prefill_starts: list[int] = []

    def prefill_forward(
        *,
        start_pos: torch.Tensor,
        prompt_lens: NDArray[np.int64],
        empty_slots: list[int],
        **kwargs: object,
    ) -> torch.Tensor:
        """Record each real prefill submission and return a host token tensor."""
        prefill_starts.append(int(start_pos.item()))
        assert prompt_lens.tolist() == [prefill_starts[-1] + 4]
        assert empty_slots == [1]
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

        assert prefill_starts[-1] == computed
        omitted = batch.build_model_input(runner, decode, None, decode_plan)
        assert omitted.input_positions[1] == expected_position
        assert runner.async_decode.plan_decode_reload(omitted).reload_inputs
        assert bool(omitted.block_tables_per_group[0][1].any()) == (computed == 4)
    assert prefill_starts == [0, 4]


def _lane_batch(groups: int = 1) -> TTLaneInputBatch:
    """Create two stable lane slots with independently addressed KV groups."""
    return TTLaneInputBatch(
        num_lanes=1,
        per_lane=2,
        max_model_len=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=[BLOCK] * groups,
    )


def _cached_request(
    req_id: str, prompt: list[int], output: list[int]
) -> CachedRequestState:
    """Create a greedy request whose prompt is computed, copying token history."""
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=list(prompt),
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        generator=None,
        block_ids=([0],),
        num_computed_tokens=len(prompt),
        output_token_ids=list(output),
    )


def _scheduler() -> TTScheduler:
    """Build the real two-request async scheduler without model or device loading."""
    model = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    model.max_model_len = MAX_MODEL_LEN
    with stub_model_resolution():
        config = VllmConfig(
            model_config=model,
            scheduler_config=SchedulerConfig(
                max_num_seqs=2,
                max_num_batched_tokens=MAX_MODEL_LEN,
                max_model_len=MAX_MODEL_LEN,
                enable_chunked_prefill=False,
                async_scheduling=False,
                is_encoder_decoder=False,
            ),
            cache_config=CacheConfig(block_size=BLOCK, enable_prefix_caching=False),
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
        )
    config.scheduler_config.async_scheduling = True
    config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
    config.cache_config.num_gpu_blocks = 32
    kv_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    return TTScheduler(
        vllm_config=config,
        kv_cache_config=kv_config,
        block_size=BLOCK,
        log_stats=False,
        structured_output_manager=StructuredOutputManager(config),
    )
