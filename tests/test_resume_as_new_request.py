# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A request delivered in ``scheduled_new_reqs`` replaces what the runner holds.

vLLM's V2 scheduler output delivers a request resumed after preemption in
``scheduled_new_reqs``, and its generated tokens appear only in
``NewRequestData.prefill_token_ids``. The runner rebuilds the request's state
from that record, keeping from the held state only what the record cannot carry.
A request can also come back as new while it still holds a persistent-batch row:
a resumable streaming-input request with its next input chunk, or a resume in
the step that reports its preemption.

These tests drive the front-packed ``TTModelRunner._update_states`` and the
lane-DP ``TTLaneInputBatch.apply_step_plan``.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from tests.test_lane_input_batch import _lane_batch, _plan, _step_output
from tests.test_stage_inputs import _run_prefill, _runner, _step
from vllm_tt_plugin.input_batch import build_cached_request_state
from vllm_tt_plugin.model_runner import TTModelRunner

PROMPT = [11, 12, 13, 14]
GENERATED = [21, 22, 23]
HISTORY = PROMPT + GENERATED
SEED = 7


def _record(
    req_id,
    prompt,
    *,
    generated=(),
    num_computed_tokens=0,
    block_ids=([0],),
    seed=None,
) -> NewRequestData:
    """A ``scheduled_new_reqs`` entry; ``generated`` is a resume's history."""
    sampling_params = (
        SamplingParams(temperature=0.0)
        if seed is None
        else SamplingParams(temperature=1.0, seed=seed)
    )
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=list(prompt),
        mm_features=[],
        sampling_params=sampling_params,
        pooling_params=None,
        block_ids=block_ids,
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
        prefill_token_ids=[*prompt, *generated],
    )


def _rows_holding(batch, req_id) -> list[int]:
    return [row for row, rid in enumerate(batch.req_ids) if rid == req_id]


# --------------------------------------------------------------------------
# build_cached_request_state
# --------------------------------------------------------------------------


def test_a_new_request_starts_with_no_generated_tokens():
    state = build_cached_request_state(
        _record("a", PROMPT), supports_stage_inputs=False
    )
    assert state.output_token_ids == []
    assert state.num_tokens == len(PROMPT)


def test_a_resume_seeds_the_generated_tokens_from_prefill_token_ids():
    state = build_cached_request_state(
        _record("a", PROMPT, generated=GENERATED), supports_stage_inputs=False
    )
    assert state.output_token_ids == GENERATED
    assert state.num_tokens == len(HISTORY)


def test_the_generated_tokens_are_copied_out_of_the_schedulers_list():
    """In a single-process engine ``prefill_token_ids`` can be the scheduler's own
    ``Request._all_token_ids``, which grows after this step."""
    record = _record("a", PROMPT, generated=GENERATED)
    state = build_cached_request_state(record, supports_stage_inputs=False)

    record.prefill_token_ids.append(99)

    assert state.output_token_ids == GENERATED


def test_a_record_without_its_prompt_in_prefill_token_ids_is_refused() -> None:
    """Reject a prefill record shorter than the request's prompt."""
    record = _record("a", PROMPT)
    record.prefill_token_ids = PROMPT[:2]

    with pytest.raises(ValueError):
        build_cached_request_state(record, supports_stage_inputs=False)


def _sampled_from(state):
    """Advance a seeded state's generator once per ``GENERATED`` token, as host
    sampling would; return the generator state after those draws."""
    for _ in GENERATED:
        torch.rand(4, generator=state.generator)
    return state.generator.get_state().clone()


def test_a_resume_with_generated_tokens_keeps_the_held_generator():
    held = build_cached_request_state(
        _record("a", PROMPT, seed=SEED), supports_stage_inputs=False
    )
    advanced = _sampled_from(held)

    state = build_cached_request_state(
        _record("a", PROMPT, generated=GENERATED, seed=SEED),
        supports_stage_inputs=False,
        held=held,
    )

    assert state.generator is held.generator
    assert torch.equal(state.generator.get_state(), advanced)


def test_a_streaming_continuation_keeps_its_advanced_generator():
    """A streaming-input continuation's record holds no generated tokens: the
    previous turn's output is part of its prompt now. Its generator has still
    advanced, and a fresh one would repeat the previous turn's draws."""
    held = build_cached_request_state(
        _record("a", PROMPT, seed=SEED), supports_stage_inputs=False
    )
    advanced = _sampled_from(held)

    state = build_cached_request_state(
        _record("a", PROMPT + GENERATED + [31], generated=[], seed=SEED),
        supports_stage_inputs=False,
        held=held,
    )

    assert state.generator is held.generator
    assert torch.equal(state.generator.get_state(), advanced)


def test_a_streaming_continuation_with_a_new_seed_samples_from_that_seed():
    """``InputBatch.add_request`` gives the device path the continuation's new
    seed, so the host generator must start from that seed too."""
    held = build_cached_request_state(
        _record("a", PROMPT, seed=SEED), supports_stage_inputs=False
    )
    _sampled_from(held)

    state = build_cached_request_state(
        _record("a", PROMPT + GENERATED + [31], generated=[], seed=SEED + 1),
        supports_stage_inputs=False,
        held=held,
    )

    assert state.generator is not held.generator
    fresh = torch.Generator().manual_seed(SEED + 1).get_state()
    assert torch.equal(state.generator.get_state(), fresh)


def test_a_new_request_gets_a_generator_seeded_from_its_params():
    state = build_cached_request_state(
        _record("a", PROMPT, seed=SEED), supports_stage_inputs=False
    )

    fresh = torch.Generator().manual_seed(SEED).get_state()
    assert torch.equal(state.generator.get_state(), fresh)


# --------------------------------------------------------------------------
# Front-packed: TTModelRunner._update_states
# --------------------------------------------------------------------------


def _preempted_runner():
    """A runner whose seeded request "a" sampled ``GENERATED`` and was then
    preempted. Returns the runner and the generator state after those samples."""
    runner = _runner(supports_stage_inputs=False)
    runner._update_states(
        _step(new=[_record("a", PROMPT, seed=SEED)], scheduled={"a": len(PROMPT)})
    )
    # The runner appends every sampled token to the cached state.
    runner.requests["a"].output_token_ids.extend(GENERATED)
    advanced = _sampled_from(runner.requests["a"])
    runner._update_states(_step(preempted={"a"}))
    assert "a" not in runner.input_batch.req_id_to_index
    return runner, advanced


def _resume_step(num_scheduled):
    return _step(
        new=[_record("a", PROMPT, generated=GENERATED, block_ids=([1],), seed=SEED)],
        scheduled={"a": num_scheduled},
    )


def test_a_resume_replays_the_prompt_and_the_generated_tokens():
    runner, _ = _preempted_runner()
    step = _resume_step(len(HISTORY))

    runner._update_states(step)
    model_input = runner._prepare_model_inputs(step, None)

    batch = runner.input_batch
    row = batch.req_id_to_index["a"]
    assert runner.requests["a"].output_token_ids == GENERATED
    assert batch.num_tokens[row] == len(HISTORY)
    assert batch.num_prompt_tokens[row] == len(PROMPT)
    assert model_input.input_tokens[0, : len(HISTORY)].tolist() == HISTORY
    assert list(model_input.prompt_lens) == [len(HISTORY)]
    assert model_input.intermediate_prefill_mask.tolist() == [False]


def test_a_resume_replayed_in_chunks_samples_only_after_the_last():
    """Every chunk but the last stops short of ``num_tokens``, so it samples
    nothing. With the generated tokens missing, the first chunk would already
    reach ``num_tokens`` and sample against a partial replay."""
    runner, _ = _preempted_runner()
    first = _resume_step(5)

    runner._update_states(first)
    model_input = runner._prepare_model_inputs(first, None)

    assert model_input.input_tokens[0, :5].tolist() == HISTORY[:5]
    assert model_input.intermediate_prefill_mask.tolist() == [True]


def test_a_seeded_resume_samples_on_from_its_advanced_generator():
    """Host sampling draws from the row's generator. A resume that restarted it
    from the seed would repeat the draws of the tokens already generated."""
    runner, advanced = _preempted_runner()

    runner._update_states(_resume_step(len(HISTORY)))

    batch = runner.input_batch
    generator = batch.sampling.generators[batch.req_id_to_index["a"]]
    assert torch.equal(generator.get_state(), advanced)


def test_a_request_scheduled_as_new_while_holding_a_row_is_rebuilt_in_that_row():
    """A streaming-input continuation: "a" ran in the previous step and comes
    back as new with its next input chunk, now unseeded."""
    runner = _runner(supports_stage_inputs=False)
    runner._update_states(
        _step(
            new=[_record("a", PROMPT, seed=SEED), _record("b", [5, 6])],
            scheduled={"a": len(PROMPT), "b": 2},
        )
    )
    batch = runner.input_batch
    assert batch.req_id_to_index["a"] in batch.sampling.generators

    continuation = _record("a", PROMPT + [31, 32], num_computed_tokens=len(PROMPT))
    runner._update_states(_step(new=[continuation], scheduled={"a": 2, "b": 1}))

    assert _rows_holding(batch, "a") == [batch.req_id_to_index["a"]]
    assert _rows_holding(batch, "b") == [batch.req_id_to_index["b"]]
    row = batch.req_id_to_index["a"]
    assert row not in batch.sampling.generators
    assert batch.num_tokens[row] == len(PROMPT) + 2


def test_a_resume_in_the_step_that_reports_the_preemption_holds_one_row():
    """Request "a" is in ``preempted_req_ids`` and in ``scheduled_new_reqs`` of
    one step, as after ``reset_prefix_cache(reset_running_requests=True)``. The
    model hears of the preemption once, and "a" ends on one row with its full
    history."""
    runner = _runner(supports_stage_inputs=False)
    _run_prefill(
        runner,
        _step(
            new=[_record("a", PROMPT), _record("b", [5, 6])],
            scheduled={"a": len(PROMPT), "b": 2},
        ),
    )
    slot = runner._req_state_slot["a"]
    runner.requests["a"].output_token_ids.extend(GENERATED)

    runner._update_states(
        _step(
            new=[_record("a", PROMPT, generated=GENERATED, block_ids=([1],))],
            scheduled={"a": len(HISTORY), "b": 1},
            preempted={"a"},
        )
    )

    batch = runner.input_batch
    assert runner.model.released == [slot]
    assert _rows_holding(batch, "a") == [batch.req_id_to_index["a"]]
    row = batch.req_id_to_index["a"]
    assert batch.token_ids_cpu[row, : len(HISTORY)].tolist() == HISTORY


# --------------------------------------------------------------------------
# Lane-DP: TTLaneInputBatch.apply_step_plan
# --------------------------------------------------------------------------


def test_lane_resume_rebuilds_the_row_from_its_record_and_held_state():
    b = _lane_batch(num_lanes=1, per_lane=2)
    requests: dict = {}
    b.apply_step_plan(
        _step_output(new_reqs=[_record("a", PROMPT, seed=SEED), _record("b", [5, 6])]),
        _plan({"a": 0, "b": 1}, capacity=2),
        requests,
        {},
    )
    requests["a"].output_token_ids.extend(GENERATED)
    advanced = _sampled_from(requests["a"])
    b.apply_step_plan(
        _step_output(preempted=["a"]),
        _plan({"b": 1}, is_decode=True, capacity=2),
        requests,
        {},
    )

    resume = _step_output(
        new_reqs=[
            _record("a", PROMPT, generated=GENERATED, block_ids=([7],), seed=SEED)
        ]
    )
    b.apply_step_plan(resume, _plan({"a": 0}, capacity=2), requests, {})

    assert b.req_id_to_index == {"a": 0, "b": 1}
    assert requests["a"].block_ids == ([7],)
    assert requests["a"].output_token_ids == GENERATED
    assert b.num_tokens[0] == len(HISTORY)
    assert b.token_ids_cpu[0, : len(HISTORY)].tolist() == HISTORY
    assert torch.equal(b.sampling.generators[0].get_state(), advanced)


def test_lane_request_scheduled_as_new_on_its_own_row_drops_its_old_row_state():
    """The coordinator keeps a row for a request that still holds one, so a
    streaming-input continuation is placed on the row it already occupies.
    The rebuilt row is a layout change: the coordinator reports one for this
    step (``test_a_request_listed_as_new_on_the_row_it_holds_changes_the_layout``
    in ``test_lane_scheduler.py``), and ``TTModelRunner`` requires the two to
    agree."""
    b = _lane_batch(num_lanes=1, per_lane=2)
    requests: dict = {}
    b.apply_step_plan(
        _step_output(new_reqs=[_record("a", PROMPT, seed=SEED)]),
        _plan({"a": 0}, capacity=2),
        requests,
        {},
    )
    assert 0 in b.sampling.generators

    continuation = _record("a", PROMPT + [31, 32], num_computed_tokens=len(PROMPT))
    layout_changed = b.apply_step_plan(
        _step_output(new_reqs=[continuation]),
        _plan({"a": 0}, capacity=2),
        requests,
        {},
    )

    assert layout_changed is True
    assert b.req_id_to_index == {"a": 0}
    assert 0 not in b.sampling.generators
    assert b.num_tokens[0] == len(PROMPT) + 2


# --------------------------------------------------------------------------
# A held history the scheduler disagrees with
# --------------------------------------------------------------------------

# The runner still holds a trailing token (99) that the scheduler did not keep.
HELD_OUTPUT = [31, 32, 99]
SCHEDULED_OUTPUT = [31, 32]
SCHEDULED_HISTORY = PROMPT + SCHEDULED_OUTPUT


def test_a_resume_replays_the_schedulers_history_not_a_stale_held_token():
    """The resume record, not the held state, decides the replayed history.

    A held ``99`` kept as history would make ``num_tokens`` one longer than
    the scheduled replay, so the last chunk would be taken for an intermediate
    one and never sample.
    """
    runner = _runner(supports_stage_inputs=False)
    runner._update_states(
        _step(new=[_record("a", PROMPT)], scheduled={"a": len(PROMPT)})
    )
    runner.requests["a"].output_token_ids.extend(HELD_OUTPUT)
    runner._update_states(_step(preempted={"a"}))
    resume = _step(
        new=[_record("a", PROMPT, generated=SCHEDULED_OUTPUT, block_ids=([1],))],
        scheduled={"a": len(SCHEDULED_HISTORY)},
    )
    runner._update_states(resume)
    model_input = runner._prepare_model_inputs(resume, None)
    batch = runner.input_batch
    row = batch.req_id_to_index["a"]
    assert runner.requests["a"].output_token_ids == SCHEDULED_OUTPUT
    assert batch.num_tokens[row] == len(SCHEDULED_HISTORY)
    assert model_input.input_tokens[0, : len(SCHEDULED_HISTORY)].tolist() == (
        SCHEDULED_HISTORY
    )
    assert model_input.intermediate_prefill_mask.tolist() == [False]


def _lane_runner(batch, requests) -> SimpleNamespace:
    """The runner fields a non-speculating lane prefill build reads."""
    runner = SimpleNamespace(
        max_num_blocks_per_req=batch.block_table.block_tables[0].max_num_blocks_per_req,
        _block_tables_per_layer=lambda _: None,
        check_perform_device_sampling=lambda **_: True,
        _output_tokens_per_step=1,
        _num_speculative_tokens=0,
        model_config=SimpleNamespace(is_multimodal_model=False),
        requests=requests,
        supports_prefill_next_token_ids=False,
    )
    for name in (
        "_spec_decode_rows",
        "_decode_device_sampled",
        "_reset_spec_state_for_prefill",
        "_spec_grammar_rows_per_request",
    ):
        setattr(runner, name, getattr(TTModelRunner, name).__get__(runner))
    return runner


def test_lane_resume_replays_the_schedulers_history_not_a_stale_held_token():
    b = _lane_batch(num_lanes=1, per_lane=2)
    requests: dict = {}
    b.apply_step_plan(
        _step_output(new_reqs=[_record("a", PROMPT), _record("b", [5, 6])]),
        _plan({"a": 0, "b": 1}, capacity=2),
        requests,
        {},
    )
    requests["a"].output_token_ids.extend(HELD_OUTPUT)
    b.apply_step_plan(
        _step_output(preempted=["a"]),
        _plan({"b": 1}, is_decode=True, capacity=2),
        requests,
        {},
    )

    resume = _step_output(
        new_reqs=[_record("a", PROMPT, generated=SCHEDULED_OUTPUT, block_ids=([7],))]
    )
    resume.num_scheduled_tokens = {"a": len(SCHEDULED_HISTORY)}
    resume.total_num_scheduled_tokens = len(SCHEDULED_HISTORY)
    plan = _plan({"a": 0}, capacity=2)
    b.apply_step_plan(resume, plan, requests, {})
    model_input = b.build_model_input(_lane_runner(b, requests), resume, None, plan)

    assert requests["a"].output_token_ids == SCHEDULED_OUTPUT
    assert b.num_tokens[0] == len(SCHEDULED_HISTORY)
    assert model_input.input_tokens.tolist() == [SCHEDULED_HISTORY]
    assert model_input.intermediate_prefill_mask.tolist() == [False]
