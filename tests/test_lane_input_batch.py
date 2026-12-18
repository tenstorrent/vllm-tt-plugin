# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Host-only unit tests for ``TTLaneInputBatch`` (single-process lane-DP).

Covers the lane-chunked layout the batch owns on behalf of the model runner:
  1. Placement: requests land at a stable lane-local slot (row = lane*per_lane
     + slot); existing requests never move; freed rows become reusable gaps;
     condense is a no-op.
  2. Merged host sampling: one ``SamplingMetadata`` over the whole slot batch
     samples each live request exactly as a per-request batch-of-1 reference,
     across penalties / logit_bias / min_tokens / min_p / allowed_token_ids /
     bad_words and a CUSTOM logits processor -- including the case where a slot
     is freed and reused within the same step (the builtin-logitsproc
     remove+re-add reconciliation).

No device / ttnn execution required.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

import vllm_tt_plugin  # noqa: F401  (activates tt platform / ttnn import)
from tests.support.lane import new_req as _new_req
from tests.support.lane import plan as _plan
from tests.support.lane import step_output as _step_output
from vllm_tt_plugin import input_batch as input_batch_module
from vllm_tt_plugin.input_batch import InputBatch, TTLaneInputBatch
from vllm_tt_plugin.model_input import TTSamplingParams
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.request_state import CachedRequestState
from vllm_tt_plugin.sample.logits_processor import build_logitsprocs
from vllm_tt_plugin.sample.metadata import SamplingMetadata
from vllm_tt_plugin.sample.sampler import Sampler

VOCAB = 64
BLOCK = 16
MAX_MODEL_LEN = 256


class FirstPromptTokenBoost(LogitsProcessor):
    """Custom logits processor: boost the token equal to the request's first
    prompt token. Intrinsic to the request, so it is batching-invariant."""

    def __init__(self, vllm_config, req_states):
        self.req_states = req_states

    def apply(self, logits, ctx):
        slots = ctx.expanded_idx_mapping.long()
        rows = torch.arange(logits.shape[0])[self.req_states.prompt_len.gpu[slots] > 0]
        first = self.req_states.all_token_ids.gpu[slots[rows], 0].long()
        logits[rows, first] += 50.0
        return logits


def _make_logitsprocs(max_num_reqs, with_custom=True):
    cfg = SimpleNamespace(
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_reqs),
        model_config=SimpleNamespace(
            max_model_len=MAX_MODEL_LEN, get_vocab_size=lambda: VOCAB
        ),
    )
    return build_logitsprocs(
        cfg, custom_logitsprocs=[FirstPromptTokenBoost] if with_custom else []
    )


def _make_req(req_id, prompt, output, sp_kwargs, seed=None):
    gen = None
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(seed)
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=list(prompt),
        mm_features=None,
        sampling_params=SamplingParams(**sp_kwargs),
        generator=gen,
        block_ids=([0],),
        num_computed_tokens=len(prompt),
        output_token_ids=list(output),
    )


def _lane_batch(num_lanes, per_lane, with_custom=True, disable_logprobs=False):
    return TTLaneInputBatch(
        num_lanes=num_lanes,
        per_lane=per_lane,
        max_model_len=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=[BLOCK],
        logitsprocs=_make_logitsprocs(num_lanes * per_lane, with_custom=with_custom),
        disable_logprobs=disable_logprobs,
    )


def _host_runner(host_sampler=None, *, vocab=VOCAB, **attrs):
    """Fake runner for host read-back, carrying the real logits-shape guard so
    the well-formed shapes these tests use stay well-formed."""
    runner = SimpleNamespace(
        host_sampler=host_sampler, model=SimpleNamespace(), vocab_size=vocab, **attrs
    )
    runner._check_host_logits = MethodType(TTModelRunner._check_host_logits, runner)
    return runner


def _without_speculation(runner):
    """Bind the speculative row helpers a lane build calls on every step.

    On a launch that does not speculate they return the rows unchanged.
    """
    runner._num_speculative_tokens = 0
    for name in (
        "_spec_decode_rows",
        "_decode_device_sampled",
        "_reset_spec_state_for_prefill",
        "_spec_grammar_rows_per_request",
    ):
        setattr(runner, name, getattr(TTModelRunner, name).__get__(runner))
    return runner


def _add_to_lane(batch, req, lane):
    """Place ``req`` at the lowest free row in ``lane``'s chunk.

    Slot allocation (which lane, which free row) is the coordinator's job
    (see ``TTLaneCoordinator``). This helper stands in for that policy so the
    batch's placement behavior can be tested in isolation, driving the batch
    through its scheduler-owned entry point ``add_request_to_row``.
    """
    base = lane * batch.per_lane
    for slot in range(batch.per_lane):
        row = base + slot
        if batch._req_ids[row] is None:
            return batch.add_request_to_row(req, row)
    raise ValueError(f"lane {lane} has no free slot (capacity {batch.per_lane})")


# --------------------------------------------------------------------------
# Placement / stable slots
# --------------------------------------------------------------------------


def test_requests_land_in_their_lane_chunk():
    b = _lane_batch(num_lanes=2, per_lane=4)  # rows 0..3 lane0, 4..7 lane1
    r0 = _add_to_lane(b, _make_req("a", [1], [], dict(temperature=0.0)), lane=0)
    r1 = _add_to_lane(b, _make_req("b", [1], [], dict(temperature=0.0)), lane=1)
    r2 = _add_to_lane(b, _make_req("c", [1], [], dict(temperature=0.0)), lane=0)
    assert (r0, r2) == (0, 1)  # lane 0 chunk, lowest free slots
    assert r1 == 4  # lane 1 chunk base
    assert b.occupied_rows() == [0, 1, 4]
    assert b.lane_of("b") == 1


def test_existing_requests_keep_row_on_admission_and_removal():
    b = _lane_batch(num_lanes=1, per_lane=8)
    rows = {
        rid: _add_to_lane(b, _make_req(rid, [1], [], dict(temperature=0.0)), 0)
        for rid in ("a", "b", "c")
    }
    assert rows == {"a": 0, "b": 1, "c": 2}
    # Remove the middle request: its row becomes a gap; others do not move.
    assert b.remove_request("b") == 1
    assert b.req_id_to_index["a"] == 0 and b.req_id_to_index["c"] == 2
    assert b.occupied_rows() == [0, 2]
    # A new request reuses the lowest free slot (the gap at row 1).
    assert _add_to_lane(b, _make_req("d", [1], [], dict(temperature=0.0)), 0) == 1


def test_condense_is_noop():
    b = _lane_batch(num_lanes=1, per_lane=4)
    _add_to_lane(b, _make_req("a", [1], [], dict(temperature=0.0)), 0)
    _add_to_lane(b, _make_req("b", [1], [], dict(temperature=0.0)), 0)
    b.remove_request("a")  # gap at row 0
    b.condense([0])  # must not move "b" down into row 0
    assert b.req_id_to_index["b"] == 1


# --------------------------------------------------------------------------
# State update via apply_step_plan (moved here from the lane executor)
# --------------------------------------------------------------------------


def test_apply_step_plan_places_new_requests_and_reports_layout_change():
    from vllm_tt_plugin.lane_scheduler import TTStepPlan

    b = _lane_batch(num_lanes=2, per_lane=2)  # rows 0,1 lane0; 2,3 lane1
    requests: dict = {}
    out = _step_output(new_reqs=[_new_req("a", [1, 2]), _new_req("b", [3])])
    plan = TTStepPlan(
        is_decode=False,
        capacity=4,
        scheduled_req_ids=("a", "b"),
        scheduled_rows=(0, 2),
        input_rows=(0, 2),
        req_id_to_row={"a": 0, "b": 2},
        batch_size_per_dp=(1, 1),
        prefill_empty_slots=(0, 2),
    )

    changed = b.apply_step_plan(out, plan, requests, encoder_cache={})

    assert changed is True
    assert set(requests) == {"a", "b"}
    assert b.req_id_to_index == {"a": 0, "b": 2}
    assert b.occupied_rows() == [0, 2]


def test_apply_step_plan_finished_request_releases_slot():
    from vllm_tt_plugin.lane_scheduler import TTStepPlan

    b = _lane_batch(num_lanes=1, per_lane=4)
    requests: dict = {}
    empty_plan = TTStepPlan(
        is_decode=False,
        capacity=4,
        scheduled_req_ids=("a",),
        scheduled_rows=(0,),
        input_rows=(0,),
        req_id_to_row={"a": 0},
        batch_size_per_dp=(1,),
        prefill_empty_slots=(0,),
    )
    b.apply_step_plan(
        _step_output(new_reqs=[_new_req("a", [1])]), empty_plan, requests, {}
    )
    assert "a" in requests and b.occupied_rows() == [0]

    # A later step finishes "a": its row is freed and the request map cleaned.
    changed = b.apply_step_plan(
        _step_output(finished=["a"]),
        TTStepPlan(
            is_decode=True,
            capacity=4,
            scheduled_req_ids=(),
            scheduled_rows=(),
            input_rows=(),
            req_id_to_row={},
            batch_size_per_dp=(0,),
            prefill_empty_slots=None,
        ),
        requests,
        {},
    )
    assert changed is True
    assert "a" not in requests
    assert b.occupied_rows() == []


@pytest.mark.parametrize("num_lanes, lane", [(1, 0), (2, 1)])
def test_lane_prefill_input_ends_at_scheduled_chunk_boundary(
    monkeypatch, num_lanes, lane
):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_tt_plugin.lane_scheduler import TTStepPlan

    batch = _lane_batch(num_lanes=num_lanes, per_lane=1)
    request = _make_req("request", list(range(8)), [], dict(temperature=0.0))
    row = _add_to_lane(batch, request, lane=lane)
    assert row == lane
    # Two prompt tokens already computed; this step schedules one more, so the
    # chunk ends at position 3 while the prompt runs to 8.
    batch.num_computed_tokens_cpu[row] = 2

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"request": 1}
    scheduler_output.total_num_scheduled_tokens = 1
    plan = TTStepPlan(
        is_decode=False,
        capacity=num_lanes,
        scheduled_req_ids=("request",),
        scheduled_rows=(row,),
        input_rows=(row,),
        req_id_to_row={"request": row},
        batch_size_per_dp=tuple(int(i == lane) for i in range(num_lanes)),
        prefill_empty_slots=(row,),
    )
    runner = _without_speculation(
        SimpleNamespace(
            max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK,
            _block_tables_per_layer=lambda _: None,
            check_perform_device_sampling=lambda **_: True,
            _output_tokens_per_step=1,
            model_config=SimpleNamespace(is_multimodal_model=False),
            requests={"request": request},
            supports_prefill_next_token_ids=False,
        )
    )

    logged: list[str] = []
    monkeypatch.setattr(
        input_batch_module,
        "logger",
        SimpleNamespace(info=lambda msg, *args: logged.append(msg % args)),
    )

    model_input = batch.build_model_input(runner, scheduler_output, plan)

    assert logged == ["Prefill chunk for request request: tokens [2, 3) of 8."]
    assert model_input.input_positions.tolist() == [2]
    assert model_input.prompt_lens.tolist() == [3]
    assert model_input.input_tokens.tolist() == [[0, 1, 2]]
    assert model_input.intermediate_prefill_mask.tolist() == [True]
    # An intermediate chunk must not advance device RNG state.
    assert model_input.perform_device_sampling is False
    assert model_input.prefill_next_token_ids is None
    # A model declaring prefill_next_token_ids also gets the next chunk's first
    # prompt token, which ``input_tokens`` stops short of, read from the
    # request's own row (lane 1's row in a two-lane batch).
    runner.supports_prefill_next_token_ids = True
    model_input = batch.build_model_input(runner, scheduler_output, plan)
    assert model_input.prefill_next_token_ids.tolist() == [3]


@pytest.mark.parametrize("prefill_logprobs", [None, 0])
def test_lane_prefill_reads_logprobs_from_its_own_rows(prefill_logprobs):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_tt_plugin.lane_scheduler import TTStepPlan

    batch = _lane_batch(num_lanes=2, per_lane=1)
    prefill = _make_req(
        "prefill", [1, 2, 3], [], dict(temperature=1.0, logprobs=prefill_logprobs)
    )
    # A decoding request in the other lane asks for its sampled token's
    # logprob; this step does not sample it.
    resident = _make_req("resident", [4, 5], [6], dict(temperature=1.0, logprobs=0))
    row = _add_to_lane(batch, prefill, lane=0)
    _add_to_lane(batch, resident, lane=1)
    batch.num_computed_tokens_cpu[row] = 0

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"prefill": 3}
    scheduler_output.total_num_scheduled_tokens = 3
    plan = TTStepPlan(
        is_decode=False,
        capacity=2,
        scheduled_req_ids=("prefill",),
        scheduled_rows=(row,),
        input_rows=(row,),
        req_id_to_row={"prefill": row},
        batch_size_per_dp=(1, 0),
        prefill_empty_slots=(row,),
    )
    runner = _without_speculation(
        SimpleNamespace(
            max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK,
            _block_tables_per_layer=lambda _: None,
            check_perform_device_sampling=lambda **_: True,
            _output_tokens_per_step=1,
            model_config=SimpleNamespace(is_multimodal_model=False),
            requests={"prefill": prefill, "resident": resident},
            supports_prefill_next_token_ids=False,
        )
    )

    model_input = batch.build_model_input(runner, scheduler_output, plan)

    assert batch.max_num_logprobs == 0
    assert model_input.max_num_logprobs == [prefill_logprobs]


def test_lane_structured_decode_captures_expected_grammar_request_ids():
    from vllm.v1.core.sched.output import SchedulerOutput

    batch = _lane_batch(num_lanes=1, per_lane=2, with_custom=False)
    request = _make_req(
        "request",
        [1, 2],
        [3],
        {
            "temperature": 0.0,
            "structured_outputs": StructuredOutputsParams(json_object=True),
        },
    )
    row = _add_to_lane(batch, request, lane=0)
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"request": 1}
    scheduler_output.total_num_scheduled_tokens = 1
    plan = _plan({"request": row}, is_decode=True, capacity=2)
    runner = _without_speculation(
        SimpleNamespace(
            max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK,
            _block_tables_per_layer=lambda _: None,
            check_perform_device_sampling=lambda **_: True,
            _decode_layout_changed_since_last_decode=False,
            model_config=SimpleNamespace(is_multimodal_model=False),
            requests={"request": request},
        )
    )

    model_input = batch.build_model_input(runner, scheduler_output, plan)

    assert model_input.grammar_bitmask == [None]
    assert model_input.structured_output_req_ids == frozenset({"request"})
    assert model_input.defer_device_sampling is True


def test_lane_decode_input_gaps_a_slot_with_prefill_work() -> None:
    """Keep partial prompts and preemption replays inactive during decode."""
    from vllm.v1.core.sched.output import SchedulerOutput

    batch = _lane_batch(num_lanes=1, per_lane=3, with_custom=False)
    decoding = _make_req("decoding", [1, 2, 3], [4], dict(temperature=0.0))
    decoding.block_ids = ([3],)
    # Four of the eight prompt tokens are written; the coordinator interleaves
    # a decode step of the other request before the next chunk.
    prefilling = _make_req("prefilling", list(range(8)), [], dict(temperature=0.0))
    prefilling.block_ids = ([5],)
    prefilling.num_computed_tokens = 4
    # Resumed after preemption: the replay of its eight prompt tokens and four
    # outputs has reached ten, past the prompt but two short of the sequence.
    resumed = _make_req(
        "resumed", list(range(8)), [8, 9, 10, 11], dict(temperature=0.0)
    )
    resumed.block_ids = ([6],)
    resumed.num_computed_tokens = 10
    decoding_row = _add_to_lane(batch, decoding, lane=0)
    prefilling_row = _add_to_lane(batch, prefilling, lane=0)
    resumed_row = _add_to_lane(batch, resumed, lane=0)
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"decoding": 1}
    scheduler_output.total_num_scheduled_tokens = 1
    plan = _plan({"decoding": decoding_row}, is_decode=True, capacity=3)
    runner = _without_speculation(
        SimpleNamespace(
            max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK,
            _block_tables_per_layer=lambda _: None,
            check_perform_device_sampling=lambda **_: True,
            _decode_layout_changed_since_last_decode=False,
            model_config=SimpleNamespace(is_multimodal_model=False),
            requests={
                "decoding": decoding,
                "prefilling": prefilling,
                "resumed": resumed,
            },
        )
    )

    model_input = batch.build_model_input(runner, scheduler_output, plan)

    # A slot with prefill work decodes nothing: no position, no token, no blocks.
    table = model_input.block_tables_per_group[0]
    for row in (prefilling_row, resumed_row):
        assert model_input.input_positions.tolist()[row] == -1
        assert model_input.input_tokens.tolist()[row] == [0]
        assert not table[row].any()
    assert model_input.input_positions.tolist()[decoding_row] == 3
    assert model_input.input_tokens.tolist()[decoding_row] == [4]
    assert table[decoding_row, 0] == 3


def test_apply_step_plan_preempted_request_frees_its_row_and_keeps_its_state():
    b = _lane_batch(num_lanes=1, per_lane=2)
    requests: dict = {}
    b.apply_step_plan(
        _step_output(new_reqs=[_new_req("a", [1]), _new_req("b", [2])]),
        _plan({"a": 0, "b": 1}, capacity=2),
        requests,
        {},
    )
    assert b.occupied_rows() == [0, 1]

    # "a" is preempted: the coordinator hands its row back, so the batch must
    # give the row up in the same step or the next placement would land on a
    # live occupant. The request state survives -- the resume needs it.
    changed = b.apply_step_plan(
        _step_output(preempted=["a"]),
        _plan({"b": 1}, is_decode=True, capacity=2),
        requests,
        {},
    )

    assert changed is True
    assert "a" in requests
    assert "a" not in b.req_id_to_index
    assert b.occupied_rows() == [1]

    # The freed row takes a newcomer without stacking it on the preempted one.
    b.apply_step_plan(
        _step_output(new_reqs=[_new_req("c", [3])]),
        _plan({"c": 0}, capacity=2),
        requests,
        {},
    )
    assert b.req_id_to_index == {"c": 0, "b": 1}

    # "c" finishes, and "a" resumes into the row it left. The V2 scheduler output
    # delivers the resume as a new request with fresh blocks; the state kept
    # above is what ``build_cached_request_state`` reads as the held state.
    resumed = _new_req("a", [1])
    resumed.block_ids = ([7],)
    resumed.num_computed_tokens = 0
    b.apply_step_plan(
        _step_output(finished=["c"], new_reqs=[resumed]),
        _plan({"a": 0}, capacity=2),
        requests,
        {},
    )
    assert b.req_id_to_index == {"a": 0, "b": 1}
    assert requests["a"].block_ids == ([7],)


def test_apply_step_plan_releases_a_freed_slot_to_the_model_first():
    """Finish and preemption hand the model the request's row before freeing it.

    The row is the device state slot, and a model-owned drafter keeps a
    session per slot, so the model has to hear of the release while the slot
    mapping still names the request, exactly as the front-packed path does
    through ``_release_model_request``.
    """
    released: list[tuple[int, dict]] = []
    b = _lane_batch(num_lanes=2, per_lane=2)
    requests: dict = {}

    def release(slot):
        # Captured with the batch's occupancy at the time of the call.
        released.append((slot, dict(b.req_id_to_index)))

    b.apply_step_plan(
        _step_output(
            new_reqs=[_new_req("a", [1]), _new_req("b", [2]), _new_req("c", [3])]
        ),
        _plan({"a": 0, "b": 1, "c": 3}, capacity=4, num_lanes=2),
        requests,
        {},
        release_request=release,
    )
    assert released == []

    # "c" finishes in lane 1's last slot: released while it still holds row 3.
    b.apply_step_plan(
        _step_output(finished=["c"]),
        _plan({"a": 0, "b": 1}, is_decode=True, capacity=4, num_lanes=2),
        requests,
        {},
        release_request=release,
    )
    assert released == [(3, {"a": 0, "b": 1, "c": 3})]
    assert b.occupied_rows() == [0, 1]

    # "a" is preempted: its slot is released the same way, and its request
    # state is kept for the resume.
    b.apply_step_plan(
        _step_output(preempted=["a"]),
        _plan({"b": 1}, is_decode=True, capacity=4, num_lanes=2),
        requests,
        {},
        release_request=release,
    )
    assert released[-1] == (0, {"a": 0, "b": 1})
    assert "a" in requests and "a" not in b.req_id_to_index

    # "a" is aborted before it resumes: it holds no row and its slot was
    # already released, so the model hears nothing more.
    b.apply_step_plan(
        _step_output(finished=["a"]),
        _plan({"b": 1}, is_decode=True, capacity=4, num_lanes=2),
        requests,
        {},
        release_request=release,
    )
    assert len(released) == 2
    assert "a" not in requests


def test_apply_step_plan_refuses_a_preemption_of_a_request_without_a_row():
    b = _lane_batch(num_lanes=1, per_lane=2)
    requests: dict = {}
    b.apply_step_plan(
        _step_output(new_reqs=[_new_req("b", [2])]),
        _plan({"b": 1}, capacity=2),
        requests,
        {},
    )
    with pytest.raises(
        RuntimeError, match="'ghost' was preempted but holds no lane row"
    ):
        b.apply_step_plan(
            _step_output(preempted=["ghost"]),
            _plan({"b": 1}, is_decode=True, capacity=2),
            requests,
            {},
            release_request=lambda slot: None,
        )


def test_lane_full_raises():
    b = _lane_batch(num_lanes=1, per_lane=2)
    _add_to_lane(b, _make_req("a", [1], [], dict(temperature=0.0)), 0)
    _add_to_lane(b, _make_req("b", [1], [], dict(temperature=0.0)), 0)
    try:
        _add_to_lane(b, _make_req("c", [1], [], dict(temperature=0.0)), 0)
    except ValueError as e:
        assert "no free slot" in str(e)
    else:
        raise AssertionError("expected ValueError on full lane")


# --------------------------------------------------------------------------
# Merged host sampling == per-request reference
# --------------------------------------------------------------------------


def _ref_sampling_metadata(batch, n):
    """Reference builder over a front-packed batch-of-n (mirrors the merged
    builder but on a plain front-packed InputBatch)."""
    s = batch.sampling
    temperature = s.temperature[:n]
    all_greedy = bool((temperature == 0.0).all())
    all_random = bool((temperature != 0.0).all())
    presence, frequency, repetition = (
        s.presence_penalty[:n],
        s.frequency_penalty[:n],
        s.repetition_penalty[:n],
    )
    no_penalties = bool(
        (presence == 0.0).all()
        and (frequency == 0.0).all()
        and (repetition == 1.0).all()
    )
    if not no_penalties:
        prompt_token_ids = batch.make_prompt_token_ids_tensor().to(torch.int64)
        prompt_token_ids = prompt_token_ids.masked_fill(prompt_token_ids == -1, VOCAB)
        out = batch.make_output_token_ids_tensor()
        output_token_ids = [[t for t in row.tolist() if t != -1] for row in out]
    else:
        prompt_token_ids = None
        output_token_ids = [[] for _ in range(n)]
    allowed = s.allowed_token_ids_mask
    if allowed is not None:
        allowed = allowed[:n]
    return SamplingMetadata(
        temperature=temperature if not all_greedy else None,
        all_greedy=all_greedy,
        all_random=all_random,
        top_p=s.top_p[:n],
        top_k=s.top_k[:n],
        generators=dict(s.generators),
        max_num_logprobs=batch.max_num_logprobs,
        no_penalties=no_penalties,
        prompt_token_ids=prompt_token_ids,
        frequency_penalties=frequency,
        presence_penalties=presence,
        repetition_penalties=repetition,
        output_token_ids=output_token_ids,
        allowed_token_ids_mask=allowed,
        bad_words_token_ids=dict(s.bad_words_token_ids),
        logitsprocs=s.logitsprocs,
        committed_rows=list(range(n)),
    )


def _plain_batch_of_one(
    req, with_custom=True, disable_logprobs=False, output_tokens_per_step=1
):
    b = InputBatch(
        max_num_reqs=1,
        max_model_len=MAX_MODEL_LEN,
        vocab_size=VOCAB,
        block_sizes=[BLOCK],
        logitsprocs=_make_logitsprocs(1, with_custom=with_custom),
        disable_logprobs=disable_logprobs,
        output_tokens_per_step=output_tokens_per_step,
    )
    b.add_request(req)
    b.refresh_logitsprocs()
    return b


def test_worker_guard_neutralizes_logprobs_for_block_output():
    req = _make_req("block", [1], [], dict(temperature=0.0, logprobs=0))

    batch = _plain_batch_of_one(req, disable_logprobs=True)

    assert batch.max_num_logprobs is None


def test_worker_guard_clamps_max_tokens_for_block_output():
    leftover = MAX_MODEL_LEN - 1
    req = _make_req("block", [1], [], dict(temperature=0.0, max_tokens=leftover))

    _plain_batch_of_one(req, output_tokens_per_step=16)

    # prompt=1 tiles to 32; remaining 224 of 16-token canvases.
    assert req.sampling_params.max_tokens == 224


def test_worker_guard_preserves_max_tokens_that_already_fit():
    req = _make_req("block", [1], [], dict(temperature=0.0, max_tokens=16))

    _plain_batch_of_one(req, output_tokens_per_step=16)

    assert req.sampling_params.max_tokens == 16


def test_lane_batch_forwards_the_logprobs_guard():
    # Unreachable today (block models pin DP=1), but the lane constructor must
    # not silently drop the guard a future lane-capable block model relies on.
    batch = _lane_batch(num_lanes=1, per_lane=2, disable_logprobs=True)
    _add_to_lane(
        batch, _make_req("block", [1], [], dict(temperature=0.0, logprobs=0)), 0
    )

    assert batch.max_num_logprobs is None


def _feature_specs():
    # Heterogeneous greedy requests exercising every host sampling feature.
    return [
        dict(
            req_id="r0",
            prompt=[5, 1, 2],
            output=[5, 5, 7],
            sp=dict(temperature=0.0, presence_penalty=1.5),
        ),
        dict(
            req_id="r1",
            prompt=[9, 3],
            output=[],
            sp=dict(temperature=0.0, logit_bias={10: 80.0}),
        ),
        dict(
            req_id="r2",
            prompt=[2, 2, 2],
            output=[2, 2],
            sp=dict(temperature=0.0, repetition_penalty=2.0, frequency_penalty=1.0),
        ),
        dict(
            req_id="r3",
            prompt=[40],
            output=[],
            sp=dict(temperature=0.0, min_p=0.2, allowed_token_ids=[11, 12, 13]),
        ),
        dict(
            req_id="r4",
            prompt=[7, 8],
            output=[15],
            sp=dict(temperature=0.0, max_tokens=64, min_tokens=20),
        ),
        dict(req_id="r5", prompt=[33, 1], output=[], sp=dict(temperature=0.0)),
    ]


def test_merged_lane_sampling_equals_per_request():
    # Place 6 heterogeneous requests across 2 lanes of 4 (rows 0,1,2 and 4,5,6;
    # rows 3 and 7 are gaps), then sample the whole slot batch in one call.
    torch.manual_seed(1234)
    specs = _feature_specs()
    placement = [(0, "r0"), (0, "r1"), (0, "r2"), (1, "r3"), (1, "r4"), (1, "r5")]
    spec_by_id = {s["req_id"]: s for s in specs}

    batch = _lane_batch(num_lanes=2, per_lane=4)
    rows = {}
    for lane, rid in placement:
        s = spec_by_id[rid]
        rows[rid] = _add_to_lane(
            batch, _make_req(rid, s["prompt"], s["output"], s["sp"]), lane
        )
    batch.refresh_logitsprocs()

    n_slots = batch.max_num_reqs
    logits = torch.randn(n_slots, VOCAB)
    sampler = Sampler()

    merged = (
        sampler(
            logits=logits.clone(),
            sampling_metadata=batch.build_merged_sampling_metadata(),
        )
        .sampled_token_ids.reshape(-1)
        .tolist()
    )

    # Each live request's merged token must equal its batch-of-1 reference at
    # the same logits row.
    for rid, row in rows.items():
        s = spec_by_id[rid]
        ref_batch = _plain_batch_of_one(
            _make_req(rid, s["prompt"], s["output"], s["sp"])
        )
        ref = (
            sampler(
                logits=logits[row : row + 1].clone(),
                sampling_metadata=_ref_sampling_metadata(ref_batch, 1),
            )
            .sampled_token_ids.reshape(-1)
            .tolist()[0]
        )
        assert merged[row] == ref, f"{rid}@row{row}: merged={merged[row]} ref={ref}"


def test_merged_sampling_correct_after_free_and_reuse_same_step():
    # Free a min_p slot and reuse it in the SAME step. Without reconciling the
    # logitsproc remove+re-add, the reused request's min_p would be cleared and
    # it would sample differently from its reference.
    torch.manual_seed(7)
    batch = _lane_batch(num_lanes=1, per_lane=4, with_custom=False)
    a = _make_req("a", [1], [], dict(temperature=0.0, min_p=0.5))
    keep = _make_req("b", [2], [], dict(temperature=0.0, min_p=0.3))
    _add_to_lane(batch, a, 0)  # row 0
    _add_to_lane(batch, keep, 0)  # row 1
    batch.refresh_logitsprocs()

    # Same step: remove "a" (frees row 0), admit "c" (min_p) -> reuses row 0.
    batch.remove_request("a")
    c = _make_req("c", [3], [], dict(temperature=0.0, min_p=0.7))
    row_c = _add_to_lane(batch, c, 0)
    assert row_c == 0  # reused the freed gap
    batch.refresh_logitsprocs()

    logits = torch.randn(batch.max_num_reqs, VOCAB)
    sampler = Sampler()
    merged = (
        sampler(
            logits=logits.clone(),
            sampling_metadata=batch.build_merged_sampling_metadata(),
        )
        .sampled_token_ids.reshape(-1)
        .tolist()
    )

    for rid, row, sp in (
        ("c", 0, dict(temperature=0.0, min_p=0.7)),
        ("b", 1, dict(temperature=0.0, min_p=0.3)),
    ):
        ref_batch = _plain_batch_of_one(
            _make_req(rid, [int(rid != "b") + 2], [], sp), with_custom=False
        )
        ref = (
            sampler(
                logits=logits[row : row + 1].clone(),
                sampling_metadata=_ref_sampling_metadata(ref_batch, 1),
            )
            .sampled_token_ids.reshape(-1)
            .tolist()[0]
        )
        assert merged[row] == ref, f"{rid}@row{row}: merged={merged[row]} ref={ref}"


def test_max_num_logprobs_over_gappy_layout():
    b = _lane_batch(num_lanes=2, per_lane=4, with_custom=False)
    assert b.max_num_logprobs is None  # empty
    _add_to_lane(b, _make_req("a", [1], [], dict(temperature=0.0)), 0)
    assert b.max_num_logprobs is None  # no logprobs requested
    _add_to_lane(b, _make_req("b", [1], [], dict(temperature=0.0, logprobs=5)), 1)
    assert b.max_num_logprobs == 5  # found despite the gappy (row 0 + row 4) layout
    # The speculative input reads the SCHEDULED rows only: a step that
    # schedules the greedy row 0 while row 4 (logprobs) sits in its prefill
    # carries no logprob request, so an argmax_ids verify is not refused.
    assert b.max_num_logprobs_for_rows([0]) is None
    assert b.max_num_logprobs_for_rows([4]) == 5
    assert b.max_num_logprobs_for_rows([0, 4]) == 5
    assert b.max_num_logprobs_for_rows([]) is None


def test_merged_sampling_metadata_filters_generators_to_scheduled_rows():
    b = _lane_batch(num_lanes=2, per_lane=4, with_custom=False)
    row0 = _add_to_lane(b, _make_req("a", [1], [], dict(temperature=0.7), seed=11), 0)
    row4 = _add_to_lane(b, _make_req("b", [1], [], dict(temperature=0.7), seed=22), 1)
    assert (row0, row4) == (0, 4)

    metadata = b.build_merged_sampling_metadata(scheduled_rows=[row4])

    assert set(metadata.generators) == {row4}
    assert metadata.generators[row4] is b.sampling.generators[row4]


def test_merged_sampling_metadata_clones_intermediate_generators():
    # A scheduled intermediate-prefill row must keep its slot in the sampler's
    # fixed layout without spending one of the request's RNG draws.
    b = _lane_batch(num_lanes=1, per_lane=1, with_custom=False)
    row = _add_to_lane(b, _make_req("a", [1], [], dict(temperature=0.7), seed=11), 0)
    generator = b.sampling.generators[row]
    before = generator.get_state().clone()

    metadata = b.build_merged_sampling_metadata(
        scheduled_rows=[row], non_sampling_rows=[row]
    )

    assert metadata.generators[row] is not generator
    assert torch.equal(metadata.generators[row].get_state(), before)
    Sampler()(torch.randn(1, VOCAB), metadata)
    assert torch.equal(generator.get_state(), before)


def test_scheduled_seeded_row_isolated_from_unscheduled_random_row():
    """A scheduled seeded request samples identically whether or not an
    unscheduled (slot-occupying, not in ``scheduled_rows``) random request
    shares the merged batch, and the unscheduled request's RNG is not advanced.

    Guards the concern that filtering generators to the scheduled rows makes
    ``len(generators) != batch_size``, so the sampler takes the global
    ``exponential_`` path over every row. That is safe here because the merged
    batch is ALWAYS the full, constant-size slot grid (decode = full logits,
    prefill = scattered onto the full grid), so each row's randomness is
    independent and seeded rows are overwritten by their own filtered generator
    -- an unscheduled row can neither change the global RNG draw count nor
    another row's value.
    """
    torch.manual_seed(99)
    seed = 4321
    sampler = Sampler()

    # Reference: the seeded request sampled alone (batch of 1).
    ref_batch = _plain_batch_of_one(
        _make_req("a", [1], [], dict(temperature=0.8, top_k=5), seed=seed),
        with_custom=False,
    )
    logits_a = torch.randn(1, VOCAB)
    ref = (
        sampler(
            logits=logits_a.clone(),
            sampling_metadata=_ref_sampling_metadata(ref_batch, 1),
        )
        .sampled_token_ids.reshape(-1)
        .tolist()[0]
    )

    # Lane: seeded "a" at row 0 (scheduled) + unscheduled random "b" at row 4.
    b = _lane_batch(num_lanes=2, per_lane=4, with_custom=False)
    row_a = _add_to_lane(
        b, _make_req("a", [1], [], dict(temperature=0.8, top_k=5), seed=seed), 0
    )
    row_b = _add_to_lane(b, _make_req("b", [2], [], dict(temperature=0.9), seed=777), 1)
    b.refresh_logitsprocs()
    assert (row_a, row_b) == (0, 4)

    logits = torch.randn(b.max_num_reqs, VOCAB)
    logits[row_a] = logits_a[0]  # same logits row as the reference

    gen_b_before = b.sampling.generators[row_b].get_state().clone()
    merged = (
        sampler(
            logits=logits.clone(),
            sampling_metadata=b.build_merged_sampling_metadata(scheduled_rows=[row_a]),
        )
        .sampled_token_ids.reshape(-1)
        .tolist()
    )

    # The scheduled seeded request matches its batch-of-1 reference: neither the
    # unscheduled row nor the global exponential draw perturbs it.
    assert merged[row_a] == ref
    # The unscheduled request's generator was not advanced (it is excluded).
    assert torch.equal(b.sampling.generators[row_b].get_state(), gen_b_before)


# --------------------------------------------------------------------------
# Runner lane-mode selection (which persistent batch initialize_kv_cache builds)
# --------------------------------------------------------------------------


def _runner_with(data_parallel_size, tt_data_parallel_size):
    from vllm_tt_plugin.model_runner import TTModelRunner

    r = TTModelRunner.__new__(TTModelRunner)
    r.parallel_config = SimpleNamespace(data_parallel_size=data_parallel_size)
    r.tt_data_parallel_size = tt_data_parallel_size
    return r


def test_runner_is_lane_mode_property():
    # Lane mode: vLLM sees one engine (data_parallel_size == 1) but the TT
    # backend runs >1 in-process lane -> build a TTLaneInputBatch.
    assert _runner_with(data_parallel_size=1, tt_data_parallel_size=4)._is_lane_mode
    # Non-DP: one engine, one lane -> plain InputBatch.
    assert not _runner_with(data_parallel_size=1, tt_data_parallel_size=1)._is_lane_mode
    # Standard multi-process DP: each rank is its own engine -> plain InputBatch.
    assert not _runner_with(data_parallel_size=4, tt_data_parallel_size=4)._is_lane_mode


def _lane_routing_runner(
    batch: TTLaneInputBatch, *requests: CachedRequestState
) -> SimpleNamespace:
    """Use the real routing decision on a two-lane, four-device host fixture."""
    runner = _without_speculation(
        SimpleNamespace(
            input_batch=batch,
            sample_on_device_mode="all",
            seeded_sampling_policy="host",
            num_devices=4,
            tt_data_parallel_size=2,
            model=SimpleNamespace(
                model_capabilities={
                    "supports_sample_on_device": True,
                    "max_device_top_k": 32,
                    "supports_device_penalties": False,
                }
            ),
            model_config=SimpleNamespace(is_multimodal_model=False),
            max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK,
            _decode_layout_changed_since_last_decode=False,
            _output_tokens_per_step=1,
            _block_tables_per_layer=lambda _: None,
            requests={r.req_id: r for r in requests},
            supports_prefill_next_token_ids=False,
        )
    )
    runner.check_perform_device_sampling = MethodType(
        TTModelRunner.check_perform_device_sampling, runner
    )
    return runner


@pytest.mark.parametrize(
    "controls",
    [
        pytest.param(dict(seed=0), id="seed"),
        pytest.param(dict(presence_penalty=1.0), id="presence"),
        pytest.param(dict(frequency_penalty=1.0), id="frequency"),
        pytest.param(dict(repetition_penalty=1.1), id="repetition"),
        pytest.param(dict(allowed_token_ids=[7]), id="allowed"),
        pytest.param(dict(_bad_words_token_ids=[[1, 2]]), id="bad-words"),
        pytest.param(dict(min_p=0.1), id="min-p"),
        pytest.param(dict(min_tokens=2, stop_token_ids=[5]), id="min-tokens"),
        pytest.param(dict(logit_bias={2: 1}), id="bias"),
        pytest.param(dict(logprobs=0), id="sampled-score"),
        pytest.param(dict(logprobs=3), id="top-scores"),
        pytest.param(dict(logprob_token_ids=[3]), id="named-score"),
    ],
)
def test_lane_prefill_selects_controls_by_slot(controls: dict[str, object]) -> None:
    """Only submitted rows determine sampling, penalty uploads and score requests."""
    batch = _lane_batch(num_lanes=2, per_lane=2, with_custom=False)
    prompt = _make_req("prompt", [1, 2], [], dict(top_k=20))
    other = _make_req("other", [3, 4], [], dict(top_k=20, **controls))
    for row, request in ((0, other), (3, prompt)):
        request.num_computed_tokens = 0
        batch.add_request_to_row(request, row)
    batch.refresh_logitsprocs()
    runner = _lane_routing_runner(batch, prompt, other)
    output = _step_output()
    output.num_scheduled_tokens = {"prompt": 2}
    output.total_num_scheduled_tokens = 2
    plan = _plan({"prompt": 3}, num_lanes=2)
    first = batch.build_model_input(runner, output, plan)
    assert first.perform_device_sampling
    assert first.prompt_tokens is None and first.output_tokens is None
    assert first.max_num_logprobs == [None]
    metadata = batch.build_merged_sampling_metadata([3])
    assert metadata.max_num_logprobs is None
    assert metadata.logprob_token_ids is None

    output.num_scheduled_tokens["other"] = 2
    output.total_num_scheduled_tokens = 4
    plan = _plan({"prompt": 3, "other": 0}, num_lanes=2)
    both = batch.build_model_input(runner, output, plan)
    assert not both.perform_device_sampling
    assert both.max_num_logprobs == [controls.get("logprobs")]

    batch.remove_request("other")
    batch.add_request_to_row(_make_req("new", [5], [], dict(top_k=20)), 0)
    batch.refresh_logitsprocs()
    assert runner.check_perform_device_sampling(False, False, sampling_rows=[0, 3])


@pytest.mark.parametrize("bounded", [False, True])
def test_lane_prefill_omits_idle_min_p(
    monkeypatch: pytest.MonkeyPatch, bounded: bool
) -> None:
    """Keep the original adapter fields when only an idle slot has min_p."""
    monkeypatch.setattr(input_batch_module, "_metal_sampling_fields", {"min_p"})
    batch = _lane_batch(num_lanes=2, per_lane=2, with_custom=False)
    idle = _make_req("idle", [1], [2], dict(top_k=32, min_p=0.05))
    prompt = _make_req("prompt", [3, 4], [], dict(top_k=32))
    prompt.num_computed_tokens = 0
    batch.add_request_to_row(idle, 0)
    batch.add_request_to_row(prompt, 3)
    batch.refresh_logitsprocs()
    runner = _lane_routing_runner(batch, prompt, idle)
    if not bounded:
        del runner.model.model_capabilities["max_device_top_k"]
    output = _step_output()
    output.num_scheduled_tokens = {"prompt": 2}
    output.total_num_scheduled_tokens = 2
    inputs = batch.build_model_input(runner, output, _plan({"prompt": 3}, num_lanes=2))
    assert inputs.perform_device_sampling
    assert type(inputs.tt_sampling_params) is TTSamplingParams
    assert batch.slot_sampling_params([0]).min_p.tolist() == pytest.approx([0.05])


@pytest.mark.parametrize("scores, expected", [(32, True), (33, False), (-1, False)])
def test_lane_score_width_is_independent_of_sampling_k(
    scores: int, expected: bool
) -> None:
    """The device can report 32 scores even when sampling five candidates."""
    batch = _lane_batch(num_lanes=2, per_lane=2, with_custom=False)
    prompt = _make_req("prompt", [1], [], dict(top_k=5, logprobs=scores))
    other = _make_req("other", [2], [], dict(top_k=5, logprobs=33))
    batch.add_request_to_row(prompt, 3)
    batch.add_request_to_row(other, 0)
    runner = _lane_routing_runner(batch, prompt, other)
    runner.num_devices = 16
    runner.supports_topk_logprobs = True
    assert (
        runner.check_perform_device_sampling(False, False, sampling_rows=[3])
        is expected
    )
    assert not runner.check_perform_device_sampling(True, False)


def test_lane_prefill_zero_logprobs_with_idle_top_scores() -> None:
    """Eight devices can return a sampled token score without top-N support."""
    batch = _lane_batch(num_lanes=2, per_lane=2, with_custom=False)
    prompt = _make_req("prompt", [1], [], dict(top_k=20, logprobs=0))
    other = _make_req("other", [2], [], dict(top_k=20, logprobs=3))
    batch.add_request_to_row(prompt, 3)
    batch.add_request_to_row(other, 0)
    batch.refresh_logitsprocs()
    runner = _lane_routing_runner(batch, prompt, other)
    runner.num_devices = 16
    runner.supports_topk_logprobs = False
    assert runner.check_perform_device_sampling(False, False, sampling_rows=[3])
    assert batch.build_merged_sampling_metadata([3]).max_num_logprobs == 0
    assert not runner.check_perform_device_sampling(False, False, sampling_rows=[0, 3])


def test_lane_prefill_custom_processor_is_launch_wide() -> None:
    """A custom processor may affect any request in any lane."""
    batch = _lane_batch(num_lanes=2, per_lane=2)
    prompt = _make_req("prompt", [1], [], dict(top_k=20))
    other = _make_req("other", [2], [], dict(top_k=20))
    batch.add_request_to_row(prompt, 3)
    batch.add_request_to_row(other, 0)
    batch.refresh_logitsprocs()
    runner = _lane_routing_runner(batch, prompt, other)
    assert not runner.check_perform_device_sampling(False, False, sampling_rows=[3])


@pytest.mark.parametrize("scheduled_top_k", [20, 64])
@pytest.mark.parametrize("is_decode", [False, True])
def test_lane_top_k_uses_rows_in_submitted_step(
    scheduled_top_k: int, is_decode: bool
) -> None:
    """Prefill samples scheduled rows, but merged decode samples occupied rows."""
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_tt_plugin.lane_scheduler import TTStepPlan

    batch = _lane_batch(num_lanes=2, per_lane=2, with_custom=False)
    prompt = _make_req(
        "prompt", [1, 2, 3], [], dict(temperature=0.7, top_k=scheduled_top_k)
    )
    waiting = _make_req("waiting", [4, 5], [6], dict(temperature=0.7, top_k=64))
    prompt.num_computed_tokens = 2 if is_decode else 0
    row = _add_to_lane(batch, prompt, lane=0)
    _add_to_lane(batch, waiting, lane=1)
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {"prompt": 1 if is_decode else 3}
    output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
    plan = TTStepPlan(
        is_decode=is_decode,
        capacity=4,
        scheduled_req_ids=("prompt",),
        scheduled_rows=(row,),
        input_rows=tuple(range(4)) if is_decode else (row,),
        req_id_to_row={"prompt": row},
        batch_size_per_dp=(1, 1) if is_decode else (1, 0),
        prefill_empty_slots=None if is_decode else (row,),
    )
    runner = _lane_routing_runner(batch, prompt, waiting)
    result = batch.build_model_input(runner, output, plan)
    # Prefill submits only the selected row; merged decode submits every
    # occupied slot, including the waiting top-k 64 request in the other lane.
    assert result.perform_device_sampling is (not is_decode and scheduled_top_k <= 32)
    if not is_decode:
        assert result.input_tokens.tolist() == [[1, 2, 3]]


@pytest.mark.parametrize(
    "is_decode,precompacted", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("features", ["unrestricted", "filters", "penalties"])
def test_compact_host_sampling_matches_full_slots_and_preserves_rng(
    is_decode, precompacted, features
):
    batch = _lane_batch(num_lanes=4, per_lane=4, with_custom=False)
    params = dict(temperature=0.8, logprobs=3)
    if features == "filters":
        params.update(top_k=7, top_p=0.8)
    elif features == "penalties":
        params.update(
            presence_penalty=0.3,
            frequency_penalty=0.2,
            repetition_penalty=1.1,
            allowed_token_ids=list(range(2, 50)),
        )
    batch.add_request_to_row(_make_req("a", [2, 3], [4, 4], params, seed=42), 7)
    batch.add_request_to_row(_make_req("b", [5, 6], [7], params, seed=55), 12)
    batch.add_request_to_row(_make_req("idle", [8], [], params, seed=66), 0)
    if features == "penalties":
        batch.sampling.bad_words_token_ids[7] = [[9], [4, 10]]
    batch.refresh_logitsprocs()
    rows = [12, 7]
    intermediate = [] if is_decode else [12]
    sampler = Sampler()
    torch.manual_seed(1729)
    output = torch.randn(16 if is_decode else 2, VOCAB)
    full_logits = batch._host_logits(output.clone(), rows, is_decode, 16)
    before = {
        i: gen.get_state().clone() for i, gen in batch.sampling.generators.items()
    }
    reference = sampler(
        logits=full_logits.clone(),
        sampling_metadata=batch.build_merged_sampling_metadata(rows, intermediate),
    )
    expected_rng = {
        i: gen.get_state().clone() for i, gen in batch.sampling.generators.items()
    }
    expected_logprobs = batch._host_logprobs(reference.logprobs_tensors, rows)
    for i, state in before.items():
        batch.sampling.generators[i].set_state(state)
    seen = []

    def capture(*, logits, sampling_metadata):
        seen.append(logits.shape[0])
        return sampler(logits=logits, sampling_metadata=sampling_metadata)

    model_input = SimpleNamespace(
        perform_device_sampling=False,
        grammar_bitmask=[None],
        intermediate_prefill_mask=torch.tensor([True, False])
        if not is_decode
        else None,
    )
    from vllm_tt_plugin.model_input import TTCompactedHostLogits

    decoded = (
        TTCompactedHostLogits(output[rows].clone(), tuple(rows))
        if precompacted
        else output.clone()
    )
    sampled, logprobs = batch.extract_output(
        _host_runner(capture),
        decoded,
        None,
        model_input,
        rows,
        is_decode,
    )
    assert seen == [2]
    torch.testing.assert_close(
        sampled.reshape(-1), reference.sampled_token_ids.reshape(-1)[rows]
    )
    torch.testing.assert_close(
        torch.as_tensor(logprobs.logprob_token_ids),
        torch.as_tensor(expected_logprobs.logprob_token_ids),
    )
    torch.testing.assert_close(
        torch.tensor(logprobs.logprobs), torch.tensor(expected_logprobs.logprobs)
    )
    torch.testing.assert_close(
        torch.as_tensor(logprobs.sampled_token_ranks),
        torch.as_tensor(expected_logprobs.sampled_token_ranks),
    )
    for i, state in expected_rng.items():
        assert torch.equal(batch.sampling.generators[i].get_state(), state)
    assert torch.equal(before[0], expected_rng[0])
    if not is_decode:
        assert torch.equal(before[12], expected_rng[12])


@pytest.mark.parametrize(
    "custom,sp",
    [
        (True, {}),
        (False, {"min_p": 0.1}),
        (False, {"logit_bias": {3: 1.0}}),
        (False, {"min_tokens": 3, "stop_token_ids": [4]}),
    ],
)
def test_compact_host_sampling_keeps_stateful_processors_on_slot_rows(custom, sp):
    batch = _lane_batch(num_lanes=2, per_lane=4, with_custom=custom)
    batch.add_request_to_row(
        _make_req("a", [1], [], dict(temperature=1.0, **sp), seed=42), 6
    )
    batch.refresh_logitsprocs()
    seen = []
    sampler = Sampler()

    def capture(*, logits, sampling_metadata):
        seen.append(logits.shape[0])
        return sampler(logits=logits, sampling_metadata=sampling_metadata)

    inp = SimpleNamespace(
        perform_device_sampling=False,
        grammar_bitmask=[None],
        intermediate_prefill_mask=None,
    )
    batch.extract_output(
        _host_runner(capture),
        torch.randn(8, VOCAB),
        None,
        inp,
        [6],
        True,
    )
    assert seen == [8]


def test_compact_metadata_omits_only_noop_filters():
    batch = _lane_batch(num_lanes=2, per_lane=4, with_custom=False)
    batch.add_request_to_row(_make_req("a", [1], [], dict(temperature=1.0), seed=42), 6)
    metadata = batch.build_merged_sampling_metadata([6], compact=True)
    assert metadata.top_k is None and metadata.top_p is None
    assert set(metadata.generators) == {0}
    batch.sampling.top_p[6] = 0.9
    batch.sampling.top_k[6] = 5
    metadata = batch.build_merged_sampling_metadata([6], compact=True)
    assert metadata.top_k.tolist() == [5]
    torch.testing.assert_close(metadata.top_p, torch.tensor([0.9]))


@pytest.mark.parametrize("mode", ["raw_logprobs", "processed_logprobs"])
def test_compact_mixed_greedy_random_preserves_logprobs(mode):
    batch = _lane_batch(num_lanes=2, per_lane=4, with_custom=False)
    batch.add_request_to_row(
        _make_req("greedy", [1], [], dict(temperature=0.0, top_k=1, logprobs=3)), 6
    )
    batch.add_request_to_row(
        _make_req("random", [2], [], dict(temperature=1.0, logprobs=3), seed=42), 1
    )
    batch.refresh_logitsprocs()
    sampler = Sampler(logprobs_mode=mode)
    logits = torch.randn(8, VOCAB)
    rows = [6, 1]
    state = batch.sampling.generators[1].get_state().clone()
    reference = sampler(
        logits=logits.clone(),
        sampling_metadata=batch.build_merged_sampling_metadata(rows),
    )
    batch.sampling.generators[1].set_state(state)
    compact = sampler(
        logits=logits[rows].clone(),
        sampling_metadata=batch.build_merged_sampling_metadata(rows, compact=True),
    )
    torch.testing.assert_close(
        compact.sampled_token_ids, reference.sampled_token_ids[rows]
    )
    torch.testing.assert_close(
        compact.logprobs_tensors.logprobs, reference.logprobs_tensors.logprobs[rows]
    )
    torch.testing.assert_close(
        compact.logprobs_tensors.logprob_token_ids,
        reference.logprobs_tensors.logprob_token_ids[rows],
    )
