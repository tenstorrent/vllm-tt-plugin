# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from itertools import count
from types import SimpleNamespace

import pytest
from vllm.config import VllmConfig
from vllm.config.aux_output import AuxOutputConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.test_block_scheduler import _request, _runner_output
from tests.test_block_scheduler import _scheduler as _real_scheduler
from vllm_tt_plugin.scheduler import (
    TTDecodeInterleavePolicy,
    TTScheduler,
    TTSchedulingMode,
)

_running_ids = count()


def _running(is_prefill_chunk=False):
    """A stand-in for a running request, seen only through the fields TT reads."""
    return SimpleNamespace(
        request_id=f"running-{next(_running_ids)}", is_prefill_chunk=is_prefill_chunk
    )


def _scheduler(
    *, running=(), waiting=0, kv_holding_waiting=0, async_kv_waiting=0, mode
):
    scheduler = TTScheduler.__new__(TTScheduler)
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.waiting = create_request_queue(scheduler.policy)
    for _ in range(waiting):
        scheduler.waiting.add_request(
            SimpleNamespace(
                status=RequestStatus.WAITING,
                num_output_placeholders=0,
            )
        )
    scheduler.kv_holding_waiting = create_request_queue(scheduler.policy)
    for _ in range(kv_holding_waiting):
        scheduler.kv_holding_waiting.add_request(object())
    scheduler.async_kv_waiting = create_request_queue(scheduler.policy)
    for _ in range(async_kv_waiting):
        scheduler.async_kv_waiting.add_request(object())
    scheduler.running = list(running)
    scheduler.max_num_running_reqs = 8
    scheduler.max_num_active_reqs = 8
    scheduler.finished_req_ids = set()
    scheduler.reset_preempted_req_ids = set()
    scheduler._forced_mode = mode
    # Production defaults; the decode-interleave cadence itself is covered in
    # tests/test_decode_interleave.py.
    scheduler._decode_interleave = TTDecodeInterleavePolicy(
        SimpleNamespace(additional_config={})
    )
    return scheduler


def test_forced_prefill_does_not_fallback_to_decode_per_lane(monkeypatch):
    scheduler = _scheduler(
        running=[_running()], waiting=1, mode=TTSchedulingMode.PREFILL_ONLY
    )

    monkeypatch.setattr(scheduler, "_schedule_prefill_only", SchedulerOutput.make_empty)

    def fail_local_decode_fallback():
        raise AssertionError("forced prefill must remain coordinated across lanes")

    monkeypatch.setattr(scheduler, "_schedule_decode_only", fail_local_decode_fallback)

    output = scheduler.schedule()

    assert output.total_num_scheduled_tokens == 0


@pytest.mark.parametrize("prefill_preemptions", [None, {"preempted"}])
def test_decode_fallback_preserves_cleanup_from_both_outputs(
    monkeypatch, prefill_preemptions
):
    scheduler = _scheduler(
        running=[_running()], waiting=1, mode=TTSchedulingMode.DEFAULT
    )
    prefill = SchedulerOutput.make_empty()
    prefill.finished_req_ids = {"finished"}
    prefill.preempted_req_ids = prefill_preemptions
    prefill.free_encoder_mm_hashes = ["image-prefill"]

    def decode_pass():
        # Like the base scheduler, report the IDs pending on the scheduler.
        decode = SchedulerOutput.make_empty()
        decode.num_scheduled_tokens = {"running": 1}
        decode.total_num_scheduled_tokens = 1
        decode.finished_req_ids = scheduler.finished_req_ids
        decode.preempted_req_ids = scheduler.reset_preempted_req_ids
        decode.free_encoder_mm_hashes = ["image-decode"]
        return decode

    monkeypatch.setattr(scheduler, "_schedule_prefill_only", lambda: prefill)
    monkeypatch.setattr(scheduler, "_schedule_decode_only", decode_pass)

    result = scheduler.schedule()

    assert result.num_scheduled_tokens == {"running": 1}
    assert result.finished_req_ids == {"finished"}
    assert result.preempted_req_ids == (prefill_preemptions or set())
    assert result.free_encoder_mm_hashes == ["image-prefill", "image-decode"]


def test_forced_decode_hides_and_restores_kv_holding_waiting(monkeypatch):
    scheduler = _scheduler(
        running=[_running()],
        kv_holding_waiting=1,
        async_kv_waiting=1,
        mode=TTSchedulingMode.DECODE_ONLY,
    )

    saved_waiting = scheduler.waiting
    saved_kv_holding_waiting = scheduler.kv_holding_waiting
    saved_async_kv_waiting = scheduler.async_kv_waiting
    kv_holding_request = scheduler.kv_holding_waiting.peek_request()
    async_kv_request = scheduler.async_kv_waiting.peek_request()
    visible_queues = []

    def fake_base_schedule(self, throttle_prefills=False):
        visible_queues.append(
            (
                bool(self.waiting),
                bool(self.kv_holding_waiting),
                bool(self.async_kv_waiting),
            )
        )
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert visible_queues == [(False, False, False)]
    assert scheduler.waiting is saved_waiting
    assert scheduler.kv_holding_waiting is saved_kv_holding_waiting
    assert scheduler.async_kv_waiting is saved_async_kv_waiting
    assert scheduler.kv_holding_waiting.peek_request() is kv_holding_request
    assert scheduler.async_kv_waiting.peek_request() is async_kv_request


def test_running_continuation_alone_still_schedules_prefill(monkeypatch):
    # Nothing waiting; the only work is a partial prefill in `running`. Only a
    # prefill step can advance it, so DEFAULT mode must not pick decode.
    scheduler = _scheduler(
        running=[_running(is_prefill_chunk=True)], mode=TTSchedulingMode.DEFAULT
    )

    calls = []
    monkeypatch.setattr(
        scheduler,
        "_schedule_prefill_only",
        lambda: calls.append("prefill") or SchedulerOutput.make_empty(),
    )

    def fail_decode_fallback():
        raise AssertionError("a decode step cannot advance a partial prefill")

    monkeypatch.setattr(scheduler, "_schedule_decode_only", fail_decode_fallback)

    scheduler.schedule()

    assert calls == ["prefill"]


def test_prefill_only_hides_decodes_but_keeps_continuations(monkeypatch):
    continuation = _running(is_prefill_chunk=True)
    decode = _running()
    scheduler = _scheduler(
        running=[decode, continuation], waiting=1, mode=TTSchedulingMode.PREFILL_ONLY
    )
    seen = {}

    def fake_base_schedule(self, throttle_prefills=False):
        seen["running"] = list(self.running)
        seen["max_num_running_reqs"] = self.max_num_running_reqs
        seen["max_num_active_reqs"] = self.max_num_active_reqs
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert seen["running"] == [continuation]
    # One slot is held by the hidden decode, so the waiting loop sees 8 - 1.
    assert seen["max_num_running_reqs"] == 7
    assert seen["max_num_active_reqs"] == 7
    # Restored: the hidden decodes are appended back after the base pass.
    assert scheduler.running == [continuation, decode]
    assert scheduler.max_num_running_reqs == 8
    assert scheduler.max_num_active_reqs == 8


def test_a_scheduler_that_needs_auxiliary_outputs_refuses_to_start(monkeypatch):
    # vLLM admits --enable-return-routed-experts for MoE models with prefix
    # caching, and its update_from_output then asserts an auxiliary output for
    # every request that emits tokens; the TT model runner produces none. The
    # local test model is dense, so skip the MoE admission check.
    monkeypatch.setattr(
        VllmConfig, "_verify_aux_output_compatibility", lambda self: None
    )
    monkeypatch.setattr(AuxOutputConfig, "enabled", property(lambda self: True))

    with pytest.raises(ValueError, match="auxiliary model outputs"):
        _real_scheduler(output_width=1)


def _real_scheduler_with_running_decode() -> TTScheduler:
    """A real two-slot scheduler whose request ``A`` has finished prefill."""
    scheduler = _real_scheduler(output_width=1, max_num_seqs=2)
    scheduler.add_request(_request(4, request_id="A"))
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, _runner_output(prefill, [7]))
    return scheduler


def test_prefill_admission_counts_the_running_decodes_it_hides():
    # A running decode holds one of the two slots. The prefill pass hides it
    # from the base scheduler, so the base waiting loop must still stop after
    # one newcomer; admitting both overflows the runner's persistent batch.
    scheduler = _real_scheduler_with_running_decode()
    scheduler.add_request(_request(4, request_id="B"))
    scheduler.add_request(_request(4, request_id="C"))

    step = scheduler.schedule()

    assert set(step.num_scheduled_tokens) == {"B"}
    assert {request.request_id for request in scheduler.running} == {"A", "B"}
    assert [request.request_id for request in scheduler.waiting] == ["C"]


def _hold_in_kv_holding_waiting(scheduler: TTScheduler, request_id: str):
    """Queue a request where the base scheduler keeps one that holds KV."""
    request = _request(4, request_id=request_id)
    scheduler.add_request(request)
    scheduler.waiting.remove_request(request)
    scheduler.kv_holding_waiting.add_request(request)
    return request


def test_a_kv_holding_request_is_pending_prefill_work():
    # The base scheduler admits from kv_holding_waiting before waiting, so a
    # request there needs a prefill step even when waiting is empty.
    scheduler = _real_scheduler_with_running_decode()
    _hold_in_kv_holding_waiting(scheduler, "B")

    step = scheduler.schedule()

    assert set(step.num_scheduled_tokens) == {"B"}


def test_decode_step_does_not_admit_a_kv_holding_request():
    scheduler = _real_scheduler_with_running_decode()
    held = _hold_in_kv_holding_waiting(scheduler, "B")
    scheduler.set_forced_mode(TTSchedulingMode.DECODE_ONLY)

    step = scheduler.schedule()

    assert set(step.num_scheduled_tokens) == {"A"}
    assert list(scheduler.kv_holding_waiting) == [held]


def test_decode_only_hides_continuations_and_restores_them(monkeypatch):
    continuation = _running(is_prefill_chunk=True)
    decode = _running()
    scheduler = _scheduler(
        running=[decode, continuation], mode=TTSchedulingMode.DECODE_ONLY
    )
    seen = {}

    def fake_base_schedule(self, throttle_prefills=False):
        seen["running"] = list(self.running)
        return SchedulerOutput.make_empty()

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_base_schedule)

    scheduler.schedule()

    assert seen["running"] == [decode]
    assert scheduler.running == [decode, continuation]


class _CacheMissAsyncKVConnector(KVConnectorBase_V1):
    """Minimal ``KVConnectorBase_V1`` reporting a 0-token external cache miss.

    Inherits ``KVConnectorBase_V1.may_load_async`` directly so requests with
    ``kv_transfer_params={"do_remote_prefill": True}`` enter
    ``Scheduler.async_kv_waiting`` via the real upstream contract.
    """

    def __init__(self) -> None:
        pass

    def start_load_kv(self, forward_context, **kwargs) -> None:
        return

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name: str, kv_layer, attn_metadata, **kwargs) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int):
        return

    def build_connector_meta(self, scheduler_output):
        return None


def _async_kv_scheduler() -> TTScheduler:
    """Real async two-slot ``TTScheduler`` with ``async_kv_waiting`` enabled."""
    scheduler = _real_scheduler(
        output_width=1, max_num_seqs=2, async_scheduling=True, num_blocks=16
    )
    scheduler.scheduler_config.max_num_inflight_kv_loads = 2
    scheduler.connector = _CacheMissAsyncKVConnector()
    return scheduler


def _remote_prefill_request(request_id: str, max_tokens: int = 3):
    request = _request(max_tokens, request_id=request_id, prompt_length=32)
    request.kv_transfer_params = {"do_remote_prefill": True}
    return request


def _batch_output(scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
    req_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[7] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict=dict.fromkeys(req_ids, None),
        pooler_output=[],
    )


def _drive_to_completion(
    scheduler: TTScheduler,
    in_flight: list[SchedulerOutput],
    *,
    max_steps: int = 20,
) -> list[dict[str, int]]:
    """Run an async batch-queue loop until every request finishes.

    Returns the per-step ``num_scheduled_tokens`` history and asserts that no
    step ever mixes a 32-token prefill with a 1-token decode.
    """
    history: list[dict[str, int]] = []
    for _ in range(max_steps):
        if not scheduler.has_unfinished_requests() and not in_flight:
            break
        step = scheduler.schedule()
        if step.num_scheduled_tokens:
            history.append(dict(step.num_scheduled_tokens))
            # TT invariant: no step mixes prefill (32) and decode (1).
            assert len(set(step.num_scheduled_tokens.values())) == 1, (
                f"mixed prefill and decode in one step: {step.num_scheduled_tokens}"
            )
            in_flight.append(step)
        if len(in_flight) == 2 or (
            in_flight
            and (step.total_num_scheduled_tokens == 0 or not scheduler.running)
        ):
            completed = in_flight.pop(0)
            scheduler.update_from_output(completed, _batch_output(completed))
    assert not in_flight
    return history


def test_async_kv_waiting_request_survives_release_step_and_completes():
    """A remote-prefill request queued in ``async_kv_waiting`` while a prefill
    result is outstanding must stay in ``async_kv_waiting`` across the release
    step rather than being scheduled into the temporary ``running`` list and
    dropped on restore."""
    scheduler = _async_kv_scheduler()
    req_a = _request(3, request_id="A", prompt_length=32)
    scheduler.add_request(req_a)

    step_a = scheduler.schedule()
    assert step_a.num_scheduled_tokens == {"A": 32}
    assert scheduler.running == [req_a]

    req_b = _remote_prefill_request("B", max_tokens=3)
    scheduler.add_request(req_b)
    assert list(scheduler.async_kv_waiting) == [req_b]
    assert not scheduler.waiting

    # A's prefill result is still outstanding, so schedule() must emit an empty
    # release step and leave B intact in async_kv_waiting.
    release = scheduler.schedule()
    assert release.total_num_scheduled_tokens == 0
    assert list(scheduler.async_kv_waiting) == [req_b]
    assert scheduler.running == [req_a]
    assert req_b.status == RequestStatus.WAITING

    # Commit A's prefill; B is now admitted alone as a prefill step and both
    # requests finish cleanly with all queues drained.
    scheduler.update_from_output(step_a, _batch_output(step_a))
    step_b = scheduler.schedule()
    assert step_b.num_scheduled_tokens == {"B": 32}
    assert not scheduler.async_kv_waiting
    assert {r.request_id for r in scheduler.running} == {"A", "B"}

    _drive_to_completion(scheduler, [step_b])
    assert not scheduler.has_unfinished_requests()
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.kv_holding_waiting
    assert not scheduler.async_kv_waiting
    assert req_a.is_finished() and req_a.num_output_tokens == 3
    assert req_b.is_finished() and req_b.num_output_tokens == 3


def test_async_kv_waiting_request_stays_isolated_from_decode_and_completes():
    """A remote-prefill request in ``async_kv_waiting`` counts as pending
    prefill work and stays hidden during decode-only steps so it never mixes
    with a running decode."""
    scheduler = _async_kv_scheduler()
    req_a = _request(3, request_id="A", prompt_length=32)
    scheduler.add_request(req_a)
    prefill_a = scheduler.schedule()
    scheduler.update_from_output(prefill_a, _batch_output(prefill_a))

    req_b = _remote_prefill_request("B", max_tokens=3)
    scheduler.add_request(req_b)
    assert list(scheduler.async_kv_waiting) == [req_b]
    assert scheduler._has_pending_prefill()

    # Forced decode-only must hide async_kv_waiting and schedule only A's decode.
    scheduler.set_forced_mode(TTSchedulingMode.DECODE_ONLY)
    decode_only = scheduler.schedule()
    assert decode_only.num_scheduled_tokens == {"A": 1}
    assert list(scheduler.async_kv_waiting) == [req_b]

    # Commit A's decode and return to DEFAULT mode: B's prefill runs alone
    # without mixing A's decode, and both requests finish cleanly.
    scheduler.update_from_output(decode_only, _batch_output(decode_only))
    scheduler.set_forced_mode(TTSchedulingMode.DEFAULT)
    prefill_b = scheduler.schedule()
    assert prefill_b.num_scheduled_tokens == {"B": 32}
    assert not scheduler.async_kv_waiting
    assert {r.request_id for r in scheduler.running} == {"A", "B"}

    _drive_to_completion(scheduler, [prefill_b])
    assert not scheduler.has_unfinished_requests()
    assert not scheduler.running
    assert not scheduler.waiting
    assert not scheduler.kv_holding_waiting
    assert not scheduler.async_kv_waiting
    assert req_a.is_finished() and req_a.num_output_tokens == 3
    assert req_b.is_finished() and req_b.num_output_tokens == 3
