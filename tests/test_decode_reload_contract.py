# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Host-only coverage for the explicit TT decode reload contract."""

import threading
from collections import deque
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData

from vllm_tt_plugin.async_decode import (
    AsyncTTModelRunnerOutput,
    CompletedDecodeStep,
    DeferredDecodeOutput,
    SubmittedStepContext,
    TTAsyncDecodeController,
)
from vllm_tt_plugin.model_input import TTDecodeReloadPlan, TTSamplingParams
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.spec_decode import VerifyOutput


def _bind_committed_width(runner: SimpleNamespace) -> SimpleNamespace:
    """Attach the block-output width helpers ``_apply_sampled_tokens_to_state``
    resolves the committed width through (``_tt_committed_width`` reads
    ``_is_adaptive_block_output`` and ``_output_tokens_per_step``). These decode
    fakes are non-adaptive, so the committed width is ``_output_tokens_per_step``."""
    runner._is_adaptive_block_output = False
    runner._tt_committed_width = lambda toks: TTModelRunner._tt_committed_width(
        runner, toks
    )
    return runner


def _controller(*, trace_mode="decode_only", supports_async=True):
    runner = SimpleNamespace(
        model=SimpleNamespace(
            model_capabilities={"supports_async_decode": supports_async}
        ),
        trace_mode=trace_mode,
    )
    return TTAsyncDecodeController(runner)


def _decode_input(
    *, device_sampling=True, layout_changed=False, page=0, spec_mode=None
):
    return SimpleNamespace(
        perform_device_sampling=device_sampling,
        decode_layout_changed=layout_changed,
        block_tables_per_group=[torch.tensor([[page, 0]], dtype=torch.int32)],
        # A verify can never use resident inputs: its candidate block is
        # assembled from this step's drafts. Default None, so every test here
        # is about the plain decode unless it says otherwise.
        spec_mode=spec_mode,
    )


def _commit(controller, model_input, *, host_answered=False):
    plan = controller.plan_decode_reload(model_input)
    controller.commit_decode_submission(model_input, plan, host_answered=host_answered)
    return plan


def _sampling_params(rows=1):
    return TTSamplingParams(
        temperature=torch.ones(rows),
        top_k=torch.full((rows,), 32),
        top_p=torch.ones(rows),
        presence_penalty=torch.zeros(rows),
        frequency_penalty=torch.zeros(rows),
        repetition_penalty=torch.ones(rows),
        seed=torch.full((rows,), -1),
        num_logprobs=torch.full((rows,), -2),
        enable_log_probs=torch.zeros(rows, dtype=torch.bool),
    )


def _submission_input(
    *, device_sampling=True, layout_changed=True, page=0, spec_mode=None
):
    page_table = torch.tensor([[page]], dtype=torch.int32)
    # submit_decode sends spec_mode only together with the two side tensors,
    # so a verify carries them and a plain decode carries neither.
    side_tensor = None if spec_mode is None else torch.tensor([1], dtype=torch.int32)
    return SimpleNamespace(
        input_tokens=torch.zeros((1, 1), dtype=torch.int32),
        input_positions=torch.zeros((1,), dtype=torch.int32),
        block_tables=page_table,
        block_tables_per_group=[page_table],
        block_tables_per_layer=None,
        unpadded_batch_size=1,
        tt_sampling_params=_sampling_params(),
        perform_device_sampling=device_sampling,
        prompt_tokens=None,
        output_tokens=None,
        decode_layout_changed=layout_changed,
        num_valid_drafts=side_tensor,
        accepted_counts=side_tensor,
        spec_mode=spec_mode,
        slot_remap=torch.tensor([0], dtype=torch.int32),
    )


def _accepted_decode_hooks(runner):
    runner.note_decode_layout_consumed = lambda: None
    runner.note_decode_state_slots_settled = lambda: None
    return runner


class _VerifyingModel:
    """A version-1 adapter that serves both plain decodes and verifies.

    It records the commands of every call it accepts. Setting ``fail`` to
    ``"verify"`` or ``"plain"`` makes calls of that kind raise instead, which
    is a submission the model did not accept.
    """

    decode_input_update_contract = 1
    model_capabilities = {"supports_async_decode": True}

    def __init__(self):
        self.calls = []
        self.fail = None

    def decode_forward(self, **kwargs):
        kind = "plain" if kwargs.get("spec_mode") is None else "verify"
        if kind == self.fail:
            raise RuntimeError("submission failed")
        self.calls.append(kwargs)
        if kind == "plain":
            return torch.zeros((1, 1))
        return VerifyOutput(
            spec_mode="argmax_ids",
            argmax_ids=torch.zeros((1, 2), dtype=torch.int32),
        )


def _verifying_controller():
    model = _VerifyingModel()
    runner = _accepted_decode_hooks(
        SimpleNamespace(
            model=model,
            trace_mode="decode_only",
            kv_caches=object(),
            request_specific_rope=False,
            supports_stage_outputs=False,
        )
    )
    return TTAsyncDecodeController(runner), model


def _submit(controller, *, spec_mode=None, layout_changed=False):
    controller.submit_decode(
        _submission_input(layout_changed=layout_changed, spec_mode=spec_mode),
        read_from_device=True,
    )


def _cached_reqs(req_ids, *, context_phase=(), resumed=()):
    req_ids = list(req_ids)
    context_phase = set(context_phase)
    return CachedRequestData(
        req_ids=req_ids,
        resumed_req_ids=set(resumed),
        new_token_ids=[[] for _ in req_ids],
        all_token_ids={},
        new_block_ids=[None for _ in req_ids],
        num_computed_tokens=[1 for _ in req_ids],
        num_output_tokens=[0 if req_id in context_phase else 1 for req_id in req_ids],
    )


def test_first_and_steady_device_decode_commands():
    controller = _controller()

    first = _commit(controller, _decode_input(page=1))
    steady = _commit(controller, _decode_input(page=1))

    assert first.reload_inputs
    assert first.reload_sampling_params
    assert first.reset_sampling_state
    assert not first.overlap_safe
    assert not steady.reload_inputs
    assert not steady.reload_page_table
    assert not steady.reload_sampling_params
    assert not steady.reset_sampling_state
    assert steady.overlap_safe


def test_reload_plan_rejects_incoherent_command_combinations():
    with pytest.raises(AssertionError, match="reset_sampling_state requires"):
        TTDecodeReloadPlan(
            reload_inputs=False,
            reload_page_table=False,
            reload_sampling_params=True,
            reset_sampling_state=True,
        )

    with pytest.raises(AssertionError, match="reload_page_table"):
        TTDecodeReloadPlan(
            reload_inputs=True,
            reload_page_table=True,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )


def test_page_table_only_refresh_is_overlap_safe():
    controller = _controller()
    _commit(controller, _decode_input(page=1))

    plan = _commit(controller, _decode_input(page=2))

    assert not plan.reload_inputs
    assert plan.reload_page_table
    assert plan.overlap_safe


def test_a_verify_always_reloads_its_inputs():
    """A candidate block cannot be resident, so the commands say so.

    The resident-input mode exists for the plain decode: the device sampler
    writes the token it chose into the buffer the next decode reads, so the
    host's copy is stale by design and the model is told to ignore it. A
    verify's ``tokens`` are a block built this step from the scheduler's
    drafts and each row's last committed token. A model told to ignore those
    would verify whatever it happened to hold, so ``reload_inputs`` is true
    for every verify however steady the batch is.
    """
    controller = _controller()
    # A settled chain: the plain decode that follows this is overlap-safe with
    # no input upload, which is what makes the verify's demand visible.
    _commit(controller, _decode_input())
    assert not _commit(controller, _decode_input()).reload_inputs

    plan = _commit(controller, _decode_input(spec_mode="argmax_ids"))

    assert plan.reload_inputs
    assert not plan.reload_page_table


def test_the_plain_decode_after_a_verify_reloads_its_inputs():
    """A verify leaves the resident inputs where the last plain decode left them.

    The device sampler feeds a plain decode's token back into the buffer the
    next plain decode reads, but a verify feeds back nothing: how many of its
    tokens commit is decided on the host after the forward. So once a batch
    falls from speculation to plain decode, which happens when a peer joins a
    request the drafter only serves alone, the resident token predates every
    token the verifies committed. The first plain decode after a verify must
    reload, and rebuild the sampling state whose seed counters the commit moved
    past, even with the layout and the sampling route unchanged.
    """
    controller = _controller()
    _commit(controller, _decode_input())
    _commit(controller, _decode_input(spec_mode="argmax_ids"))
    # Two verifies in a row: the first must not leave the second asking for a
    # sampling reset it never needed.
    second_verify = _commit(controller, _decode_input(spec_mode="argmax_ids"))

    after_verify = _commit(controller, _decode_input())
    steady = _commit(controller, _decode_input())

    assert not second_verify.reload_sampling_params
    assert not second_verify.reset_sampling_state
    assert after_verify.reload_inputs
    assert after_verify.reload_sampling_params
    assert after_verify.reset_sampling_state
    assert not after_verify.overlap_safe
    assert not steady.reload_inputs
    assert steady.overlap_safe


@pytest.mark.parametrize(
    "sampling_after_verify, resets_sampling",
    [
        # Host sampling uploads its inputs on every step and has no device
        # sampler to rebuild.
        ((False,), False),
        # The host-sampled decode ends the chain the verify left, and the
        # return to device sampling is a sampling-mode transition of its own.
        ((False, True), True),
    ],
    ids=["verify-host", "verify-host-device"],
)
def test_host_sampled_decodes_after_a_verify(sampling_after_verify, resets_sampling):
    controller = _controller()
    _commit(controller, _decode_input())
    _commit(controller, _decode_input(spec_mode="argmax_ids"))

    for device_sampling in sampling_after_verify:
        plan = _commit(controller, _decode_input(device_sampling=device_sampling))

    assert plan.reload_inputs
    assert plan.reload_sampling_params == resets_sampling
    assert plan.reset_sampling_state == resets_sampling


def test_submit_decode_reloads_the_plain_decode_after_a_verify():
    controller, model = _verifying_controller()

    _submit(controller, layout_changed=True)
    _submit(controller)
    _submit(controller, spec_mode="argmax_ids")
    _submit(controller)

    steady, after_verify = model.calls[1], model.calls[3]
    assert steady["reload_inputs"] is False
    assert after_verify["reload_inputs"] is True
    assert after_verify["reload_sampling_params"] is True
    assert after_verify["reset_sampling_state"] is True


def test_previous_submission_verified_commits_only_after_accepted_decode():
    controller, model = _verifying_controller()
    _submit(controller, layout_changed=True)

    model.fail = "verify"
    with pytest.raises(RuntimeError, match="submission failed"):
        _submit(controller, spec_mode="argmax_ids")
    model.fail = None
    _submit(controller)
    # The refused verify fed nothing back, so the resident inputs still hold
    # what the first plain decode left there.
    assert model.calls[-1]["reload_inputs"] is False

    _submit(controller, spec_mode="argmax_ids")
    model.fail = "plain"
    with pytest.raises(RuntimeError, match="submission failed"):
        _submit(controller)
    model.fail = None
    _submit(controller)
    # The refused plain decode did not consume the verify's transition.
    assert model.calls[-1]["reload_inputs"] is True
    assert model.calls[-1]["reset_sampling_state"] is True


def test_the_plain_decode_after_a_host_answered_decode_reloads_its_inputs():
    """A drafter-answered ordinary decode leaves the resident inputs like a verify.

    SPEC_DECODE_CONTRACT.md section 4d lets a speculating model answer an
    ordinary decode from its drafter and return host ids. The decode trace ran
    for none of that step's rows, so it fed nothing back: the resident token
    predates the answer exactly as it does after a verify, and the model
    cannot refill it from ``tokens`` under ``reload_inputs=False``, which
    declares them stale. The plain decode after such a step reloads, with the
    sampling reset the verify transition carries, and the chain is steady
    again from the step after: once, not from then on, and not after the
    trace-answered steps around it.
    """
    controller = _controller()
    _commit(controller, _decode_input())
    served = _commit(controller, _decode_input(), host_answered=True)
    after_served = _commit(controller, _decode_input())
    steady = _commit(controller, _decode_input())

    # The answer's form is known only after the forward, so the served step's
    # own commands are the steady ones.
    assert not served.reload_inputs
    assert served.overlap_safe
    assert after_served.reload_inputs
    assert after_served.reload_sampling_params
    assert after_served.reset_sampling_state
    assert not after_served.overlap_safe
    assert not steady.reload_inputs
    assert steady.overlap_safe


def test_a_verify_after_a_host_answered_decode_leaves_one_reload():
    """The two transitions do not stack: the verify's commit replaces the flag,
    and the plain decode after the verify reloads for the verify's reason."""
    controller = _controller()
    _commit(controller, _decode_input())
    _commit(controller, _decode_input(), host_answered=True)
    verify = _commit(controller, _decode_input(spec_mode="argmax_ids"))
    after_verify = _commit(controller, _decode_input())
    steady = _commit(controller, _decode_input())

    assert verify.reload_inputs
    assert not verify.reset_sampling_state
    assert after_verify.reload_inputs
    assert after_verify.reset_sampling_state
    assert not steady.reload_inputs


class _HostAnsweringModel(_VerifyingModel):
    """A version-1 adapter whose drafter can answer an ordinary decode.

    The model side of SPEC_DECODE_CONTRACT.md section 4d. A plain decode
    returns a device output, which ``read_decode_output`` turns into a host
    buffer and a read event; a step the drafter answered returns host ids,
    which the same hook passes straight through with nothing to read.
    """

    def __init__(self):
        super().__init__()
        self.answer_next_from_host = False
        self.refuse_next_read = False

    def decode_forward(self, **kwargs):
        if kwargs.get("spec_mode") is None and self.answer_next_from_host:
            self.answer_next_from_host = False
            self.calls.append(kwargs)
            return torch.zeros((1,), dtype=torch.int32)
        out = super().decode_forward(**kwargs)
        if kwargs.get("spec_mode") is None:
            return SimpleNamespace(device_output=out)
        return out

    def read_decode_output(self, tt_out, async_read=False):
        if self.refuse_next_read:
            self.refuse_next_read = False
            raise RuntimeError("read refused")
        if isinstance(tt_out, torch.Tensor):
            return (tt_out, []) if async_read else tt_out
        if async_read:
            return tt_out.device_output, ["read"]
        return tt_out.device_output


def _host_answering_controller(*, speculative_tokens):
    model = _HostAnsweringModel()
    runner = _accepted_decode_hooks(
        SimpleNamespace(
            model=model,
            trace_mode="decode_only",
            kv_caches=object(),
            request_specific_rope=False,
            supports_stage_outputs=False,
            _num_speculative_tokens=speculative_tokens,
        )
    )
    return TTAsyncDecodeController(runner), model


def _submit_async(controller, *, layout_changed=False):
    return controller.submit_decode(
        _submission_input(layout_changed=layout_changed),
        read_from_device=False,
        async_read=True,
    )


def _commands(model):
    return [
        (
            call["reload_inputs"],
            call["reload_sampling_params"],
            call["reset_sampling_state"],
        )
        for call in model.calls
    ]


def test_submit_decode_reloads_the_plain_decode_after_a_host_answered_decode():
    """``submit_decode`` reads the answer's form off the read it initiated.

    A speculating model's drafter answers an ordinary decode with host ids and
    nothing to read, on a submission whose device output the runner would
    otherwise have read itself. That submission records ``host_answered``,
    the next plain decode receives the reload commands, and the one after
    that is steady again.
    """
    controller, model = _host_answering_controller(speculative_tokens=3)

    _submit_async(controller, layout_changed=True)
    steady = _submit_async(controller)
    model.answer_next_from_host = True
    served = _submit_async(controller)
    after_served = _submit_async(controller)
    steady_again = _submit_async(controller)

    assert not steady.host_answered
    assert served.host_answered
    assert served.read_events == []
    assert not after_served.host_answered
    assert after_served.read_events == ["read"]
    assert not steady_again.host_answered
    assert _commands(model) == [
        (True, True, True),
        (False, False, False),
        # The served step itself was planned before its answer was known.
        (False, False, False),
        (True, True, True),
        (False, False, False),
    ]


def test_an_answer_still_being_computed_marks_itself_host_answered():
    """A drafter need not block the submission until its answer exists.

    An output of the model's own whose ``host_answered`` is True, read without
    events, is planned over exactly like host ids: the next plain decode
    reloads. The same output without the mark is an ordinary device output.
    """
    for marked in (True, False):
        controller, model = _host_answering_controller(speculative_tokens=3)
        _submit_async(controller)
        model.read_decode_output = lambda out, async_read=False, marked=marked: (
            SimpleNamespace(host_answered=marked),
            [],
        )
        served = _submit_async(controller)
        after_served = _submit_async(controller)

        assert served.host_answered is marked
        assert not isinstance(served.tt_out, torch.Tensor)
        assert after_served.reload_plan.reload_inputs is marked


@pytest.mark.parametrize("chain", ["steady", "host_answered"])
def test_a_read_the_model_refuses_invalidates_the_chain(chain):
    """A decode the model accepted but whose read raised commits nothing.

    The device may have run the step and fed its resident inputs, while the
    host never applied the answer. Keeping the previous chain would plan the
    next decode steady over that gap; instead the chain and the transition
    flags are dropped before the error propagates, so the next decode reloads
    from host inputs (with the sampling reset a new chain carries), once, and
    the one after is steady again.

    The steady case is the one the chain alone decides: nothing but the
    dropped chain makes the decode after the failure reload. The host-answered
    case has the transition flag set when the read raises, and shows the
    handler clearing it rather than the flag forcing the reload.
    """
    controller, model = _host_answering_controller(speculative_tokens=5)
    _submit_async(controller)
    _submit_async(controller)
    if chain == "host_answered":
        model.answer_next_from_host = True
        _submit_async(controller)
    assert controller._decode_chain_valid
    assert not controller._previous_submission_verified
    assert controller._previous_submission_host_answered is (chain == "host_answered")

    model.refuse_next_read = True
    with pytest.raises(RuntimeError, match="read refused"):
        _submit_async(controller)
    assert not controller._decode_chain_valid
    assert not controller._previous_submission_verified
    assert not controller._previous_submission_host_answered

    after_failure = _submit_async(controller)
    steady = _submit_async(controller)

    assert not after_failure.host_answered and after_failure.read_events == ["read"]
    assert not steady.host_answered
    # The refused step's own commands were planned before its read: steady
    # over a steady chain, a reload after the host answer.
    refused = (chain == "host_answered",) * 3
    assert _commands(model) == [
        (True, True, True),
        (False, False, False),
        *([(False, False, False)] if chain == "host_answered" else []),
        refused,
        # The decode after the refused read reloads: nothing was committed.
        (True, True, True),
        (False, False, False),
    ]


def test_a_host_answer_is_a_transition_only_on_a_speculating_launch():
    """Section 4d defines the drafter-answered step for a speculating launch.

    A model that hands back host tensors on a decode of a launch that never
    speculates answered from its trace, however it reads, so its resident
    chain is kept.
    """
    controller, model = _host_answering_controller(speculative_tokens=0)

    _submit_async(controller, layout_changed=True)
    model.answer_next_from_host = True
    served = _submit_async(controller)
    after_served = _submit_async(controller)

    assert not served.host_answered
    assert not after_served.host_answered
    assert _commands(model) == [
        (True, True, True),
        (False, False, False),
        (False, False, False),
    ]


def test_a_model_that_reads_its_own_output_keeps_its_chain():
    """``read_from_device=True`` makes every answer a host tensor.

    The runner asked the model to read, so host tensors are that call's shape
    rather than the drafter's answer, and the runner cannot see a
    drafter-served step on that path. A speculating launch's steady decode
    stays resident through it.
    """
    controller, model = _verifying_controller()
    controller.runner._num_speculative_tokens = 3

    _submit(controller, layout_changed=True)
    _submit(controller)
    _submit(controller)

    assert [call["reload_inputs"] for call in model.calls] == [True, False, False]


def test_submit_decode_delivers_page_table_only_refresh():
    calls = []

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": True}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros((1, 1))

    runner = _accepted_decode_hooks(
        SimpleNamespace(
            model=Model(),
            trace_mode="decode_only",
            kv_caches=object(),
            request_specific_rope=False,
            supports_stage_outputs=False,
        )
    )
    controller = TTAsyncDecodeController(runner)

    controller.submit_decode(
        _submission_input(layout_changed=True, page=1), read_from_device=True
    )
    controller.submit_decode(
        _submission_input(layout_changed=False, page=2), read_from_device=True
    )

    assert calls[1]["reload_inputs"] is False
    assert calls[1]["reload_page_table"] is True
    assert calls[1]["reload_sampling_params"] is False
    assert calls[1]["reset_sampling_state"] is False


@pytest.mark.parametrize("deferred_grammar", [False, True])
def test_v0_preserves_host_to_device_overlap_predicate(deferred_grammar):
    """Check how legacy and version-1 models decide whether decode can overlap.

    For a device-sampled step, compare a previous host-sampled step with a
    previous device-sampled step, with and without deferred grammar sampling.
    The legacy predicate keeps its existing result, while version 1 rejects
    host-to-device transitions and a captured plan that requires input reload.
    """
    # region Prepare shared runner settings and a device-sampled decode input
    common_runner = dict(
        async_decode_scheduling=True,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        trace_mode="decode_only",
    )
    model_input = SimpleNamespace(
        prompt_lens=None,
        perform_device_sampling=True,
        decode_layout_changed=False,
        defer_device_sampling=deferred_grammar,
        spec_mode=None,
        grammar_bitmask=[None],
        prompt_tokens=None,
        output_tokens=None,
        allowed_token_ids_mask_list=[None],
        bad_words_token_ids_list=[{}],
        max_num_logprobs=[None],
        block_tables_per_group=[torch.zeros((1, 1), dtype=torch.int32)],
    )
    # endregion

    # region Check the legacy predicate after host sampling
    v0 = TTAsyncDecodeController(
        SimpleNamespace(model=SimpleNamespace(), **common_runner)
    )
    v0._decode_chain_valid = True
    v0._previous_device_sampling = False
    assert v0.can_use_steady_decode_fast_path(model_input), (
        "Legacy overlap eligibility should retain its existing host-to-device behavior."
    )
    # endregion

    # region Check version 1 rejects a host-to-device transition
    v1 = TTAsyncDecodeController(
        SimpleNamespace(
            model=SimpleNamespace(
                decode_input_update_contract=1,
                model_capabilities={"supports_async_decode": True},
            ),
            **common_runner,
        )
    )
    v1._decode_chain_valid = True
    v1._previous_device_sampling = False
    assert not v1.can_use_steady_decode_fast_path(model_input), (
        "Version 1 should reject overlap when the previous step sampled on the host."
    )
    # endregion

    # region Check version 1 allows a device-to-device continuation
    v1._previous_device_sampling = True
    assert v1.can_use_steady_decode_fast_path(model_input), (
        "Version 1 should allow overlap when both steps sample on device."
    )
    # endregion

    # region Check the captured reload plan overrides apparently steady state
    # Submission has already committed controller state when its sampling tail
    # runs. Eligibility must still respect commands captured before that commit.
    assert not v1.can_use_steady_decode_fast_path(
        model_input,
        reload_plan=TTDecodeReloadPlan(True, False, True, True),
    ), "A captured plan requiring input reload should still prevent overlap."
    # endregion


def test_failed_deferred_readback_is_terminal():
    calls = 0

    class FailedReadback(DeferredDecodeOutput):
        def __init__(self):
            self._completion_event = threading.Event()
            self._init_deferred()

        def _get_output_impl(self):
            nonlocal calls
            calls += 1
            raise RuntimeError("readback failed")

    readback = FailedReadback()
    for _ in range(2):
        try:
            readback.ensure_finalized()
        except RuntimeError as exc:
            assert str(exc) == "readback failed"
        else:
            raise AssertionError("terminal readback failure was not replayed")

    assert calls == 1
    assert readback.is_resolved()


def test_state_slot_ownership_commits_only_after_accepted_decode():
    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": True}
        fail = True

        def decode_forward(self, **kwargs):
            if self.fail:
                raise RuntimeError("submission failed")
            return torch.zeros((1, 1))

    runner = SimpleNamespace(
        model=Model(),
        trace_mode="decode_only",
        kv_caches=object(),
        request_specific_rope=False,
        supports_stage_outputs=False,
        tt_per_lane_max_num_seqs=2,
        _req_state_slot={"a": 1, "b": 0},
        _pending_state_slot_settle=None,
        _decode_layout_changed_since_last_decode=True,
    )
    runner.note_decode_layout_consumed = lambda: (
        TTModelRunner.note_decode_layout_consumed(runner)
    )
    runner.note_decode_state_slots_settled = lambda: (
        TTModelRunner.note_decode_state_slots_settled(runner)
    )
    controller = TTAsyncDecodeController(runner)

    remap = TTModelRunner._decode_state_slot_remap(runner, ["a", "b"])
    model_input = _submission_input(layout_changed=True)
    model_input.slot_remap = remap

    assert remap.tolist() == [1, 0]
    assert runner._req_state_slot == {"a": 1, "b": 0}
    assert runner._pending_state_slot_settle == {"a": 0, "b": 1}

    with pytest.raises(RuntimeError, match="submission failed"):
        controller.submit_decode(model_input, read_from_device=True)
    assert runner._req_state_slot == {"a": 1, "b": 0}
    assert runner._decode_layout_changed_since_last_decode

    runner.model.fail = False
    controller.submit_decode(model_input, read_from_device=True)
    assert runner._req_state_slot == {"a": 0, "b": 1}
    assert runner._pending_state_slot_settle is None
    assert not runner._decode_layout_changed_since_last_decode


def test_host_sampling_and_host_to_device_transition_reload():
    controller = _controller()

    first_host = _commit(controller, _decode_input(device_sampling=False))
    second_host = _commit(controller, _decode_input(device_sampling=False))
    device = _commit(controller, _decode_input(device_sampling=True))

    assert first_host.reload_inputs
    assert second_host.reload_inputs
    assert not second_host.reload_sampling_params
    assert device.reload_inputs
    assert device.reload_sampling_params
    assert device.reset_sampling_state


def test_prefill_layout_trace_and_capability_force_input_reload():
    controller = _controller()
    _commit(controller, _decode_input())
    controller.note_prefill_submitted()
    assert _commit(controller, _decode_input()).reload_inputs
    assert _commit(controller, _decode_input(layout_changed=True)).reload_inputs

    no_trace = _controller(trace_mode="none")
    _commit(no_trace, _decode_input())
    assert _commit(no_trace, _decode_input()).reload_inputs

    no_residency = _controller(supports_async=False)
    _commit(no_residency, _decode_input())
    assert _commit(no_residency, _decode_input()).reload_inputs


def test_transition_applies_drained_token_before_host_authoritative_reload():
    request_state = SimpleNamespace(output_token_ids=[])
    input_batch = SimpleNamespace(
        req_id_to_index={"request": 0},
        num_tokens=np.array([3], dtype=np.int32),
        token_ids_cpu=np.zeros((1, 8), dtype=np.int32),
    )
    runner = _bind_committed_width(
        SimpleNamespace(
            _num_speculative_tokens=0,
            _output_tokens_per_step=1,
            requests={"request": request_state},
            input_batch=input_batch,
            model_config=SimpleNamespace(max_model_len=8),
            model=SimpleNamespace(
                decode_input_update_contract=1,
                model_capabilities={"supports_async_decode": True},
            ),
            trace_mode="decode_only",
        )
    )
    runner._apply_sampled_tokens_to_state = lambda **kwargs: (
        TTModelRunner._apply_sampled_tokens_to_state(runner, **kwargs)
    )
    controller = TTAsyncDecodeController(runner)
    _commit(controller, _decode_input())
    completed = CompletedDecodeStep(
        sampled_token_ids=torch.tensor([[7]], dtype=torch.int32),
        logprobs=None,
        context=SubmittedStepContext(
            req_ids=["request"],
            req_id_to_index={"request": 0},
            submit_time_ns=1,
            request_states=(request_state,),
        ),
        completion_time_ns=2,
    )

    controller.apply_completed_decode_step(completed)
    controller.note_prefill_submitted()
    plan = controller.plan_decode_reload(_decode_input())

    next_position = int(input_batch.num_tokens[0]) - 1
    assert next_position == 3
    assert input_batch.token_ids_cpu[0, next_position] == 7
    assert request_state.output_token_ids == [7]
    assert plan.reload_inputs
    assert plan.reset_sampling_state


def test_scheduler_context_phase_distinguishes_chunked_prefill_from_decode():
    input_batch = SimpleNamespace(
        req_id_to_index={"request": 0},
        num_computed_tokens_cpu=np.array([2], dtype=np.int32),
        num_tokens=np.array([8], dtype=np.int32),
    )
    runner = SimpleNamespace(
        model=SimpleNamespace(decode_input_update_contract=1),
        input_batch=input_batch,
        _decode_layout_changed_since_last_decode=False,
    )
    controller = TTAsyncDecodeController(runner)
    controller._decode_chain_valid = True
    controller._previous_device_sampling = True
    cached_reqs = _cached_reqs(["request"], context_phase=["request"])
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens={"request": 4},
    )

    assert not controller.steady_decode_scheduler_invariants_met(
        scheduler_output, decode_layout_changed=False
    )
    # A decode may schedule several speculative tokens; only the scheduler's
    # phase marker, not a token-count heuristic, classifies it.
    scheduler_output.scheduled_cached_reqs = _cached_reqs(["request"])
    runner.requests = {}
    scheduler_output.pending_structured_output_tokens = None
    input_batch.no_penalties = True
    input_batch.no_allowed_token_ids = True
    input_batch.sampling = SimpleNamespace(
        bad_words_token_ids={}, has_active_logitsprocs=lambda: False
    )
    input_batch.max_num_logprobs = None
    runner.model_config = SimpleNamespace(logits_processors=[])
    runner.check_perform_device_sampling = lambda **kwargs: True
    assert controller.steady_decode_scheduler_invariants_met(
        scheduler_output, decode_layout_changed=False
    )


@pytest.mark.parametrize("structured_signal", ["none", "request", "pending"])
def test_scheduler_prediction_rejects_every_front_packed_layout_transition(
    structured_signal: str,
) -> None:
    """Check which scheduled batches may overlap an earlier token readback.

    Start with two requests that keep their batch rows, using either plain
    sampling or structured output, then change the batch or sampling needs.
    Check that unchanged device-sampled decode can overlap, while layout
    changes, prefill work and sampling that requires the host must wait.
    """
    # region Prepare two requests and a controller continuing device sampling
    req_ids = ["a", "b"]
    input_batch = SimpleNamespace(
        req_id_to_index={"a": 0, "b": 1},
        no_penalties=True,
        no_allowed_token_ids=True,
        sampling=SimpleNamespace(
            bad_words_token_ids={}, has_active_logitsprocs=lambda: False
        ),
        max_num_logprobs=None,
    )
    runner = SimpleNamespace(
        model=SimpleNamespace(
            decode_input_update_contract=1,
            model_capabilities={"supports_async_decode": True},
        ),
        input_batch=input_batch,
        requests={
            req_id: SimpleNamespace(
                sampling_params=SamplingParams(
                    structured_outputs=(
                        StructuredOutputsParams(choice=["yes", "no"])
                        if structured_signal != "none"
                        else None
                    )
                )
            )
            for req_id in req_ids
        },
        model_config=SimpleNamespace(logits_processors=[]),
        _decode_layout_changed_since_last_decode=False,
        sample_on_device_mode="decode_only",
        seeded_sampling_policy="auto",
        num_devices=1,
        tt_data_parallel_size=1,
        supports_device_grammar=True,
        supports_topk_logprobs=False,
    )
    runner.check_perform_device_sampling = partial(
        TTModelRunner.check_perform_device_sampling, runner
    )
    controller = TTAsyncDecodeController(runner)
    controller._decode_chain_valid = True
    controller._previous_device_sampling = True
    # endregion

    # region Define a helper to describe the next scheduled batch
    def output(ids, *, context=(), resumed=(), scheduled_counts=None):
        ids = list(ids)
        return SimpleNamespace(
            num_scheduled_tokens=scheduled_counts or {req_id: 1 for req_id in ids},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=_cached_reqs(
                ids, context_phase=context, resumed=resumed
            ),
            pending_structured_output_tokens=structured_signal == "pending",
        )

    # endregion

    # region Check an unchanged batch can overlap
    assert controller.steady_decode_scheduler_invariants_met(output(req_ids)), (
        "The same two requests in the same rows should remain eligible for overlap."
    )
    # endregion

    # region Check requests leaving, joining or resuming prevent overlap
    assert not controller.steady_decode_scheduler_invariants_met(output(["a"])), (
        "Removing a request should prevent overlap with the previous batch."
    )
    assert not controller.steady_decode_scheduler_invariants_met(
        output(["a", "b", "c"])
    ), "Adding a request should prevent overlap with the previous batch."
    assert not controller.steady_decode_scheduler_invariants_met(
        output(req_ids, resumed=["b"])
    ), "Resuming a request should prevent overlap even if request IDs are unchanged."
    # endregion

    # region Distinguish prefill work from decode scheduling several tokens
    assert not controller.steady_decode_scheduler_invariants_met(
        output(req_ids, context=["b"])
    ), "A request in its prefill phase should prevent decode overlap."
    assert controller.steady_decode_scheduler_invariants_met(
        output(req_ids, scheduled_counts={"a": 1, "b": 4})
    ), "Scheduling several decode tokens alone should not classify a step as prefill."
    # endregion

    # region Check structured output needs device grammar support to overlap
    runner.supports_device_grammar = False
    assert controller.steady_decode_scheduler_invariants_met(output(req_ids)) is (
        structured_signal == "none"
    ), (
        "Without device grammar support, only plain sampling should remain "
        "eligible for overlap."
    )
    # endregion

    # region Check even logprobs=0 prevents overlap
    runner.supports_device_grammar = True
    input_batch.max_num_logprobs = 0
    assert not controller.steady_decode_scheduler_invariants_met(output(req_ids)), (
        "Requesting logprobs=0 should still prevent overlap."
    )
    # endregion

    # region Check a pending grammar flag without structured requests prevents overlap
    input_batch.max_num_logprobs = None
    if structured_signal != "none":
        for req in runner.requests.values():
            req.sampling_params = None
        pending_only = output(req_ids)
        pending_only.pending_structured_output_tokens = True
        assert not controller.steady_decode_scheduler_invariants_met(pending_only), (
            "A pending grammar flag without a scheduled structured request "
            "should prevent overlap."
        )
    # endregion


def test_contract_v1_receives_commands_without_legacy_reset():
    captured = {}

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": True}

        def decode_forward(self, **kwargs):
            captured.update(kwargs)
            return torch.zeros((1, 1))

    runner = _accepted_decode_hooks(
        SimpleNamespace(
            model=Model(),
            trace_mode="decode_only",
            kv_caches=object(),
            request_specific_rope=False,
            supports_stage_outputs=False,
        )
    )
    controller = TTAsyncDecodeController(runner)

    submission = controller.submit_decode(_submission_input(), read_from_device=True)

    assert submission.reload_plan is not None
    assert "reset_batch" not in captured
    assert captured["reload_inputs"] is True
    assert captured["reload_page_table"] is False
    assert captured["reload_sampling_params"] is True
    assert captured["reset_sampling_state"] is True
    assert captured["slot_remap"].tolist() == [0]


def test_contract_v1_host_sampling_still_receives_commands_and_remap():
    captured = {}

    class Model:
        decode_input_update_contract = 1
        model_capabilities = {"supports_async_decode": False}

        def decode_forward(self, **kwargs):
            captured.update(kwargs)
            return torch.zeros((1, 1))

    runner = _accepted_decode_hooks(
        SimpleNamespace(
            model=Model(),
            trace_mode="decode_only",
            kv_caches=object(),
            request_specific_rope=False,
            supports_stage_outputs=False,
        )
    )
    controller = TTAsyncDecodeController(runner)

    controller.submit_decode(
        _submission_input(device_sampling=False), read_from_device=True
    )

    assert captured["reload_inputs"] is True
    assert captured["reload_sampling_params"] is False
    assert captured["reset_sampling_state"] is False
    assert captured["slot_remap"].tolist() == [0]


def test_contract_v0_keeps_legacy_call_shape_and_warns_once(monkeypatch):
    calls = []
    warnings = []
    monkeypatch.setattr(
        "vllm_tt_plugin.async_decode.logger.warning",
        lambda *args: warnings.append(args),
    )

    class Model:
        model_capabilities = {"supports_async_decode": True}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros((1, 1))

    runner = _accepted_decode_hooks(
        SimpleNamespace(
            model=Model(),
            trace_mode="decode_only",
            kv_caches=object(),
            request_specific_rope=False,
            supports_stage_outputs=False,
            async_decode_scheduling=True,
        )
    )
    controller = TTAsyncDecodeController(runner)
    model_input = _submission_input()

    first = controller.submit_decode(model_input, read_from_device=True)
    second = controller.submit_decode(model_input, read_from_device=True)

    assert first.reload_plan is None
    assert second.reload_plan is None
    assert all(call["reset_batch"] is True for call in calls)
    assert all("reload_inputs" not in call for call in calls)
    # Slot-remap delivery in both sampling modes predates this contract in the
    # standalone plugin and therefore remains unchanged for version 0.
    assert all(call["slot_remap"].tolist() == [0] for call in calls)
    assert len(warnings) == 1


def test_contract_v0_sync_mode_is_informational_once(monkeypatch):
    calls = []
    warnings = []
    infos = []
    monkeypatch.setattr(
        "vllm_tt_plugin.async_decode.logger.warning",
        lambda *args: warnings.append(args),
    )
    monkeypatch.setattr(
        "vllm_tt_plugin.async_decode.logger.info",
        lambda *args: infos.append(args),
    )

    class Model:
        model_capabilities = {"supports_async_decode": False}

        def decode_forward(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros((1, 1))

    runner = _accepted_decode_hooks(
        SimpleNamespace(
            model=Model(),
            trace_mode="decode_only",
            kv_caches=object(),
            request_specific_rope=False,
            supports_stage_outputs=False,
            async_decode_scheduling=False,
        )
    )
    controller = TTAsyncDecodeController(runner)
    model_input = _submission_input()

    controller.submit_decode(model_input, read_from_device=True)
    controller.submit_decode(model_input, read_from_device=True)

    assert len(calls) == 2
    assert not warnings
    assert len(infos) == 1
    assert "synchronous scheduling" in infos[0][0]


def _completed_step(
    token: int, runner_output=None, request_state=None
) -> CompletedDecodeStep:
    """A completed step submitted for ``request_state``, the runner's state of
    request "request" at submission."""
    return CompletedDecodeStep(
        sampled_token_ids=torch.tensor([[token]], dtype=torch.int32),
        logprobs=None,
        context=SubmittedStepContext(
            req_ids=["request"],
            req_id_to_index={"request": 0},
            submit_time_ns=1,
            request_states=(request_state,),
        ),
        completion_time_ns=2,
        runner_output=runner_output,
    )


def _async_apply_runner(request_state):
    runner = _bind_committed_width(
        SimpleNamespace(
            _num_speculative_tokens=0,
            _output_tokens_per_step=1,
            scheduler_config=SimpleNamespace(async_scheduling=True),
            requests={"request": request_state},
            input_batch=SimpleNamespace(
                req_id_to_index={},
                num_tokens=np.zeros(1, dtype=np.int32),
                token_ids_cpu=np.zeros((1, 8), dtype=np.int32),
            ),
            model_config=SimpleNamespace(max_model_len=8),
            _steady_decode_lock=threading.Lock(),
            _completed_decode_steps=deque(),
            _pending_async_steps=deque(),
            _pending_async_overlap_ok=deque(),
        )
    )
    runner._apply_sampled_tokens_to_state = lambda **kwargs: (
        TTModelRunner._apply_sampled_tokens_to_state(runner, **kwargs)
    )
    return runner


def test_finished_async_result_updates_neither_runner_nor_published_output():
    request_state = SimpleNamespace(output_token_ids=[])
    runner_output = SimpleNamespace(
        req_id_to_index={"request": 0}, sampled_token_ids=[[7]]
    )
    runner = _async_apply_runner(request_state)
    controller = TTAsyncDecodeController(runner)
    completed = _completed_step(7, runner_output, request_state)

    controller.apply_completed_decode_step(
        completed,
        suppress_output_req_ids={"request"},
        skip_state_req_ids={"request"},
    )

    assert request_state.output_token_ids == []
    assert runner_output.sampled_token_ids == [[]]


@pytest.mark.parametrize("lifecycle", ["preempted", "resumed"])
def test_ordinary_preemption_or_resume_keeps_inflight_token(lifecycle):
    request_state = SimpleNamespace(output_token_ids=[])
    runner_output = SimpleNamespace(
        req_id_to_index={"request": 0}, sampled_token_ids=[[7]]
    )
    runner = _async_apply_runner(request_state)
    controller = TTAsyncDecodeController(runner)
    scheduler_output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids={"request"} if lifecycle == "preempted" else set(),
        scheduled_cached_reqs=_cached_reqs(
            ["request"], resumed=["request"] if lifecycle == "resumed" else []
        ),
    )

    controller.apply_completed_decode_step(
        _completed_step(7, runner_output, request_state),
        suppress_output_req_ids=controller.suppressed_output_req_ids(scheduler_output),
    )

    assert request_state.output_token_ids == [7]
    assert runner_output.sampled_token_ids == [[7]]


def test_only_finished_result_ids_are_suppressed_from_scheduler_output():
    scheduler_output = SimpleNamespace(
        finished_req_ids={"finished"},
        preempted_req_ids={"preempted"},
        scheduled_cached_reqs=_cached_reqs(["resumed"], resumed=["resumed"]),
    )

    assert TTAsyncDecodeController.suppressed_output_req_ids(scheduler_output) == {
        "finished"
    }


def test_a_result_submitted_before_a_rebuild_is_published_but_not_applied():
    """A request listed in ``scheduled_new_reqs`` while a decode for it is still
    in flight gets a new cached state: a resumable streaming-input request with
    its next chunk (vLLM drops the in-flight token, ``drop_stale_output``), or a
    resume (vLLM already put the token in ``prefill_token_ids``). Applying the
    late token to the new state would add a token vLLM does not have."""
    submitted_for = SimpleNamespace(output_token_ids=[])
    runner = _async_apply_runner(submitted_for)
    controller = TTAsyncDecodeController(runner)
    runner_output = SimpleNamespace(
        req_id_to_index={"request": 0}, sampled_token_ids=[[7]]
    )
    runner._completed_decode_steps.append(
        _completed_step(7, runner_output, submitted_for)
    )
    rebuilt = SimpleNamespace(output_token_ids=[])
    runner.requests["request"] = rebuilt

    controller.apply_ready_completed_decode_steps()

    assert rebuilt.output_token_ids == []
    assert submitted_for.output_token_ids == []
    assert runner_output.sampled_token_ids == [[7]], "vLLM still sees the output"


def test_forced_reset_skips_only_newest_counted_runner_state_frames():
    request_state = SimpleNamespace(output_token_ids=[])
    runner = _async_apply_runner(request_state)
    controller = TTAsyncDecodeController(runner)
    outputs = [
        SimpleNamespace(req_id_to_index={"request": 0}, sampled_token_ids=[[token]])
        for token in (5, 6, 7)
    ]
    runner._completed_decode_steps.extend(
        _completed_step(token, output, request_state)
        for token, output in zip((5, 6, 7), outputs)
    )

    controller.apply_ready_completed_decode_steps(
        forced_reset_discard_counts={"request": 2}
    )

    assert request_state.output_token_ids == [5]
    assert [output.sampled_token_ids for output in outputs] == [
        [[5]],
        [[6]],
        [[7]],
    ]


def test_async_scheduled_final_prefill_uses_forced_reset_lifecycle():
    request_state = SimpleNamespace(output_token_ids=[])
    runner = _async_apply_runner(request_state)
    controller = TTAsyncDecodeController(runner)
    runner.async_decode = controller
    runner_output = SimpleNamespace(
        req_id_to_index={"request": 0}, sampled_token_ids=[[7]]
    )

    TTModelRunner._enqueue_deferred_state_apply(
        runner,
        torch.tensor([[7]], dtype=torch.int32),
        ["request"],
        runner_output,
    )

    # Sampling completed and its output is publishable, but the runner waits
    # for the next SchedulerOutput before committing host state.
    assert request_state.output_token_ids == []
    assert runner_output.sampled_token_ids == [[7]]

    controller.apply_ready_completed_decode_steps(
        forced_reset_discard_counts={"request": 1}
    )

    # The stale prefill frame stays published so AsyncScheduler consumes its
    # discard counter, while runner state remains at the committed prefix.
    assert request_state.output_token_ids == []
    assert runner_output.sampled_token_ids == [[7]]


def test_async_scheduled_final_prefill_applies_on_ordinary_next_step():
    request_state = SimpleNamespace(output_token_ids=[])
    runner = _async_apply_runner(request_state)
    controller = TTAsyncDecodeController(runner)
    runner.async_decode = controller
    runner_output = SimpleNamespace(
        req_id_to_index={"request": 0}, sampled_token_ids=[[7]]
    )
    TTModelRunner._enqueue_deferred_state_apply(
        runner,
        torch.tensor([[7]], dtype=torch.int32),
        ["request"],
        runner_output,
    )

    controller.apply_ready_completed_decode_steps()

    assert request_state.output_token_ids == [7]
    assert runner_output.sampled_token_ids == [[7]]


def test_step_resolved_during_apply_stays_pending_until_drained():
    request_state = SimpleNamespace(output_token_ids=[])
    runner = _async_apply_runner(request_state)
    controller = TTAsyncDecodeController(runner)
    runner_output = SimpleNamespace(
        req_id_to_index={"request": 0}, sampled_token_ids=[[7]]
    )
    completed = _completed_step(7, runner_output, request_state)
    # The step's completion goes through the real output path: ensure_finalized
    # runs _get_output_impl, whose enqueue_completed_decode_step is followed by
    # the event set.
    controller.complete_decode_step = lambda **_: completed
    controller.build_runner_output_from_completed_step = lambda _: runner_output
    step = AsyncTTModelRunnerOutput(
        controller,
        submission=None,
        model_input=None,
        completion_event=threading.Event(),
        context=completed.context,
    )
    runner._pending_async_steps.append(step)
    runner._pending_async_overlap_ok.append(True)
    drain = controller.drain_completed_decode_steps

    def drain_then_resolve_on_output_thread():
        completed_steps = drain()
        # The output thread finalizes the step after the drain released the
        # lock.
        step.ensure_finalized()
        return completed_steps

    controller.drain_completed_decode_steps = drain_then_resolve_on_output_thread
    controller.apply_ready_completed_decode_steps()

    # The step's token is not applied yet, so the step must stay pending.
    assert request_state.output_token_ids == []
    assert len(runner._pending_async_steps) == 1

    controller.drain_completed_decode_steps = drain
    controller.apply_ready_completed_decode_steps()

    assert request_state.output_token_ids == [7]
    assert not runner._pending_async_steps


def test_forced_reset_discard_count_requires_all_stale_frames():
    request_state = SimpleNamespace(output_token_ids=[])
    runner = _async_apply_runner(request_state)
    controller = TTAsyncDecodeController(runner)
    runner._completed_decode_steps.append(
        _completed_step(
            7,
            SimpleNamespace(req_id_to_index={"request": 0}, sampled_token_ids=[[7]]),
            request_state,
        )
    )

    with pytest.raises(RuntimeError, match="Not enough completed outputs"):
        controller.apply_ready_completed_decode_steps(
            forced_reset_discard_counts={"request": 2}
        )


def test_unscheduled_live_request_keeps_accepted_token_in_cached_state():
    request_state = SimpleNamespace(output_token_ids=[])
    runner = _bind_committed_width(
        SimpleNamespace(
            _num_speculative_tokens=0,
            _output_tokens_per_step=1,
            requests={"request": request_state},
            input_batch=SimpleNamespace(req_id_to_index={}),
            model_config=SimpleNamespace(max_model_len=8),
        )
    )

    TTModelRunner._apply_sampled_tokens_to_state(
        runner,
        sampled_token_ids=torch.tensor([[7]], dtype=torch.int32),
        req_ids=["request"],
    )

    assert request_state.output_token_ids == [7]


def test_full_vocab_min_p_decode_uses_current_slots_and_keeps_other_filters():
    from vllm.v1.sample.logits_processor import (
        LogitBiasLogitsProcessor,
        LogitsProcessors,
        MinPLogitsProcessor,
        MoveDirectionality,
    )

    from vllm_tt_plugin.input_batch import SamplingInputBatch

    cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4))
    min_p = MinPLogitsProcessor(cfg, torch.device("cpu"), False)
    bias = LogitBiasLogitsProcessor(cfg, torch.device("cpu"), False)
    sampling = SamplingInputBatch(4, LogitsProcessors([min_p, bias]))
    sampling.top_k[:] = 1000
    sampling.temperature[:] = 1.0
    builder = sampling.batch_update_builder
    builder.added.append((0, SamplingParams(min_p=0.005), [], []))
    min_p.update_state(builder.get_and_reset(1))
    controller, model = _verifying_controller()
    model.model_capabilities = {}
    runner = controller.runner
    runner.sample_on_device_mode = "all"
    runner.seeded_sampling_policy = "auto"
    runner.num_devices = 4
    runner.tt_data_parallel_size = 1
    runner.vocab_size = 1000
    runner.model_config = SimpleNamespace(logits_processors=[])
    runner.input_batch = SimpleNamespace(
        sampling=sampling,
        req_id_to_index={"a": 0},
        no_penalties=True,
        no_allowed_token_ids=True,
        max_num_logprobs=None,
    )

    def on_device(decode=True):
        return TTModelRunner.check_perform_device_sampling(runner, decode, False)

    runner._decode_layout_changed_since_last_decode = False
    runner.requests = {}
    runner.check_perform_device_sampling = partial(
        TTModelRunner.check_perform_device_sampling, runner
    )
    controller._decode_chain_valid = True
    controller._previous_device_sampling = True
    output = SimpleNamespace(
        num_scheduled_tokens={"a": 1},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_cached_reqs(["a"]),
        pending_structured_output_tokens=False,
    )

    def can_overlap():
        return controller.steady_decode_scheduler_invariants_met(
            output, decode_layout_changed=False
        )

    assert not on_device()
    assert not can_overlap()
    model.model_capabilities["device_sampler_full_vocab"] = True
    # Full vocabulary alone (an adapter without device min_p) keeps min_p rows on the host.
    assert not on_device()
    assert not can_overlap()
    model.model_capabilities["device_decode_min_p"] = True
    assert can_overlap()
    assert not on_device(decode=False)
    assert on_device()
    _submit(controller)
    params = model.calls[-1]["sampling_params"]
    assert params.min_p == pytest.approx([0.005])
    builder.added.append((0, SamplingParams(min_p=0.1), [], []))
    min_p.update_state(builder.get_and_reset(1))
    assert sampling.decode_min_p(4) == pytest.approx([0.1, 0, 0, 0])
    builder.added.append((1, SamplingParams(min_p=0.25), [], []))
    min_p.update_state(builder.get_and_reset(2))
    builder.moved.append((1, 0, MoveDirectionality.UNIDIRECTIONAL))
    min_p.update_state(builder.get_and_reset(1))
    assert sampling.decode_min_p(4) == pytest.approx([0.25, 0, 0, 0])
    assert params.min_p == pytest.approx([0.005])
    sampling.top_p[0] = 0.9
    assert not on_device()
    sampling.top_p[0] = 1.0
    sampling.top_k[0] = 32
    assert not on_device()
    sampling.top_k[0] = 1000
    bias.biases[0] = {4: 1.0}
    assert not on_device()
    assert not can_overlap()


def test_full_vocab_prefill_min_p_is_opt_in_and_selects_scheduled_rows():
    from vllm.v1.sample.logits_processor import (
        LogitBiasLogitsProcessor,
        LogitsProcessors,
        MinPLogitsProcessor,
    )

    from vllm_tt_plugin.input_batch import SamplingInputBatch

    cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4))
    min_p = MinPLogitsProcessor(cfg, torch.device("cpu"), False)
    bias = LogitBiasLogitsProcessor(cfg, torch.device("cpu"), False)
    sampling = SamplingInputBatch(4, LogitsProcessors([min_p, bias]))
    sampling.top_k[:] = 1000
    sampling.temperature[:] = 1.0
    builder = sampling.batch_update_builder
    builder.added.append((0, SamplingParams(min_p=0.005), [], []))
    min_p.update_state(builder.get_and_reset(1))
    controller, model = _verifying_controller()
    model.model_capabilities = {}
    runner = controller.runner
    runner.sample_on_device_mode = "all"
    runner.seeded_sampling_policy = "auto"
    runner.num_devices = 4
    runner.tt_data_parallel_size = 1
    runner.vocab_size = 1000
    runner.model_config = SimpleNamespace(logits_processors=[])
    runner.input_batch = SimpleNamespace(
        sampling=sampling,
        req_id_to_index={"a": 0},
        no_penalties=True,
        no_allowed_token_ids=True,
        max_num_logprobs=None,
    )

    def device():
        return TTModelRunner.check_perform_device_sampling(
            runner, False, False, sampling_rows=[0]
        )

    model.model_capabilities = {"device_sampler_full_vocab": True}
    assert not device()
    model.model_capabilities["device_prefill_min_p"] = True
    assert device()
    builder.added.append((1, SamplingParams(min_p=0.25), [], []))
    min_p.update_state(builder.get_and_reset(2))
    selected = sampling.prefill_min_p([1, 0])
    assert selected.tolist() == pytest.approx([0.25, 0.005])
    builder.added.append((0, SamplingParams(min_p=0.0), [], []))
    min_p.update_state(builder.get_and_reset(2))
    assert sampling.prefill_min_p([0, 1]).tolist() == pytest.approx([0.0, 0.25])
    assert selected.tolist() == pytest.approx([0.25, 0.005])
    runner.seeded_sampling_policy = "host"
    sampling.seed[0] = 55
    assert not device()
    runner.seeded_sampling_policy = "auto"
    assert device()
    runner.input_batch.max_num_logprobs = 1
    assert not device()
    runner.input_batch.max_num_logprobs = None
    assert not TTModelRunner.check_perform_device_sampling(runner, False, True)
    runner.input_batch.no_penalties = False
    assert not device()
    runner.input_batch.no_penalties = True
    sampling.top_p[0] = 0.8
    assert not device()
    sampling.top_p[0] = 1.0
    sampling.top_k[0] = 10
    assert not device()
    sampling.top_k[0] = 1000
    bias.biases[0] = {4: 1.0}
    assert not device()
