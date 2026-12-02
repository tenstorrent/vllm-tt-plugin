# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A front-packed ``TTModelRunner`` fake and the scheduler outputs it consumes.

``front_packed_runner`` binds every ``TTModelRunner`` method to a namespace
that carries only the attributes a host-only step needs, so
``_update_states``, ``_prepare_model_inputs`` and ``submit_prefill`` run as
in production against a caller-supplied model. ``new_request`` and ``step``
build the ``SchedulerOutput`` entries those methods read.
"""

import inspect
from collections.abc import Iterable
from types import SimpleNamespace

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

from vllm_tt_plugin.input_batch import InputBatch
from vllm_tt_plugin.model_runner import TTModelRunner

VOCAB_SIZE = 64
BLOCK_SIZE = 16
MAX_MODEL_LEN = 64
MAX_NUM_REQS = 4
PROMPT_LEN = 4


def front_packed_runner(
    model: object,
    *,
    input_batch: InputBatch | None = None,
    supports_stage_inputs: bool = False,
) -> SimpleNamespace:
    """A front-packed runner fake whose lifecycle and prefill methods are real.

    Parameters
    ----------
    model : object
        The model the runner calls, for example for ``prefill_forward`` and
        ``release_request``.
    input_batch : InputBatch | None
        The persistent batch. Default: an ``InputBatch`` of ``MAX_NUM_REQS``
        rows with no custom logits processors.
    supports_stage_inputs : bool
        The resolved ``supports_stage_inputs`` capability.
    """
    if input_batch is None:
        input_batch = InputBatch(
            max_num_reqs=MAX_NUM_REQS,
            max_model_len=MAX_MODEL_LEN,
            vocab_size=VOCAB_SIZE,
            block_sizes=[BLOCK_SIZE],
        )
    runner = SimpleNamespace(
        model=model,
        input_batch=input_batch,
        requests={},
        encoder_cache={},
        kv_caches=object(),
        trace_mode="none",
        request_specific_rope=False,
        async_decode=SimpleNamespace(note_prefill_submitted=lambda: None),
        _output_tokens_per_step=1,
        _is_block_output_model=False,
        _is_adaptive_block_output=False,
        _num_speculative_tokens=0,
        async_decode_scheduling=False,
        _spec_method=None,
        _spec_supports_narrow_decode=False,
        _spec_drafts_from_model=False,
        _req_accepted_counts={},
        _proposed_draft_token_ids={},
        _ngram_proposer=None,
        _req_state_slot={},
        vllm_config=SimpleNamespace(
            speculative_config=None,
            model_config=SimpleNamespace(max_model_len=MAX_MODEL_LEN),
            scheduler_config=SimpleNamespace(max_num_seqs=MAX_NUM_REQS),
        ),
        tt_per_lane_max_num_seqs=MAX_NUM_REQS,
        tt_data_parallel_size=1,
        max_num_blocks_per_req=MAX_MODEL_LEN // BLOCK_SIZE,
        supports_stage_inputs=supports_stage_inputs,
        supports_stage_outputs=False,
        supports_prefill_next_token_ids=False,
        model_config=SimpleNamespace(
            is_multimodal_model=False, max_model_len=MAX_MODEL_LEN
        ),
        check_perform_device_sampling=lambda **_: False,
        _block_tables_per_layer=lambda _: None,
        _decode_state_slot_remap=lambda row_req_ids: None,
        _sampling_params_for_padded_decode=lambda params, req_indices, n: params,
        _decode_layout_changed_since_last_decode=False,
        note_decode_layout_consumed=lambda: None,
        note_decode_state_slots_settled=lambda: None,
    )
    for name, member in vars(TTModelRunner).items():
        if hasattr(runner, name):
            continue
        if isinstance(member, staticmethod):
            setattr(runner, name, member.__func__)
        elif isinstance(member, classmethod):
            setattr(runner, name, member.__func__.__get__(TTModelRunner))
        elif inspect.isfunction(member):
            setattr(runner, name, member.__get__(runner))
    return runner


def new_request(req_id: str) -> NewRequestData:
    """A greedy request of ``PROMPT_LEN`` tokens as the scheduler admits it."""
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=[1] * PROMPT_LEN,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0.0),
        pooling_params=None,
        block_ids=([0],),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=[1] * PROMPT_LEN,
    )


def step(
    *,
    new: Iterable[NewRequestData] = (),
    scheduled: dict[str, int] | None = None,
    finished: Iterable[str] = (),
    preempted: Iterable[str] = (),
) -> SchedulerOutput:
    """A scheduler output with no cached requests.

    Parameters
    ----------
    new : Iterable[NewRequestData]
        The ``scheduled_new_reqs`` entries.
    scheduled : dict[str, int] | None
        Request id -> tokens scheduled this step.
    finished, preempted : Iterable[str]
        Request ids whose lifetime ends this step.
    """
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = list(new)
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=[],
        resumed_req_ids=set(),
        new_token_ids=[],
        all_token_ids={},
        new_block_ids=[],
        num_computed_tokens=[],
        num_output_tokens=[],
    )
    output.num_scheduled_tokens = dict(scheduled or {})
    output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
    output.finished_req_ids = set(finished)
    output.preempted_req_ids = set(preempted)
    return output
