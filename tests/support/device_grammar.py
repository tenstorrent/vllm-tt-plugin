# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Builders for device-grammar runner tests.

Real ``TTModelInput``, ``TTDecodeSubmission``, ``GrammarOutput`` and
``CachedRequestState`` values for one decode step. The tests call real
``TTModelRunner`` and ``TTAsyncDecodeController`` methods on fake runners built
from these values.
"""

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import GrammarOutput

from vllm_tt_plugin.async_decode import TTDecodeSubmission
from vllm_tt_plugin.model_input import TTModelInput
from vllm_tt_plugin.model_runner import _SyncForward
from vllm_tt_plugin.request_state import CachedRequestState

VOCAB_WORDS = 2
"""Packed int32 words per grammar mask row."""


def model_input(**overrides: Any) -> TTModelInput:
    """Build a one-row decode input with no grammar mask.

    Parameters
    ----------
    **overrides
        ``TTModelInput`` fields to replace. Unless overridden,
        ``grammar_row_req_ids`` follows ``row_req_ids``, padded with ``None``
        to the row count of ``input_tokens``.

    Returns
    -------
    TTModelInput
        A real frozen input, so ``dataclasses.replace`` works on it.
    """
    fields: dict[str, Any] = dict(
        input_tokens=torch.zeros((1, 1), dtype=torch.int32),
        input_positions=torch.zeros((1,), dtype=torch.int32),
        prompt_lens=None,
        block_tables=torch.zeros((1, 1), dtype=torch.int32),
        block_tables_per_group=[torch.zeros((1, 1), dtype=torch.int32)],
        block_tables_per_layer=None,
        unpadded_batch_size=1,
        tt_sampling_params=object(),
        multi_modal_kwargs={},
        perform_device_sampling=False,
        grammar_bitmask=[None],
        logitsprocs_list=[None],
        bad_words_token_ids_list=[{}],
        allowed_token_ids_mask_list=[None],
        generators_list=[{}],
        max_num_logprobs=[None],
        row_req_ids=["req-0"],
    )
    fields.update(overrides)
    if "grammar_row_req_ids" not in overrides:
        row_req_ids = fields["row_req_ids"] or []
        num_rows = fields["input_tokens"].shape[0]
        fields["grammar_row_req_ids"] = tuple(row_req_ids) + (None,) * (
            num_rows - len(row_req_ids)
        )
    return TTModelInput(**fields)


def deferred_decode_input(
    structured: tuple[str, ...], plain: tuple[str, ...] = ()
) -> TTModelInput:
    """Build a decode input submitted with deferred device sampling.

    Parameters
    ----------
    structured : tuple[str, ...]
        Request IDs with a grammar; they take the first rows.
    plain : tuple[str, ...], optional
        Request IDs without a grammar; they take the rows after.
    """
    req_ids = [*structured, *plain]
    return model_input(
        input_tokens=torch.zeros((len(req_ids), 1), dtype=torch.int32),
        row_req_ids=req_ids,
        structured_output_req_ids=frozenset(structured),
        perform_device_sampling=True,
        defer_device_sampling=True,
    )


def grammar(num_structured: int) -> GrammarOutput:
    """Build grammar output for ``req-0`` .. ``req-{num_structured - 1}``.

    Mask row ``i`` holds the distinct values ``2i`` and ``2i + 1``.
    """
    bitmask = np.arange(num_structured * VOCAB_WORDS, dtype=np.int32).reshape(
        num_structured, VOCAB_WORDS
    )
    req_ids = [f"req-{i}" for i in range(num_structured)]
    return GrammarOutput(structured_output_request_ids=req_ids, grammar_bitmask=bitmask)


def live_grammar() -> GrammarOutput:
    """Build grammar output with one mask row ``[7, 8]``, for ``req-live``."""
    return GrammarOutput(
        structured_output_request_ids=["req-live"],
        grammar_bitmask=np.array([[7, 8]], dtype=np.int32),
    )


def request_state(req_id: str, *, structured: bool = False) -> CachedRequestState:
    """Build a live greedy decode request with one prompt and one output token.

    Parameters
    ----------
    req_id : str
        Request ID.
    structured : bool
        Give the request a JSON-object grammar.
    """
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[0],
        mm_features=None,
        sampling_params=SamplingParams(
            temperature=0.0,
            structured_outputs=(
                StructuredOutputsParams(json_object=True) if structured else None
            ),
        ),
        generator=None,
        block_ids=([0],),
        num_computed_tokens=1,
        output_token_ids=[0],
    )


def sync_forward(received_input: TTModelInput) -> _SyncForward:
    """Build a submitted host-sampled decode forward for ``received_input``."""
    return _SyncForward(
        tt_out=object(),
        tt_log_probs=None,
        sampling_params=object(),
        model_input=received_input,
        batch_size_per_dp=[1],
        perform_device_sampling=False,
        is_decode=True,
    )


def deferred_submission(num_rows: int) -> TTDecodeSubmission:
    """Build a decode submission whose sampling waits for the grammar mask.

    ``num_rows`` is the row count of the single data-parallel replica.
    """
    return TTDecodeSubmission(
        tt_out=object(),
        read_events=None,
        batch_size_per_dp=[num_rows],
        sampling_params=SimpleNamespace(enable_log_probs=torch.tensor([False])),
        perform_device_sampling=True,
        device_sampling_params=object(),
        deferred_device_sampling=True,
    )
