# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Find structured-output requests in a step and place their grammar masks.

vLLM returns one packed grammar bitmask per step, with rows in the order of its
structured request IDs. TT decodes rows in its own batch order. This module
finds the structured requests a step schedules, records the ones a decode
submits, and moves each request's mask row to the TT row that decodes it.

Entry points:

- ``uses_structured_output``: whether vLLM holds a grammar for a cached
  request.
- ``get_scheduled_structured_req_ids``: the scheduled structured
  requests; callers use it to choose host or device sampling.
- ``has_unseen_grammar``: whether vLLM has a grammar for the step that the
  runner's cached requests do not carry; such a step samples on the host.
- ``check_decode_structured_rows``: check that each scheduled structured
  request has a decode row, before submission.
- ``reorder_grammar_bitmask``: one mask row per TT row, for a step
  that commits one token per row.
- ``unpack_spec_grammar_bitmask``: the same for a speculating launch, where
  vLLM gives each request a block of rows.

The module does not apply masks or sample.
"""

from __future__ import annotations

__all__ = (
    "uses_structured_output",
    "get_scheduled_structured_req_ids",
    "has_unseen_grammar",
    "check_decode_structured_rows",
    "reorder_grammar_bitmask",
    "unpack_spec_grammar_bitmask",
)

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from vllm_tt_plugin.exceptions import VTTRuntimeError

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_tt_plugin.request_state import CachedRequestState


def uses_structured_output(req_state: object) -> bool:
    """Return whether vLLM holds a grammar for a cached request.

    True when the request's sampling parameters set ``structured_outputs``, or
    when its ``TTCachedRequestState.use_structured_output`` is set: vLLM keeps
    a request's grammar when a streaming-input continuation replaces its
    sampling parameters with ones that set no ``structured_outputs``, and
    still sends a mask row for it at sample time.

    Parameters
    ----------
    req_state : object
        A cached request state, or ``None``.

    Returns
    -------
    bool
        Whether the request is structured for vLLM.
    """
    if getattr(req_state, "use_structured_output", False):
        return True
    params = getattr(req_state, "sampling_params", None)
    return params is not None and params.structured_outputs is not None


def get_scheduled_structured_req_ids(
    requests: Mapping[str, CachedRequestState],
    scheduler_output: SchedulerOutput,
) -> frozenset[str]:
    """Return the scheduled requests that have structured-output parameters.

    Decode callers require rows for all returned IDs. Prefill callers can
    exclude intermediate chunks, which must not sample a token.

    Parameters
    ----------
    requests : Mapping[str, CachedRequestState]
        The runner's cached requests, by request ID.
    scheduler_output : SchedulerOutput
        The step's scheduler output; its ``num_scheduled_tokens`` keys are the
        scheduled request IDs.

    Returns
    -------
    frozenset[str]
        Scheduled IDs whose cached request is structured
        (``uses_structured_output``). IDs missing from ``requests`` are left
        out.
    """
    return frozenset(
        req_id
        for req_id in scheduler_output.num_scheduled_tokens
        if uses_structured_output(requests.get(req_id))
    )


def has_unseen_grammar(
    requests: Mapping[str, CachedRequestState],
    scheduler_output: SchedulerOutput,
) -> bool:
    """Return whether vLLM has a grammar for the step that the runner cannot see.

    vLLM sets ``pending_structured_output_tokens`` when a scheduled request
    with a grammar has a token in flight. ``uses_structured_output`` finds
    such a request also after a streaming continuation replaced its sampling
    parameters with plain ones. A step where vLLM marks a structured token
    pending and no scheduled cached request is structured has a grammar the
    runner cannot place; it must keep its logits for the host and must not run
    ahead of the mask vLLM sends at sample time.

    Parameters
    ----------
    requests : Mapping[str, CachedRequestState]
        The runner's cached requests, by request ID.
    scheduler_output : SchedulerOutput
        The step's scheduler output.

    Returns
    -------
    bool
        True when vLLM marks a structured token pending and no scheduled
        cached request is structured (``uses_structured_output``).
    """
    return bool(
        scheduler_output.pending_structured_output_tokens
    ) and not get_scheduled_structured_req_ids(requests, scheduler_output)


def check_decode_structured_rows(
    scheduled_req_ids: Collection[str],
    row_req_ids: Sequence[str | None],
) -> frozenset[str]:
    """Check that every scheduled structured request has a decode row.

    The result is later passed to ``reorder_grammar_bitmask`` as
    ``required_req_ids``.

    Parameters
    ----------
    scheduled_req_ids : Collection[str]
        Scheduled structured request IDs, from
        ``get_scheduled_structured_req_ids``.
    row_req_ids : Sequence[str or None]
        Request ID of each decode row; ``None`` for an empty row.

    Returns
    -------
    frozenset[str]
        ``scheduled_req_ids``, recorded as the decode's structured requests.

    Raises
    ------
    VTTRuntimeError
        A scheduled structured request has no decode row.
    """
    captured_ids = frozenset(scheduled_req_ids)
    local_row_ids = {req_id for req_id in row_req_ids if req_id is not None}
    missing_ids = sorted(captured_ids - local_row_ids)
    if missing_ids:
        raise VTTRuntimeError(
            "scheduled structured requests are absent from the submitted TT "
            f"decode rows: {missing_ids}"
        )
    return captured_ids


def reorder_grammar_bitmask(
    *,
    bitmask: torch.Tensor,
    bitmask_req_ids: Sequence[str],
    row_req_ids: Sequence[str | None],
    num_rows: int,
    required_req_ids: Collection[str] | None = None,
    mask_stride: int = 1,
) -> torch.Tensor:
    """Move each request's grammar mask row to the TT row that decodes it.

    vLLM orders mask rows by structured request; TT orders rows by batch slot.
    The result has one mask row per TT row, for a step that commits one token
    per row.

    A mask row packs one bit per vocabulary token into int32 words: bit ``j``
    of word ``w`` allows token ``32 * w + j``. ``-1`` has every bit set and
    allows every token. This function copies whole rows and never reads the
    bits.

    Parameters
    ----------
    bitmask : torch.Tensor
        vLLM's packed mask, int32 of shape ``[len(bitmask_req_ids) *
        mask_stride, W]``, with ``W = ceil(vocab_size / 32)``.
    bitmask_req_ids : Sequence[str]
        Request ID of each block of ``mask_stride`` mask rows, in mask order.
    row_req_ids : Sequence[str or None]
        Request ID of each TT row; ``None`` for a row without a request. Only
        the first ``num_rows`` entries are read.
    num_rows : int
        Number of TT rows, and of rows in the result.
    required_req_ids : Collection[str] or None, optional
        Structured requests the step submitted, from
        ``check_decode_structured_rows``, which already checked that
        each has a TT row. When given (strict mode), each must have a mask
        block, and only their rows are mapped. When ``None`` (relaxed mode),
        every request with a block is mapped. Relaxed mode serves async
        steps: a request that finished while its step was in flight gets no
        block, and vLLM drops its token.
    mask_stride : int, optional
        Mask rows per request: ``num_speculative_tokens + 1`` on a speculating
        launch (see ``grammar_mask_stride``), else 1. Only the first row of
        each block is read: the grammar at the request's committed output.

    Returns
    -------
    torch.Tensor
        A new ``[num_rows, W]`` mask with ``bitmask``'s dtype and device. Rows
        without a mapped request are ``-1``.

    Raises
    ------
    VTTRuntimeError
        ``bitmask`` does not have ``mask_stride`` rows per ID in
        ``bitmask_req_ids``, so the runner's speculation setting and vLLM's
        block layout disagree. In strict mode, also when a required request
        has no mask block; its row would otherwise sample without its grammar.

    Examples
    --------
    A 64-token vocabulary packs into two words per row. ``a`` allows tokens 0
    and 1 (``0b11`` in word 0); ``b`` allows token 32 (bit 0 of word 1). TT
    decodes ``b`` in row 0, a plain request in row 1, and ``a`` in row 2. No
    TT hardware is needed.

    >>> import torch
    >>> from vllm_tt_plugin.structured_output import reorder_grammar_bitmask
    >>> bitmask = torch.tensor([[0b11, 0], [0, 0b1]], dtype=torch.int32)
    >>> reorder_grammar_bitmask(
    ...     bitmask=bitmask,
    ...     bitmask_req_ids=["a", "b"],
    ...     row_req_ids=["b", "plain", "a"],
    ...     num_rows=3,
    ...     required_req_ids={"a", "b"},
    ... ).tolist()
    [[0, 1], [-1, -1], [3, 0]]

    Relaxed mode: ``a`` finished while its async step was in flight, and vLLM
    sent no block for it. Its row stays all-allowed. Strict mode raises.

    >>> only_b = bitmask[1:]
    >>> reorder_grammar_bitmask(
    ...     bitmask=only_b,
    ...     bitmask_req_ids=["b"],
    ...     row_req_ids=["a", "b"],
    ...     num_rows=2,
    ... ).tolist()
    [[-1, -1], [0, 1]]
    >>> reorder_grammar_bitmask(
    ...     bitmask=only_b,
    ...     bitmask_req_ids=["b"],
    ...     row_req_ids=["a", "b"],
    ...     num_rows=2,
    ...     required_req_ids={"a", "b"},
    ... )  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    vllm_tt_plugin.exceptions.VTTRuntimeError: ... missing TT batch request IDs: ['a']
    """
    if bitmask.shape[0] != len(bitmask_req_ids) * mask_stride:
        raise VTTRuntimeError(
            "grammar bitmask row count must match request IDs, got "
            f"rows={bitmask.shape[0]}, request_ids={len(bitmask_req_ids)}"
            f", rows per request={mask_stride}"
        )

    block_start = {req_id: i * mask_stride for i, req_id in enumerate(bitmask_req_ids)}
    if required_req_ids is None:
        mapped_req_ids: Collection[str] = block_start.keys()
    else:
        missing_ids = sorted(set(required_req_ids) - block_start.keys())
        if missing_ids:
            raise VTTRuntimeError(
                "sample-time grammar output is missing TT batch request IDs: "
                f"{missing_ids}"
            )
        mapped_req_ids = set(required_req_ids)

    reordered = torch.full(
        (num_rows, bitmask.shape[1]), -1, dtype=bitmask.dtype, device=bitmask.device
    )
    for row, req_id in enumerate(row_req_ids[:num_rows]):
        if req_id in mapped_req_ids:
            reordered[row] = bitmask[block_start[req_id]]

    return reordered


def unpack_spec_grammar_bitmask(
    *,
    bitmask: torch.Tensor,
    bitmask_req_ids: Sequence[str],
    filled_rows: Mapping[str, int],
    row_req_ids: Sequence[str | None],
    num_rows: int,
    width: int | None,
    mask_stride: int,
    required_req_ids: Collection[str] | None = None,
) -> torch.Tensor:
    """Move a speculating launch's grammar mask blocks to the TT rows.

    On a speculating launch, vLLM's ``StructuredOutputManager.grammar_bitmask``
    gives each structured request a block of ``mask_stride``
    (``num_speculative_tokens + 1``) consecutive rows. It fills the first
    ``1 + len(scheduled_spec_decode_tokens[req])`` of them: row ``j`` is the
    grammar after the request's first ``j`` scheduled drafts, and the last
    filled row is the bonus. It leaves the rest of the block unwritten. An
    async launch reserves ``-1`` placeholder drafts on every step, prefill and
    plain decode included, so a request fills several rows even when nothing
    is verified. Row 0 is always the grammar at the committed output.

    Rows pack one bit per vocabulary token into int32 words, as in
    ``reorder_grammar_bitmask``; ``-1`` allows every token. This function
    copies whole rows and never reads the bits.

    Parameters
    ----------
    bitmask : torch.Tensor
        vLLM's packed mask, int32 of shape ``[len(bitmask_req_ids) *
        mask_stride, W]``, with ``W = ceil(vocab_size / 32)``.
    bitmask_req_ids : Sequence[str]
        Request ID of each block, in mask order.
    filled_rows : Mapping[str, int]
        Rows vLLM filled in each request's block this step, from
        ``TTModelRunner._spec_grammar_rows_per_request``. It covers every
        scheduled request. Read only when ``width`` is given.
    row_req_ids : Sequence[str or None]
        Request ID of each TT row; ``None`` for a row without a request. Only
        the first ``num_rows`` entries are read.
    num_rows : int
        Number of TT rows, and of rows in the result.
    width : int or None
        ``None`` for a step that commits one token per row. Otherwise the
        verify width: mask columns per row.
    mask_stride : int
        Rows per block, from ``grammar_mask_stride``.
    required_req_ids : Collection[str] or None, optional
        Structured requests the step submitted. When given (strict mode),
        each must have a block. When ``None`` (relaxed mode), a request
        without a block keeps its rows all-allowed; see
        ``reorder_grammar_bitmask``. Either way, every row whose request has
        a block is mapped.

    Returns
    -------
    torch.Tensor
        A new mask with ``bitmask``'s dtype and device. ``width=None``:
        ``[num_rows, W]``, each request's row 0. ``width=w``:
        ``[num_rows, w, W]``; column ``j`` is the request's row ``j`` while
        ``j`` is below its filled-row count, and ``-1`` after that. Rows
        without a mapped request are ``-1`` throughout.

    Raises
    ------
    VTTRuntimeError
        ``bitmask`` does not have ``mask_stride`` rows per ID in
        ``bitmask_req_ids``, so the runner's speculation setting and vLLM's
        block layout disagree. In strict mode, also when a required request
        has no block; its rows would otherwise sample without its grammar.

    Examples
    --------
    Two drafts give each request a block of three rows; a 32-token vocabulary
    fits one word per row. ``a`` filled all three rows (two drafts); ``b``
    filled one (no drafts), so its other two rows are unwritten. TT decodes
    ``b`` in row 0 and ``a`` in row 1. No TT hardware is needed.

    >>> import torch
    >>> from vllm_tt_plugin.structured_output import unpack_spec_grammar_bitmask
    >>> bitmask = torch.tensor(
    ...     [[0b001], [0b010], [0b100], [0b1000], [0], [0]], dtype=torch.int32
    ... )
    >>> layout = dict(
    ...     bitmask=bitmask,
    ...     bitmask_req_ids=["a", "b"],
    ...     filled_rows={"a": 3, "b": 1},
    ...     row_req_ids=["b", "a"],
    ...     num_rows=2,
    ...     mask_stride=3,
    ... )

    A verify of width 3 gets one mask per candidate column; ``b``'s unfilled
    columns stay all-allowed.

    >>> unpack_spec_grammar_bitmask(**layout, width=3)[:, :, 0].tolist()
    [[8, -1, -1], [1, 2, 4]]

    A step that commits one token per row reads row 0 of each block.

    >>> unpack_spec_grammar_bitmask(**layout, width=None).tolist()
    [[8], [1]]
    """
    if bitmask.shape[0] != len(bitmask_req_ids) * mask_stride:
        raise VTTRuntimeError(
            f"the grammar bitmask has {int(bitmask.shape[0])} rows, but "
            f"{len(bitmask_req_ids)} structured requests at "
            f"{mask_stride} rows each need {len(bitmask_req_ids) * mask_stride}; "
            "the scheduler and this step disagree about how many rows each "
            "request owns"
        )
    block_start = {req_id: i * mask_stride for i, req_id in enumerate(bitmask_req_ids)}
    if required_req_ids is not None:
        missing_ids = sorted(set(required_req_ids) - block_start.keys())
        if missing_ids:
            raise VTTRuntimeError(
                "sample-time grammar output is missing TT batch request IDs: "
                f"{missing_ids}"
            )

    words = bitmask.shape[1]
    shape = (num_rows, words) if width is None else (num_rows, width, words)
    unpacked = torch.full(shape, -1, dtype=bitmask.dtype, device=bitmask.device)
    for row, req_id in enumerate(row_req_ids[:num_rows]):
        start = block_start.get(req_id)
        if start is None:
            continue
        if width is None:
            unpacked[row] = bitmask[start]
        else:
            columns = min(width, filled_rows[req_id])
            unpacked[row, :columns] = bitmask[start : start + columns]
    return unpacked


def grammar_mask_stride(num_speculative_tokens: int) -> int:
    """Rows of vLLM's grammar bitmask that each structured request owns.

    ``StructuredOutputManager.grammar_bitmask`` gives every structured request a
    block of ``num_speculative_tokens + 1`` rows, however many drafts it
    scheduled. TT's ``num_speculative_tokens`` is the spec plan's
    ``effective_k``, which the platform writes back to vLLM's config.
    """
    return num_speculative_tokens + 1
