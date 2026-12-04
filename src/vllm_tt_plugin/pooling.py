# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Pooling models (``runner="pooling"``) on TT: one prefill per request, no sampling.

``execute_pooling_step`` serves native pooling adapters and generative adapters
converted with ``--convert embed``. Native adapters return per-token states;
converted adapters return only the last token's final hidden state, with a
pooler attached by ``TTModelLoader``. The runner applies the upstream pooler
with each request's ``PoolingParams`` so projection, dimensions, and activation
retain upstream semantics. Each request finishes after one step; the generation
runner's persistent request batch is not used.
"""

from __future__ import annotations

__all__ = ("supported_pooling_tasks", "execute_pooling_step")

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

from vllm_tt_plugin.exceptions import VTTRuntimeError, VTTValueError

if TYPE_CHECKING:
    from vllm.model_executor.layers.pooler import Pooler
    from vllm.pooling_params import PoolingParams
    from vllm.tasks import PoolingTask
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput


class _PoolingModel(Protocol):
    """The model-owned pooler and TT prefill operation used by this runner."""

    pooler: Pooler

    def prefill_forward(
        self,
        tokens: torch.Tensor,
        prompt_lens: list[int],
        **kwargs: object,
    ) -> torch.Tensor | Sequence[torch.Tensor]:
        """Return per-token states, or last-token states for explicit conversion."""
        ...


def supported_pooling_tasks(model: _PoolingModel) -> list[PoolingTask]:
    """Return the model pooler's tasks, or no tasks when it has no pooler."""
    pooler = getattr(model, "pooler", None)
    return [] if pooler is None else sorted(pooler.get_supported_tasks())


def execute_pooling_step(
    model: _PoolingModel,
    scheduler_output: SchedulerOutput,
    last_token_only: bool = False,
    kv_cache: object = None,
    max_num_blocks: int = 0,
    enable_trace: bool = True,
) -> ModelRunnerOutput:
    """Prefill whole requests and apply their upstream pooler.

    Parameters
    ----------
    model : _PoolingModel
        Initialized TT adapter supplying ``prefill_forward`` and an upstream
        compatible ``pooler``. Converted adapters require a LAST pooler.
    scheduler_output : SchedulerOutput
        New requests with complete, uncomputed prompts, supported pooling
        parameters, and, for conversion, allocated KV block IDs. Pooler defaults
        are applied to each request's ``pooling_params`` in place.
    last_token_only : bool, optional
        Use a converted generative adapter with ``return_hidden_states=True``.
        Its output is ``[1, hidden_size]``, already selected at the last real
        token. The default, False, uses native per-token output shaped
        ``[prompt_len, features]``.
    kv_cache : object, optional
        Borrowed runner-owned KV storage for a converted generative adapter.
        Defaults to None and is unused for native pooling.
    max_num_blocks : int, optional
        Page-table width prepared by the runner's KV initialization and warmup.
        Must fit every converted request's allocated blocks. Defaults to zero
        and is unused for native pooling.
    enable_trace : bool, optional
        Whether converted prefill may replay traces, as selected by the runner's
        ``trace_mode``. Defaults to True and is unused for native pooling.

    Raises
    ------
    VTTValueError
        A request lacks supported pooling parameters, or conversion receives
        other than one KV group.
    VTTRuntimeError
        The scheduler supplies continuing requests or incomplete or previously
        computed prompts. Also raised when allocated blocks exceed the prepared
        page-table width, or converted prefill returns something other than a
        tensor shaped ``[1, hidden_size]``.

    Notes
    -----
    Converted output uses compact cursor offsets while retaining the actual
    prompt lengths and completion metadata. The upstream LAST pooler and
    embedding head still own projection, dimensions, and normalization.

    Examples
    --------
    Pool a two-token prompt using CPU doubles; no TT device is required.
    LAST selects the final state ``[0, 4]`` and normalizes it to ``[0, 1]``:

    >>> from types import SimpleNamespace
    >>> from unittest.mock import Mock
    >>> import torch
    >>> from vllm.pooling_params import PoolingParams
    >>> from vllm.model_executor.layers.pooler.activations import PoolerNormalize
    >>> from vllm.model_executor.layers.pooler.seqwise.heads import EmbeddingPoolerHead
    >>> from vllm.model_executor.layers.pooler.seqwise.methods import LastPool
    >>> from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
    >>> pooler = SequencePooler(
    ...     pooling=LastPool(), head=EmbeddingPoolerHead(activation=PoolerNormalize())
    ... )
    >>> request = SimpleNamespace(
    ...     req_id="doc",
    ...     prompt_token_ids=[10, 20],
    ...     num_computed_tokens=0,
    ...     pooling_params=PoolingParams(task="embed", use_activation=True),
    ...     mm_features=[],
    ... )
    >>> step = SimpleNamespace(
    ...     scheduled_new_reqs=[request],
    ...     scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
    ...     num_scheduled_tokens={"doc": 2},
    ... )
    >>> model = SimpleNamespace(
    ...     pooler=pooler,
    ...     prefill_forward=Mock(return_value=[torch.tensor([[3.0, 0.0], [0.0, 4.0]])]),
    ... )
    >>> output = execute_pooling_step(model, step)
    >>> output.pooler_output[0].tolist()
    [0.0, 1.0]
    """
    # Pooling has no continuation step or persistent generation request batch.
    if scheduler_output.scheduled_cached_reqs.req_ids:
        raise VTTRuntimeError(
            "TT pooling requires new requests only; continuing request IDs: "
            f"{scheduler_output.scheduled_cached_reqs.req_ids}"
        )

    new_reqs = scheduler_output.scheduled_new_reqs
    if not new_reqs:
        return EMPTY_MODEL_RUNNER_OUTPUT

    pooler = model.pooler
    tasks = pooler.get_supported_tasks()
    req_ids: list[str] = []
    params: list[PoolingParams] = []
    prompts: list[list[int]] = []
    states: list[torch.Tensor] = []
    for new_req in new_reqs:
        pooling_params = new_req.pooling_params
        # A request needs a task the attached pooler can actually execute.
        if pooling_params is None or pooling_params.task not in tasks:
            raise VTTValueError(
                f"Request {new_req.req_id!r}: unsupported pooling task "
                f"{getattr(pooling_params, 'task', None)!r}; "
                f"supported tasks: {sorted(tasks)}"
            )

        prompt = new_req.prompt_token_ids or []
        scheduled = scheduler_output.num_scheduled_tokens[new_req.req_id]
        # This path cannot combine cached prefixes or chunks into a full state.
        if new_req.num_computed_tokens != 0 or scheduled != len(prompt):
            raise VTTRuntimeError(
                f"Request {new_req.req_id!r}: TT pooling requires a whole uncomputed "
                f"prompt; prompt_tokens={len(prompt)}, scheduled_tokens={scheduled}, "
                f"computed_tokens={new_req.num_computed_tokens}"
            )

        pooler.get_pooling_updates(pooling_params.task).apply(pooling_params)
        tokens = torch.tensor([prompt], dtype=torch.long)
        kwargs = _multi_modal_kwargs(new_req)
        if last_token_only:
            # Conversion passes one page table, with no per-group routing.
            if len(new_req.block_ids) != 1:
                raise VTTValueError(
                    f"Request {new_req.req_id!r}: TT embedding conversion requires "
                    f"one KV group; got {len(new_req.block_ids)}"
                )

            (blocks,) = new_req.block_ids
            # Allocated block IDs must fit the width used during model warmup.
            if len(blocks) > max_num_blocks:
                raise VTTRuntimeError(
                    f"Request {new_req.req_id!r}: {len(blocks)} KV blocks exceed "
                    f"page-table width {max_num_blocks}"
                )

            page_table = torch.zeros((1, max_num_blocks), dtype=torch.int32)
            page_table[0, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
            state = model.prefill_forward(
                tokens,
                prompt_lens=[len(prompt)],
                page_table=page_table,
                kv_cache=kv_cache,
                return_hidden_states=True,
                enable_trace=enable_trace,
                **kwargs,
            )

            # Compact LAST pooling needs exactly one feature row per request.
            if (
                not isinstance(state, torch.Tensor)
                or state.ndim != 2
                or state.shape[0] != 1
            ):
                actual = (
                    f"shape {tuple(state.shape)}"
                    if isinstance(state, torch.Tensor)
                    else type(state).__name__
                )
                raise VTTRuntimeError(
                    f"Request {new_req.req_id!r}: TT embedding prefill expected a "
                    f"tensor shaped [1, hidden_size]; got {actual}"
                )

        else:
            (state,) = model.prefill_forward(
                tokens, prompt_lens=[len(prompt)], **kwargs
            )

        req_ids.append(new_req.req_id)
        params.append(pooling_params)
        prompts.append(prompt)
        states.append(state)

    lens = [len(prompt) for prompt in prompts]
    prompt_lens = torch.tensor(lens, dtype=torch.int32)
    # As vLLM's GPU runner: the CPU IDs only, and only when a pooler asks (STEP).
    needs_ids = any(p.requires_token_ids for p in params)
    metadata = PoolingMetadata(
        prompt_lens=prompt_lens,
        prompt_token_ids=None,
        prompt_token_ids_cpu=_prompt_token_ids_cpu(prompts) if needs_ids else None,
        pooling_params=params,
        pooling_states=[PoolingStates() for _ in params],
    )

    hidden_states = torch.cat(states)
    metadata.build_pooling_cursor(
        np.array(lens),
        prompt_lens,
        device=hidden_states.device,
        query_start_loc_gpu=(
            torch.arange(len(lens) + 1, device=hidden_states.device)
            if last_token_only
            else None
        ),
    )

    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[[] for _ in req_ids],
        pooler_output=list(
            pooler(hidden_states=hidden_states, pooling_metadata=metadata)
        ),
    )


def _multi_modal_kwargs(new_req: NewRequestData) -> dict[str, list]:
    """The request's multimodal fields as one user of a batch: field -> [per item]."""
    fields: dict[str, list] = {}
    items = [f.data for f in new_req.mm_features or () if f.data is not None]
    for item in items:
        for key in item:
            fields.setdefault(key, [])
    for key, values in fields.items():
        values.extend(item[key].data if key in item else None for item in items)
    return {key: [values] for key, values in fields.items()}


def _prompt_token_ids_cpu(prompts: list[list[int]]) -> torch.Tensor:
    """Pad a nonempty prompt batch as CPU int64 ``[num_reqs, max_len]``."""
    return pad_sequence(
        [torch.tensor(prompt, dtype=torch.long, device="cpu") for prompt in prompts],
        batch_first=True,
        padding_value=-1,
    )
