# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.sampling_params import SamplingType
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import LogprobsLists, LogprobsTensors

from vllm_tt_plugin.block_table import MultiGroupBlockTable
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.logprobs import build_device_logprobs
from vllm_tt_plugin.model_input import (
    TTCompactedHostLogits,
    TTModelInput,
    TTSamplingParams,
    slice_tt_sampling_params,
)
from vllm_tt_plugin.request_state import CachedRequestState
from vllm_tt_plugin.sample.logits_processor import (
    BatchUpdate,
    BatchUpdateBuilder,
    LogitBiasLogitsProcessor,
    LogitsProcessors,
    MinPLogitsProcessor,
    MinTokensLogitsProcessor,
    MoveDirectionality,
)
from vllm_tt_plugin.sample.metadata import SamplingMetadata
from vllm_tt_plugin.spec_admission import SUPPORTS_SPEC_DEVICE_TOP_P
from vllm_tt_plugin.spec_decode import ACCEPT_MODE_LOGITS
from vllm_tt_plugin.structured_output import (
    check_decode_structured_rows,
    get_scheduled_structured_req_ids,
    uses_structured_output,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_tt_plugin.lane_scheduler import TTStepPlan
    from vllm_tt_plugin.model_runner import TTModelRunner

logger = init_tt_logger(__name__)

# Sentinel value for None seed. vLLM treats -1 as equivalent to None
# (see SamplingParams.__post_init__), so we use -1 as the sentinel.
SEED_NONE_SENTINEL = -1

# Sentinel for logprobs=None (disabled). Can't use 0 because
# SamplingParams.logprobs=0 means "return the sampled token's logprob".
# Can't use -1 because SamplingParams.logprobs=-1 means "all vocab logprobs".
# although -1 gets remapped before writing to SamplingInputBatch.num_logprobs
LOGPROBS_NONE_SENTINEL = -2


def prefill_next_token_ids(
    token_ids: torch.Tensor,
    rows: Sequence[int] | np.ndarray,
    prompt_lens: np.ndarray,
    intermediate_prefill_mask: torch.Tensor,
) -> torch.Tensor:
    """The ``next_token_ids`` of a prefill step, int64, one per row.

    Row ``i`` holds the token at position ``prompt_lens[i]`` when its chunk is
    intermediate, the first token of the request's next chunk, and -1 when the
    chunk ends the scheduled sequence. A model that fills a drafter cache
    during prefill needs that token for the chunk's last position: an MTP or
    EAGLE position ``p`` takes the token at ``p + 1``, which is how vLLM's own
    drafters treat a partial prefill. The ``tokens`` a prefill receives stop
    at the step's largest chunk end, so a lone intermediate row's next token
    is not among them. ``token_ids`` is the persistent batch's token buffer,
    ``rows`` the step's rows in it.
    """
    rows_t = torch.as_tensor(np.asarray(rows, dtype=np.int64).reshape(-1))
    ends = torch.as_tensor(np.asarray(prompt_lens, dtype=np.int64).reshape(-1))
    inter = torch.as_tensor(intermediate_prefill_mask, dtype=torch.bool).reshape(-1)
    out = torch.full((int(rows_t.numel()),), -1, dtype=torch.int64)
    if bool(inter.any()):
        out[inter] = token_ids[rows_t[inter], ends[inter]].to(torch.int64)
    return out


def log_prefill_chunks(
    input_batch,
    req_indices,
    input_positions: np.ndarray,
    prompt_lens: np.ndarray,
    intermediate_prefill_mask: torch.Tensor,
    cached_reqs,
    output_tokens_per_step: int,
) -> None:
    """Log one line per scheduled chunk of a prefill that runs in parts.

    Neither vLLM's /metrics nor its iteration stats show that a prompt was
    split: an intermediate chunk emits no token. This line is the per-request
    evidence that chunked prefill ran. A row is a chunk of a split prefill when
    it stops short of the sequence end (an intermediate chunk), or when it is
    a running request that resumes prefill work mid-way (a continuation,
    including the final chunk). Prefill work is what
    ``TTModelRunner._prepare_model_inputs`` counts: an uncomputed prompt token,
    or, in a replay after preemption, more than one step's output uncomputed.
    A decode row has exactly one step's output left. A prefix-cache hit on a
    new request starts mid-prompt too, but is not a continuation and is not
    logged.
    """
    continuing = set(cached_reqs.req_ids)
    for i, row in enumerate(req_indices):
        req_id = input_batch.req_ids[row]
        start = int(input_positions[i])
        intermediate = bool(intermediate_prefill_mask[i])
        continuation = (
            req_id in continuing
            and start > 0
            and (
                start < input_batch.num_prompt_tokens[row]
                or start + output_tokens_per_step < input_batch.num_tokens[row]
            )
        )
        if intermediate or continuation:
            logger.info(
                "Prefill chunk for request %s: tokens [%d, %d) of %d%s.",
                req_id,
                start,
                int(prompt_lens[i]),
                int(input_batch.num_tokens[row]),
                "" if intermediate else ", final",
            )


@dataclass
class TTCachedRequestState(CachedRequestState):
    # A pipeline stage's per-request input: vLLM-Omni's ``additional_information``
    # as it stood when the request arrived, decoded to a plain dict. It lives as
    # long as the request: kept across preemption, also when the resume rebuilds
    # the cached state (``build_cached_request_state`` takes it from the held
    # state), so a resumed prefill sees it again, and dropped on finish or abort.
    stage_inputs: Any = None
    # vLLM's ``Request.use_structured_output``: vLLM holds a grammar for the
    # request. vLLM keeps the grammar for the request's whole life, also when a
    # streaming-input continuation replaces the sampling params with ones that
    # set no ``structured_outputs``, so the value is kept across rebuilds and
    # dropped only with the request (finish or abort).
    use_structured_output: bool = False


def _decode_stage_inputs(payload: Any) -> dict | None:
    """vLLM-Omni's ``additional_information`` as the plain dict it was built from.

    vLLM-Omni carries it as a serialized ``AdditionalInformationPayload``. Such a
    struct exists only when vLLM-Omni is installed, so the import is lazy.
    """
    if payload is None or isinstance(payload, dict):
        return payload
    from vllm_omni.engine.serialization import deserialize_additional_information

    return deserialize_additional_information(payload)


def build_cached_request_state(
    new_req_data,
    *,
    supports_stage_inputs: bool,
    held: TTCachedRequestState | None = None,
) -> TTCachedRequestState:
    """Build the cached state for one newly-scheduled request.

    Shared by the front-packed (``TTModelRunner._update_states``) and lane-DP
    (``TTLaneInputBatch.apply_step_plan``) state updates so request-cache
    construction -- prompt validation and per-request generator seeding -- lives
    in exactly one place.

    ``supports_stage_inputs`` is the model's declaration. Without it the request's
    ``additional_information`` is not kept: vLLM-Omni puts engine bookkeeping on
    every request, so its presence does not mean the model needs it. With it,
    ``stage_inputs`` is the payload the request arrived with, so a request the
    caller still holds keeps ``held.stage_inputs`` and its record's payload is
    not read.

    ``NewRequestData.prefill_token_ids`` seeds ``output_token_ids``. vLLM's
    scheduler output delivers a request resumed after preemption as a new
    request, and that field is the only place its generated tokens appear.

    ``held`` is the state the caller still holds for this request id, or
    ``None``: a request resumed after preemption, or a resumable streaming-input
    request back with its next input chunk. The record cannot carry a seeded
    request's host ``torch.Generator``, which has advanced once per draw, so a
    held request with an unchanged seed keeps ``held.generator``; a fresh one
    would repeat the draws already made. A streaming-input continuation that
    brings a different seed gets a generator seeded from it, because
    ``InputBatch.add_request`` gives the device path that new seed, as vLLM's V2
    runner does for its own sampler. A held request that is structured
    (``uses_structured_output``) stays structured, because vLLM keeps its
    grammar whatever the continuation's sampling params set.
    """
    assert new_req_data.sampling_params is not None, (
        "Pooling is not supported for TT yet"
    )
    if new_req_data.prompt_token_ids is None:
        raise NotImplementedError("TT backend does not support prompt_embeds yet")
    num_prompt_tokens = len(new_req_data.prompt_token_ids)
    prefill_token_ids = new_req_data.prefill_token_ids
    if len(prefill_token_ids) < num_prompt_tokens:
        raise ValueError(
            f"Request {new_req_data.req_id}: prefill_token_ids contains "
            f"{len(prefill_token_ids)} tokens, expected at least {num_prompt_tokens}"
        )
    # Copied, never kept by reference: in a single-process engine
    # prefill_token_ids can be the scheduler's own Request._all_token_ids,
    # which keeps growing.
    output_token_ids = list(prefill_token_ids[num_prompt_tokens:])
    sampling_params = new_req_data.sampling_params
    if sampling_params.sampling_type != SamplingType.RANDOM_SEED:
        generator = None
    elif (
        held is not None
        and held.generator is not None
        and held.sampling_params.seed == sampling_params.seed
    ):
        generator = held.generator
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(sampling_params.seed)
    stage_inputs = None
    if supports_stage_inputs and held is not None:
        stage_inputs = held.stage_inputs
    elif supports_stage_inputs:
        stage_inputs = _decode_stage_inputs(
            getattr(new_req_data, "additional_information", None)
        )
    return TTCachedRequestState(
        req_id=new_req_data.req_id,
        prompt_token_ids=new_req_data.prompt_token_ids,
        mm_features=new_req_data.mm_features,
        sampling_params=sampling_params,
        pooling_params=None,
        generator=generator,
        block_ids=new_req_data.block_ids,
        num_computed_tokens=new_req_data.num_computed_tokens,
        output_token_ids=output_token_ids,
        lora_request=new_req_data.lora_request,
        prompt_embeds=new_req_data.prompt_embeds,
        stage_inputs=stage_inputs,
        use_structured_output=(
            sampling_params.structured_outputs is not None
            or (held is not None and uses_structured_output(held))
        ),
    )


def apply_cached_req_state_update(
    req_state: CachedRequestState,
    num_computed_tokens: int,
    new_block_ids,
) -> None:
    """Apply a ``scheduled_cached_reqs`` update to a request's cached state.

    Identical for front-packed and lane-DP: the newly allocated blocks are
    appended. A request resumed after preemption is not a cached request in the
    V2 scheduler output; it arrives in ``scheduled_new_reqs`` with its new block
    ids. Persistent-batch row bookkeeping is left to the caller.
    """
    req_state.num_computed_tokens = num_computed_tokens
    if new_block_ids is not None:
        for block_ids, new_ids in zip(req_state.block_ids, new_block_ids):
            block_ids.extend(new_ids)


def clone_torch_generator(generator: torch.Generator) -> torch.Generator:
    """Copy a generator so the sampler advances the copy, not the original."""
    clone = torch.Generator(device=generator.device)
    clone.set_state(generator.get_state())
    return clone


def drop_unbounded_top_k_top_p(
    top_k: torch.Tensor, top_p: torch.Tensor, vocab_size: int
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return ``None`` for a filter no row uses, as vLLM's GPU input batch does.

    An all-``vocab_size`` top_k or an all-1.0 top_p truncates nothing, but a
    tensor still makes vLLM's native sampler sort the whole vocabulary.
    Each filter is decided on its own; a mixed batch keeps its tensor.
    """
    if bool((top_k == vocab_size).all()):
        top_k = None
    if bool((top_p == 1.0).all()):
        top_p = None
    return top_k, top_p


# Temperatures tt-metal's exact full-vocabulary sampler takes
# (``full_vocab.MIN_TEMPERATURE`` / ``MAX_TEMPERATURE``); outside them its
# FP32 scores could overflow or underflow, so such rows sample on the host.
FULL_VOCAB_MIN_TEMPERATURE = 2.0**-64
FULL_VOCAB_MAX_TEMPERATURE = 2.0**64


def full_vocab_device_batch(
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor,
    vocab_size: int,
    *,
    has_logprobs: bool,
) -> bool:
    """Whether a model's exact full-vocabulary device sampler takes these rows.

    The full-vocab path of tt-metal's TTSampling (capability
    ``supports_device_full_vocab_sampling``) samples a batch exactly when every
    row is greedy (temperature 0, top_k 1 or top_p 0) or has no top-k / top-p filter
    (top_k normalized to ``vocab_size``, top_p 1) and a temperature from
    ``FULL_VOCAB_MIN_TEMPERATURE`` to ``FULL_VOCAB_MAX_TEMPERATURE``, no row
    carries a request seed and no logprobs are requested. Any other batch keeps
    the device's bounded top-k sampler, so its unbounded rows must go to the
    host. Mirrors
    ``batch_route`` in tt-metal ``models/common/sampling/full_vocab.py``.
    """
    if has_logprobs or bool((seed != SEED_NONE_SENTINEL).any()):
        return False
    greedy = (temperature == 0) | (top_k == 1) | (top_p == 0.0)
    in_range = (temperature >= FULL_VOCAB_MIN_TEMPERATURE) & (
        temperature <= FULL_VOCAB_MAX_TEMPERATURE
    )
    unbounded = ((top_k < 1) | (top_k >= vocab_size)) & (top_p == 1.0) & in_range
    return bool((greedy | unbounded).all())


class SamplingInputBatch:
    # Default values for padding sampling parameters in decode mode.
    DEFAULTS = {
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": SEED_NONE_SENTINEL,  # Sentinel represents None (no seed)
        "num_logprobs": LOGPROBS_NONE_SENTINEL,
    }

    def __init__(self, max_num_reqs: int, logitsprocs: LogitsProcessors | None = None):
        self.max_num_reqs = max_num_reqs
        # Initialize sampling parameter tensors with default values.
        default_tensors = self.create_default_tensors()
        # Set attributes explicitly for each parameter.
        self.temperature = default_tensors["temperature"]
        self.top_p = default_tensors["top_p"]
        self.top_k = default_tensors["top_k"]
        self.presence_penalty = default_tensors["presence_penalty"]
        self.frequency_penalty = default_tensors["frequency_penalty"]
        self.repetition_penalty = default_tensors["repetition_penalty"]
        self.seed = default_tensors["seed"]
        self.num_logprobs = default_tensors["num_logprobs"]
        # Asserting that all defaults have corresponding attributes.
        for name in self.DEFAULTS:
            assert hasattr(self, name), (
                f"Missing attribute '{name}' in SamplingInputBatch"
            )

        # req_index -> generator
        # NOTE: The indices of the requests that do not have their own
        # generator should not be included in the dictionary.
        self.generators: dict[int, torch.Generator] = {}

        # Internal representation of per-step batch state changes, used for
        # reordering persistent batch and generating logitsprocs batch state
        # updates. Should reset each step.
        self.batch_update_builder = BatchUpdateBuilder()

        # Loaded logits processors (builtin + optional custom), initialized by
        # the model runner and passed in here.
        self.logitsprocs = logitsprocs or LogitsProcessors()

        # Allowed token IDs tracking
        self.has_allowed_token_ids: set[str] = set()
        # NOTE: In the mask tensor, if the corresponding token is allowed,
        # the value is False. Since we use masked_fill_ to set -inf.
        self.allowed_token_ids_mask: torch.Tensor | None = None

        # req_index -> bad_words_token_ids
        self.bad_words_token_ids: dict[int, list[list[int]]] = {}

        # req_index -> SamplingParams.logprob_token_ids. Kept apart from
        # num_logprobs, as upstream does: a row that names its tokens asks for
        # their full-vocabulary logprobs, not for a top-N.
        self.logprob_token_ids: dict[int, list[int]] = {}

    def has_active_logitsprocs(self, include_min_tokens: bool = True) -> bool:
        """True if custom logits processors are loaded, or a built-in one has
        work for some request.

        ``include_min_tokens`` False leaves out ``min_tokens``, which a
        verify's device token mask applies (``supports_spec_device_mask``).
        ``min_tokens`` has work for a request whose output is still shorter
        than its ``min_tokens`` and that has stop ids to hold back, the rule
        ``TTModelRunner._needs_token_mask`` reads. It is read from the output
        list ``MinTokensLogitsProcessor.min_toks`` holds by reference, which
        the runner extends at every commit: ``min_toks`` drops a request only
        at ``refresh_logitsprocs``, and under asynchronous scheduling a commit
        can come after the step's refresh.
        """
        if self.logitsprocs.custom is not None:
            return True
        for proc in self.logitsprocs.all:
            if isinstance(proc, MinPLogitsProcessor) and proc.min_p_count:
                return True
            if isinstance(proc, LogitBiasLogitsProcessor) and proc.biases:
                return True
            if (
                include_min_tokens
                and isinstance(proc, MinTokensLogitsProcessor)
                and any(
                    len(output) < min_tokens and stop_ids
                    for min_tokens, output, stop_ids, _ in proc.min_toks.values()
                )
            ):
                return True
        return False

    def create_default_tensors(self) -> dict[str, torch.Tensor]:
        """Create tensors filled with default values for all parameters in
        DEFAULTS."""
        # Map Python types to PyTorch dtypes
        # Note: torch.full infers dtype, but int defaults to int64, so we
        # explicitly specify int32.
        dtype_map = {
            float: torch.float32,
            int: torch.int32,
            bool: torch.bool,
        }
        result: dict[str, torch.Tensor] = {}
        for name, default_value in self.DEFAULTS.items():
            # Keep the API seed intact through batching and host sampling.
            # Models narrow it only at their device-sampling boundary.
            dtype = torch.int64 if name == "seed" else dtype_map[type(default_value)]
            result[name] = torch.full((self.max_num_reqs,), default_value, dtype=dtype)
        return result


class InputBatch:
    """Persistent input batch, based on InputBatch for GPU/TPU backends."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        vocab_size: int,
        block_sizes: list[int],  # The block_size of each kv cache group
        logitsprocs: LogitsProcessors | None = None,
        disable_logprobs: bool = False,
        output_tokens_per_step: int = 1,
        max_num_blocks: list[int] | None = None,
    ):
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.vocab_size = vocab_size
        self.disable_logprobs = disable_logprobs
        self.output_tokens_per_step = output_tokens_per_step

        self._req_ids: list[str | None] = []
        self.req_id_to_index: dict[str, int] = {}
        # Sampling fast-path bookkeeping (track by req_id like GPUInputBatch).
        # These are used to answer common "batch-wide" queries in O(1).
        self.random_reqs: set[str] = set()
        self.presence_penalties_reqs: set[str] = set()
        self.frequency_penalties_reqs: set[str] = set()
        self.repetition_penalties_reqs: set[str] = set()

        # TODO(woosuk): This buffer could be too large if max_model_len is big.
        # Find a way to reduce the CPU memory usage.
        self.token_ids_cpu_tensor = torch.zeros(
            (max_num_reqs, max_model_len),
            dtype=torch.int32,
        )
        self.token_ids_cpu = self.token_ids_cpu_tensor.numpy()

        self.num_tokens = np.zeros(max_num_reqs, dtype=np.int32)
        self.num_prompt_tokens = np.zeros(max_num_reqs, dtype=np.int32)
        self.num_computed_tokens_cpu = np.zeros(max_num_reqs, dtype=np.int32)

        # Block table.
        self.block_table = MultiGroupBlockTable(
            max_num_reqs=max_num_reqs,
            block_sizes=block_sizes,
            # Per-group max blocks per request; TT runs without context
            # parallelism (cp_world_size == 1).
            max_num_blocks=max_num_blocks
            or [cdiv(max_model_len, bs) for bs in block_sizes],
        )

        self.req_output_token_ids: list[list[int] | None] = []

        # Sampling-related.
        self.sampling = SamplingInputBatch(max_num_reqs, logitsprocs=logitsprocs)

        # Condense-move remap: remap[i] = j means slot i's data came from slot j.
        # ``condense`` is the only writer and ``TTLaneInputBatch`` overrides it to a
        # no-op, so ``pop_slot_remap``'s one caller always reads the identity; the
        # non-lane path resets it and uses ``_req_state_slot``, which subsumes it.
        self._slot_remap = torch.arange(max_num_reqs, dtype=torch.int32)

    def reset_slot_remap(self) -> None:
        """Drop any pending slot remap; the identity from here."""
        self._slot_remap = torch.arange(self.max_num_reqs, dtype=torch.int32)

    def pop_slot_remap(self) -> torch.Tensor:
        """Return pending slot remap and reset to identity."""
        remap = self._slot_remap
        self.reset_slot_remap()
        return remap

    @property
    def req_ids(self) -> list[str]:
        # None elements should only be present transiently
        # while performing state updates to the batch.
        return cast(list[str], self._req_ids)

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    @property
    def all_greedy(self) -> bool:
        """True iff all active requests are greedy (temperature == 0.0)."""
        return len(self.random_reqs) == 0

    @property
    def no_penalties(self) -> bool:
        """True iff no active request has sampling penalties."""
        return (
            len(self.presence_penalties_reqs) == 0
            and len(self.frequency_penalties_reqs) == 0
            and len(self.repetition_penalties_reqs) == 0
        )

    def has_prefill_work(
        self, row: int, output_tokens_per_step: int | None = None
    ) -> bool:
        """Check fresh request state for uncomputed prompt or replay tokens.

        Parameters
        ----------
        row : int
            Batch row with a current scheduler snapshot. Completed output can
            advance ``num_tokens`` independently of ``num_computed_tokens_cpu``;
            omitted lane rows must use their retained prefill status instead.
        output_tokens_per_step : int, optional
            Pending output width of a normal decode step. Defaults to the
            batch's width; a larger uncomputed output tail is replay work.

        Returns
        -------
        bool
            Whether a prompt token or more than one output step is uncomputed.
        """
        if output_tokens_per_step is None:
            output_tokens_per_step = self.output_tokens_per_step
        num_computed = self.num_computed_tokens_cpu[row]
        return bool(
            num_computed < self.num_prompt_tokens[row]
            or num_computed + output_tokens_per_step < self.num_tokens[row]
        )

    def add_request(
        self,
        request: "CachedRequestState",
        req_index: int | None = None,
    ) -> None:
        if req_index is None:
            req_index = self.num_reqs
        assert req_index < self.max_num_reqs, (
            f"req_index={req_index} >= max_num_reqs={self.max_num_reqs}"
        )

        req_id = request.req_id
        if req_index == len(self._req_ids):
            self._req_ids.append(req_id)
            self.req_output_token_ids.append(request.output_token_ids)
        else:
            self._req_ids[req_index] = req_id
            self.req_output_token_ids[req_index] = request.output_token_ids

        self.req_id_to_index[req_id] = req_index

        # Copy the prompt token ids and output token ids.
        prompt_token_ids = request.prompt_token_ids
        assert prompt_token_ids is not None, "prompt_embeds are not supported for TT"
        num_prompt_tokens = len(prompt_token_ids)
        self.num_prompt_tokens[req_index] = num_prompt_tokens
        self.token_ids_cpu[req_index, :num_prompt_tokens] = prompt_token_ids
        start_idx = num_prompt_tokens
        end_idx = start_idx + len(request.output_token_ids)
        self.token_ids_cpu[req_index, start_idx:end_idx] = request.output_token_ids
        # Number of token ids in token_ids_cpu.
        self.num_tokens[req_index] = request.num_tokens

        self.num_computed_tokens_cpu[req_index] = request.num_computed_tokens
        self.block_table.add_row(request.block_ids, req_index)

        # Sampling-related.
        sampling_params = request.sampling_params
        assert sampling_params is not None, "pooling requests not supported yet"

        # Block-output models commit a full canvas per step. Keep this
        # worker-side clamp even if a prebuilt EngineCoreRequest bypasses the
        # frontend validation: an unaligned leftover max_tokens (for example
        # max_model_len - prompt_len) would apply the last canvas past
        # max_model_len and kill the engine.
        if self.output_tokens_per_step > 1:
            from vllm_tt_plugin.platform import _fit_block_output_max_tokens

            fitted = _fit_block_output_max_tokens(
                num_prompt_tokens,
                sampling_params.max_tokens,
                self.output_tokens_per_step,
                self.max_model_len,
            )
            if sampling_params.max_tokens != fitted:
                sampling_params.max_tokens = fitted

        # Register with batch update builder for logits processors. A row
        # freed earlier in the same step is still in ``removed``, and the
        # builtin processors (``process_dict_updates``,
        # ``MinPLogitsProcessor.update_state``) apply ``added`` before
        # ``removed``, so the row must leave ``removed`` or the new request's
        # per-row state is cleared.
        builder = self.sampling.batch_update_builder
        if req_index in builder._removed:
            builder._removed.remove(req_index)
        builder.added.append(
            (
                req_index,
                sampling_params,
                request.prompt_token_ids,
                request.output_token_ids,
            )
        )

        self.sampling.temperature[req_index] = sampling_params.temperature
        top_p = sampling_params.top_p
        top_k = sampling_params.top_k
        if not (0 < top_k < self.vocab_size):
            # Normalize top_k <= 0 or >= vocab_size to vocab_size
            # (consider all tokens)
            top_k = self.vocab_size
        # Workaround for https://github.com/tenstorrent/tt-metal/issues/46827
        # top_k == 1 means greedy/argmax for this request. The on-device sampler
        # always builds a fixed top-32 candidate set and its per-user top_k does
        # NOT collapse that set to a single token before the RNG draw, so with
        # any top_p < 1.0 a multi-token nucleus survives and the random seed makes
        # top_k=1 non-deterministic (e.g. Qwen3's generation_config defaults
        # top_p=0.95). Force top_p to 0 so the nucleus keeps exactly the single
        # most-probable token (cum_prob > 0 keeps one), i.e. exact argmax and
        # RNG-independent. Per-request, so mixed-k batches are unaffected.
        if top_k == 1:
            top_p = 0.0
        self.sampling.top_p[req_index] = top_p
        self.sampling.top_k[req_index] = top_k
        self.sampling.presence_penalty[req_index] = sampling_params.presence_penalty
        self.sampling.frequency_penalty[req_index] = sampling_params.frequency_penalty
        self.sampling.repetition_penalty[req_index] = sampling_params.repetition_penalty
        # Store seed, using sentinel value for None
        self.sampling.seed[req_index] = (
            sampling_params.seed
            if sampling_params.seed is not None
            else SEED_NONE_SENTINEL
        )

        # Update fast-path bookkeeping sets.
        # NOTE: Use `discard()` because `req_id` can be reused (abort+resubmit)
        # and slots can be overwritten.
        if sampling_params.temperature == 0.0:
            self.random_reqs.discard(req_id)
        else:
            self.random_reqs.add(req_id)
        if sampling_params.presence_penalty == 0.0:
            self.presence_penalties_reqs.discard(req_id)
        else:
            self.presence_penalties_reqs.add(req_id)
        if sampling_params.frequency_penalty == 0.0:
            self.frequency_penalties_reqs.discard(req_id)
        else:
            self.frequency_penalties_reqs.add(req_id)
        if sampling_params.repetition_penalty == 1.0:
            self.repetition_penalties_reqs.discard(req_id)
        else:
            self.repetition_penalties_reqs.add(req_id)

        # Generator for random sampling
        if request.generator is not None:
            self.sampling.generators[req_index] = request.generator

        # Block-output models cannot return per-token logprobs. Keep this
        # worker-side guard even if a prebuilt EngineCoreRequest bypasses the
        # frontend validation.
        if self.disable_logprobs:
            self.sampling.num_logprobs[req_index] = LOGPROBS_NONE_SENTINEL
        # Logprobs (-1 means all vocab logprobs, remap to vocab_size)
        elif sampling_params.logprobs is not None:
            self.sampling.num_logprobs[req_index] = (
                self.vocab_size
                if sampling_params.logprobs == -1
                else sampling_params.logprobs
            )
        else:
            self.sampling.num_logprobs[req_index] = LOGPROBS_NONE_SENTINEL

        # Pop on every add: a reused row must not keep the previous request's ids.
        if not self.disable_logprobs and sampling_params.logprob_token_ids:
            self.sampling.logprob_token_ids[req_index] = list(
                sampling_params.logprob_token_ids
            )
        else:
            self.sampling.logprob_token_ids.pop(req_index, None)

        # Allowed token IDs
        if sampling_params.allowed_token_ids:
            self.sampling.has_allowed_token_ids.add(req_id)
            if self.sampling.allowed_token_ids_mask is None:
                # Lazy allocation for this tensor, which can be large.
                # True means we fill with -inf (disallowed).
                self.sampling.allowed_token_ids_mask = torch.zeros(
                    self.max_num_reqs, self.vocab_size, dtype=torch.bool, device="cpu"
                )
            self.sampling.allowed_token_ids_mask[req_index] = True
            # False means we don't fill with -inf (allowed).
            self.sampling.allowed_token_ids_mask[req_index][
                sampling_params.allowed_token_ids
            ] = False
        elif self.sampling.allowed_token_ids_mask is not None:
            # This request has no allowlist. The slot may have been reused from
            # a previous request that did, so its mask row could hold stale
            # "disallowed" bits. The mask is read as ``mask[req_indices]``
            # whenever *any* batched request has an allowlist, so a stale row
            # would wrongly constrain this request. Reset it.
            self.sampling.allowed_token_ids_mask[req_index] = False

        # Bad words
        if sampling_params.bad_words_token_ids:
            self.sampling.bad_words_token_ids[req_index] = (
                sampling_params.bad_words_token_ids
            )

    def remove_request(self, req_id: str) -> int | None:
        """This method must always be followed by a call to condense()."""

        req_index = self.req_id_to_index.pop(req_id, None)
        if req_index is None:
            return None
        self.sampling.batch_update_builder.removed_append(req_index)
        self._req_ids[req_index] = None
        self.req_output_token_ids[req_index] = None

        # Update fast-path bookkeeping sets.
        self.random_reqs.discard(req_id)
        self.presence_penalties_reqs.discard(req_id)
        self.frequency_penalties_reqs.discard(req_id)
        self.repetition_penalties_reqs.discard(req_id)

        # Clean up host-only sampling param tracking
        self.sampling.generators.pop(req_index, None)
        self.sampling.has_allowed_token_ids.discard(req_id)
        self.sampling.bad_words_token_ids.pop(req_index, None)
        self.sampling.logprob_token_ids.pop(req_index, None)
        # Clear the allowlist mask row so a stale "disallowed" set can never
        # survive into a request that later reuses this slot.
        if self.sampling.allowed_token_ids_mask is not None:
            self.sampling.allowed_token_ids_mask[req_index] = False

        return req_index

    def condense(self, empty_req_indices: list[int]) -> None:
        """Move non-empty requests down into lower, empty indices.

        Args:
            empty_req_indices: empty batch indices, sorted descending.
        """
        num_reqs = self.num_reqs
        if num_reqs == 0:
            # The batched states are empty.
            self._req_ids.clear()
            self.req_output_token_ids.clear()
            return

        # NOTE(woosuk): This function assumes that the empty_req_indices
        # is sorted in descending order.
        last_req_index = num_reqs + len(empty_req_indices) - 1
        while empty_req_indices:
            # Find the largest non-empty index.
            while last_req_index in empty_req_indices:
                last_req_index -= 1

            # Find the smallest empty index.
            empty_index = empty_req_indices.pop()
            if empty_index >= last_req_index:
                break

            # Track the move for logits processors
            self.sampling.batch_update_builder.moved.append(
                (last_req_index, empty_index, MoveDirectionality.UNIDIRECTIONAL)
            )
            # Condense-move tracking (see ``self._slot_remap``): the only write.
            self._slot_remap[empty_index] = self._slot_remap[last_req_index]

            # Swap the states.
            req_id = self._req_ids[last_req_index]
            output_token_ids = self.req_output_token_ids[last_req_index]
            assert req_id is not None
            self._req_ids[empty_index] = req_id
            self._req_ids[last_req_index] = None
            self.req_output_token_ids[empty_index] = output_token_ids
            self.req_output_token_ids[last_req_index] = None
            self.req_id_to_index[req_id] = empty_index

            num_tokens = self.num_tokens[last_req_index]
            self.token_ids_cpu[empty_index, :num_tokens] = self.token_ids_cpu[
                last_req_index, :num_tokens
            ]
            self.num_tokens[empty_index] = num_tokens
            self.num_prompt_tokens[empty_index] = self.num_prompt_tokens[last_req_index]
            self.num_computed_tokens_cpu[empty_index] = self.num_computed_tokens_cpu[
                last_req_index
            ]
            self.block_table.move_row(last_req_index, empty_index)

            # Sampling-related.
            sampling = self.sampling
            sampling.temperature[empty_index] = sampling.temperature[last_req_index]
            sampling.top_p[empty_index] = sampling.top_p[last_req_index]
            sampling.top_k[empty_index] = sampling.top_k[last_req_index]
            sampling.presence_penalty[empty_index] = sampling.presence_penalty[
                last_req_index
            ]
            sampling.frequency_penalty[empty_index] = sampling.frequency_penalty[
                last_req_index
            ]
            sampling.repetition_penalty[empty_index] = sampling.repetition_penalty[
                last_req_index
            ]
            sampling.seed[empty_index] = sampling.seed[last_req_index]
            sampling.num_logprobs[empty_index] = sampling.num_logprobs[last_req_index]

            # Move host-only sampling params
            if last_req_index in self.sampling.generators:
                self.sampling.generators[empty_index] = self.sampling.generators.pop(
                    last_req_index
                )

            if last_req_index in self.sampling.bad_words_token_ids:
                self.sampling.bad_words_token_ids[empty_index] = (
                    self.sampling.bad_words_token_ids.pop(last_req_index)
                )

            if last_req_index in self.sampling.logprob_token_ids:
                self.sampling.logprob_token_ids[empty_index] = (
                    self.sampling.logprob_token_ids.pop(last_req_index)
                )

            # Move allowed_token_ids_mask row
            if self.sampling.allowed_token_ids_mask is not None:
                self.sampling.allowed_token_ids_mask[empty_index] = (
                    self.sampling.allowed_token_ids_mask[last_req_index]
                )

            # Decrement last_req_index since it is now empty.
            last_req_index -= 1

        # Trim lists to the batch size.
        del self._req_ids[self.num_reqs :]
        del self.req_output_token_ids[self.num_reqs :]

    @property
    def max_num_logprobs(self) -> int | None:
        """Returns the max logprobs across requests, or None if none need logprobs."""
        if self.num_reqs == 0:
            return None
        max_val = int(self.sampling.num_logprobs[: self.num_reqs].max().item())
        if max_val < 0:
            return None
        return max_val

    def max_num_logprobs_for_rows(self, rows: Sequence[int]) -> int | None:
        """Max logprobs over ``rows`` only, or None if none of them need logprobs.

        A forward that samples only some of the resident rows reads its
        logprobs from those rows: an occupied slot the step did not schedule (a
        request partway through its prefill while the lane decodes, or a
        decoding request beside a lane prefill) produces no token, so its
        logprobs request must neither reach a verify, whose ``argmax_ids`` mode
        refuses a step that carries one, nor move a prefill to the host.
        """
        if not rows:
            return None
        max_val = int(self.sampling.num_logprobs[list(rows)].max().item())
        if max_val < 0:
            return None
        return max_val

    @property
    def no_allowed_token_ids(self) -> bool:
        """True if no requests have allowed_token_ids set."""
        return len(self.sampling.has_allowed_token_ids) == 0

    def refresh_logitsprocs(self) -> None:
        """Update logits processors with batch state changes."""

        # For non-pooling models - generate and apply logitsprocs update;
        # reset batch update tracking.
        # Update sampling metadata if batch state is changed.
        batch_update = self.sampling.batch_update_builder.get_and_reset(self.num_reqs)
        self._update_logitsprocs(batch_update)

    def _update_logitsprocs(self, batch_update: BatchUpdate | None) -> None:
        logitsprocs = self.sampling.logitsprocs
        for logit_proc in logitsprocs.all:
            logit_proc.update_state(batch_update)
        if logitsprocs.custom is not None:
            logitsprocs.custom.update_state(batch_update, self._req_ids)

    def release_custom_logitsproc_slots(
        self, scheduler_output: "SchedulerOutput"
    ) -> None:
        """Free the custom logits processor slots of the requests whose
        lifetime ends this step, where vLLM's V2 runner frees them: finished,
        preempted, or rebuilt from a ``scheduled_new_reqs`` entry. A running
        request that the step does not schedule keeps its slot."""
        custom = self.sampling.logitsprocs.custom
        if custom is None:
            return
        custom.release_requests(
            chain(
                scheduler_output.finished_req_ids,
                scheduler_output.preempted_req_ids or (),
                (new_req.req_id for new_req in scheduler_output.scheduled_new_reqs),
            )
        )

    def make_prompt_token_ids_tensor(
        self, req_indices: list[int] | None = None
    ) -> torch.Tensor:
        """Create a tensor of prompt token IDs, padded with -1.

        ``req_indices`` selects which rows of the persistent batch to emit (one
        row per index, in order). ``None`` means the whole local batch
        (``range(num_reqs)``). Lane-DP passes one lane's indices so the result
        is attributed to that lane's requests rather than the merged batch's
        leading rows.

        NOTE: TT device sampling relies on -1 as the padding sentinel.
        If these tokens are passed to the host sampler for penalties, they must
        be canonicalized (cast to int64 and -1 replaced with vocab_size) before
        scatter operations.
        """
        rows = list(range(self.num_reqs)) if req_indices is None else list(req_indices)
        n = len(rows)
        idx = np.asarray(rows, dtype=np.int64)
        max_prompt_len = int(self.num_prompt_tokens[idx].max()) if n > 0 else 0
        prompt_token_ids_tensor = torch.full(
            (n, max_prompt_len),
            -1,
            device="cpu",
            dtype=torch.int32,
        )
        prompt_token_ids = prompt_token_ids_tensor.numpy()
        prompt_token_ids[:] = self.token_ids_cpu[idx, :max_prompt_len]
        # Pad with -1 for positions beyond actual prompt length
        for row, i in enumerate(rows):
            prompt_token_ids[row, self.num_prompt_tokens[i] :] = -1
        return prompt_token_ids_tensor

    def make_output_token_ids_tensor(
        self, req_indices: list[int] | None = None
    ) -> torch.Tensor:
        """Create a tensor of output token IDs, padded with -1.

        ``req_indices`` selects which rows of the persistent batch to emit (see
        ``make_prompt_token_ids_tensor``).

        NOTE: TT device sampling relies on -1 as the padding sentinel.
        If these tokens are used by the host sampler penalties logic, -1 padding
        should be removed/handled before use.
        """
        rows = list(range(self.num_reqs)) if req_indices is None else list(req_indices)
        n = len(rows)
        idx = np.asarray(rows, dtype=np.int64)
        output_lens = self.num_tokens[idx] - self.num_prompt_tokens[idx]
        max_output_len = int(output_lens.max()) if n > 0 else 0

        output_token_ids_tensor = torch.full(
            (n, max_output_len),
            -1,
            device="cpu",
            dtype=torch.int32,
        )
        output_token_ids = output_token_ids_tensor.numpy()
        # Copy output tokens from token_ids_cpu
        for row, i in enumerate(rows):
            prompt_len = self.num_prompt_tokens[i]
            total_len = self.num_tokens[i]
            output_len = total_len - prompt_len
            if output_len > 0:
                output_token_ids[row, :output_len] = self.token_ids_cpu[
                    i, prompt_len:total_len
                ]
        return output_token_ids_tensor

    def block_tables_for_rows(
        self, rows: torch.Tensor | list[int], width: int
    ) -> list[torch.Tensor]:
        """Per-group block tables sliced to ``rows`` and right-padded on the
        block dimension to ``width``.

        Constant ``width`` (``max_num_blocks_per_req``) is required for ttnn
        tracing: runtime block tables must match the traced width even when
        their underlying group is narrower. Columns past each row's live
        block count are zero.
        """
        out: list[torch.Tensor] = []
        for bt in self.block_table.block_tables:
            bt_cpu = bt.get_cpu_tensor()[rows, :width].clone()
            # vLLM tracks only the live prefix of a row; the columns past it
            # keep earlier occupants' block ids (condense/move leave them), so a
            # consumer that writes padded rows would reach another request's
            # blocks. Zero them: 0 is the null block, never allocated.
            # Index a tensor, not the NumPy array: NumPy turns a one-element tensor
            # selector into scalar indexing and the mask below would lose its row axis.
            live = torch.as_tensor(
                np.asarray(bt.num_blocks_per_row), dtype=torch.int64
            )[rows].reshape(-1)
            cols = torch.arange(bt_cpu.shape[1], dtype=torch.int64)
            bt_cpu[cols.unsqueeze(0) >= live.unsqueeze(1)] = 0
            if bt_cpu.shape[1] < width:
                pad = torch.zeros(
                    bt_cpu.shape[0], width - bt_cpu.shape[1], dtype=bt_cpu.dtype
                )
                bt_cpu = torch.cat([bt_cpu, pad], dim=1)
            out.append(bt_cpu)
        return out


class TTLaneInputBatch(InputBatch):
    """Persistent input batch for single-process multi-lane (lane-DP) execution.

    One engine process drives ``num_lanes`` data-parallel KV-cache replicas
    ("lanes") that execute in lockstep against a single gathered device batch.
    This batch owns the lane layout so the model runner does not: it lays the
    persistent rows out as ``num_lanes`` contiguous chunks of ``per_lane`` rows
    and binds each request to a stable row for its whole lifetime.

    Layout: lane ``l`` owns rows ``[l * per_lane, (l + 1) * per_lane)``. A
    request placed at lane-local slot ``s`` lives at persistent row
    ``l * per_lane + s``. **That persistent row IS the request's device decode
    slot**, so the merged device input is the batch's own row layout -- no
    scatter, and no separate ``req_id -> slot`` map. ``max_num_reqs`` is
    ``num_lanes * per_lane`` (the global ``max_num_seqs`` in lane mode).

    Stable slots: a request never moves once placed. Removing a request leaves
    its row as an empty gap to be reused by a later request in the same lane.
    There is no condense (``condense`` is a no-op): keeping every live request
    pinned to its row keeps the on-device per-slot seed RNG correct and makes
    the seed manager's ``slot_remap`` the identity. Gaps are reset to neutral
    sampling defaults so they cannot perturb batch-wide flags (``all_greedy`` /
    ``no_penalties``) or sample an invalid value.

    Merged host sampling: requests without active slot-indexed logits processors
    are compacted to scheduled rows. The path for active/custom processors
    samples the whole ``max_num_reqs`` slot batch
    in one call against one :class:`SamplingMetadata` built here over every row
    (``build_merged_sampling_metadata``). The builtin/custom logits processors
    keep per-row state over this full slot batch (``refresh_logitsprocs`` passes
    ``max_num_reqs`` as the batch size), exactly like a normal single-engine
    vLLM batch -- so there is no per-lane slicing, no per-lane generator/penalty
    remap, and custom logits processors work unchanged. Pad rows sample greedy
    garbage that the runner drops when reading back the occupied rows.
    """

    def __init__(
        self,
        num_lanes: int,
        per_lane: int,
        max_model_len: int,
        vocab_size: int,
        block_sizes: list[int],
        logitsprocs: LogitsProcessors | None = None,
        disable_logprobs: bool = False,
        output_tokens_per_step: int = 1,
    ):
        if num_lanes < 1 or per_lane < 1:
            raise ValueError(
                f"num_lanes and per_lane must be >= 1, got num_lanes={num_lanes}, "
                f"per_lane={per_lane}"
            )
        self.num_lanes = num_lanes
        self.per_lane = per_lane
        super().__init__(
            max_num_reqs=num_lanes * per_lane,
            max_model_len=max_model_len,
            vocab_size=vocab_size,
            block_sizes=block_sizes,
            logitsprocs=logitsprocs,
            disable_logprobs=disable_logprobs,
            output_tokens_per_step=output_tokens_per_step,
        )
        # Rows are a fixed slot grid (lane-chunked), not a front-packed list:
        # pre-size so a request can occupy any slot in its lane's chunk, with
        # gaps, instead of always appending at ``num_reqs``.
        self._req_ids = [None] * self.max_num_reqs
        self.req_output_token_ids = [None] * self.max_num_reqs
        # Omitted rows keep their scheduler snapshot while completed output
        # advances their token count. Track prefill separately from that gap.
        self._prefill_rows: set[int] = set()

    # ------------------------------------------------------------------
    # Lane geometry / membership
    # ------------------------------------------------------------------

    def lane_of(self, req_id: str) -> int:
        """Return the lane a request is bound to.

        Derived from the request's row: lane ``l`` owns the contiguous chunk
        ``[l * per_lane, (l + 1) * per_lane)``, so the row alone determines the
        lane and no separate ``req_id -> lane`` map is needed.
        """
        return self.req_id_to_index[req_id] // self.per_lane

    def occupied_rows(self) -> list[int]:
        """Persistent rows holding a live request, in ascending (lane-major,
        slot) order. This is the canonical merged order used for output."""
        return [row for row, rid in enumerate(self._req_ids) if rid is not None]

    # ------------------------------------------------------------------
    # Placement (stable lane-local slots)
    # ------------------------------------------------------------------

    def add_request_to_row(self, request: "CachedRequestState", row: int) -> int:
        """Materialize a scheduler-owned stable row assignment.

        :class:`~vllm_tt_plugin.lane_scheduler.TTLaneCoordinator` owns slot
        allocation (which lane, which free row); this batch only places the
        request at the row the coordinator already chose.
        """
        if not (0 <= row < self.max_num_reqs):
            raise ValueError(f"row {row} out of range [0, {self.max_num_reqs})")
        if self._req_ids[row] is not None and self._req_ids[row] != request.req_id:
            raise ValueError(f"row {row} is already occupied")
        super().add_request(request, row)
        if self.has_prefill_work(row):
            self._prefill_rows.add(row)
        else:
            self._prefill_rows.discard(row)
        return row

    def remove_request(self, req_id: str) -> int | None:
        row = super().remove_request(req_id)
        if row is not None:
            self._reset_slot(row)
        return row

    def _reset_slot(self, row: int) -> None:
        """Reset a freed row to neutral defaults so a gap never perturbs the
        merged batch's sampling. ``super().remove_request`` already clears the
        generator, bad-words and allowed-token-ids entries; this also resets the
        per-row sampling tensors and token counts (so the row reads as an empty,
        greedy, no-penalty request until it is reused)."""
        sampling = self.sampling
        for name, default in sampling.DEFAULTS.items():
            getattr(sampling, name)[row] = default
        self.num_tokens[row] = 0
        self.num_prompt_tokens[row] = 0
        self.num_computed_tokens_cpu[row] = 0
        self._prefill_rows.discard(row)

    def condense(self, empty_req_indices: list[int]) -> None:
        """No-op: lane slots are stable.

        The base class condenses by moving the highest live request into the
        lowest empty index. That would move requests across lane boundaries and
        shift their device slots, corrupting the on-device per-slot seed RNG.
        Lane mode instead leaves freed rows as gaps (reused in place by later
        requests in the same lane), so live requests never move and the seed
        manager's ``slot_remap`` stays the identity.
        """
        return

    # ------------------------------------------------------------------
    # State update (lane step plan -> batch + request map)
    # ------------------------------------------------------------------

    def apply_step_plan(
        self,
        scheduler_output: "SchedulerOutput",
        plan: "TTStepPlan",
        requests: dict[str, TTCachedRequestState],
        encoder_cache: dict,
        *,
        release_request: Callable[[int], None] | None = None,
    ) -> bool:
        """Apply one lane step plan to this batch and the runner's request map.

        The lane-DP counterpart of ``TTModelRunner._update_states``. Here a row
        is the request's device state slot, so the request holds it for its
        whole lifetime: being left out of a step -- as every running decode is
        on a prefill step -- changes nothing, and ``condense`` is a no-op. A row
        comes back only when its contents stop being authoritative: on finish,
        and on preemption, which freed the KV and reset ``num_computed_tokens``
        so the resume re-prefills from zero into whatever row it is given then.
        A preempted request's ``CachedRequestState`` stays in ``requests`` for
        that resume. A request listed in ``scheduled_new_reqs`` while it still
        holds its row (a resumable streaming-input request with its next input
        chunk) is rebuilt on that row without a release.

        ``release_request`` is the model's hook of that name, or ``None`` when
        the model defines none. It is called with the row of every request
        whose row this step frees, while the request still holds it, which is
        what ``TTModelRunner._update_states`` does through
        ``_release_model_request`` for the front-packed batch (the contract's
        lifecycle hooks). A lane row never moves (``condense`` is a no-op and
        ``slot_remap`` the identity), so the row a request was prefilled into
        is its current slot for its whole life and there is no move to notify.

        ``requests`` (the runner's canonical ``req_id -> CachedRequestState``
        map) and ``encoder_cache`` are mutated in place. Placement rows come
        from ``plan.req_id_to_row`` -- the scheduler owns slot allocation, this
        batch only materializes it. Returns whether the decode layout changed
        (a placement or a freed slot), which the caller uses to reset the device
        decode batch.
        """
        layout_changed = False
        self.release_custom_logitsproc_slots(scheduler_output)

        # Finished requests release their slot. One that holds no row was never
        # placed (aborted while queued) or was preempted and aborted before its
        # resume, and the preemption already released its slot.
        for req_id in scheduler_output.finished_req_ids:
            requests.pop(req_id, None)
            layout_changed |= self._free_row(req_id, release_request)

        # Preempted requests release their row, in the same step as the
        # coordinator returns it to the lane's free list
        # (``TTLaneCoordinator._build_step_plan``). Both must give it up
        # together, or the next ``add_request_to_row`` places a newcomer on top
        # of the occupant still sitting here. ``preempted_req_ids`` is typed
        # optional, hence the ``or ()``.
        for req_id in scheduler_output.preempted_req_ids or ():
            layout_changed |= self._free_row(req_id, release_request, must_hold=True)

        # Free cached encoder outputs.
        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            encoder_cache.pop(mm_hash, None)

        req_ids_to_add: list[str] = []
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            # A scheduled_new_reqs entry rebuilds the request from its record;
            # ``build_cached_request_state`` keeps from the held state only what
            # the record cannot carry. A resumable streaming-input request comes
            # back as new with its next input chunk while it still holds its
            # row, and the coordinator places it on that same row.
            # ``add_request`` writes a row's generator, bad words and allowlist
            # membership only when the new sampling params set them, so the row
            # is cleared first or the previous record's entries survive.
            # Model-owned state is not released here: only finish and
            # preemption release it, so a streaming-input continuation keeps it.
            self.remove_request(req_id)
            # Lane mode refuses supports_stage_inputs at config time: its prefill
            # inputs carry no per-row stage inputs.
            requests[req_id] = build_cached_request_state(
                new_req_data, supports_stage_inputs=False, held=requests.get(req_id)
            )
            req_ids_to_add.append(req_id)

        # Running requests.
        req_data = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(req_data.req_ids):
            req_state = requests[req_id]
            num_computed_tokens = req_data.num_computed_tokens[i]
            new_block_ids = req_data.new_block_ids[i]
            apply_cached_req_state_update(req_state, num_computed_tokens, new_block_ids)
            req_index = self.req_id_to_index.get(req_id)
            if req_index is None:
                req_ids_to_add.append(req_id)
                continue
            self.num_computed_tokens_cpu[req_index] = num_computed_tokens
            if new_block_ids is not None:
                self.block_table.append_row(new_block_ids, req_index)

        # Place new / resumed requests at scheduler-owned stable rows.
        for req_id in req_ids_to_add:
            self.add_request_to_row(requests[req_id], plan.req_id_to_row[req_id])
            layout_changed = True

        # The coordinator schedules prefill and decode separately. Omission
        # changes neither a request's prefill status nor its resident inputs.
        if plan.is_decode:
            self._prefill_rows.difference_update(plan.scheduled_rows)
        else:
            self._prefill_rows.update(plan.scheduled_rows)

        self.refresh_logitsprocs()
        return layout_changed

    def note_prefill_completed(
        self, rows: list[int], intermediate_prefill_mask: torch.Tensor
    ) -> None:
        """Record progress after a synchronous prefill has run.

        Parameters
        ----------
        rows : list[int]
            Stable batch rows, in the submitted prefill's order.
        intermediate_prefill_mask : torch.Tensor
            CPU boolean tensor of shape ``[len(rows)]``. True retains a row's
            prefill status; False makes that row ready for decode.

        Notes
        -----
        Call after prefill submission invalidates resident decode inputs, so
        the next decode reloads positions for intermediate and final chunks.
        Scheduler token-count snapshots remain unchanged.
        """
        for row, intermediate in zip(
            rows, intermediate_prefill_mask.tolist(), strict=True
        ):
            if intermediate:
                self._prefill_rows.add(row)
            else:
                self._prefill_rows.discard(row)

    def _free_row(
        self,
        req_id: str,
        release_request: Callable[[int], None] | None,
        *,
        must_hold: bool = False,
    ) -> bool:
        """Give ``req_id``'s row back, telling the model first.

        The row is the request's device state slot, so the model's
        ``release_request`` is handed it while the request still holds it, and
        the row is freed after. The model has to hear of it before the row is
        reused: a model-owned drafter keeps a session per slot, and a newcomer
        placed on a slot nobody released inherits a stale one.

        Returns whether a row was freed. ``must_hold`` says the request has to
        hold one: a preempted request was running, so it was placed, and one
        without a row is a bookkeeping fault reported with the occupancy rather
        than a slot left unreleased.
        """
        row = self.req_id_to_index.get(req_id)
        if row is None:
            if must_hold:
                occupancy = {
                    rid: row for row, rid in enumerate(self._req_ids) if rid is not None
                }
                raise RuntimeError(
                    f"request {req_id!r} was preempted but holds no lane row, so "
                    "its device state slot cannot be released; occupied rows: "
                    f"{occupancy}"
                )
            return False
        if release_request is not None:
            release_request(row)
        self.remove_request(req_id)
        return True

    # ------------------------------------------------------------------
    # Sampling layout (merged, over the full slot batch)
    # ------------------------------------------------------------------

    @property
    def max_num_logprobs(self) -> int | None:
        """Max logprobs across live requests, or None if none need logprobs.

        Computed over every slot row rather than ``[:num_reqs]`` because live
        rows are not front-packed; gap rows carry the ``LOGPROBS_NONE_SENTINEL``
        default (the minimum value), so the max over all rows equals the max
        over the live rows.
        """
        if self.num_reqs == 0:
            return None
        max_val = int(self.sampling.num_logprobs[: self.max_num_reqs].max().item())
        if max_val < 0:
            return None
        return max_val

    def refresh_logitsprocs(self) -> None:
        """Apply batch state changes to logits processors over the full slot
        batch. Passes ``max_num_reqs`` (not ``num_reqs``) as the batch size so
        each processor's per-row state spans every slot, matching the full slot
        logits the runner samples."""
        batch_update = self.sampling.batch_update_builder.get_and_reset(
            self.max_num_reqs
        )
        self._update_logitsprocs(batch_update)

    def can_compact_host_sampling(self) -> bool:
        """Whether sampling can operate independently of persistent slot rows.

        ``MinTokensLogitsProcessor`` masks stop ids by slot row for every
        ``min_toks`` entry until the next ``refresh_logitsprocs``, including a
        request that has reached its ``min_tokens`` since, so compacted rows
        also need ``min_toks`` empty.
        """
        return not self.sampling.has_active_logitsprocs() and not any(
            isinstance(proc, MinTokensLogitsProcessor) and proc.min_toks
            for proc in self.sampling.logitsprocs.all
        )

    def build_merged_sampling_metadata(
        self,
        scheduled_rows: list[int] | None = None,
        non_sampling_rows: list[int] | None = None,
        compact: bool = False,
    ) -> SamplingMetadata:
        """Build sampling metadata over slot rows, or compact scheduled rows.

        ``compact`` is used only when slot-indexed logits processors have no
        work. It reindexes all per-request data, while keeping seeded generators
        attached to their requests and cloning intermediate-prefill generators.

        Mirrors a normal single-engine ``SamplingMetadata`` build, but over
        the full ``max_num_reqs`` slot batch (live rows interleaved with neutral
        gap rows) so it lines up row-for-row with the full slot logits the
        runner hands the host sampler and with the per-row logits-processor
        state. Gap rows carry neutral defaults (greedy, no penalties), so they
        do not change ``all_greedy`` / ``no_penalties`` and sample harmless
        greedy tokens the runner discards.

        ``all_random`` is intentionally computed over the full tensor, so it is
        False whenever any gap exists; that keeps the sampler's div-by-zero
        guard active for the default-``temperature=0`` gap rows.

        ``scheduled_rows`` are the rows actually producing a token this step. The
        host sampler advances *every* per-request generator handed to it (one
        ``exponential_`` draw per row in ``generators``), so only the scheduled
        rows' generators are passed through: a seeded request occupying a slot
        but not scheduled this step (e.g. a running decode request during a
        prefill-only step) must not have its RNG advanced, or its token stream
        would drift by one draw per step it sat out. ``None`` advances all live
        generators (whole-batch fallback / tests).

        ``non_sampling_rows`` are scheduled intermediate-prefill rows: they
        occupy a row in the fixed slot layout the sampler runs over, but their
        token is discarded, so they are handed a generator clone and the
        request's real RNG state stays put.

        ``committed_rows`` of the result are the scheduled rows (all live rows
        when ``scheduled_rows`` is None) less ``non_sampling_rows``, as indices
        into the sampled logits. Custom logits processors run on them only.
        """
        if compact and scheduled_rows is None:
            raise ValueError("Compacted sampling requires scheduled_rows")
        rows = list(scheduled_rows) if compact else list(range(self.max_num_reqs))
        n = len(rows)
        sampling = self.sampling
        temperature = sampling.temperature[rows]
        all_greedy = bool((temperature == 0.0).all())
        all_random = bool((temperature != 0.0).all())
        presence = sampling.presence_penalty[rows]
        frequency = sampling.frequency_penalty[rows]
        repetition = sampling.repetition_penalty[rows]
        no_penalties = bool(
            (presence == 0.0).all()
            and (frequency == 0.0).all()
            and (repetition == 1.0).all()
        )
        bad_words_token_ids = {
            i: sampling.bad_words_token_ids[row]
            for i, row in enumerate(rows)
            if row in sampling.bad_words_token_ids
        }
        logprob_token_ids = {
            i: sampling.logprob_token_ids[row]
            for i, row in enumerate(rows)
            if row in sampling.logprob_token_ids
        }
        if not no_penalties:
            prompt_token_ids = self.make_prompt_token_ids_tensor(rows).to(torch.int64)
            prompt_token_ids = prompt_token_ids.masked_fill(
                prompt_token_ids == -1, self.vocab_size
            )
        else:
            prompt_token_ids = None
        # Multi-token bad words need output history even with neutral penalties.
        if not no_penalties or bad_words_token_ids:
            output_rows = self.make_output_token_ids_tensor(rows)
            output_token_ids = [
                [tok for tok in row.tolist() if tok != -1] for row in output_rows
            ]
        else:
            output_token_ids = [[] for _ in range(n)]
        # Only hand the sampler an allowlist mask when some live request
        # actually constrains its tokens. The mask tensor is allocated lazily
        # and never freed, and freed rows are reset to all-False, so once any
        # request has ever used an allowlist the tensor lingers as an all-False
        # no-op; passing it would just make the sampler do wasted masked_fill
        # work. Gate on ``no_allowed_token_ids`` exactly like upstream.
        if self.no_allowed_token_ids:
            allowed_token_ids_mask = None
        else:
            allowed_token_ids_mask = sampling.allowed_token_ids_mask
            if allowed_token_ids_mask is not None:
                allowed_token_ids_mask = allowed_token_ids_mask[rows]
        if scheduled_rows is None:
            generators = dict(sampling.generators)
        else:
            scheduled = set(scheduled_rows)
            non_sampling = set(non_sampling_rows or ())
            generators = {
                row: clone_torch_generator(gen) if row in non_sampling else gen
                for row, gen in sampling.generators.items()
                if row in scheduled
            }
        kept = set(self.occupied_rows() if scheduled_rows is None else scheduled_rows)
        kept -= set(non_sampling_rows or ())
        committed_rows = [i for i, row in enumerate(rows) if row in kept]
        top_p = sampling.top_p[rows]
        top_k = sampling.top_k[rows]
        if compact:
            top_k, top_p = drop_unbounded_top_k_top_p(top_k, top_p, self.vocab_size)
        return SamplingMetadata(
            temperature=temperature if not all_greedy else None,
            all_greedy=all_greedy,
            all_random=all_random,
            top_p=top_p,
            top_k=top_k,
            generators={
                i: generators[row] for i, row in enumerate(rows) if row in generators
            },
            max_num_logprobs=self.max_num_logprobs,
            logprob_token_ids=logprob_token_ids or None,
            no_penalties=no_penalties,
            prompt_token_ids=prompt_token_ids,
            frequency_penalties=frequency,
            presence_penalties=presence,
            repetition_penalties=repetition,
            output_token_ids=output_token_ids,
            allowed_token_ids_mask=allowed_token_ids_mask,
            bad_words_token_ids=bad_words_token_ids,
            logitsprocs=LogitsProcessors() if compact else sampling.logitsprocs,
            committed_rows=committed_rows,
        )

    # ------------------------------------------------------------------
    # Per-row tensor views (the lane batch owns its own slicing/padding)
    # ------------------------------------------------------------------

    def slot_block_tables(
        self, rows: list[int], zero_gaps: bool, total: int, width: int
    ) -> list[torch.Tensor]:
        """Per-group block tables for ``rows`` (one row per slot), each padded
        to ``width`` (``max_num_blocks_per_req``). When ``zero_gaps`` is set,
        rows of ``range(total)`` not in ``rows`` are zeroed (empty decode slots
        carry no blocks)."""
        occupied = set(rows)
        sel = list(range(total)) if zero_gaps else rows
        out = self.block_tables_for_rows(sel, width)
        if zero_gaps and len(occupied) < total:
            gap = torch.ones(total, dtype=torch.bool)
            gap[list(occupied)] = False
            for bt_cpu in out:
                bt_cpu[gap] = 0
        return [bt.contiguous() for bt in out]

    def slot_sampling_params(self, rows: list[int]) -> TTSamplingParams:
        """Slice the slot-ordered sampling tensors to ``rows``."""
        return slice_tt_sampling_params(
            self.sampling, torch.as_tensor(rows, dtype=torch.long)
        )

    # ------------------------------------------------------------------
    # Merged model-input assembly (decode/prefill) and output extraction
    # ------------------------------------------------------------------
    #
    # The lane batch materializes the whole merged device input from its own
    # slot layout and reads the merged device output back into per-request
    # tokens. ``runner`` is passed in for the genuinely runner/model-owned
    # helpers (KV-layer block tables, device-sampling policy, multi-modal
    # gather, the host sampler); everything row/slot-shaped lives here.

    def build_model_input(
        self,
        runner: "TTModelRunner",
        scheduler_output: "SchedulerOutput",
        plan: "TTStepPlan",
    ) -> TTModelInput:
        """Build the merged device input for one lane step (decode or prefill)."""
        if plan.is_decode:
            return self._build_decode_input(runner, scheduler_output, plan)
        return self._build_prefill_input(runner, scheduler_output, plan)

    def _build_decode_input(
        self,
        runner: "TTModelRunner",
        scheduler_output: "SchedulerOutput",
        plan: "TTStepPlan",
    ) -> TTModelInput:
        """Build the merged decode input straight from the slot-ordered batch.

        Every slot is present (gaps padded), so this is the device decode batch
        with no scatter: row == device slot.
        """
        lane_batch = self
        total = plan.capacity
        occupied = lane_batch.occupied_rows()
        scheduled_rows = list(plan.scheduled_rows)
        row_req_ids = [lane_batch.req_ids[row] for row in scheduled_rows]

        num_tokens = lane_batch.num_tokens
        positions_np = num_tokens[:total].astype(np.int32) - 1  # gaps -> -1
        # Prefill and replay rows must not read unwritten KV or write through
        # incomplete page tables. Omitted ordinary decoders keep their tables;
        # a stale computed-token snapshot does not make them prefill rows.
        decoding = [row for row in occupied if row not in lane_batch._prefill_rows]
        positions_np[sorted(set(occupied) - set(decoding))] = -1
        input_positions = torch.from_numpy(positions_np)
        tokens_np = np.zeros((total, 1), dtype=np.int32)
        for row in decoding:
            tokens_np[row, 0] = lane_batch.token_ids_cpu[row, num_tokens[row] - 1]
        input_tokens = torch.from_numpy(tokens_np)

        # The shared speculative row builder, over the whole slot batch: the
        # scheduled slots are its live rows and every other slot a padding row
        # (an occupied slot the step did not schedule included: on a
        # speculating launch it is sent inactive rather than with the real
        # last token ``occupied`` filled in above), so a verify's block keeps
        # the slot layout the device decodes.
        # The lane step's device-sampling decision, made once before the block
        # over the rows the submission samples (every occupied slot: an
        # unscheduled occupant must not change its sampling route) as the
        # front-packed path makes it (``_prepare_model_inputs``): on a model
        # declaring ``spec_ids_are_sampled`` it is what certifies a sampled
        # slot, and the submission below reuses it.
        device_sampled = runner._decode_device_sampled(
            scheduler_output, occupied, verify=True
        )
        spec = runner._spec_decode_rows(
            scheduler_output,
            row_req_ids,
            input_tokens,
            input_positions,
            live_rows=scheduled_rows,
            device_sampled=device_sampled,
        )
        model = getattr(runner, "model", None)
        capabilities = getattr(model, "model_capabilities", None) or {}
        if (
            spec.spec_mode is None
            and device_sampled
            and (
                lane_batch.max_num_logprobs_for_rows(occupied) is not None
                or capabilities.get(SUPPORTS_SPEC_DEVICE_TOP_P, False) is True
            )
        ):
            # An ordinary decode returns the device sampler's logprobs and
            # draws, not a verify's, so its own rules decide.
            device_sampled = runner._decode_device_sampled(
                scheduler_output, occupied, verify=False
            )
        input_tokens, input_positions = spec.input_tokens, spec.input_positions
        # A ``logits`` verify is walked on the host from the step's own copies
        # of the live rows' sampling (``spec_sampling_inputs``), so it is
        # handed what the lane host path otherwise rebuilds from the batch at
        # sample time, keyed by slot row: the scheduled generators, the token
        # filters, and the token histories that penalties and bad words read.
        walk_samples = spec.spec_mode == ACCEPT_MODE_LOGITS

        block_tables_per_group = lane_batch.slot_block_tables(
            decoding, zero_gaps=True, total=total, width=runner.max_num_blocks_per_req
        )
        rows_all = list(range(total))
        tt_sampling_params = lane_batch.slot_sampling_params(rows_all)

        scheduled_structured_req_ids = get_scheduled_structured_req_ids(
            runner.requests,
            scheduler_output,
        )
        has_scheduled_structured = bool(scheduled_structured_req_ids)
        structured_output_req_ids = check_decode_structured_rows(
            scheduled_structured_req_ids,
            lane_batch.req_ids[:total],
        )
        # The standing decision above (the structured-output rule included).
        perform_device_sampling = device_sampled
        if walk_samples:
            # The host walk samples from the logits this verify returns, so
            # the model must not sample on device.
            perform_device_sampling = False

        # The prompt/output token tensors feed device-side penalties and the
        # host walk of a ``logits`` verify. The ordinary host path rebuilds
        # them itself in ``build_merged_sampling_metadata``, so building them
        # there too would be dead work.
        sampling = lane_batch.sampling
        prompt_tokens = output_tokens = None
        if (perform_device_sampling or walk_samples) and not lane_batch.no_penalties:
            prompt_tokens = lane_batch.make_prompt_token_ids_tensor(rows_all)
            output_tokens = lane_batch.make_output_token_ids_tensor(rows_all)
        elif walk_samples and sampling.bad_words_token_ids:
            # A word's last token is banned only where this history ends with
            # the rest of the word.
            output_tokens = lane_batch.make_output_token_ids_tensor(rows_all)
        generators: dict[int, torch.Generator] = {}
        allowed_token_ids_mask = None
        bad_words_token_ids: dict[int, list[list[int]]] = {}
        if walk_samples:
            # The scheduled rows' own generators, which the walk advances; an
            # unscheduled seeded row must not have its stream moved.
            scheduled = set(scheduled_rows)
            generators = {
                row: gen for row, gen in sampling.generators.items() if row in scheduled
            }
            if (
                not lane_batch.no_allowed_token_ids
                and sampling.allowed_token_ids_mask is not None
            ):
                allowed_token_ids_mask = sampling.allowed_token_ids_mask.clone()
            bad_words_token_ids = dict(sampling.bad_words_token_ids)
        decode_layout_changed = runner._decode_layout_changed_since_last_decode
        slot_remap = lane_batch.pop_slot_remap()  # identity for stable slots

        return TTModelInput(
            input_tokens=input_tokens,
            input_positions=input_positions,
            prompt_lens=None,
            block_tables=block_tables_per_group[0],
            block_tables_per_group=block_tables_per_group,
            block_tables_per_layer=runner._block_tables_per_layer(
                block_tables_per_group
            ),
            # Device decodes every slot; only used for the empty-batch guard.
            unpadded_batch_size=list(plan.batch_size_per_dp),
            tt_sampling_params=tt_sampling_params,
            multi_modal_kwargs={},
            perform_device_sampling=perform_device_sampling,
            grammar_bitmask=[None],
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            decode_layout_changed=decode_layout_changed,
            slot_remap=slot_remap,
            # Ordinary host sampling reads the merged batch directly (see
            # ``extract_output``); only a ``logits`` verify's walk reads the
            # sidecars, keyed by slot row.
            allowed_token_ids_mask_list=[allowed_token_ids_mask],
            bad_words_token_ids_list=[bad_words_token_ids],
            # Over the scheduled rows, like ``row_req_ids`` / ``live_rows``: an
            # occupied slot the step did not schedule contributes no token and
            # must not make an ``argmax_ids`` verify refuse the step.
            max_num_logprobs=[lane_batch.max_num_logprobs_for_rows(scheduled_rows)],
            logitsprocs_list=[None],
            generators_list=[generators],
            prefill_empty_slots=None,
            defer_device_sampling=(
                perform_device_sampling and has_scheduled_structured
            ),
            structured_output_req_ids=structured_output_req_ids,
            grammar_row_req_ids=tuple(lane_batch.req_ids[:total]),
            # The scheduled requests in slot order, and the slots they sit at:
            # what the speculative tail reads rows through.
            row_req_ids=row_req_ids,
            live_rows=tuple(scheduled_rows),
            num_valid_drafts=spec.num_valid_drafts,
            accepted_counts=spec.accepted_counts,
            draft_token_ids=spec.draft_token_ids,
            spec_mode=spec.spec_mode,
            grammar_rows_per_request=runner._spec_grammar_rows_per_request(
                scheduler_output
            ),
            spec_min_tokens=spec.spec_min_tokens,
        )

    def _build_prefill_input(
        self,
        runner: "TTModelRunner",
        scheduler_output: "SchedulerOutput",
        plan: "TTStepPlan",
    ) -> TTModelInput:
        """Build the prefill input for the requests scheduled this step.

        Prefill rows are front-packed in scheduler plan order. The plan carries
        the stable slots (``prefill_empty_slots``) so ``submit_prefill`` seeds
        each user at the device row decode will later read from. The output is
        one token per prefilled request, in this same order.
        """
        lane_batch = self
        rows = list(plan.input_rows)
        rows_np = np.asarray(rows, dtype=np.int64)
        # A prefill, a resume included, restarts a request's speculative state.
        runner._reset_spec_state_for_prefill([lane_batch.req_ids[row] for row in rows])
        input_positions_np = lane_batch.num_computed_tokens_cpu[rows_np]
        input_positions = torch.from_numpy(input_positions_np.astype(np.int32))
        # The generator processes ``tokens[start_pos:prompt_lens]``, so
        # ``prompt_lens`` is the end position of the chunk scheduled this step,
        # not the full sequence length. They coincide for an unchunked prefill.
        chunk_lens = np.asarray(
            [
                scheduler_output.num_scheduled_tokens[lane_batch.req_ids[row]]
                for row in rows
            ],
            dtype=np.int64,
        )
        prompt_lens = input_positions_np + chunk_lens
        intermediate_prefill_mask = torch.from_numpy(
            prompt_lens < lane_batch.num_tokens[rows_np]
        )
        log_prefill_chunks(
            lane_batch,
            rows,
            input_positions_np,
            prompt_lens,
            intermediate_prefill_mask,
            scheduler_output.scheduled_cached_reqs,
            runner._output_tokens_per_step,
        )
        max_prefill = int(prompt_lens.max())
        input_tokens = lane_batch.token_ids_cpu_tensor[rows_np, :max_prefill]
        next_token_ids = (
            prefill_next_token_ids(
                lane_batch.token_ids_cpu_tensor,
                rows_np,
                prompt_lens,
                intermediate_prefill_mask,
            )
            if runner.supports_prefill_next_token_ids
            else None
        )

        block_tables_per_group = lane_batch.slot_block_tables(
            rows, zero_gaps=False, total=0, width=runner.max_num_blocks_per_req
        )
        tt_sampling_params = lane_batch.slot_sampling_params(rows)
        batch_size_per_dp = list(plan.batch_size_per_dp)

        scheduled_structured_req_ids = get_scheduled_structured_req_ids(
            runner.requests,
            scheduler_output,
        )
        structured_output_req_ids = frozenset(
            lane_batch.req_ids[row]
            for local_row, row in enumerate(rows)
            if lane_batch.req_ids[row] in scheduled_structured_req_ids
            and not bool(intermediate_prefill_mask[local_row])
        )
        prefill_rows = set(rows)
        perform_device_sampling = runner.check_perform_device_sampling(
            is_decode=False,
            has_structured_outputs=bool(scheduled_structured_req_ids),
            sampling_rows=rows,
        )
        if intermediate_prefill_mask.any():
            # Device sampling advances device RNG state for every row it reads,
            # which an intermediate chunk must not do. Host sampling can hand
            # those rows a generator clone instead.
            perform_device_sampling = False

        # Device-side penalties only; host sampling rebuilds these in
        # ``build_merged_sampling_metadata`` (over the full slot batch), so
        # building them here on the host path would be dead work.
        prompt_tokens = output_tokens = None
        if perform_device_sampling and not lane_batch.no_penalties:
            prompt_tokens = lane_batch.make_prompt_token_ids_tensor(rows)
            output_tokens = lane_batch.make_output_token_ids_tensor(rows)

        multi_modal_kwargs = (
            runner._gather_multi_modal_inputs(req_indices=list(rows))
            if runner.model_config.is_multimodal_model
            else {}
        )

        return TTModelInput(
            input_tokens=input_tokens,
            input_positions=input_positions,
            prompt_lens=prompt_lens,
            block_tables=block_tables_per_group[0],
            block_tables_per_group=block_tables_per_group,
            block_tables_per_layer=runner._block_tables_per_layer(
                block_tables_per_group
            ),
            unpadded_batch_size=batch_size_per_dp,
            tt_sampling_params=tt_sampling_params,
            multi_modal_kwargs=multi_modal_kwargs,
            perform_device_sampling=perform_device_sampling,
            grammar_bitmask=[None],
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            decode_layout_changed=False,
            slot_remap=None,
            allowed_token_ids_mask_list=[None],
            bad_words_token_ids_list=[{}],
            max_num_logprobs=[lane_batch.max_num_logprobs_for_rows(rows)],
            logitsprocs_list=[None],
            generators_list=[{}],
            prefill_empty_slots=(
                list(plan.prefill_empty_slots)
                if plan.prefill_empty_slots is not None
                else None
            ),
            intermediate_prefill_mask=intermediate_prefill_mask,
            prefill_next_token_ids=next_token_ids,
            defer_device_sampling=False,
            structured_output_req_ids=structured_output_req_ids,
            grammar_row_req_ids=tuple(
                lane_batch.req_ids[row] if row in prefill_rows else None
                for row in range(lane_batch.max_num_reqs)
            ),
            grammar_rows_per_request=runner._spec_grammar_rows_per_request(
                scheduler_output
            ),
        )

    def extract_output(
        self,
        runner: "TTModelRunner",
        tt_out: Any,
        tt_log_probs: Any,
        model_input: TTModelInput,
        scheduled_rows: list[int],
        is_decode: bool,
    ) -> tuple[torch.Tensor, LogprobsLists | None]:
        """Read back one merged lane step into per-request sampled tokens.

        Returns ``(sampled_token_ids[n, 1], logprobs)`` for the ``n``
        ``scheduled_rows`` in order. Device sampling reads the sampled tokens
        directly from each slot. Host sampling uses scheduled rows when no
        slot-indexed logits processors are active, otherwise the whole slot
        batch so builtin/custom processor state remains row-aligned. Also called
        from ``TTAsyncDecodeController`` to finalize an async lane-decode step.
        """
        n = len(scheduled_rows)
        rows_t = torch.as_tensor(scheduled_rows, dtype=torch.long)
        intermediate_rows: list[int] = []
        # The mask is prefill-only; a decode step never carries one.
        if not is_decode and model_input.intermediate_prefill_mask is not None:
            mask = model_input.intermediate_prefill_mask
            assert mask.numel() == n
            intermediate_rows = [
                row
                for row, is_intermediate in zip(
                    scheduled_rows, mask.tolist(), strict=True
                )
                if is_intermediate
            ]
            if len(intermediate_rows) == n:
                # Nothing to sample: every row is mid-prompt. The placeholder
                # tokens are dropped by the caller.
                return torch.zeros((n, 1), dtype=torch.int32), None
        if model_input.perform_device_sampling:
            assert not intermediate_rows, (
                "Intermediate prefill rows must use host sampling so their "
                "device RNG state is not advanced."
            )
            assert model_input.grammar_bitmask[0] is None, (
                "grammar bitmask is set but device sampling can't apply it"
            )

            tokens = tt_out.reshape(-1) if isinstance(tt_out, torch.Tensor) else tt_out
            # Decode reads each scheduled slot; prefill returns one token per
            # scheduled request, already in row order.
            sampled = tokens[rows_t] if is_decode else tokens[:n]
            sampled = sampled.reshape(n, 1).to(torch.int32)
            logprobs = self._device_logprobs(
                tt_log_probs, model_input, scheduled_rows, sampled, is_decode
            )
            return sampled, logprobs

        # Host sampling over the full slot batch.
        total = self.max_num_reqs
        precompacted = isinstance(tt_out, TTCompactedHostLogits)
        # Compacted logits hold only the scheduled rows; a full decode readback
        # holds every slot.
        runner._check_host_logits(
            tt_out.logits if precompacted else tt_out,
            rows_needed=total if is_decode and not precompacted else n,
            live_rows=n,
            where="lane decode" if is_decode else "lane prefill",
        )
        bitmask = model_input.grammar_bitmask[0]
        # Stateful processors index persistent slot rows. Keep their existing
        # full-slot path; compact only when the known builtins have no work.
        compact = self.can_compact_host_sampling()
        if precompacted:
            if tt_out.rows != tuple(scheduled_rows) or not compact:
                raise ValueError(
                    f"Compact host logits do not match scheduled slots: "
                    f"output={tt_out.rows}, scheduled={scheduled_rows}"
                )
            logits = tt_out.logits
            logits = logits[:, -1, :] if logits.dim() == 3 else logits
            if logits.shape[0] != n:
                raise ValueError(f"Expected {n} compact rows, got {logits.shape}")
        elif compact:
            # The sampler only reads the scheduled rows, so take them straight
            # from the model output: prefill logits are front-packed in
            # scheduled order, decode logits are slot-indexed. Scattering them
            # onto a ``[max_num_reqs, vocab]`` zero tensor first and gathering
            # them back is the same rows at the cost of filling the whole slot
            # batch (128 MB of float32 for 128 slots of a 262K vocabulary,
            # ~19 ms of host time on the TTFT path of every lane prefill step).
            logits = self._compact_logits(tt_out, rows_t, is_decode)
        else:
            logits = self._host_logits(tt_out, scheduled_rows, is_decode, total)
        if bitmask is not None:
            if compact:
                bitmask = bitmask[rows_t]
            runner.apply_grammar_bitmask(logits, bitmask)
        sampling_metadata = self.build_merged_sampling_metadata(
            scheduled_rows, non_sampling_rows=intermediate_rows, compact=compact
        )
        sampler_output = runner.host_sampler(
            logits=logits, sampling_metadata=sampling_metadata
        )
        output_rows = list(range(n)) if compact else scheduled_rows
        sampled = sampler_output.sampled_token_ids.reshape(-1)[output_rows].reshape(
            n, 1
        )
        logprobs = self._host_logprobs(sampler_output.logprobs_tensors, output_rows)
        return sampled.to(torch.int32), logprobs

    @staticmethod
    def _compact_logits(
        tt_out: Any, rows_t: torch.Tensor, is_decode: bool
    ) -> torch.Tensor:
        """``[n, vocab]`` logits of the ``n`` scheduled rows, in scheduled order.

        Decode logits cover every slot, so the scheduled slots are gathered.
        Prefill logits cover only the scheduled requests, front-packed in
        scheduled order, so the first ``n`` rows are the scheduled rows. Both
        are copies: the host sampler scales logits in place.
        """
        logits = tt_out[:, -1, :] if tt_out.dim() == 3 else tt_out
        if is_decode:
            return logits[rows_t]
        return logits[torch.arange(rows_t.numel(), dtype=torch.long)]

    def _host_logits(
        self, tt_out: Any, scheduled_rows: list[int], is_decode: bool, total: int
    ) -> torch.Tensor:
        """Full ``[total, vocab]`` slot logits for host sampling.

        Decode logits already cover every slot. Prefill logits cover only the
        scheduled requests (row order), so scatter them onto their slot rows;
        the unscheduled / gap rows are sampled harmlessly and dropped.
        """
        logits = tt_out[:, -1, :] if tt_out.dim() == 3 else tt_out
        if is_decode:
            return logits
        full = torch.zeros((total, logits.shape[-1]), dtype=logits.dtype)
        full[torch.as_tensor(scheduled_rows, dtype=torch.long)] = logits[
            : len(scheduled_rows)
        ]
        return full

    def _host_logprobs(
        self, logprobs_tensors: LogprobsTensors | None, scheduled_rows: list[int]
    ) -> LogprobsLists | None:
        if logprobs_tensors is None:
            return None
        rows_t = torch.as_tensor(scheduled_rows, dtype=torch.long)
        return LogprobsTensors(
            logprob_token_ids=logprobs_tensors.logprob_token_ids[rows_t],
            logprobs=logprobs_tensors.logprobs[rows_t],
            selected_token_ranks=logprobs_tensors.selected_token_ranks[rows_t],
        ).tolists()

    def _device_logprobs(
        self,
        tt_log_probs: Any,
        model_input: TTModelInput,
        scheduled_rows: list[int],
        sampled: torch.Tensor,
        is_decode: bool,
    ) -> LogprobsLists | None:
        """Build logprobs for device-sampled tokens over the scheduled slot
        rows, mirroring the runner's device logprobs path."""
        n = len(scheduled_rows)
        assert isinstance(model_input.tt_sampling_params.enable_log_probs, torch.Tensor)
        enable = model_input.tt_sampling_params.enable_log_probs
        sel = (
            torch.as_tensor(scheduled_rows, dtype=torch.long)
            if is_decode
            else torch.arange(n, dtype=torch.long)
        )
        if not enable[sel].any():
            return None
        assert tt_log_probs is not None, "model should return logprobs when requested"
        return build_device_logprobs(
            logprobs=tt_log_probs,
            sampled_token_ids=sampled.reshape(n),
            rows=sel,
            max_num_logprobs=model_input.max_num_logprobs[0] or 0,
        ).tolists()
