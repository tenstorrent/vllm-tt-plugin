# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import ttnn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.forward_context import set_forward_context
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.tasks import GenerationTask, PoolingTask, SupportedTask
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    DraftTokenIds,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)

from vllm_tt_plugin.async_decode import (
    AsyncTTModelRunnerOutput,
    AsyncTTSpecDecodeOutput,
    CompletedDecodeStep,
    DeferredDecodeOutput,
    SubmittedStepContext,
    TTAsyncDecodeController,
    TTDecodeSubmission,
)
from vllm_tt_plugin.config import (
    NIXL_CONNECTORS,
    get_tt_data_parallel_size,
    get_tt_max_batch_size,
    get_tt_output_tokens_per_step,
    get_tt_per_lane_max_num_seqs,
    get_tt_seeded_sampling_policy,
    get_tt_spec_plan,
    get_tt_supports_device_grammar,
    get_tt_supports_prefill_next_token_ids,
    get_tt_supports_stage_inputs,
    get_tt_supports_stage_outputs,
    is_tt_adaptive_block_output_model,
    is_tt_block_output_model,
    is_tt_device_grammar_preload_eligible,
)
from vllm_tt_plugin.exceptions import VTTRuntimeError
from vllm_tt_plugin.host_sampler import create_host_sampler
from vllm_tt_plugin.input_batch import (
    SEED_NONE_SENTINEL,
    InputBatch,
    TTCachedRequestState,
    TTLaneInputBatch,
    apply_cached_req_state_update,
    build_cached_request_state,
    clone_torch_generator,
    drop_unbounded_top_k_top_p,
    full_vocab_device_batch,
    log_prefill_chunks,
    prefill_next_token_ids,
)
from vllm_tt_plugin.kv.connector import KVConnectorModelRunnerMixin
from vllm_tt_plugin.kv.dram import kv_dram_layout
from vllm_tt_plugin.kv.layout import kv_transfer_layout, parse_layer_index
from vllm_tt_plugin.lane_scheduler import get_tt_step_plan
from vllm_tt_plugin.loader import TTModelLoader
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.logprobs import build_device_logprobs
from vllm_tt_plugin.mamba_state import MambaCacheGroups, mamba_cache_groups
from vllm_tt_plugin.model_input import (
    TTModelInput,
    TTSamplingParams,
    live_row_index,
    penalty_history,
    penalty_prompt_ids,
    slice_tt_sampling_params,
    spec_verify_num_logprobs,
)
from vllm_tt_plugin.platform import TTPlatform
from vllm_tt_plugin.pooling import execute_pooling_step, supported_pooling_tasks
from vllm_tt_plugin.sample.logits_processor import LogitsProcessors, build_logitsprocs
from vllm_tt_plugin.sample.metadata import SamplingMetadata
from vllm_tt_plugin.spec_accept import accept_sampled_drafts, spec_sampling_inputs
from vllm_tt_plugin.spec_admission import (
    SUPPORTS_SPEC_DEVICE_LOGPROBS,
    SUPPORTS_SPEC_DEVICE_TOP_P,
    method_requirements,
    resolve_speculative_method,
    spec_device_penalties,
)
from vllm_tt_plugin.spec_chain import (
    ChainPlan,
    chained_rows,
    check_chained_rows_certifiable,
    fill_chained_input,
    plan_chain,
    prefill_over_pending,
)
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    ACCEPT_MODE_FUSED_SAMPLE,
    ACCEPT_MODE_LOGITS,
    MAX_SPEC_DEVICE_LOGPROBS,
    PLACEHOLDER_TOKEN_ID,
    SPEC_REQUIREMENT_DEVICE_PROPOSE,
    DraftOutput,
    SpecLogprobs,
    accept_greedy_drafts,
    check_spec_logprobs,
)
from vllm_tt_plugin.spec_token_mask import (
    chains_token_masks,
    compose_token_mask,
    fill_token_masked_successor,
    mask_may_allow_nothing,
    spec_masks_on_device,
    step_static_token_mask,
)
from vllm_tt_plugin.stage_outputs import TTStageFrame, set_tt_stage_outputs
from vllm_tt_plugin.structured_output import (
    check_decode_structured_rows,
    get_scheduled_structured_req_ids,
    grammar_mask_stride,
    has_unseen_grammar,
    reorder_grammar_bitmask,
    unpack_spec_grammar_bitmask,
    uses_structured_output,
)

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

import numpy as np

logger = init_tt_logger(__name__)


@dataclass(frozen=True)
class _SyncForward:
    """Materialized front-packed forward result awaiting sampling.

    Carries everything ``_get_output_tokens`` needs so the sampling tail can
    run in a later ``sample_tokens`` call rather than inside ``execute_model``.
    """

    tt_out: Any
    tt_log_probs: Any
    sampling_params: TTSamplingParams
    model_input: TTModelInput
    batch_size_per_dp: list[int]
    perform_device_sampling: bool
    is_decode: bool
    decode_submission: TTDecodeSubmission | None = None
    # The verify's hidden handle, for a model whose drafter consumes it.
    spec_hidden: Any | None = None


def _declares(runner: Any, capability: str) -> bool:
    """Whether ``runner``'s loaded model declares the boolean ``capability``."""
    capabilities = getattr(getattr(runner, "model", None), "model_capabilities", None)
    return (capabilities or {}).get(capability, False) is True


def _has_penalty(params: Any) -> bool:
    """Whether vLLM ``SamplingParams`` carry a presence, frequency or
    repetition penalty that changes the logits."""
    return bool(
        getattr(params, "presence_penalty", 0.0) != 0.0
        or getattr(params, "frequency_penalty", 0.0) != 0.0
        or getattr(params, "repetition_penalty", 1.0) != 1.0
    )


def _has_unresolved_commit(accepted_counts: torch.Tensor, num_rows: int) -> bool:
    """Whether a live row's previous step committed more than one token.

    ``accepted_counts`` is how the model finds which candidate state slot that
    commit landed on, so the step after such a commit carries the count even
    when it drafts nothing. Only the live rows are read: a padding row sits at
    the post-prefill default of 1 and owns no request, so it says nothing about
    state to resolve.
    """
    return any(int(accepted_counts[row]) > 1 for row in range(num_rows))


class SpecWalk(NamedTuple):
    """One verify's accept walk: ``[B, 1+K]`` committed ids and ``[B]`` counts.

    ``logprobs`` has one row per committed token of the live rows, in row
    order, with ``cu_num_generated_tokens`` marking where each row starts;
    ``None`` when no row asked for logprobs.
    """

    committed: torch.Tensor
    counts: torch.Tensor
    logprobs: LogprobsTensors | None = None


class SpecDecodeRows(NamedTuple):
    """One decode step's rows after ``TTModelRunner._spec_decode_rows``.

    ``input_tokens`` and ``input_positions`` are the plain ``[B, 1]`` and
    ``[B]`` rows on an ordinary decode, and the ``[B, 1+K]`` candidate block
    on a verify, where the three side tensors are set and ``spec_mode`` names
    the accept mode asked for. ``accepted_counts`` alone is set on an ordinary
    decode that still carries an unresolved multi-token commit.
    """

    input_tokens: torch.Tensor
    input_positions: torch.Tensor
    draft_token_ids: torch.Tensor | None = None
    num_valid_drafts: torch.Tensor | None = None
    accepted_counts: torch.Tensor | None = None
    spec_mode: str | None = None
    spec_min_tokens: dict[int, tuple[int, tuple[int, ...]]] | None = None
    # An ``argmax_ids`` verify whose draws a device token mask constrains
    # (``supports_spec_device_mask``): it samples on the device, deferred to
    # ``sample_tokens``.
    token_mask: bool = False


def _step_verifies(
    supports_narrow_decode: bool,
    every_row_speculable: bool,
    num_valid_drafts: torch.Tensor,
    accepted_counts: torch.Tensor,
    num_rows: int,
) -> bool:
    """Whether a speculating launch sends the model a verify on this step.

    Two things make a step speculative. A row carrying drafts is the obvious
    one. The other is an unresolved commit (``_has_unresolved_commit``). One
    step resolves that, because the step commits a single token and records a
    count of 1.

    A row whose request is not speculable
    (``TTModelRunner._request_is_speculable``) overrules both. The step runs
    as the ordinary decode instead, which samples each row with its own
    request's parameters, so no ``argmax_ids`` verify can answer that row with
    the target argmax: a greedy token for a request that asked to sample. The
    other rows' drafts are dropped, and an unresolved commit reaches that
    ordinary decode as ``accepted_counts``.

    A model that does not declare ``supports_narrow_decode`` implements one
    input shape, so every step it is sent is a verify. Where that model does
    not serve ``logits``,
    ``TTPlatform._reject_unsupported_speculative_request`` keeps every request
    that is not speculable off the launch.
    """
    if not supports_narrow_decode:
        return True
    if not every_row_speculable:
        return False
    if bool(num_valid_drafts.any()):
        return True
    return _has_unresolved_commit(accepted_counts, num_rows)


def _coerce_output_block(
    sampled_token_ids: torch.Tensor, num_reqs: int, width: int
) -> torch.Tensor:
    """Validate one step's sampled tokens against the output-width contract.

    Returns the tensor shaped ``[num_reqs, width]`` (reshaping the empty
    tensor) or raises when the model output violates the contract.
    """
    assert sampled_token_ids.shape[0] == num_reqs, (
        f"Number of request outputs {sampled_token_ids.shape[0]} != "
        f"number of requests in input batch {num_reqs}"
    )
    if num_reqs == 0 and sampled_token_ids.numel() == 0:
        sampled_token_ids = sampled_token_ids.reshape(0, width)
    if sampled_token_ids.dim() != 2 or sampled_token_ids.shape[1] != width:
        raise ValueError(
            "Model output width violates output_tokens_per_step: "
            f"got shape {tuple(sampled_token_ids.shape)}, expected "
            f"[num_requests, {width}]"
        )
    return sampled_token_ids


def _notify_model_slot_moves(runner, moves: dict[int, int]) -> None:
    """Tell the model that its per-slot state moved ``old -> new``.

    The model keys B=1 session ownership on the slot it was handed at prefill
    (``empty_slots``), and the decode gather permutes every slot. Two things have
    to stay true for a release to identify the right request:

    * the model's recorded owner slot must follow the gather -- otherwise a
      request prefilled at slot 1 and gathered to row 0 is released as 0 while
      the model still holds 1, and its session outlives the request;
    * the release must then use the request's CURRENT slot.

    Keying on the prefill slot instead (the first attempt at this) is not enough,
    because slots are REUSED: a cancelled request frees its slot, a survivor is
    gathered into it, and a new request is then prefilled into the survivor's old
    slot and arms a session there. Releasing the survivor by its prefill slot
    matches the newcomer's owner slot and clears a live session
    (vllm-tt-plugin#118 review, finding 1).

    The hook is optional -- models that hold no per-slot session do not define it.
    Reached through ``runner.__dict__``/``getattr`` so it also works on a
    partially initialised runner and on the ``SimpleNamespace`` stand-ins the
    state-slot tests pass as ``self`` when calling these methods unbound.
    """
    if not moves:
        return
    note = getattr(getattr(runner, "model", None), "note_state_slots_moved", None)
    if callable(note):
        note(dict(moves))


# Multimodal item kinds a TT model forward may consume (images, video frames
# and audio clips); see ``TTModelRunner._validate_mm_feature``.
_SUPPORTED_MM_MODALITIES = frozenset({"image", "video", "audio"})


class TTModelRunner(KVConnectorModelRunnerMixin):
    def __init__(
        self,
        vllm_config: VllmConfig,
        mesh_device: ttnn.MeshDevice,
        trace_mode: str,
        enable_model_warmup: bool,
        num_devices: int,
    ):
        """Set up runner state from the config; ``load_model`` loads the model."""
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        # runner="pooling": each request is one prefill whose output is pooled.
        self.runs_pooling = getattr(self.model_config, "runner_type", None) == "pooling"
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config
        self.device_config = vllm_config.device_config
        self._output_tokens_per_step = get_tt_output_tokens_per_step(vllm_config)
        self._is_block_output_model = is_tt_block_output_model(vllm_config)
        self._shutdown_complete = False
        self._is_adaptive_block_output = is_tt_adaptive_block_output_model(vllm_config)
        self._device_grammar_poisoned = False

        # Resolved and validated by the platform's config-time admission;
        # ``None`` means the launch asked for no speculation. The draft length
        # is the plan's, not ``speculative_config.num_speculative_tokens``, for
        # a model that reduced it -- though the platform publishes the
        # reduction back, so the two agree.
        spec_plan = get_tt_spec_plan(vllm_config)
        self._spec_plan = spec_plan
        self._num_speculative_tokens = spec_plan.effective_k if spec_plan else 0
        self._spec_method = (
            resolve_speculative_method(vllm_config.speculative_config)
            if spec_plan
            else None
        )
        # A model that also serves a narrow [B, 1] decode lets a step on which
        # no request carries drafts run as the ordinary decode it is, which is
        # what keeps batched baseline decoding overlapped inside a speculating
        # server. ``resolve_speculative_plan`` has already revoked it for a
        # drafter that an ordinary decode cannot feed.
        self._spec_supports_narrow_decode = bool(
            spec_plan and spec_plan.supports_narrow_decode
        )
        # What the model's verify can return. ``_spec_mode_for_step`` picks one
        # per step from the rows that step carries.
        self._spec_accept_modes: tuple[str, ...] = (
            tuple(spec_plan.accept_modes) if spec_plan else ()
        )
        # Who proposes: the model's own drafter on device, or a host drafter.
        # Read from the one requirements table rather than from a second list of
        # method names, and once, because that table is rebuilt per call.
        self._spec_drafts_from_model = bool(
            self._spec_method
            and SPEC_REQUIREMENT_DEVICE_PROPOSE
            in method_requirements(self._spec_method)
        )
        if self.model_config.is_encoder_decoder:
            raise ValueError("Encoder-decoder models aren't yet supported for TT")

        # Detect if the model has "mrope" rope_scaling type.
        # mrope requires keeping "rope_deltas" between prefill/decode phases.
        self.request_specific_rope = bool(self.model_config.uses_mrope)
        if self.request_specific_rope:
            self.previous_req_ids: set[str] = set()

        self.mesh_device = mesh_device
        self.trace_mode = trace_mode
        self.enable_model_warmup = enable_model_warmup
        self.supports_stage_inputs = get_tt_supports_stage_inputs(vllm_config)
        # MODEL_CAPABILITIES.md: a prefill also hands the model each
        # intermediate row's next prompt token.
        self.supports_prefill_next_token_ids = get_tt_supports_prefill_next_token_ids(
            vllm_config
        )
        self.supports_stage_outputs = get_tt_supports_stage_outputs(vllm_config)
        self.supports_device_grammar = is_tt_device_grammar_preload_eligible(
            vllm_config,
            trace_mode=self.trace_mode,
            enable_model_warmup=self.enable_model_warmup,
        )
        if (
            not self.supports_device_grammar
            and get_tt_supports_device_grammar(vllm_config)
            and self.trace_mode != "none"
            and not self.enable_model_warmup
        ):
            logger.warning(
                "TT device grammar sampling requires model warmup before "
                "traced execution; retaining host grammar sampling because "
                "enable_model_warmup is false"
            )
            self.supports_device_grammar = False
        # Runtime-discovered physical device count, supplied by the worker.
        self.num_devices = num_devices
        # Whether to sample on device
        self.sample_on_device_mode = getattr(TTPlatform, "sample_on_device_mode", None)
        assert self.sample_on_device_mode in (None, "all", "decode_only")
        self.seeded_sampling_policy = get_tt_seeded_sampling_policy(vllm_config)
        if self.supports_device_grammar and self.sample_on_device_mode is None:
            logger.info(
                "TT device grammar runtime activation is disabled "
                "(sample_on_device_mode=None); retaining host grammar sampling"
            )
            self.supports_device_grammar = False
        # Whether the model supports top-K logprobs on device.
        # Detected from model_type (available to all DP ranks without
        # requiring the model to be loaded). Models like gpt-oss-120b
        # set use_topk_logprobs=True and return top-32 logprobs from device.
        # TODO: Update this check as more models add top-K logprobs support.
        # https://github.com/tenstorrent/tt-metal/issues/40810
        self.supports_topk_logprobs = (
            self.model_config.hf_config.model_type == "gpt_oss"
        )

        logger.info(
            "TTModelRunner: trace_mode=%s, "
            "sample_on_device_mode=%s, enable_model_warmup=%s",
            self.trace_mode,
            self.sample_on_device_mode,
            self.enable_model_warmup,
        )

        # mm_hash -> encoder_output
        self.encoder_cache: dict[str, torch.Tensor] = {}

        # Cached request states. Request states are tracked in the runner so
        # they don't need to be re-sent every scheduling step. For requests
        # that have been scheduled before, only the diff is received from
        # the scheduler output.
        self.requests: dict[str, TTCachedRequestState] = {}

        # Cache the arange needed for unpacking structured output bitmask
        self.structured_output_arange = torch.arange(0, 32)
        self.vocab_size = self.model_config.get_vocab_size()
        self.bitmask_size = cdiv(self.vocab_size, 32)

        # For on-device decode sampling, we must signal if the padded decode
        # batch layout changed since the *previous decode step*. Layout can
        # change during prefill steps (e.g. new requests added), so we keep a
        # sticky flag and clear it only after a decode input consumes it.
        self._decode_layout_changed_since_last_decode: bool = True

        # Forward/sampling split: ``execute_model`` runs the device forward,
        # enqueues a deferred sampler here, and returns ``None``; the engine
        # then calls ``sample_tokens`` which pops and runs it. FIFO matches the
        # batch-queue's oldest-first finalization order, so a single queue stays
        # correct even with one forward in flight.
        self._pending_samples: deque[Any] = deque()

        # The platform has already disabled upstream async scheduling when the
        # registered model lacks async-decode capability. Contract negotiation
        # selects reload semantics, not async eligibility.
        self.async_decode_scheduling = self.scheduler_config.async_scheduling
        self._steady_decode_lock = threading.Lock()
        self._pending_async_steps: deque[DeferredDecodeOutput] = deque()
        self._pending_async_overlap_ok: deque[bool] = deque()
        self._completed_decode_steps: deque[CompletedDecodeStep] = deque()
        self.async_decode = TTAsyncDecodeController(self)
        self.tt_data_parallel_size = get_tt_data_parallel_size(vllm_config)
        self.tt_max_batch_size = get_tt_max_batch_size(vllm_config)
        self.tt_per_lane_max_num_seqs = get_tt_per_lane_max_num_seqs(vllm_config)
        # The KV cache config's MambaSpec groups, set by ``initialize_kv_cache``.
        self._mamba_groups: MambaCacheGroups | None = None

        # req_id -> device slot holding its per-slot state (GDN recurrent/conv, seed
        # RNG, decode trace buffers). Needed because evict/re-add and condense move a
        # request's ROW, not its state.
        self._req_state_slot: dict[str, int] = {}

        # req_id -> how many tokens its last step committed, for the same
        # reason: a running request the scheduler skips for one step is removed
        # from the persistent batch and added back later, and only an explicit
        # preemption releases the model's candidate state, so the count that
        # selects among those candidates has to survive the row going away.
        # Draft IDs are resolved separately by _drafts_to_verify according to
        # scheduling mode. An absent accepted-count entry defaults to 1.
        self._req_accepted_counts: dict[str, int] = {}

        # Pending proposal IDs. Synchronous execution hands them to the
        # scheduler through take_draft_token_ids. Asynchronous execution
        # consumes them in _drafts_to_verify within the scheduled lookahead
        # reservation. Each consumer takes a proposal only once.
        self._proposed_draft_token_ids: dict[str, list[int]] = {}
        # Asynchronous execution only. The drafts the latest verify submitted
        # for its structured-output rows, until take_draft_token_ids hands
        # them to the scheduler to validate against each grammar; then the ids
        # of the requests whose drafts that grammar bitmask was computed from.
        # See _grammar_validated_drafts.
        self._grammar_draft_handoff: dict[str, list[int]] = {}
        self._grammar_handed_over_req_ids: set[str] = set()
        # Built on first use rather than here: importing its module imports
        # numba, which a launch that never speculates must not pay for. numba
        # compiles the n-gram kernel at the first proposal.
        self._ngram_proposer: Any = None
        self._pending_state_slot_settle: dict[str, int] | None = None
        # Slot-level ``old -> new`` for the same pending gather, forwarded to the
        # model once the decode is accepted so its recorded session owner follows
        # the move (see ``_notify_model_slot_moves``).
        self._pending_state_slot_moves: dict[int, int] | None = None

        # Every standard-DP rank owns its own mesh and therefore its own host
        # sampler state. Single-process modes also instantiate exactly one.
        self.host_sampler = create_host_sampler()

        # Host-side logits processors (min_p, logit_bias, min_tokens, plus any
        # custom logits processors). Used by the host sampler when device
        # sampling isn't supported for a given batch.
        self._host_logitsprocs: LogitsProcessors = build_logitsprocs(
            vllm_config=vllm_config,
            custom_logitsprocs=(self.model_config.logits_processors or ()),
        )

    def shutdown(self) -> None:
        """Release the model and its KV caches while the mesh is still open.

        Called from ``TTWorker.shutdown``, which explains why this is explicit
        rather than left to reference counting. Idempotent.

        Pending async decode reads are finalized first, best effort, so that no
        device read still targets the model or its KV caches when they are
        released; a failed read is logged and the release continues. The
        submissions themselves are not released: after a failed read, its read
        destination and ttnn read events may still be a device read target, so
        they leak to process exit.
        """
        if getattr(self, "_shutdown_complete", False):
            return
        async_decode = getattr(self, "async_decode", None)
        if async_decode is not None:
            try:
                async_decode.wait_for_all_pending_async_steps()
            except Exception:
                logger.exception("Async decode drain failed during shutdown")

        # ``_pending_samples`` and ``_pending_async_steps`` are not cleared:
        # a step that ran but was not sampled is held only by this runner,
        # and clearing would free a buffer ttnn may still be writing into.

        # While the model is still alive, and before the mesh closes.
        release = getattr(
            getattr(self, "model", None), "release_persistent_capture", None
        )
        if callable(release):
            try:
                release()
            except Exception:
                logger.exception("Failed to release persistent model capture")

        self.model = None
        self.kv_caches = []

        if async_decode is not None:
            # An engine-held async output keeps ``_controller``, so cut the
            # controller's edge back to this runner: otherwise it walks into
            # a runner whose model is gone and fails as a missing
            # ``process_decode_output_host``.
            async_decode.runner = None
            self.async_decode = None

        # Last, so an interrupted drain or release leaves shutdown retryable.
        self._shutdown_complete = True

    @property
    def lane_batch(self) -> TTLaneInputBatch:
        """The persistent batch as its lane-DP type.

        Valid only in lane mode, where ``initialize_kv_cache`` builds a
        ``TTLaneInputBatch``. The lane step orchestration (``_execute_lane_step``)
        reads this instead of re-casting ``input_batch`` at every use site.
        """
        return cast(TTLaneInputBatch, self.input_batch)

    @property
    def _is_lane_mode(self) -> bool:
        """Single-process multi-lane (lane-DP) mode: one engine drives
        ``tt_data_parallel_size`` in-process DP replicas. In this mode the
        persistent batch is a ``TTLaneInputBatch`` that owns the lane layout
        (stable per-lane device slots, merged sampling) and the runner only
        orchestrates; single-process execution and standard multi-process DP
        ranks keep the plain ``InputBatch``, one per engine.

        Derived (rather than cached in ``__init__``) so it depends only on
        already-set runner state -- this mirrors ``uses_tt_lane_coordinator``:
        vLLM sees a single engine (``data_parallel_size == 1``) while the TT
        backend runs more than one lane.
        """
        return (
            self.parallel_config.data_parallel_size == 1
            and self.tt_data_parallel_size > 1
        )

    def load_model(self) -> None:
        loader = TTModelLoader(self.load_config)
        # As upstream's loader: a model reads the config when it builds its pooler.
        with set_current_vllm_config(self.vllm_config):
            self.model = loader.load_model(
                vllm_config=self.vllm_config, model_config=self.model_config
            )
        if self.supports_device_grammar:
            activate = getattr(self.model, "enable_device_grammar", None)
            if callable(activate):
                activate()
            runtime_support = bool(getattr(self.model, "device_grammar_enabled", False))
            has_sample_api = callable(
                getattr(self.model, "sample_deferred_decode", None)
            )
            if not runtime_support or not has_sample_api:
                logger.warning(
                    "TT model declares device grammar support but this runtime "
                    "layout has no compatible sampler; retaining host grammar "
                    "sampling (runtime_support=%s, sample_api=%s)",
                    runtime_support,
                    has_sample_api,
                )
                self.supports_device_grammar = False

    def _poison_device_grammar(self) -> None:
        """Reject all later runner work after a deferred decode becomes unsafe."""
        self._device_grammar_poisoned = True

    def _raise_if_device_grammar_poisoned(self) -> None:
        if getattr(self, "_device_grammar_poisoned", False):
            raise RuntimeError(
                "TT device grammar sampling previously failed after decode "
                "submission; reconstruct the model runner before continuing"
            )

    def _uses_async_scheduler(self) -> bool:
        """Whether upstream publishes outputs through placeholder accounting.

        Synchronously produced outputs such as final prefills still require
        lifecycle-deferred host state when the engine uses ``AsyncScheduler``.
        """
        return bool(
            getattr(getattr(self, "scheduler_config", None), "async_scheduling", False)
        )

    def get_supported_generation_tasks(self) -> list[GenerationTask]:
        # TT backend currently supports text generation only.
        # (No transcription support yet.)
        return ["generate"]

    def get_supported_pooling_tasks(self) -> list[PoolingTask]:
        return supported_pooling_tasks(self.model)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks = list[SupportedTask]()

        if self.model_config.runner_type == "generate":
            tasks.extend(self.get_supported_generation_tasks())
        if self.model_config.runner_type == "pooling":
            tasks.extend(self.get_supported_pooling_tasks())

        return tuple(tasks)

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize KV cache based on ``kv_cache_config``.

        Args:
            kv_cache_config: Configuration for the KV cache. May contain one
                group (uniform attention) or multiple groups (hybrid models
                like Gemma3/4 / GPT-OSS that mix sliding-window and full
                attention layers).

        With a KV connector, the worker-side connector's
        ``register_kv_caches`` gets the allocated KV's DRAM regions, a
        ``KVDramLayout`` (see ``vllm_tt_plugin.kv.dram``).
        """
        kv_cache_groups = kv_cache_config.kv_cache_groups
        self._validate_kv_cache_groups(kv_cache_groups)
        self._mamba_groups = mamba_cache_groups(kv_cache_config, self.vllm_config)
        if self._mamba_groups is not None and not callable(
            getattr(self.model, "zero_kv_cache_blocks", None)
        ):
            # vLLM sends ``new_block_ids_to_zero`` for every config with Mamba
            # layers (``KVCacheConfig.needs_kv_cache_zeroing``); see
            # ``_zero_new_kv_cache_blocks``.
            raise ValueError(
                f"{type(self.model).__name__} declares MambaSpec KV cache groups "
                "but does not implement zero_kv_cache_blocks"
            )

        # Stash on the runner for downstream phases that need to walk the
        # group structure during input prep / forward.
        self.kv_cache_config = kv_cache_config

        # Upstream's hybrid kv cache manager equalises *page size*
        # (block_size × num_kv_heads × head_size × dtype_bytes) across
        # groups, not block_size itself: when groups have different
        # ``num_kv_heads × head_size`` (e.g. Gemma4's full layers use
        # head_dim=512 vs sliding head_dim=256), upstream's
        # ``unify_kv_cache_spec_page_size`` adjusts ``block_size`` per
        # spec instead. Use each group's own ``block_size`` here; the
        # input batch / MultiGroupBlockTable already takes a per-group
        # list. ``self.cache_config.block_size`` (the user-specified
        # value) is still used elsewhere for per-request bounds — that's
        # the smaller of the unified sizes, which conservatively
        # overestimates for the larger-block groups (extra block-table
        # rows allocated, never indexed).
        per_group_block_sizes = [g.kv_cache_spec.block_size for g in kv_cache_groups]

        max_num_reqs = self.tt_max_batch_size
        max_model_len = self.model_config.max_model_len
        # Block-table row width per group, as upstream's
        # ``MambaSpec.max_num_blocks_per_req``: a MambaSpec row also holds the
        # K speculative blocks past the running one.
        per_group_max_num_blocks = [
            cdiv(max_model_len, g.kv_cache_spec.block_size)
            + (
                g.kv_cache_spec.num_speculative_blocks
                if isinstance(g.kv_cache_spec, MambaSpec)
                else 0
            )
            for g in kv_cache_groups
        ]
        if self._is_lane_mode:
            # Lane-chunked persistent batch: rows are partitioned into
            # ``tt_data_parallel_size`` lanes of ``tt_per_lane_max_num_seqs``
            # slots, so a request's persistent row is its stable device slot.
            # ``num_lanes * per_lane == tt_max_batch_size`` (the global
            # max_num_seqs in lane mode), so the slot count matches the device
            # batch the merged step executes.
            self.input_batch: InputBatch = TTLaneInputBatch(
                num_lanes=self.tt_data_parallel_size,
                per_lane=self.tt_per_lane_max_num_seqs,
                max_model_len=max_model_len,
                vocab_size=self.vocab_size,
                block_sizes=per_group_block_sizes,
                logitsprocs=self._host_logitsprocs,
                disable_logprobs=self._is_block_output_model,
                output_tokens_per_step=self._output_tokens_per_step,
            )
        else:
            self.input_batch = InputBatch(
                max_num_reqs=max_num_reqs,
                max_model_len=max_model_len,
                vocab_size=self.vocab_size,
                block_sizes=per_group_block_sizes,
                max_num_blocks=per_group_max_num_blocks,
                logitsprocs=self._host_logitsprocs,
                disable_logprobs=self._is_block_output_model,
                output_tokens_per_step=self._output_tokens_per_step,
            )

        # The block tables in the persistent input batch have
        # max_num_blocks_per_req = cdiv(max_model_len, block_size) but this
        # does not take into account num blocks in KV cache. Actual max is
        # min of these two. Used to slice block tables during input prep.
        self.max_num_blocks_per_req = min(
            cdiv(max_model_len, self.cache_config.block_size),
            kv_cache_config.num_blocks,
        )
        if self._mamba_groups is not None:
            # A MambaSpec model sets its block sizes in ``get_kv_cache_spec``
            # (upstream's ``update_block_size_for_backend`` returns before
            # ``_align_hybrid_block_size``: a TT model registers no vLLM
            # attention layer for ``_find_non_ssm_backends`` to find), so
            # ``cache_config.block_size`` need not be any group's block size:
            # size the table from the groups. TT chunked SDPA requires a
            # page-table row of a multiple of 32 bytes, so 8 int32 columns.
            self.max_num_blocks_per_req = round_up(
                min(max(per_group_max_num_blocks), kv_cache_config.num_blocks),
                8,
            )

        # Cache layer→group index mapping for hybrid models so submit_*
        # can expand ``block_tables_per_group`` into ``block_tables_per_layer``
        # without re-deriving vLLM's group construction order. Non-hybrid
        # configurations (single group) skip the expansion entirely. The
        # check is on ``len(kv_cache_groups)`` rather than the model class so
        # it works on every DP rank, including standard-DP subprocesses whose
        # local parallel config is collapsed to DP=1 by upstream before the TT
        # worker loads the model.
        self._layer_to_group_idx: list[int] | None = None
        if len(kv_cache_groups) > 1:
            num_layers = self._num_kv_layers(kv_cache_config)
            mapping: list[int | None] = [None] * num_layers
            for g_idx, group in enumerate(kv_cache_groups):
                for layer_name in group.layer_names:
                    idx = parse_layer_index(layer_name)
                    if not 0 <= idx < num_layers:
                        raise ValueError(
                            f"Layer index {idx} parsed from '{layer_name}' is "
                            f"out of range for {num_layers} KV cache layers"
                        )
                    mapping[idx] = g_idx
            missing = [i for i, g in enumerate(mapping) if g is None]
            if missing:
                raise ValueError(
                    f"No KVCacheGroupSpec covers layer indices {missing} "
                    f"on hybrid model; every attention layer must appear "
                    "in some group's layer_names."
                )
            self._layer_to_group_idx = mapping  # type: ignore[assignment]

        self.kv_caches = self._allocate_kv_caches(kv_cache_config)
        kv_transfer_config = getattr(self.vllm_config, "kv_transfer_config", None)
        if (
            has_kv_transfer_group()
            and kv_transfer_config is not None
            and kv_transfer_config.kv_connector in NIXL_CONNECTORS
        ):
            layout = kv_transfer_layout(self.model, self.kv_caches, kv_cache_config)
            # A server with fewer chips than the other server of a transfer
            # lists its KV in as many parts as the other has shards.
            parts = kv_transfer_config.get_from_extra_config("tt_kv_parts", None)
            get_kv_transfer_group().register_kv_caches(
                kv_dram_layout(layout, kv_cache_config.num_blocks, parts)
            )

    @staticmethod
    def _validate_kv_cache_groups(kv_cache_groups: list) -> None:
        if not kv_cache_groups:
            raise ValueError("kv_cache_config has no groups")
        for group in kv_cache_groups:
            # ``UniformTypeKVCacheSpecs`` wraps several same-type (e.g. all
            # FullAttentionSpec) layer specs that differ only in shape. vLLM
            # emits it when a hybrid model disables hybrid kv-cache groups and
            # exposes heterogeneous per-layer KV shapes (e.g. Gemma4 with
            # ``_HYBRID_KV_CACHE_GROUPS_ENABLED = False``: sliding layers 8x256,
            # full layers 1x512). We unwrap it to per-layer specs in
            # ``_build_per_layer_specs``, so accept it here too.
            if not isinstance(
                group.kv_cache_spec,
                (AttentionSpec, UniformTypeKVCacheSpecs, MambaSpec),
            ):
                raise TypeError(
                    "Expected AttentionSpec/UniformTypeKVCacheSpecs/MambaSpec "
                    f"for group {group.layer_names}, got "
                    f"{type(group.kv_cache_spec).__name__}"
                )

    def _num_kv_layers(self, kv_cache_config: KVCacheConfig) -> int:
        """Length of the per-layer lists handed to the model.

        Without MambaSpec groups this is the model's attention-layer count.
        With them, the recurrent layers sit between the attention layers in
        decoder-layer index order, so the lists cover every layer the groups
        name.
        """
        if self._mamba_groups is None:
            return self.model_config.get_num_layers_by_block_type(
                self.parallel_config, "attention"
            )
        return sum(len(g.layer_names) for g in kv_cache_config.kv_cache_groups)

    def _kv_cache_shape(
        self, spec: AttentionSpec, num_blocks: int
    ) -> tuple[int, int, int, int]:
        """Per-buffer shape ``(num_blocks, num_kv_heads, block_size,
        head_size)`` from a group's attention spec.

        TP factor is folded in here because it is handled on the model
        side for TT (caches are replicated per submesh and each device
        carries ``num_kv_heads // tp`` heads internally).
        """
        num_devices = self.num_devices // self.tt_data_parallel_size
        num_kv_heads = spec.num_kv_heads // min(num_devices, spec.num_kv_heads)
        return (num_blocks, num_kv_heads, spec.block_size, spec.head_size)

    def _allocate_kv_caches(self, kv_cache_config: KVCacheConfig) -> Any:
        """Allocate KV cache tensors, falling back to legacy uniform API.

        Builds a ``per_layer_specs`` list of ``(shape, dtype)`` tuples — one
        entry per layer in model layer-index order (see ``_num_kv_layers``).
        Hybrid models opt in to per-layer allocation by exposing
        ``allocate_kv_cache_per_layer(per_layer_specs)``; legacy models keep
        the older ``allocate_kv_cache(shape, dtype, num_layers)`` signature
        and we adapt to it here, asserting the per-layer specs are uniform.
        """
        num_layers = self._num_kv_layers(kv_cache_config)
        per_layer_specs = self._build_per_layer_specs(kv_cache_config, num_layers)

        if hasattr(self.model, "allocate_kv_cache_per_layer"):
            return self.model.allocate_kv_cache_per_layer(per_layer_specs)

        # Legacy ``allocate_kv_cache(shape, dtype, num_layers)`` API: every
        # layer must have the same shape/dtype. The third tuple element is
        # the tensor index, which is irrelevant for the legacy uniform
        # path (each layer gets its own buffer there).
        shape, dtype, _ = per_layer_specs[0]
        for entry_shape, entry_dtype, _ in per_layer_specs[1:]:
            if (entry_shape, entry_dtype) != (shape, dtype):
                raise NotImplementedError(
                    f"{type(self.model).__name__} only implements legacy "
                    "allocate_kv_cache; hybrid attention models must "
                    "override allocate_kv_cache_per_layer."
                )
        return self.model.allocate_kv_cache(shape, dtype, len(per_layer_specs))

    def _block_tables_per_layer(
        self, block_tables_per_group: list[torch.Tensor]
    ) -> list[torch.Tensor] | None:
        """Expand per-group block tables to per-layer using the cached mapping.

        Returns None for non-hybrid models (the mapping is only populated
        when the model class exposes ``get_kv_cache_spec``). The output is
        a list of ``num_layers`` tensors, where entry ``i`` is the block
        table for layer ``i``'s containing kv_cache_group — what hybrid
        bridges hand to the underlying TT model so attention layer ``i``
        can index its own paged pool (full vs. sliding-window) without
        knowing how vLLM ordered the groups.
        """
        if self._layer_to_group_idx is None:
            return None
        # Pad each group's table to the warmup shape
        # ``[max_batch, max_num_blocks_per_req]``.
        # The model side (``Transformer._page_tables_to_ttnn``) allocates
        # *persistent* ttnn device tensors at this shape during warmup so
        # captured traces can be replayed against stable device addresses;
        # ``ttnn.copy_host_to_device_tensor`` then asserts
        # ``host_shape == device_shape`` when the runtime per-layer block
        # tables push their content into those buffers. Padding rows with
        # zeros is harmless — the kernel only reads up to each layer's
        # active block count.
        # The layers of one kv_cache_group get one padded tensor, as they
        # share ``bt`` when no padding is needed: the read-only, one object
        # per group contract of ``TTModelInput.block_tables_per_layer``.
        max_batch = self.tt_max_batch_size
        target_shape = (max_batch, self.max_num_blocks_per_req)
        padded_by_group: dict[int, torch.Tensor | None] = {}
        for g in set(self._layer_to_group_idx):
            bt = block_tables_per_group[g]
            if bt is None or bt.shape == target_shape:
                padded_by_group[g] = bt
                continue
            full = torch.zeros(target_shape, dtype=bt.dtype)
            rows = min(bt.shape[0], target_shape[0])
            cols = min(bt.shape[1], target_shape[1])
            full[:rows, :cols] = bt[:rows, :cols]
            padded_by_group[g] = full
        return [padded_by_group[g] for g in self._layer_to_group_idx]

    def _build_per_layer_specs(
        self, kv_cache_config: KVCacheConfig, num_layers: int
    ) -> list[tuple[Any, Any, int]]:
        """Resolve ``KVCacheConfig`` → list of ``(shape, dtype, tensor_idx)``
        per layer in model layer-index order. A ``MambaSpec`` layer's entry
        is ``(MambaSpec.shapes, MambaSpec.dtypes, tensor_idx)``.

        ``tensor_idx`` identifies the unique DRAM buffer that each layer's
        KV cache lives in. Multiple layers from different
        ``KVCacheGroupSpec``\\ s can carry the same ``tensor_idx`` — this
        is upstream's tensor-sharing model: with a 5:1 sliding/full split,
        a full-attention layer and several sliding-window layers all share
        one buffer, and they index disjoint slots within it via per-group
        block tables (vLLM's ``BlockPool`` allocates disjoint block IDs
        across groups, so the shared tensor is sized for the worst-case
        full-attention demand and the sliding-window layers fit within
        their window's worth of slots).

        Single-group (uniform-attention) models keep the previous behavior:
        every layer gets a unique buffer and ``tensor_idx == layer_idx``.
        """
        kv_cache_groups = kv_cache_config.kv_cache_groups

        if len(kv_cache_groups) == 1:
            spec = kv_cache_groups[0].kv_cache_spec
            if isinstance(spec, AttentionSpec):
                shape = self._kv_cache_shape(spec, kv_cache_config.num_blocks)
                return [(shape, spec.dtype, i) for i in range(num_layers)]
            # ``UniformTypeKVCacheSpecs``: one group / one block table, but the
            # wrapped per-layer specs have heterogeneous shapes (e.g. Gemma4
            # with hybrid groups disabled: sliding 8x256 vs full 1x512). Every
            # layer indexes the same ``num_blocks`` block table but gets its own
            # DRAM buffer sized to its own spec, so ``tensor_idx == layer_idx``
            # (matching the uniform single-group convention above).
            assert isinstance(spec, UniformTypeKVCacheSpecs)
            per_layer: list[tuple[tuple[int, int, int, int], Any, int] | None] = [
                None
            ] * num_layers
            for layer_name, layer_spec in spec.kv_cache_specs.items():
                assert isinstance(layer_spec, AttentionSpec)
                idx = parse_layer_index(layer_name)
                if not 0 <= idx < num_layers:
                    raise ValueError(
                        f"Layer index {idx} parsed from '{layer_name}' is out "
                        f"of range for {num_layers} attention layers"
                    )
                shape = self._kv_cache_shape(layer_spec, kv_cache_config.num_blocks)
                per_layer[idx] = (shape, layer_spec.dtype, idx)
            missing = [i for i, e in enumerate(per_layer) if e is None]
            if missing:
                raise ValueError(
                    f"UniformTypeKVCacheSpecs missing per-layer specs for "
                    f"layer indices {missing}"
                )
            return per_layer  # type: ignore[return-value]

        # Multi-group: every group's KVCacheTensor starts at byte 0, so layers
        # whose regions start at the same byte share one buffer -- the i-th
        # layer of each group, as ``shared_by`` listed before vLLM 0.29. A
        # MambaSpec layer shares the buffer of the attention layers at its
        # position; its entry carries the spec's state shapes and dtypes
        # instead of a KV shape.
        spec_by_layer_name: dict[str, AttentionSpec | MambaSpec] = {}
        for group in kv_cache_groups:
            assert isinstance(group.kv_cache_spec, (AttentionSpec, MambaSpec))
            for layer_name in group.layer_names:
                spec_by_layer_name[layer_name] = group.kv_cache_spec

        per_layer: list[tuple[Any, Any, int] | None] = [None] * num_layers
        mamba_tensor_idx: dict[int, int] = {}
        tensor_idx_by_start: dict[int, int] = {}
        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            for position, layer_name in enumerate(kv_cache_tensor.layers):
                start = kv_cache_tensor.offset + position * kv_cache_tensor.layer_stride
                tensor_idx = tensor_idx_by_start.setdefault(
                    start, len(tensor_idx_by_start)
                )
                spec = spec_by_layer_name.get(layer_name)
                if spec is None:
                    raise ValueError(
                        f"KVCacheTensor.layers names layer '{layer_name}' "
                        "but it doesn't appear in any kv_cache_group"
                    )
                idx = parse_layer_index(layer_name)
                if not 0 <= idx < num_layers:
                    raise ValueError(
                        f"Layer index {idx} parsed from '{layer_name}' is "
                        f"out of range for {num_layers} attention layers"
                    )
                if per_layer[idx] is not None:
                    raise ValueError(
                        f"Layer index {idx} (from '{layer_name}') is named "
                        "by more than one KVCacheTensor; each layer must "
                        "map to exactly one DRAM buffer"
                    )
                if isinstance(spec, MambaSpec):
                    per_layer[idx] = (spec.shapes, spec.dtypes, tensor_idx)
                    mamba_tensor_idx[idx] = tensor_idx
                    continue
                shape = self._kv_cache_shape(spec, kv_cache_config.num_blocks)
                per_layer[idx] = (shape, spec.dtype, tensor_idx)

        missing = [i for i, e in enumerate(per_layer) if e is None]
        if missing:
            raise ValueError(
                f"No KVCacheTensor covers layer indices {missing}; "
                "every attention layer must appear in some "
                "kv_cache_tensors[i].layers"
            )
        # The model sizes each buffer from its attention entries, so a buffer
        # holding only Mamba state would have no shape.
        attention_tensor_idx = {
            entry[2]
            for i, entry in enumerate(per_layer)
            if entry is not None and i not in mamba_tensor_idx
        }
        mamba_only = {
            idx: t
            for idx, t in mamba_tensor_idx.items()
            if t not in attention_tensor_idx
        }
        if mamba_only:
            raise ValueError(
                "MambaSpec layers share no buffer with an attention layer "
                f"(layer index: tensor_idx) {mamba_only}; attention layers "
                f"use tensor_idx {sorted(attention_tensor_idx)}"
            )
        return per_layer  # type: ignore[return-value]

    def _release_model_request(self, req_id: str) -> None:
        """Release model-owned state while the slot mapping is still valid.

        Released by the request's CURRENT slot, which is the identity the model
        holds: it was handed the slot at prefill (``empty_slots``) and is told
        about every subsequent gather through ``note_state_slots_moved``, so the
        two agree at all times.

        Releasing by the PREFILL slot instead does not work, even though it
        survives the gather: slots are reused, so one request's prefill slot can
        be another live request's current owner slot, and the release then clears
        the newcomer's session (vllm-tt-plugin#118 review, finding 1). See
        ``_notify_model_slot_moves``.
        """
        slot = self._req_state_slot.get(req_id)
        release = getattr(getattr(self, "model", None), "release_request", None)
        if slot is not None and callable(release):
            release(slot)

    def _update_states(self, scheduler_output: SchedulerOutput) -> None:
        """Update the cached states and the persistent batch with the
        scheduler output.
        The updated states are used in `_prepare_model_inputs` to create the
        input tensors for the model.
        Based on _update_states for GPU/TPU backends.
        """
        persistent_batch_layout_changed = False
        self.input_batch.release_custom_logitsproc_slots(scheduler_output)

        # Remove finished requests from the cached states.
        for req_id in scheduler_output.finished_req_ids:
            self.requests.pop(req_id, None)
            self._proposed_draft_token_ids.pop(req_id, None)

        # Remove the finished requests from the persistent batch.
        # Upstream input processing gives resubmissions fresh internal IDs, but
        # keep the update order robust for an internal caller that bypasses it:
        # a finished and newly scheduled duplicate is treated as two requests,
        # clearing the old cached state before adding the new one.
        removed_req_indices: list[int] = []
        for req_id in scheduler_output.finished_req_ids:
            self._release_model_request(req_id)
            req_index = self.input_batch.remove_request(req_id)
            if req_index is not None:
                removed_req_indices.append(req_index)
                persistent_batch_layout_changed = True

        # Free the cached encoder outputs.
        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            self.encoder_cache.pop(mm_hash, None)

        # Explicit preemption invalidates model-owned request state. Temporary
        # unscheduling does not: a request may simply be hidden for this step.
        for req_id in scheduler_output.preempted_req_ids or ():
            if self.supports_stage_outputs:
                # A resume re-prefills from the token history alone, which
                # does not hold the frames this request already emitted.
                raise RuntimeError(
                    f"Request {req_id} was preempted, but a model with "
                    "supports_stage_outputs cannot resume a request; preempted "
                    f"this step: {sorted(scheduler_output.preempted_req_ids)}"
                )
            self._release_model_request(req_id)
            # A resume re-prefills, and its first decode verifies nothing, as
            # ``Scheduler._preempt_request`` clears ``spec_token_ids``.
            self._proposed_draft_token_ids.pop(req_id, None)

        # Only after the model released by slot: the release calls above read
        # the request's slot from the ownership map before it is dropped.
        self._release_dead_state_slots(scheduler_output)

        # Remove the unscheduled requests from the persistent batch.
        # NOTE(woosuk): The unscheduled requests are either preempted requests
        # or running requests that are not scheduled in this step. We remove
        # them from the persistent batch but keep their cached states since
        # they will be scheduled again sometime in the future.
        scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
        cached_req_ids = self.input_batch.req_id_to_index.keys()
        unscheduled_req_ids = cached_req_ids - scheduled_req_ids
        # NOTE(woosuk): The persistent batch optimization assumes that
        # consecutive batches contain mostly the same requests. If batches
        # have low request overlap (e.g., alternating between two distinct
        # sets of requests), this optimization becomes very inefficient.
        for req_id in unscheduled_req_ids:
            req_index = self.input_batch.remove_request(req_id)
            assert req_index is not None
            removed_req_indices.append(req_index)
            persistent_batch_layout_changed = True

        req_ids_to_add: list[str] = []
        # Add new requests to the cached states.
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            # A scheduled_new_reqs entry rebuilds the request from its record;
            # ``build_cached_request_state`` keeps from the held state only what
            # the record cannot carry. The id still holds a row when the request
            # was in the previous step and comes back as new in this one: a
            # resumable streaming-input request with its next input chunk, or,
            # in vLLM's V2 scheduler output, a request that resumes in the same
            # step that reports its preemption. Model-owned state is not
            # released here: only the finish and preemption handling above
            # releases it, so a streaming-input continuation keeps it.
            req_index = self.input_batch.remove_request(req_id)
            if req_index is not None:
                removed_req_indices.append(req_index)
                persistent_batch_layout_changed = True
            self.requests[req_id] = build_cached_request_state(
                new_req_data,
                supports_stage_inputs=self.supports_stage_inputs,
                held=self.requests.get(req_id),
            )
            req_ids_to_add.append(req_id)

        # Update the states of the running requests.
        req_data = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(req_data.req_ids):
            req_state = self.requests[req_id]
            num_computed_tokens = req_data.num_computed_tokens[i]
            new_block_ids = req_data.new_block_ids[i]

            # Update the cached states.
            apply_cached_req_state_update(req_state, num_computed_tokens, new_block_ids)

            req_index = self.input_batch.req_id_to_index.get(req_id)
            if req_index is None:
                # The request is not in the persistent batch: it was not
                # scheduled in the previous step and needs to be added again.
                req_ids_to_add.append(req_id)
                continue

            # Update the persistent batch.
            self.input_batch.num_computed_tokens_cpu[req_index] = num_computed_tokens
            if new_block_ids is not None:
                self.input_batch.block_table.append_row(new_block_ids, req_index)

        # Add the new or resumed requests to the persistent batch.
        # The smaller empty indices are filled first.
        removed_req_indices = sorted(removed_req_indices, reverse=True)
        for req_id in req_ids_to_add:
            req_state = self.requests[req_id]
            # Fill the empty index, or append to the end.
            req_index = removed_req_indices.pop() if removed_req_indices else None
            self.input_batch.add_request(req_state, req_index)
            persistent_batch_layout_changed = True

        # Condense the batched states if there are empty indices.
        if removed_req_indices:
            self.input_batch.condense(removed_req_indices)
            persistent_batch_layout_changed = True
        # Mark decode layout changed if persistent batch changed. This is
        # sticky across steps and will be consumed by the next decode batch.
        if persistent_batch_layout_changed:
            self._decode_layout_changed_since_last_decode = True

        # Refresh logits processors with batch state changes
        self.input_batch.refresh_logitsprocs()

    def _validate_mm_feature(self, mm_feature: MultiModalFeatureSpec) -> None:
        """Validate the multimodal feature is a modality TT models consume.

        The model's registered multimodal processor has already limited the
        request to the modalities that model supports (vLLM rejects the others
        at the API), so this only guards against an item kind no TT forward
        knows how to read.
        """
        if mm_feature.modality not in _SUPPORTED_MM_MODALITIES:
            raise NotImplementedError(
                f"Multimodal items of kind {mm_feature.modality!r} are not "
                f"supported (supported: {sorted(_SUPPORTED_MM_MODALITIES)})"
            )

    # Multimodal fields every image model gets, even when a processor does not
    # emit them, so adapters that read them positionally keep their keys.
    _MM_BASE_FIELDS = ("pixel_values", "image_grid_thw")
    # Per-item placeholder ranges (vLLM ``mm_position``) and vLLM's content identifier
    # of the item (the key its block hashes carry), after the processor fields.
    _MM_PLACEHOLDER_FIELDS = (
        "mm_placeholder_offsets",
        "mm_placeholder_lengths",
        "mm_identifiers",
    )

    def _gather_multi_modal_inputs(
        self, req_indices: list[int] | None = None
    ) -> dict[str, Any]:
        """
        Gather and batch multi-modal inputs for the current persistent batch.

        Every field the model's multimodal processor put on an item is
        forwarded under its own name (``pixel_values`` and ``image_grid_thw``
        are always present; e.g. Gemma4 adds ``pixel_position_ids``, and its
        unified 12B adds ``input_features`` / ``input_features_mask`` for audio
        and ``pixel_values_videos`` / ``pixel_position_ids_videos`` for video),
        so an adapter reads the fields its processor emits without the runner
        knowing each model's contract.

        Returns a dict keyed by field name. Each value is a list aligned with
        the persistent batch order (`self.input_batch.req_ids[:num_reqs]`).

        For request i:
        - If it has no `mm_features`, the entry is None.
        - Otherwise the entry is a list aligned with that request's
          `mm_features`, where each element is a tensor (or None if that
          feature has no data or lacks the field).

        Example (3 scheduled requests: text-only, 1 image, 2 images):
        {
          "pixel_values": [
            None,
            [pv_req1_img0],
            [pv_req2_img0, pv_req2_img1],
          ],
          "image_grid_thw": [
            None,
            [ig_req1_img0],
            [ig_req2_img0, ig_req2_img1],
          ],
        }
        """

        if req_indices is None:
            req_indices = list(range(self.input_batch.num_reqs))

        # Pass 1: the field names across the batch, base fields first so the
        # dict order (and any positional reader) is unchanged for models that
        # only emit those two.
        fields: list[str] = list(self._MM_BASE_FIELDS)
        for batch_index in req_indices:
            req_state = self.requests[self.input_batch.req_ids[batch_index]]
            for mm_feature in req_state.mm_features or ():
                item = mm_feature.data
                if item is None:
                    continue
                for key in item:
                    if key not in fields:
                        fields.append(key)

        # Each item's placeholder range in its prompt, so a model that prefills in
        # chunks can tell which items the current chunk covers (an item whose
        # placeholders lie past the chunk end has no slots yet). Appended after
        # the processor fields so positional readers of those are unchanged.
        fields = fields + list(self._MM_PLACEHOLDER_FIELDS)
        multi_modal_kwargs: dict[str, Any] = {key: [] for key in fields}

        # The model input tensors are built in persistent batch order, so
        # multi-modal inputs must follow the same order (not just new reqs).
        for batch_index in req_indices:
            req_id = self.input_batch.req_ids[batch_index]
            req_state = self.requests[req_id]

            if not req_state.mm_features:
                for key in fields:
                    multi_modal_kwargs[key].append(None)
                continue

            per_field: dict[str, list[torch.Tensor | None]] = {
                key: [] for key in fields
            }
            for mm_feature in req_state.mm_features:
                self._validate_mm_feature(mm_feature)
                item = mm_feature.data
                position = getattr(mm_feature, "mm_position", None)
                offset = getattr(position, "offset", None)
                length = getattr(position, "length", None)
                # With prefix caching, an item whose tokens are fully inside the
                # cached prefix arrives with its tensor payload stripped; M-RoPE
                # models keep the CPU-side grid so positions can still be built.
                for key in fields:
                    if key == "mm_placeholder_offsets":
                        per_field[key].append(None if offset is None else int(offset))
                    elif key == "mm_placeholder_lengths":
                        per_field[key].append(None if length is None else int(length))
                    elif key == "mm_identifiers":
                        # Survives payload stripping: a model that keeps its own
                        # prefix records can match a cached item without its pixels.
                        per_field[key].append(getattr(mm_feature, "identifier", None))
                    elif item is None or key not in item:
                        per_field[key].append(None)
                    else:
                        per_field[key].append(item[key].data)

            for key in fields:
                multi_modal_kwargs[key].append(per_field[key])

        return multi_modal_kwargs

    def _sampling_params_for_padded_decode(
        self,
        sample_params,
        req_indices: list[int],
        pad_to: int,
    ) -> TTSamplingParams:
        """Build per-row sampling tensors padded to ``pad_to``.

        Decode inputs are padded to the wire capacity, so the sampling rows must
        be padded to match; the padding rows carry neutral defaults.
        """
        defaults = sample_params.create_default_tensors()

        def take(name: str) -> torch.Tensor:
            local = getattr(sample_params, name)[req_indices]
            if local.shape[0] >= pad_to:
                return local[:pad_to]
            pad_count = pad_to - local.shape[0]
            return torch.cat([local, defaults[name][:pad_count]])

        num_logprobs = take("num_logprobs")
        return TTSamplingParams(
            temperature=take("temperature"),
            top_k=take("top_k"),
            top_p=take("top_p"),
            presence_penalty=take("presence_penalty"),
            frequency_penalty=take("frequency_penalty"),
            repetition_penalty=take("repetition_penalty"),
            seed=take("seed"),
            num_logprobs=num_logprobs,
            enable_log_probs=num_logprobs >= 0,
        )

    # --- Per-request device state slots (see ``self._req_state_slot``) ---

    def _release_dead_state_slots(self, scheduler_output: SchedulerOutput) -> None:
        """Drop the slot claims of requests whose device state is no longer
        authoritative.

        The predicate is not "did the step schedule it": a RUNNING request the step
        left out (what every prefill step does to the whole decode batch) still owns
        live state and must keep its slot. Only two states release:

        - FINISHED: the request is gone.
        - PREEMPTED: ``Scheduler._preempt_request`` freed the KV blocks and reset
          ``num_computed_tokens``, so a resume re-prefills the prompt plus every
          generated token and writes the slot's final state itself. Nothing reads the
          old contents, and holding the slot only inflates ``held`` in
          ``_alloc_prefill_state_slots``, where a shortfall is fatal. The
          per-slot seed RNG does not need the hold either: the device seed is derived
          from the absolute decode position, not from slot residency.

        Both of ``_preempt_request``'s callers reach here: the scheduler's own
        running-loop, and the wholesale teardown in ``reset_prefix_cache`` when it
        is asked to reset running requests, whose preemptions surface because the
        scheduler keeps ``preempted_req_ids`` across the step boundary rather than
        rebuilding it per call.

        ``preempted_req_ids`` is typed optional, hence the ``or ()``.
        """
        for req_id in scheduler_output.finished_req_ids:
            self._req_state_slot.pop(req_id, None)
        for req_id in scheduler_output.preempted_req_ids or ():
            self._req_state_slot.pop(req_id, None)

    def _alloc_prefill_state_slots(self, row_req_ids: list[str]) -> list[int]:
        """Pick each prefilling request's state slot, skipping slots that live
        off-batch requests own. Prefers its own row (where it decodes), so the
        steady state moves nothing.

        Exhaustion is unreachable: holders and prefills are disjoint and both count
        against ``max_num_seqs``, which is ``n_slots``. Getting here means the map has
        stopped describing the device, and nothing on the host can recover it, so fail
        rather than guess and return plausible, wrong text.
        """
        n_slots = self.tt_per_lane_max_num_seqs
        if len(row_req_ids) > n_slots:
            raise RuntimeError(
                f"{len(row_req_ids)} prefill(s) exceed the {n_slots} device state "
                "slots; admission is the scheduler's job, not this function's"
            )
        prefilling = set(row_req_ids)
        held = {
            slot
            for req_id, slot in self._req_state_slot.items()
            if req_id not in prefilling and req_id in self.requests
        }
        # A request mid-prefill keeps the slot recorded for it: a stateful
        # model (recurrent carries, per-slot chunk cursors) continues from the
        # state its earlier chunks wrote, and the record follows that state
        # through any decode gather in between (_decode_state_slot_remap moves
        # every slot's owner). Reserve those first so a request joining the
        # batch at a lower row cannot take a continuing request's slot.
        kept = {
            req_id: slot
            for req_id, slot in self._req_state_slot.items()
            if req_id in prefilling
        }
        kept_slots = list(kept.values())
        # Checked over every live request's record rather than ``held``, a set
        # that collapses two off-batch holders recorded at one slot into one
        # entry and would hand the third request a slot as if nothing were
        # wrong.
        live_slots = [
            slot
            for req_id, slot in self._req_state_slot.items()
            if req_id in prefilling or req_id in self.requests
        ]
        shared = sorted({s for s in live_slots if live_slots.count(s) > 1})
        if shared:
            # The map records one live request per slot; two requests on one
            # slot means it has stopped describing the device, and handing
            # either a different slot continues it from state it never wrote.
            raise RuntimeError(
                f"device state slots {shared} are recorded for more than one live "
                f"request: prefilling={row_req_ids}, map={self._req_state_slot}"
            )
        held.update(kept_slots)
        slots: list[int] = []
        for row, req_id in enumerate(row_req_ids):
            if req_id in kept:
                slots.append(kept[req_id])
                continue
            if row not in held:
                slot = row
            else:
                free = [s for s in range(n_slots) if s not in held]
                if not free:
                    # A raise, not an assert: the message is the only way to tell a
                    # capacity shortfall from a leak in the ownership map, and ``-O``
                    # would drop an assert and leave an opaque IndexError below.
                    raise RuntimeError(
                        f"no free device state slot for {len(row_req_ids)} prefill(s): "
                        f"held={sorted(held)}, capacity={n_slots}, "
                        f"map={self._req_state_slot}"
                    )
                slot = free[0]
            held.add(slot)
            self._req_state_slot[req_id] = slot
            slots.append(slot)
        return slots

    def _decode_state_slot_remap(self, row_req_ids: list[str]) -> torch.Tensor | None:
        """Gather permutation taking each request's state to its decode row: row
        ``i`` reads slot ``remap[i]``. Always full slot width (no OOB gather); None
        means identity, so skip it. The resulting ownership map remains pending
        until ``decode_forward`` accepts the submission."""
        n_slots = self.tt_per_lane_max_num_seqs
        # More decode rows than slots means the batch cannot be described at all, so
        # truncating would just drop a request's state silently.
        if len(row_req_ids) > n_slots:
            raise RuntimeError(
                f"{len(row_req_ids)} decode row(s) exceed the {n_slots} device state "
                "slots"
            )
        want: list[int] = []
        for req_id in row_req_ids:
            slot = self._req_state_slot.get(req_id)
            # Every decoding request got a slot at prefill. Inventing one here is how
            # a second request ends up recorded at an owned slot.
            if slot is None:
                raise RuntimeError(
                    f"decoding request {req_id!r} has no device state slot: "
                    f"map={self._req_state_slot}"
                )
            want.append(slot)
        if len(set(want)) != len(want) or any(not 0 <= s < n_slots for s in want):
            # Refusing the remap is not the safe option: no gather goes out for the
            # WHOLE batch, so every off-row request reads another's state.
            duplicates = sorted({s for s in want if want.count(s) > 1})
            raise RuntimeError(
                f"TT decode state slots are not a permutation: want={want}, "
                f"duplicated={duplicates}, capacity={n_slots}, "
                f"map={self._req_state_slot}"
            )
        taken = set(want)
        remap = want + [s for s in range(n_slots) if s not in taken]
        # The gather moves every slot, not just the batch rows: ownership must follow.
        # Build the new map whole and swap it in, so no read sees it half-written.
        by_slot: dict[int, list[str]] = {}
        for req_id, slot in self._req_state_slot.items():
            by_slot.setdefault(slot, []).append(req_id)
        moved = dict(self._req_state_slot)
        for row, slot in enumerate(remap):
            for req_id in by_slot.get(slot, ()):
                moved[req_id] = row
        self._pending_state_slot_settle = moved
        # Slot-level view of the SAME permutation, for the model's own per-slot
        # state: row ``i`` reads slot ``remap[i]``, so slot ``remap[i]`` becomes
        # slot ``i``. Handed over whole, not applied one pair at a time -- a
        # sequential walk over a permutation can move the same state twice.
        self._pending_state_slot_moves = {
            remap[i]: i for i in range(n_slots) if remap[i] != i
        }
        if all(remap[i] == i for i in range(n_slots)):
            self._pending_state_slot_settle = None
            self._pending_state_slot_moves = None
            return None
        return torch.tensor(remap, dtype=torch.int32)

    def note_decode_state_slots_settled(self) -> None:
        """Commit a remap only after the model accepted the decode.

        The model is told about the move here, for the same reason the commit
        happens here: a gather that the model refused never took effect on the
        device, so telling it earlier would leave its owner slot describing a
        permutation that did not happen.
        """
        if self._pending_state_slot_settle is not None:
            self._req_state_slot = self._pending_state_slot_settle
            self._pending_state_slot_settle = None
        moves = self.__dict__.get("_pending_state_slot_moves")
        if moves:
            _notify_model_slot_moves(self, moves)
        self._pending_state_slot_moves = None

    def note_decode_layout_consumed(self) -> None:
        """Retire the sticky layout transition after an accepted decode."""
        self._decode_layout_changed_since_last_decode = False

    @staticmethod
    def _build_host_generators(
        input_batch: InputBatch,
        req_indices: list[int],
        intermediate_prefill_mask: torch.Tensor | None,
    ) -> dict[int, torch.Generator]:
        """Re-key generators (batch row -> Generator) to this build's rows.

        The sampler advances the request's live generator. Preparing inputs
        must not consume random values before an output is sampled.

        An intermediate-prefill row's token is discarded, so it gets a clone
        and its request's real RNG state is left untouched.
        """
        intermediate_rows = (
            set(intermediate_prefill_mask.nonzero().view(-1).tolist())
            if intermediate_prefill_mask is not None
            else set()
        )
        generators: dict[int, torch.Generator] = {}
        for local_row, batch_row in enumerate(req_indices):
            generator = input_batch.sampling.generators.get(batch_row)
            if generator is None:
                continue
            if local_row in intermediate_rows:
                generators[local_row] = clone_torch_generator(generator)
            else:
                generators[local_row] = generator
        return generators

    def _drafts_to_verify(
        self,
        scheduler_output: SchedulerOutput,
        row_req_ids: list[str],
    ) -> dict[str, list[int]]:
        """The drafts this step verifies, by request.

        Synchronously, the scheduler's own list, and that is the whole story:
        a proposer reports through ``take_draft_token_ids``, upstream stores
        the ids on the request, budgets and grammar-checks them, and delivers
        what survived.

        Asynchronously, nothing arrives that way. ``EngineCore.post_step``
        skips ``take_draft_token_ids`` entirely when asynchronous scheduling is
        on, because a step's drafts are not known before it runs, and upstream
        substitutes its own ids inside the worker instead.
        ``AsyncScheduler`` still schedules the lookahead: it leaves each
        scheduled request holding ``[-1] * num_spec_tokens_to_schedule``, which
        is a reservation of that many positions rather than a proposal. So the
        placeholders are read as the reservation they are, and the proposal the
        runner published for that request is what gets verified, trimmed to
        what the scheduler reserved.

        The runner's entry is consumed here, keeping the rule the synchronous
        path gets from ``take_draft_token_ids``: a proposal is handed over
        once, so a row that proposed nothing this step verifies nothing next
        step rather than replaying a spent proposal.
        """
        scheduled = scheduler_output.scheduled_spec_decode_tokens
        if not self.async_decode_scheduling:
            return scheduled
        drafts: dict[str, list[int]] = {}
        for req_id in row_req_ids:
            offered = list(scheduled.get(req_id) or ())
            placeholders = sum(1 for token in offered if token == PLACEHOLDER_TOKEN_ID)
            if placeholders and placeholders != len(offered):
                raise RuntimeError(
                    f"request {req_id} was scheduled a mix of placeholder and "
                    f"real draft tokens: {offered}. A scheduled list is either "
                    "the asynchronous lookahead reservation or a proposal, and "
                    "the runner cannot tell which half to verify"
                )
            if not placeholders:
                # Real ids, or nothing scheduled at all. Either way this is
                # what the scheduler means to verify.
                if offered:
                    drafts[req_id] = offered
                self._proposed_draft_token_ids.pop(req_id, None)
                continue
            proposed = self._proposed_draft_token_ids.pop(req_id, None)
            if proposed:
                drafts[req_id] = list(proposed[:placeholders])
        return drafts

    @staticmethod
    def _spec_row_state(
        accepted_counts_by_req: dict[str, int],
        scheduled_drafts: dict[str, list[int]],
        row_req_ids: list[str],
        num_drafts: int,
        draft_cap: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather ``(drafts, num_valid_drafts, accepted_counts)`` for these rows.

        The two halves come from different owners, deliberately.

        ``scheduled_drafts`` contains actual IDs resolved by
        ``_drafts_to_verify``. Synchronous execution receives scheduler-owned
        IDs after the proposal handoff. Asynchronous execution substitutes
        retained runner proposals within the scheduler's placeholder
        reservation. Both paths obey the scheduled per-request draft budget;
        structured speculative requests are not admitted.

        The **accepted count** is the runner's, because nothing upstream models
        it. It is keyed by request id rather than by row because a running
        request that one step does not schedule leaves the persistent batch and
        comes back, and only an explicit preemption releases the candidate
        state the count selects.

        A request absent from either mapping takes the post-prefill default: no
        drafts, and a count of 1.

        ``draft_cap`` is ``SpecPlan.draft_cap`` for this step's live rows, and
        ``None`` means ``num_drafts``. A proposal is made for the batch of the
        step that proposed it, so when peers join before the verify, a row can
        hold more drafts than the larger batch may verify. Only the suffix past
        the cap is dropped, so the verified drafts stay a prefix of the
        proposal; the block keeps its ``num_drafts`` width.
        """
        if draft_cap is None:
            draft_cap = num_drafts
        if not 1 <= draft_cap <= num_drafts:
            raise ValueError(f"draft_cap must be in [1, {num_drafts}], got {draft_cap}")
        drafts = torch.full(
            (len(row_req_ids), num_drafts), PLACEHOLDER_TOKEN_ID, dtype=torch.int32
        )
        num_valid = torch.zeros(len(row_req_ids), dtype=torch.int32)
        counts = torch.ones(len(row_req_ids), dtype=torch.int32)
        for row, req_id in enumerate(row_req_ids):
            counts[row] = accepted_counts_by_req.get(req_id, 1)
            row_drafts = scheduled_drafts.get(req_id) or ()
            valid = len(row_drafts)
            if valid > num_drafts:
                # The scheduler truncates to the lookahead it budgeted, which
                # the platform publishes as num_speculative_tokens, so a longer
                # list means the two disagree about the draft length. Raised
                # rather than truncated, because silently dropping the tail
                # would verify a prefix at positions the block was built for.
                raise RuntimeError(
                    f"request {req_id} was scheduled {valid} draft tokens, "
                    f"above the block's {num_drafts}: {list(row_drafts)}"
                )
            row_drafts = row_drafts[:draft_cap]
            valid = len(row_drafts)
            num_valid[row] = valid
            if valid:
                drafts[row, :valid] = torch.tensor(row_drafts, dtype=torch.int32)
        return drafts, num_valid, counts

    def _publish_draft(self, req_id: str, tokens, device_sampled: bool) -> None:
        """Record this step's proposal for ``req_id``, or erase the last one.

        Every proposer publishes through here, so ``_request_is_speculable``
        applies to all of them, and a new proposer cannot offer drafts that
        this launch's accept walks cannot certify.

        Erasing on an empty offer is not optional. This map is what the
        scheduler is told to verify next, so an entry nothing rewrote would be
        verified against a token the request has already moved past.

        A sampled request is speculable only while its steps sample on the
        device (a model declaring ``spec_ids_are_sampled``): ``device_sampled``
        is the submission's decision for the step this proposal answers
        (``TTModelInput.perform_device_sampling``, handed down by the proposer),
        and the step that verifies it decides again over its own rows
        (``_spec_decode_rows``).

        A request with a control a device token mask carries
        (``_needs_token_mask``) is speculable under the mask on a launch whose
        verifies can carry one (``spec_masks_on_device``): the step that
        verifies it is a token-masked ``argmax_ids`` verify, which samples on
        the device, and that step decides again over its own rows
        (``_decode_mask_sampled``). A request the mask cannot certify publishes
        nothing: logprobs the verify's payload does not serve
        (``_spec_payload_serves``), a penalty on a model without
        ``supports_spec_device_penalties``, or ``mask_may_allow_nothing``.
        """
        masked = spec_masks_on_device(self) and self._needs_token_mask(req_id)
        if tokens and self._request_is_speculable(
            req_id, device_sampled or masked, masked
        ):
            self._proposed_draft_token_ids[req_id] = list(tokens)
        else:
            self._proposed_draft_token_ids.pop(req_id, None)

    def _request_is_speculable(
        self, req_id: str, device_sampled: bool = False, masked: bool = False
    ) -> bool:
        """False when no accept walk this launch drives can certify the request.

        A model that serves ``logits`` lets a verify walk acceptance against
        the target distribution under the request's own temperature, top-k,
        top-p, penalties, seed, token filters and grammar, and return its
        logprobs, which covers every control admission lets through on a
        speculating launch, whichever proposer drafted. Without it only the
        greedy walk exists, which also certifies a sampled request on a model
        declaring ``spec_ids_are_sampled`` when the step samples on the device
        (``device_sampled``), and a request with token controls when the step's
        verify carries a device token mask (``masked``; see
        ``_request_is_argmax_certifiable``).
        """
        if ACCEPT_MODE_LOGITS in getattr(self, "_spec_accept_modes", ()):
            return True
        return self._request_is_argmax_certifiable(req_id, device_sampled, masked)

    def _spec_mode_for_step(
        self, row_req_ids: list[str], device_sampled: bool = False, masked: bool = False
    ) -> str:
        """The accept mode one verify asks for, from the rows it carries.

        ``argmax_ids`` while every row is certifiable by id equality
        (``_request_is_argmax_certifiable``), because it reads back ``[B, 1+K]``
        ids rather than ``[B, 1+K, V]`` logits. One row that needs its target
        distribution makes the whole step ``logits``: the mode is per step, and
        that row would otherwise commit the argmax even with no draft of its
        own. ``device_sampled`` says whether the step samples on the device if
        it is not a ``logits`` verify (``_decode_device_sampled``), and
        ``masked`` whether its ``argmax_ids`` verify would carry a device token
        mask (``_decode_mask_sampled``).
        """
        modes = getattr(self, "_spec_accept_modes", ()) or (ACCEPT_MODE_ARGMAX_IDS,)
        # ``fused_sample`` certifies exactly the rows ``argmax_ids`` does (the
        # device commits under the same greedy / spec_ids_are_sampled rules),
        # so it stands in for ``argmax_ids`` wherever that would be chosen, and
        # a model offering it has asked for it: the device's commit may span
        # more tokens than the drafts the runner sent. Not on a step whose
        # verify carries a device token mask: the mask reaches the model at
        # ``sample_tokens``, after the forward, and a ``fused_sample`` verify
        # accepts inside the forward. Such a step is one deferred, unchained
        # ``argmax_ids`` verify, which ``spec_masks_on_device`` requires the
        # plan to offer.
        if masked and ACCEPT_MODE_ARGMAX_IDS not in modes:
            raise RuntimeError(
                "a step whose verify carries a device token mask is an "
                f"argmax_ids verify, and this launch's plan offers {modes}"
            )
        id_mode = (
            ACCEPT_MODE_FUSED_SAMPLE
            if ACCEPT_MODE_FUSED_SAMPLE in modes and not masked
            else ACCEPT_MODE_ARGMAX_IDS
        )
        if ACCEPT_MODE_LOGITS not in modes:
            return id_mode
        if (
            ACCEPT_MODE_ARGMAX_IDS not in modes
            and ACCEPT_MODE_FUSED_SAMPLE not in modes
        ):
            return ACCEPT_MODE_LOGITS
        if all(
            self._request_is_argmax_certifiable(req_id, device_sampled, masked)
            for req_id in row_req_ids
        ):
            return id_mode
        return ACCEPT_MODE_LOGITS

    def _request_is_argmax_certifiable(
        self, req_id: str, device_sampled: bool = False, masked: bool = False
    ) -> bool:
        """False when this request's sampling cannot be certified by id equality.

        ``accept_greedy_drafts`` compares token ids, so it can only certify a
        greedy continuation. A non-zero temperature, or a penalty that reshapes
        the logits, makes the target distribution differ from argmax. On a
        model without ``logits`` such a request is offered no drafts; on a model
        with it, the request makes its verify ask for ``logits``
        (``_spec_mode_for_step``). top_p/top_k need no entry: they only narrow a
        distribution that temperature 0 has already collapsed to a point, so a
        greedy request carrying them is still greedy.

        A model declaring ``spec_ids_are_sampled`` answers an ``argmax_ids``
        verify of a device-sampled step with the device sampler's draws: for a
        drafted row one draw per candidate column under the row's own
        temperature, top-k, top-p and seed, for an undrafted row the plain
        decode's own draw. Against the drafts the id walk is then exact
        rejection sampling, so on such a step (``device_sampled``) a sampled
        request is certifiable; on a host-sampled step it is not, because the
        ids would be the argmax. A penalised request is certifiable on such a
        step only when the model also declares
        ``supports_spec_device_penalties``: its verify applies the presence,
        frequency and repetition penalties to every column it picks, a greedy
        row's included, over the row's committed output and earlier drafts.
        Otherwise the draws carry no penalty history and it stays
        uncertifiable either way.

        A greedy request is still not certifiable when a control moves its
        argmax or asks for more than ids: a grammar, an allowlist, a bad word
        or a pending ``min_tokens`` rules out the token the unfiltered argmax
        might be, and logprobs need the logits themselves unless the verify
        returns them (``_spec_payload_serves``). Admission refuses all of
        these on a launch without ``logits``, except the four a device token
        mask carries on a launch whose verifies can carry one (``masked``
        below), and a grammar on a launch with narrow decode; a step that
        cannot carry the mask runs as the ordinary decode
        (``_step_verifies``). On a launch that also serves ``logits`` they
        make ``_spec_mode_for_step`` pick ``logits``.

        ``masked`` is True for a step whose ``argmax_ids`` verify carries a
        device token mask (``_decode_mask_sampled``: a model declaring
        ``supports_spec_device_mask``, a device-sampled step). The model then
        draws every column of a row the mask constrains from the masked
        distribution, a greedy row the masked argmax, so a grammar, an
        allowlist, a bad word and a pending ``min_tokens`` are certifiable,
        unless the row's mask can allow no token at some column
        (``mask_may_allow_nothing``). A row with such a control that asks for
        logprobs is not (``_spec_payload_serves``). A penalised row is, on a
        model that also declares ``supports_spec_device_penalties``: its
        verify applies the penalties after the mask, as vLLM applies them
        after the bitmask and the token filters.
        """
        batch = self.input_batch
        draws_ids = bool(device_sampled) and bool(
            self.model.model_capabilities.get("spec_ids_are_sampled", False)
        )
        # getattr rather than attribute access: the gate has to stay total for
        # any batch the runner is handed. A batch that tracks none of these
        # sets has no sampled request to withhold drafts from, so the answer is
        # the same as an empty set -- speculable.
        # Under ``draws_ids`` the temperature rule is lifted: the draws follow
        # the row's temperature, top-k, top-p and seed. They follow a penalty
        # history only on a model declaring ``supports_spec_device_penalties``;
        # on any other the three penalty sets keep withholding.
        if not draws_ids and req_id in getattr(batch, "random_reqs", ()):
            return False
        penalties_drawn = draws_ids and spec_device_penalties(self.model)
        for attr in (
            "presence_penalties_reqs",
            "frequency_penalties_reqs",
            "repetition_penalties_reqs",
        ):
            if req_id in getattr(batch, attr, ()) and not penalties_drawn:
                return False
        req_state = getattr(self, "requests", {}).get(req_id)
        params = getattr(req_state, "sampling_params", None)
        if params is None:
            return True
        min_tokens_pending = params.min_tokens > len(
            req_state.output_token_ids
        ) and bool(params.all_stop_token_ids)
        if params.logprobs is not None and not self._spec_payload_serves(req_id):
            return False
        structured = uses_structured_output(req_state)
        if masked:
            return not mask_may_allow_nothing(
                structured=structured,
                allowed_ids=params.allowed_token_ids,
                bad_words=params.bad_words_token_ids or (),
                stop_ids=params.all_stop_token_ids or (),
                min_tokens_pending=min_tokens_pending,
                vocab_size=self.vocab_size,
            )
        return not (
            structured
            or bool(params.allowed_token_ids)
            or bool(params.bad_words_token_ids)
            or min_tokens_pending
        )

    def _spec_serves_logprobs(self, params: SamplingParams) -> bool:
        """Whether an ``argmax_ids`` verify returns this request's logprobs.

        A model declaring ``supports_spec_device_logprobs`` returns, with the
        ids of every ``argmax_ids`` verify sent ``spec_num_logprobs``, each
        column's raw logprob, rank and top ``MAX_SPEC_DEVICE_LOGPROBS``
        (``SpecLogprobs``). That answers a request asking for ``logprobs`` in
        ``[0, MAX_SPEC_DEVICE_LOGPROBS]`` under vLLM's ``raw_logprobs`` mode.
        Every other request keeps the ``logits`` verify: all-vocabulary
        logprobs (``-1``), more than the payload holds, specific
        ``logprob_token_ids``, another ``logprobs_mode``, and any request on a
        launch whose id mode is ``fused_sample``, which returns no payload.
        """
        if not self._declares_spec_device_logprobs():
            return False
        if ACCEPT_MODE_FUSED_SAMPLE in getattr(self, "_spec_accept_modes", ()):
            return False
        if getattr(self.model_config, "logprobs_mode", "raw_logprobs") != (
            "raw_logprobs"
        ):
            return False
        return (
            params.logprobs is not None
            and 0 <= params.logprobs <= MAX_SPEC_DEVICE_LOGPROBS
            and not getattr(params, "logprob_token_ids", None)
        )

    def _spec_payload_serves(self, req_id: str) -> bool:
        """Whether an ``argmax_ids`` verify's payload answers this request's logprobs.

        The request must be one ``_spec_serves_logprobs`` serves, with no
        control that edits its logits before the device draws: a token mask
        (``_needs_token_mask``) or a penalty. The payload describes the logits
        the device drew from, after the composed mask and the penalties, while
        vLLM's raw logprobs follow the grammar bitmask alone (``spec_accept``),
        and a penalised draw need not be among the raw logits' candidates the
        payload reads; no approved semantics covers that difference, so such a
        request keeps the ``logits`` verify, as without
        ``supports_spec_device_logprobs``.
        """
        req_state = self.requests.get(req_id)
        params = getattr(req_state, "sampling_params", None)
        return (
            params is not None
            and self._spec_serves_logprobs(params)
            and not self._needs_token_mask(req_id)
            and not _has_penalty(params)
        )

    def _declares_spec_device_logprobs(self) -> bool:
        """Whether the loaded model declares ``supports_spec_device_logprobs``."""
        capabilities = getattr(getattr(self, "model", None), "model_capabilities", None)
        return (capabilities or {}).get(SUPPORTS_SPEC_DEVICE_LOGPROBS, False) is True

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        """Hand the drafts proposed since the last call to the engine.

        On the synchronous path, ``EngineCore`` collects proposals and passes
        them to ``Scheduler.update_draft_token_ids``. The supported async path
        instead consumes retained proposals in ``_drafts_to_verify`` within
        the scheduled lookahead reservation. Returning ``None`` reports that
        no pending proposal is available for handoff.

        Asynchronously, ``EngineCore.step_with_batch_queue`` calls this for
        one purpose only: a step that holds a structured-output request defers
        its sampling until the previous step's output has advanced each
        grammar, then validates the drafts this returns
        (``update_draft_token_ids_in_output``) and computes the grammar bitmask
        from them. The drafts that step verified are already on the device, so
        what is handed over is exactly those, for its structured rows, and the
        runner's retained proposals stay where ``_drafts_to_verify`` reads
        them.
        """
        if getattr(self, "async_decode_scheduling", False):
            handoff = self.__dict__.get("_grammar_draft_handoff") or {}
            self._grammar_draft_handoff = {}
            self._grammar_handed_over_req_ids = set(handoff)
            if not handoff:
                return None
            return DraftTokenIds(
                list(handoff), [list(drafts) for drafts in handoff.values()]
            )
        if not self._proposed_draft_token_ids:
            return None
        # Only requests the runner still holds. A request can finish in the
        # step that proposed for it, and the runner drops it from
        # ``self.requests`` before the engine collects; the scheduler tolerates
        # a draft for a request it has finished, but the runner has no business
        # reporting one for a request it has forgotten.
        proposed = self._proposed_draft_token_ids
        self._proposed_draft_token_ids = {}
        req_ids = [req_id for req_id in proposed if req_id in self.requests]
        if not req_ids:
            return None
        drafts = [proposed[req_id] for req_id in req_ids]
        return DraftTokenIds(req_ids, drafts)

    def _propose_ngram_drafts(
        self, committed: dict[str, list[int]], device_sampled: bool
    ) -> None:
        """Propose the next step's drafts from the tokens just committed.

        The n-gram proposer searches the request's own text for a repeat of its
        most recent tokens and drafts what followed last time, so it reads the
        committed history and needs no model and no device. It runs after the
        commit for that reason: ``token_ids_cpu`` and ``num_tokens`` have to
        already hold this step's tokens.

        Rows are the persistent batch's, because that is what the proposer
        indexes; the result is re-keyed by request id, because that is what the
        scheduler indexes. The batch's row list is read whole: a front-packed
        batch lists its live rows, and a lane batch lists every slot with
        ``None`` at the empty ones, which are skipped like a row that committed
        nothing.
        """
        if self._spec_method != "ngram" or not committed:
            return
        if self._ngram_proposer is None:
            from vllm_tt_plugin.ngram_proposer import NgramProposer

            self._ngram_proposer = NgramProposer(self.vllm_config)

        row_req_ids = list(self.input_batch.req_ids)
        # An empty list tells the proposer to skip that row, which is what a
        # request that committed nothing this step needs.
        sampled = [
            committed.get(req_id, []) if req_id is not None else []
            for req_id in row_req_ids
        ]
        drafts = self._ngram_proposer.propose(
            self._num_speculative_tokens,
            sampled,
            self.input_batch.num_tokens[: len(row_req_ids)],
            self.input_batch.token_ids_cpu,
        )
        for req_id, row_drafts in zip(row_req_ids, drafts, strict=True):
            if req_id is None:
                continue
            # A row the proposer found no repeat for drafts nothing this step,
            # and a request whose sampling the accept walk cannot certify is
            # not drafted for at all; _publish_draft handles both by erasing.
            self._publish_draft(req_id, row_drafts, device_sampled)

    def _propose_model_drafts(
        self,
        committed: torch.Tensor,
        counts: torch.Tensor,
        model_input: TTModelInput,
        hidden: Any,
        row_req_ids: list[str],
        *,
        skip_req_ids: set[str] | None = None,
        chain_successor: AsyncTTSpecDecodeOutput | None = None,
    ) -> None:
        """Ask the model's own drafter for the next step's drafts.

        The drafter continues each row from the token that row just committed,
        so it is handed the committed block and each row's count rather than a
        single token: which entry of the block is that row's last is
        ``counts - 1``, the same arithmetic the verify uses to pick a candidate
        state slot. Rows are the verify's rows, padding included, because the
        drafter's state is indexed by row and a device graph has one shape.

        ``hidden`` is the verify's own handle, passed straight back. The runner
        does not interpret it, and a drafter that needs none is handed whatever
        its verify returned, which for a model that returns nothing is
        ``None``.
        """
        num_drafts = self._num_speculative_tokens
        width = num_drafts + 1
        rows = int(committed.shape[0])
        if int(committed.shape[1]) < width:
            # A narrow verify answers one column wide, because the model
            # declared it serves the plain decode's shapes on a step where no
            # row carries a draft. The drafter is a separate call with one
            # shape of its own, so the block is padded to the uniform 1+K,
            # which is what a row that committed less than the full width
            # already looks like after a wide step.
            committed = torch.cat(
                [
                    committed,
                    torch.full(
                        (rows, width - int(committed.shape[1])),
                        PLACEHOLDER_TOKEN_ID,
                        dtype=committed.dtype,
                    ),
                ],
                dim=1,
            )
        live_rows = live_row_index(model_input, row_req_ids).tolist()
        if model_input.spec_mode is None:
            positions = self._committed_positions_from_state(
                row_req_ids,
                live_rows,
                counts,
                submitted_positions=model_input.input_positions,
                width=width,
            )
        else:
            # A verify has authoritative submitted positions. Its physical
            # acceptance count can exceed the prefix retained at max_model_len.
            positions = self._committed_positions(model_input.input_positions, width)
        drafted = self.model.propose_draft_tokens(
            num_drafts,
            committed,
            positions,
            counts,
            hidden=hidden,
        )
        if not isinstance(drafted, DraftOutput):
            raise TypeError(
                f"TT model {type(self.model).__name__} declares "
                f"{SPEC_REQUIREMENT_DEVICE_PROPOSE!r} and its "
                "propose_draft_tokens returned "
                f"{type(drafted).__name__}; a drafter returns a DraftOutput "
                "from vllm_tt_plugin.spec_decode"
            )
        draft_token_ids = drafted.draft_token_ids
        if draft_token_ids.dtype != torch.int32:
            # Checked before the range test below, which a fractional value
            # passes: the ids are read out with ``int()``, so a float tensor
            # would have every draft silently truncated and the scheduler would
            # verify a token the drafter never proposed.
            raise ValueError(
                f"TT model {type(self.model).__name__} proposed drafts of "
                f"dtype {draft_token_ids.dtype}; propose_draft_tokens returns "
                "int32 token ids, as the candidate block and both side "
                "tensors do"
            )
        if tuple(draft_token_ids.shape) != (rows, num_drafts):
            raise ValueError(
                f"TT model {type(self.model).__name__} proposed drafts of "
                f"shape {tuple(draft_token_ids.shape)}; the contract is "
                f"[{rows}, {num_drafts}], one row per verified row"
            )
        offered = drafted.num_valid
        if offered is not None:
            if offered.dtype != torch.int32:
                raise ValueError(
                    f"TT model {type(self.model).__name__} returned "
                    f"num_valid of dtype {offered.dtype}; propose_draft_tokens "
                    "returns int32 counts, as both verify side tensors do"
                )
            if tuple(offered.shape) != (rows,):
                raise ValueError(
                    f"TT model {type(self.model).__name__} returned "
                    f"num_valid of shape {tuple(offered.shape)}; the contract "
                    f"is [{rows}], one count per verified row"
                )
            if bool(((offered < 0) | (offered > num_drafts)).any()):
                raise ValueError(
                    f"TT model {type(self.model).__name__} returned a "
                    f"num_valid outside [0, {num_drafts}]: "
                    f"{offered.tolist()}; a row offers at most the draft "
                    "length the plan resolved, and 0 to offer nothing"
                )
        offered_by_row = None if offered is None else offered.tolist()
        # A drafter that offers nothing on any row has declined the step. Its
        # ids are then never read, so there is nothing to range-check, and the
        # publish loop below reduces to erasing each live row's last proposal;
        # the declining drafter's common step skips the rest.
        declined = offered_by_row is not None and not any(offered_by_row)
        if not declined:
            # Range-checked before the ids reach the scheduler, because a
            # draft it stores is verified next step and committed if the model
            # agrees with it, and an id outside the vocabulary is not
            # something any verify can have chosen. Only the offered entries
            # are checked: a row's unoffered tail is never read, so a drafter
            # may pad it with the placeholder or with anything else.
            vocab = int(self.input_batch.vocab_size)
            if offered is None:
                out_of_range = (draft_token_ids < 0) | (draft_token_ids >= vocab)
            else:
                columns = torch.arange(num_drafts).unsqueeze(0)
                is_offered = columns < offered.to(torch.int64).unsqueeze(1)
                out_of_range = (
                    (draft_token_ids < 0) | (draft_token_ids >= vocab)
                ) & is_offered
            if bool(out_of_range.any()):
                raise ValueError(
                    f"TT model {type(self.model).__name__} proposed a draft "
                    f"token id outside [0, {vocab}); a drafter offering nothing "
                    "for a row says so with num_valid, and the ids in that row "
                    "are then not read"
                )
        max_model_len = int(self.model_config.max_model_len)
        skipped = set(skip_req_ids or ())
        counts_by_row = counts.tolist()
        chained: set[str] = set()
        if chain_successor is not None:
            # These drafts already ran as the chained verify's: they fill its
            # rows and are not published for another step.
            successor = chain_successor.model_input
            chained = set(successor.row_req_ids or ())
            if chained & skipped:
                raise RuntimeError(
                    f"chained verify rows {sorted(chained & skipped)} were "
                    "skipped at their predecessor's commit"
                )
            chain_successor.fill_chained(
                fill_token_masked_successor(
                    self,
                    fill_chained_input(
                        successor,
                        model_input,
                        committed,
                        counts,
                        draft_token_ids,
                        offered_by_row,
                        max_model_len,
                    ),
                )
            )
            for req_id in chained:
                self._proposed_draft_token_ids.pop(req_id, None)
        # ``row`` is the request's row of the step's block, which a lane step
        # places at the request's slot rather than at its live position.
        for row, req_id in zip(live_rows, row_req_ids, strict=True):
            # A row whose committed prefix was not applied has nothing to
            # continue: a forced prefix-cache reset discards those tokens, and
            # a draft of what followed them would be verified against the
            # history vLLM replays instead.
            if req_id in skipped:
                continue
            # A row that committed nothing this step proposes nothing: there is
            # no continuation to draft from.
            if counts_by_row[row] < 1 or req_id in chained:
                continue
            if declined:
                # Erase, as ``_publish_draft`` does for an empty offer.
                self._proposed_draft_token_ids.pop(req_id, None)
                continue
            # Two row spaces meet here. ``counts`` and ``draft_token_ids`` are
            # indexed by the step's rows, which is the order the model answered
            # in; the persistent batch is indexed by where the request sits
            # now, and a completion between this step's submission and its
            # commit makes ``condense`` slide a request into another row.
            batch_row = self.input_batch.req_id_to_index.get(req_id)
            if batch_row is not None:
                num_tokens = int(self.input_batch.num_tokens[batch_row])
            elif req_id in self._req_state_slot:
                # A running request the step being built left out. Under
                # asynchronous scheduling this commit runs at that step's
                # build, and a prefill step leaves out every decode row. The
                # proposal waits for the step that schedules the request
                # again, as a synchronous launch's drafts wait on
                # ``request.spec_token_ids``; without it that step verifies
                # nothing for the row.
                num_tokens = self.requests[req_id].num_tokens
            else:
                # Finished or preempted: no step continues this commit.
                continue
            # Trimmed to what the request can still hold, the way the host
            # proposer trims itself. Drafts past ``max_model_len`` would be
            # verified and then dropped at the commit.
            room = max_model_len - num_tokens
            row_offered = num_drafts if offered_by_row is None else offered_by_row[row]
            usable = max(0, min(row_offered, room))
            self._publish_draft(
                req_id,
                [int(token) for token in draft_token_ids[row, :usable]],
                model_input.perform_device_sampling,
            )

    @staticmethod
    def _committed_positions(input_positions: torch.Tensor, width: int) -> torch.Tensor:
        """Absolute positions of one step's committed block.

        The verify's input column 0 holds each row's last committed token at
        its own position, and the verify's return column ``j`` is the model's
        choice at candidate position ``j``, which follows that input. So the
        committed block starts one position past the input's first column and
        runs consecutively, whatever each row accepted.

        Padding rows carry an input position of -1 and come out negative here,
        which is what marks them as rows no request owns.
        """
        first = (
            input_positions if input_positions.dim() == 1 else input_positions[:, 0]
        ).to(torch.int32)
        offsets = torch.arange(1, width + 1, dtype=torch.int32)
        positions = first.unsqueeze(1) + offsets.unsqueeze(0)
        # A padding row's input position is -1, and the offsets would turn that
        # into 0, 1, 2 and so on, which is exactly where a request starting
        # from nothing would sit. The drafter is handed no live-row mask, so the
        # position is the only thing that marks a row as owned by no request.
        return positions.masked_fill((first < 0).unsqueeze(1), -1)

    def _committed_positions_from_state(
        self,
        row_req_ids: list[str],
        live_rows: list[int],
        counts: torch.Tensor,
        *,
        submitted_positions: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        """Build committed positions from history after each applied result.

        ``live_rows[i]`` is the block row of ``row_req_ids[i]``.
        """
        positions = self._committed_positions(submitted_positions, width)
        requests = getattr(self, "requests", {})
        counts_by_row = counts.tolist()
        rows: list[int] = []
        firsts: list[int] = []
        for row, req_id in zip(live_rows, row_req_ids, strict=True):
            req_state = requests.get(req_id)
            count = counts_by_row[row]
            if req_state is None or count < 1:
                continue
            rows.append(row)
            firsts.append(req_state.num_tokens - count)
        if rows:
            # One indexed write for every live row rather than one per row:
            # this runs after every ordinary decode of a speculating launch.
            positions[rows] = torch.tensor(firsts, dtype=torch.int32).unsqueeze(
                1
            ) + torch.arange(width, dtype=torch.int32).unsqueeze(0)
        return positions

    @staticmethod
    def _spec_candidate_block(
        drafts: torch.Tensor,
        num_valid: torch.Tensor,
        input_tokens: torch.Tensor,
        input_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Widen a ``[B, 1]`` decode into the uniform ``[B, 1+K]`` block.

        Column 0 is the row's last committed token at its own position, which
        is the token a plain decode would have sent; columns 1..K are that
        row's pending drafts at the K positions that follow. A row with fewer
        than K valid drafts pads its tail columns, and a token there is
        ``PLACEHOLDER_TOKEN_ID`` while a position there is -1, which is the
        same no-position marker the unused rows of a padded decode carry. A
        padded column must therefore never be mistaken for a real candidate,
        which is what ``num_valid_drafts`` tells the model.
        """
        num_drafts = drafts.shape[1]
        columns = torch.arange(num_drafts, dtype=torch.int32)
        # True where a column lies past that row's valid draft count.
        padded_draft = columns.unsqueeze(0) >= num_valid.unsqueeze(1)
        # Column 0 is committed, so it is never padded.
        padded = torch.cat(
            [torch.zeros(drafts.shape[0], 1, dtype=torch.bool), padded_draft], dim=1
        )

        tokens = torch.cat([input_tokens, drafts], dim=1)
        tokens = torch.where(
            padded, torch.full_like(tokens, PLACEHOLDER_TOKEN_ID), tokens
        )
        offsets = torch.arange(1 + num_drafts, dtype=input_positions.dtype)
        positions = input_positions.unsqueeze(1) + offsets.unsqueeze(0)
        positions = torch.where(padded, torch.full_like(positions, -1), positions)
        return tokens, positions

    def _spec_grammar_rows_per_request(
        self, scheduler_output: SchedulerOutput
    ) -> dict[str, int] | None:
        """How many grammar bitmask rows vLLM fills for each request this step.

        One per scheduled draft position plus one for the bonus. Every
        scheduled request is counted, not only one build's rows, because the
        bitmask is laid out over every structured request scheduled. ``None``
        on a launch that does not speculate, whose bitmask holds one row per
        structured request.
        """
        if not self._num_speculative_tokens:
            return None
        scheduled_drafts = scheduler_output.scheduled_spec_decode_tokens
        return {
            req_id: 1 + len(scheduled_drafts.get(req_id) or ())
            for req_id in scheduler_output.num_scheduled_tokens
        }

    def _forget_finished_spec_state(self) -> None:
        """Drop the accepted counts of requests that are gone for good.

        Pruned at the build rather than where requests finish, because every
        other way a request leaves the persistent batch is temporary and has
        to keep its state. ``self.requests`` is what says a request is gone
        for good: the lifecycle update drops it there only on finish. A
        preempted request keeps its entry and loses it on the prefill it
        resumes with (``_reset_spec_state_for_prefill``).
        """
        for req_id in self._req_accepted_counts.keys() - self.requests.keys():
            self._req_accepted_counts.pop(req_id, None)

    def _reset_spec_state_for_prefill(self, row_req_ids: list[str]) -> None:
        """Drop the speculative state a prefill step makes stale.

        A prefill commits one token, so its accepted count is 1, and a request
        resumed from preemption has no candidate state left to select anyway.
        Dropping the entry restores that default, so the first speculative
        step after a prefill needs no special case. The drafts a prefilling
        row may still carry are the scheduler's to drop, and it does:
        update_draft_token_ids clears spec_token_ids for a request in a
        prefill chunk. The grammar handoff is per step, and a prefill hands
        over nothing.
        """
        if not self._num_speculative_tokens:
            return
        self._forget_finished_spec_state()
        for req_id in row_req_ids:
            self._req_accepted_counts.pop(req_id, None)
        self._grammar_draft_handoff = {}
        self._grammar_handed_over_req_ids = set()

    def _decode_device_sampled(
        self,
        scheduler_output: SchedulerOutput,
        req_indices: list[int],
        verify: bool = False,
    ) -> bool:
        """Whether a decode step samples on the device unless it becomes a
        ``logits`` verify.

        The standing ``check_perform_device_sampling`` decision over the step's
        rows, with the structured-output rule the submission applies: a
        grammar that only vLLM tracks (``has_unseen_grammar``) keeps the step
        on the host. The ``logits``-mode override is not included, because the
        mode is what this value helps decide (``_spec_decode_rows``). On a
        speculating launch whose model declares
        ``supports_spec_device_penalties`` a penalty keeps the step on the
        device: the model applies it to every column it picks, on a verify and
        on the ordinary decode alike. An ordinary decode (``verify`` False)
        with a row that carries both a penalty and logprobs is the exception:
        it would return the device sampler's logprobs of the penalised logits,
        where vLLM's raw logprobs precede the penalties, so it samples on the
        host, as such a row's verify does (``_spec_payload_serves``).

        ``verify`` says the step may be an ``argmax_ids`` verify, which is
        decided after this value: its logprobs rows are answered by the
        verify's payload rather than by the device sampler
        (``check_perform_device_sampling(spec_verify=True)``). Only a caller
        that builds the step's verify passes it; a step built as an ordinary
        decode then decides again without it.
        """
        if has_unseen_grammar(self.requests, scheduler_output):
            return False

        has_structured = bool(
            get_scheduled_structured_req_ids(self.requests, scheduler_output)
        )
        spec_penalties = bool(getattr(self, "_num_speculative_tokens", 0)) and (
            spec_device_penalties(self.model)
        )
        if spec_penalties and not verify:
            batch = self.input_batch
            rows_params = [
                getattr(self.requests.get(batch.req_ids[row]), "sampling_params", None)
                for row in req_indices
            ]
            spec_penalties = not any(
                params is not None
                and params.logprobs is not None
                and _has_penalty(params)
                for params in rows_params
            )
        return bool(
            self.check_perform_device_sampling(
                is_decode=True,
                has_structured_outputs=has_structured,
                sampling_rows=req_indices,
                spec_penalties=spec_penalties,
                spec_verify=verify and bool(self._num_speculative_tokens),
            )
        )

    def _decode_mask_sampled(
        self, scheduler_output: SchedulerOutput, req_indices: list[int]
    ) -> bool:
        """Whether a decode step's verify can carry a device token mask.

        True on a launch whose model declares ``supports_spec_device_mask``
        (``spec_masks_on_device``) when a live row has a control the mask
        carries (a grammar, ``allowed_token_ids``, ``bad_words`` or a pending
        ``min_tokens``) and the step samples on the device once those controls
        leave the host (``check_perform_device_sampling`` with
        ``token_masks``). ``_spec_decode_rows`` then asks for a masked
        ``argmax_ids`` verify where every row is certifiable under the mask.
        Read before the block, like ``_decode_device_sampled``. A grammar that
        only vLLM tracks (``has_unseen_grammar``) keeps the step on the host, as
        there.
        """
        if not spec_masks_on_device(self) or has_unseen_grammar(
            self.requests, scheduler_output
        ):
            return False
        if not any(
            self._needs_token_mask(self.input_batch.req_ids[row]) for row in req_indices
        ):
            return False
        return bool(
            self.check_perform_device_sampling(
                is_decode=True,
                has_structured_outputs=False,
                sampling_rows=req_indices,
                token_masks=True,
                spec_verify=True,
                spec_penalties=bool(getattr(self, "_num_speculative_tokens", 0))
                and spec_device_penalties(self.model),
            )
        )

    def _needs_token_mask(self, req_id: str) -> bool:
        """Whether a request has a control a device token mask carries."""
        req_state = self.requests.get(req_id)
        params = getattr(req_state, "sampling_params", None)
        if params is None:
            return False
        return bool(
            uses_structured_output(req_state)
            or params.allowed_token_ids
            or params.bad_words_token_ids
            or (
                params.min_tokens > len(req_state.output_token_ids)
                and params.all_stop_token_ids
            )
        )

    def _spec_decode_rows(
        self,
        scheduler_output: SchedulerOutput,
        row_req_ids: list[str],
        input_tokens: torch.Tensor,
        input_positions: torch.Tensor,
        live_rows: Sequence[int] | None = None,
        device_sampled: bool = False,
        chain: ChainPlan | None = None,
        mask_sampled: bool = False,
    ) -> SpecDecodeRows:
        """Turn a plain decode's rows into this step's speculative rows.

        The one candidate-block builder, for both layouts. ``input_tokens`` is
        the plain ``[B, 1]`` decode and ``input_positions`` its ``[B]``
        positions; ``device_sampled`` says whether the step samples on the
        device unless it becomes a ``logits`` verify
        (``_decode_device_sampled``), which decides what an ``argmax_ids``
        walk can certify on a model declaring ``spec_ids_are_sampled``;
        ``row_req_ids`` names the live requests and ``live_rows``
        the block row each sits at, ``None`` meaning the first
        ``len(row_req_ids)`` rows. The front-packed builder passes its live
        rows alone and pads afterwards; the lane builder passes its whole slot
        batch, whose padding rows sit between the live ones.

        A row no live request owns is a padding row whichever layout built it,
        in every column: token 0 and position -1, no drafts, a count of 1. That
        covers a lane slot holding a request the step did not schedule, whose
        plain decode would carry its real last token: a plain decode of such a
        row is idempotent (the same token at the same position; a slot whose
        request still has prefill work is not, and
        ``TTLaneInputBatch._build_decode_input`` already sends it as a gap),
        but a verify
        or a proposal is not, because a drafter keeping a session per slot
        would advance a request the step commits nothing for, and the position
        is the one thing that marks a row as owned by no request. So on a
        speculating launch such a row is sent inactive on every decode step,
        verify and ordinary decode alike, and the request's next scheduled
        step rebuilds its row from host state. ``SpecPlan.draft_cap`` and
        ``_step_verifies`` read the live rows alone, so a padding row never
        decides the cap or the call shape. On an ordinary decode inside a
        speculating launch the rows stay narrow and only an unresolved
        ``accepted_counts`` is kept.

        ``mask_sampled`` (``_decode_mask_sampled``) says the step's verify may
        carry a device token mask: when every live row is certifiable under
        the mask, the step is an ``argmax_ids`` verify that samples on the
        device (``SpecDecodeRows.token_mask``). An ordinary decode never
        carries a mask, so a row with a token control keeps it on the host.
        """
        if not self._num_speculative_tokens:
            return SpecDecodeRows(input_tokens, input_positions)
        self._forget_finished_spec_state()
        num_rows = int(input_tokens.shape[0])
        num_live = len(row_req_ids)
        rows = (
            torch.arange(num_live, dtype=torch.int64)
            if live_rows is None
            else torch.as_tensor(live_rows, dtype=torch.int64)
        )
        if rows.shape != (num_live,) or (num_live and int(rows.max()) >= num_rows):
            raise RuntimeError(
                f"live_rows {rows.tolist()} do not place {num_live} live "
                f"requests {row_req_ids} inside a block of {num_rows} rows"
            )
        padding = torch.ones(num_rows, dtype=torch.bool)
        padding[rows] = False
        if bool(padding.any()):
            input_tokens = input_tokens.masked_fill(padding.unsqueeze(1), 0)
            input_positions = input_positions.masked_fill(padding, -1)
        # Consumed here on every step, whatever the step turns out to be: a
        # proposal is handed over once (``_drafts_to_verify``).
        scheduled_drafts = self._drafts_to_verify(scheduler_output, row_req_ids)
        self._grammar_draft_handoff = {}
        self._grammar_handed_over_req_ids = set()
        if chain is not None:
            # The predecessor has not proposed yet: a held proposal would be
            # an older step's.
            if any(scheduled_drafts.values()) or bool(padding.any()):
                raise RuntimeError(
                    "a chained verify carries host drafts "
                    f"{ {r: d for r, d in scheduled_drafts.items() if d} } or "
                    f"padding rows among {row_req_ids}"
                )
            check_chained_rows_certifiable(
                self, row_req_ids, device_sampled or mask_sampled, mask_sampled
            )
            spec_plan = getattr(self, "_spec_plan", None)
            cap = (
                spec_plan.draft_cap(num_live)
                if spec_plan is not None
                else self._num_speculative_tokens
            )
            tokens, positions, drafts, num_valid, counts = chained_rows(
                input_positions, self._num_speculative_tokens, cap
            )
            return SpecDecodeRows(
                tokens,
                positions,
                drafts,
                num_valid,
                counts,
                ACCEPT_MODE_ARGMAX_IDS,
                token_mask=mask_sampled,
            )
        if (
            self._spec_supports_narrow_decode
            and not any(scheduled_drafts.values())
            and not any(
                self._req_accepted_counts.get(req_id, 1) > 1 for req_id in row_req_ids
            )
        ):
            # The declined step. No row carries a draft and no live row has a
            # commit to resolve, so ``_step_verifies`` answers "ordinary
            # decode" whichever of its rules is read (rule 2 and the fall
            # through agree), and the candidate block the full build would
            # assemble below is discarded unread. A drafter that declines on
            # every step of a batched stretch makes this the common step, so
            # it skips the per-row side tensors and goes straight to the plain
            # rows the full build would also return: the same tokens and
            # positions, no side tensor, and the count reset below.
            for req_id in row_req_ids:
                self._req_accepted_counts.pop(req_id, None)
            return SpecDecodeRows(input_tokens, input_positions)
        num_drafts = self._num_speculative_tokens
        spec_plan = getattr(self, "_spec_plan", None)
        live_drafts, live_num_valid, live_counts = self._spec_row_state(
            self._req_accepted_counts,
            scheduled_drafts,
            row_req_ids,
            num_drafts,
            spec_plan.draft_cap(num_live) if spec_plan is not None else None,
        )
        # Every other row is a padding row: it carries no draft and stands on
        # its own input token, which is the count 1. ``accepted_counts`` is a
        # count in [1, 1+K] and is never 0, on a padding row as much as on a
        # real one.
        drafts = torch.full(
            (num_rows, num_drafts), PLACEHOLDER_TOKEN_ID, dtype=torch.int32
        )
        drafts[rows] = live_drafts
        num_valid_drafts = torch.zeros(num_rows, dtype=torch.int32)
        num_valid_drafts[rows] = live_num_valid
        accepted_counts = torch.ones(num_rows, dtype=torch.int32)
        accepted_counts[rows] = live_counts
        # A masked verify samples on the device whatever kept the plain
        # decision on the host: only the token controls can have.
        sampled = device_sampled or mask_sampled
        if _step_verifies(
            self._spec_supports_narrow_decode,
            all(
                self._request_is_speculable(req_id, sampled, mask_sampled)
                for req_id in row_req_ids
            ),
            live_num_valid,
            live_counts,
            num_live,
        ):
            spec_mode = self._spec_mode_for_step(row_req_ids, sampled, mask_sampled)
            # Uniformly 1+K wide, so a model needs one verify shape rather
            # than two.
            input_tokens, input_positions = self._spec_candidate_block(
                drafts, num_valid_drafts, input_tokens, input_positions
            )
            # A padding row's draft columns carry token 0 like its column 0,
            # not the short-row marker of a live row's unused columns.
            input_tokens = input_tokens.masked_fill(padding.unsqueeze(1), 0)
            if self.async_decode_scheduling:
                self._grammar_draft_handoff = self._structured_drafts(
                    row_req_ids, live_drafts, live_num_valid
                )
            return SpecDecodeRows(
                input_tokens,
                input_positions,
                drafts,
                num_valid_drafts,
                accepted_counts,
                spec_mode,
                (
                    self._pending_min_tokens(row_req_ids)
                    if spec_mode == ACCEPT_MODE_LOGITS
                    else None
                ),
                token_mask=mask_sampled and spec_mode == ACCEPT_MODE_ARGMAX_IDS,
            )
        # Either this step has nothing to verify, or a row that is not
        # speculable shares it (see ``_step_verifies``). It runs as the
        # ordinary decode: no ``spec_mode``, no ``num_valid_drafts``, the
        # sampler's own tail, and eligible for asynchronous overlap, which a
        # verify never is. That is what keeps batched baseline decoding
        # overlapped inside a server with speculation configured. Only a model
        # that declares ``supports_narrow_decode`` reaches this: for any other,
        # the step stays a wide verify whose rows all carry zero valid drafts,
        # because that model implements one input shape.
        if not _has_unresolved_commit(live_counts, num_live):
            accepted_counts = None
        # Each row commits one token here, which is the count 1. Reset at the
        # build because the ordinary commit path records no count.
        for req_id in row_req_ids:
            self._req_accepted_counts.pop(req_id, None)
        return SpecDecodeRows(
            input_tokens, input_positions, accepted_counts=accepted_counts
        )

    def _prepare_model_inputs(
        self,
        scheduler_output: SchedulerOutput,
        chain: ChainPlan | None = None,
    ) -> TTModelInput:
        """Build a ``TTModelInput`` for one prefill or decode step.

        Reads the current persistent ``self.input_batch`` and assembles the
        padded, fixed-shape tensors a TT model needs (constant shapes are
        required for ttnn tracing). This is the front-packed input builder for
        single-process execution and standard multi-process DP; each rank
        operates on its whole local
        ``input_batch``. Single-process lane mode does not use this builder --
        it builds its merged device input directly from ``TTLaneInputBatch``,
        sharing only the speculative row builder (``_spec_decode_rows``).

        Args:
            scheduler_output: Scheduler decisions for this step. Used to detect
                prefill vs. decode and which requests are structured.

        Returns:
            A ``TTModelInput`` with tokens, positions, block tables, sampling
            params and host-only metadata, padded to the appropriate wire
            capacity. ``unpadded_batch_size`` records the real (pre-pad)
            request count.
        """
        assert scheduler_output.total_num_scheduled_tokens > 0
        input_batch = self.input_batch
        batch_num_reqs = input_batch.num_reqs
        assert batch_num_reqs > 0

        # The whole local batch.
        req_indices = list(range(batch_num_reqs))
        num_reqs = len(req_indices)
        row_req_ids = [input_batch.req_ids[i] for i in req_indices]

        # Pad decode to the per-rank wire capacity, which outside lane mode is
        # the whole engine capacity.
        decode_pad_to = self.tt_per_lane_max_num_seqs

        # Models that declare ``tt_supported_decode_batch_sizes`` (e.g. Gemma4)
        # may pad only to the nearest supported size >= num_reqs, so B=1 is not
        # forced through a B=max graph.
        #
        # A model must declare only the buckets it has actually captured a decode
        # trace for on this instance: padding to a bucket with no captured trace
        # leaves the device in an undefined state. There is deliberately no
        # separate "warmed" list to fall back from -- a bucket that is not warmed
        # is not supported.
        decode_buckets = getattr(
            getattr(self, "model", None), "tt_supported_decode_batch_sizes", None
        )
        if decode_buckets:
            decode_pad_to = next(
                (
                    int(b)
                    for b in sorted(int(x) for x in decode_buckets)
                    if int(b) >= num_reqs and int(b) <= self.tt_per_lane_max_num_seqs
                ),
                self.tt_per_lane_max_num_seqs,
            )

        # Second dim of each block table is (ceil(max_model_len / block_size)).
        # Slice/pad to ``self.max_num_blocks_per_req``: slicing handles
        # over-wide tables when the total KV-cache limit is tighter than
        # ``ceil(max_model_len / block_size)``, and padding handles
        # under-wide ones from hybrid kv-cache groups whose native
        # block-table widths differ after upstream page-size unification.
        target_width = self.max_num_blocks_per_req
        block_tables_per_group = input_batch.block_tables_for_rows(
            req_indices, target_width
        )

        # Group-0 view kept on TTModelInput.block_tables for back-compat with
        # the single-tensor consumers (decode_forward page_table arg). Hybrid
        # models additionally consume ``block_tables_per_group`` via the
        # ``page_tables_per_group`` kwarg in submit_prefill / submit_decode; the
        # legacy generator_vllm wrappers strip it on the way through and raise
        # loudly if the list has more than one entry. With MambaSpec groups,
        # ``build_model_input`` replaces it with the first attention group's.
        block_tables = block_tables_per_group[0]

        # NOTE: We assume that all sequences in the group are all prompts or
        # all decodes.
        cached_reqs = scheduler_output.scheduled_cached_reqs
        num_scheduled = scheduler_output.num_scheduled_tokens

        def _is_still_prefilling(req_id: str) -> bool:
            # Any uncomputed PROMPT token is prefill work, including a final
            # chunk of exactly one token: prompt work must dispatch through
            # the prefill path, which owns chunk bookkeeping (e.g. the
            # intermediate-prefill mask and vision rope state). Past the
            # prompt, a steady-state step legitimately has exactly one output
            # width outstanding (the sampled token for AR, one whole canvas
            # for block models); only MORE than that means uncomputed history
            # (preemption-resume replay). A plain ``computed < total``
            # comparison dispatched every post-first block step as prompt
            # work, re-encoding the entire session per canvas: quadratic
            # prefill and decode never ran.
            return input_batch.has_prefill_work(
                input_batch.req_id_to_index[req_id], self._output_tokens_per_step
            )

        # A "prefill" step can contain:
        # - new requests (scheduled_new_reqs), which include requests resumed
        #   after preemption that replay their tokens to rebuild KV, and/or
        # - chunked-prefill continuations: cached requests that have not
        #   computed all their prompt tokens, or all of a resume's replay, yet.
        has_chunked_continuation = any(
            _is_still_prefilling(req_id) for req_id in cached_reqs.req_ids
        )
        is_prompt = (
            len(scheduler_output.scheduled_new_reqs) > 0 or has_chunked_continuation
        )
        sample_params = input_batch.sampling
        intermediate_prefill_mask: torch.Tensor | None = None
        next_token_ids: torch.Tensor | None = None
        num_valid_drafts: torch.Tensor | None = None
        accepted_counts: torch.Tensor | None = None
        spec_drafts: torch.Tensor | None = None
        spec_mode: str | None = None
        spec_min_tokens: dict[int, tuple[int, tuple[int, ...]]] | None = None
        token_mask = False
        if is_prompt:
            # num_computed_tokens for each request is the input position
            # (=computed previously and cached)
            input_positions = input_batch.num_computed_tokens_cpu[req_indices]
            # The generator slices ``tokens[start_pos:prompt_lens]``, so
            # ``prompt_lens`` is the end position of the chunk scheduled this
            # step, not the sequence length:
            # - Full prefill: start_pos=0, chunk=prompt_len => prompt_len.
            # - APC hit: start_pos=cached, chunk=prompt_len-cached => prompt_len.
            # - Resumed from preemption: the chunk spans the generated output
            #   tokens too, so the full sequence is replayed to rebuild KV.
            # - Chunked continuation: start_pos=computed, chunk=budget =>
            #   computed + budget, i.e. this chunk's end.
            chunk_lens = np.array(
                [num_scheduled[input_batch.req_ids[i]] for i in req_indices],
                dtype=np.int64,
            )
            prompt_lens = input_positions + chunk_lens
            intermediate_prefill_mask = torch.from_numpy(
                prompt_lens < input_batch.num_tokens[req_indices]
            )
            log_prefill_chunks(
                input_batch,
                req_indices,
                input_positions,
                prompt_lens,
                intermediate_prefill_mask,
                cached_reqs,
                self._output_tokens_per_step,
            )
            max_prefill_tokens = int(prompt_lens.max())
            input_tokens = input_batch.token_ids_cpu_tensor[
                req_indices, :max_prefill_tokens
            ]
            if self.supports_prefill_next_token_ids:
                next_token_ids = prefill_next_token_ids(
                    input_batch.token_ids_cpu_tensor,
                    req_indices,
                    prompt_lens,
                    intermediate_prefill_mask,
                )
            decode_layout_changed = False
            self._reset_spec_state_for_prefill(row_req_ids)
            device_sampled = None  # a prefill step decides at its submission
        else:
            positions_np = input_batch.num_tokens[req_indices] - 1
            input_positions = torch.from_numpy(positions_np)
            input_tokens = input_batch.token_ids_cpu_tensor[
                req_indices, positions_np
            ].view(-1, 1)
            prompt_lens = None
            # Record whether the padded decode layout changed since the previous
            # decode. The controller translates this lifecycle fact into either
            # explicit contract commands or the legacy ``reset_batch`` keyword.
            decode_layout_changed = self._decode_layout_changed_since_last_decode
            # Whether this step samples on the device, decided once, before
            # the block: on a model declaring ``spec_ids_are_sampled`` that is
            # what lets the id walk certify a sampled request, and the
            # submission below applies its own overrides on top of it.
            device_sampled = self._decode_device_sampled(
                scheduler_output, req_indices, verify=True
            )
            # The live rows alone; the padding below widens with the block.
            spec = self._spec_decode_rows(
                scheduler_output,
                row_req_ids,
                input_tokens,
                input_positions,
                device_sampled=device_sampled,
                chain=chain,
                mask_sampled=(
                    (chain is None or chains_token_masks(self))
                    and spec_masks_on_device(self)
                    and self._decode_mask_sampled(scheduler_output, req_indices)
                ),
            )
            token_mask = spec.token_mask
            device_sampled = device_sampled or token_mask
            input_tokens, input_positions = spec.input_tokens, spec.input_positions
            spec_drafts = spec.draft_token_ids
            num_valid_drafts = spec.num_valid_drafts
            accepted_counts = spec.accepted_counts
            spec_mode = spec.spec_mode
            spec_min_tokens = spec.spec_min_tokens
            if (
                spec_mode is None
                and device_sampled
                and (
                    input_batch.max_num_logprobs is not None
                    or _declares(self, SUPPORTS_SPEC_DEVICE_TOP_P)
                )
            ):
                # An ordinary decode returns the device sampler's logprobs and
                # draws, not a verify's, so its own rules decide.
                device_sampled = self._decode_device_sampled(
                    scheduler_output, req_indices, verify=False
                )

            # TODO: Remove once TT models can support arbitrary batch sizes.
            # Pad decode to the lane/rank wire capacity.
            if input_tokens.shape[0] < decode_pad_to:
                batch_pad = decode_pad_to - input_tokens.shape[0]
                # Width comes from the built block: 1 for a plain decode, 1+K
                # for a speculative one.
                input_tokens = torch.cat(
                    [
                        input_tokens,
                        torch.zeros(
                            batch_pad, input_tokens.shape[1], dtype=torch.int32
                        ),
                    ]
                )
                # Pad positions with -1 to indicate no position
                input_positions = torch.cat(
                    [
                        input_positions,
                        torch.full(
                            (batch_pad, *input_positions.shape[1:]),
                            -1,
                            dtype=input_positions.dtype,
                        ),
                    ]
                )
                if spec_drafts is not None:
                    # The accept walk reads the drafts against the verify's
                    # own row count, so they pad with the rows.
                    spec_drafts = torch.cat(
                        [
                            spec_drafts,
                            torch.full(
                                (batch_pad, spec_drafts.shape[1]),
                                PLACEHOLDER_TOKEN_ID,
                                dtype=torch.int32,
                            ),
                        ]
                    )
                if num_valid_drafts is not None:
                    num_valid_drafts = torch.cat(
                        [num_valid_drafts, torch.zeros(batch_pad, dtype=torch.int32)]
                    )
                if accepted_counts is not None:
                    # A padding row carries no draft and stands on its own
                    # input token, which is the count 1: ``accepted_counts`` is
                    # a count in [1, 1+K] and is never 0, on a padding row as
                    # much as on a real one.
                    accepted_counts = torch.cat(
                        [accepted_counts, torch.ones(batch_pad, dtype=torch.int32)]
                    )
                # Pad each per-group block table to the same wire capacity so
                # the device sees a fixed shape regardless of how many users
                # are active. Keep ``block_tables`` aliased to the (now padded)
                # group-0 view, matching the alias set up where
                # ``block_tables_per_group`` is built.
                block_tables_per_group = [
                    torch.cat(
                        [bt, torch.zeros(batch_pad, bt.shape[1], dtype=bt.dtype)],
                        dim=0,
                    )
                    for bt in block_tables_per_group
                ]
                block_tables = block_tables_per_group[0]
                # Sampling parameters are intentionally NOT padded here. The
                # per-row wire tensors are built below by
                # ``_sampling_params_for_padded_decode``, which takes this
                # build's ``req_indices`` rows and right-pads with fresh
                # defaults. The persistent ``input_batch.sampling`` tail is
                # never read, so there is nothing to default in place.

        row_req_ids = [input_batch.req_ids[i] for i in req_indices]

        tt_sampling_params = slice_tt_sampling_params(sample_params, req_indices)
        if not is_prompt and input_tokens.shape[0] > len(req_indices):
            # Decode inputs are padded to the rank batch size; pad the sampling
            # params to match, right-filling padding rows with neutral defaults.
            tt_sampling_params = self._sampling_params_for_padded_decode(
                sample_params, req_indices, input_tokens.shape[0]
            )

        if self.model_config.is_multimodal_model and is_prompt:
            multi_modal_kwargs = self._gather_multi_modal_inputs(
                req_indices=req_indices
            )
        else:
            multi_modal_kwargs = {}
        # Sent with every prefill chunk, a resumed request's included.
        stage_inputs = None
        if self.supports_stage_inputs and is_prompt:
            stage_inputs = [
                self.requests[req_id].stage_inputs for req_id in row_req_ids
            ]

        scheduled_structured_req_ids = get_scheduled_structured_req_ids(
            self.requests,
            scheduler_output,
        )
        has_scheduled_structured = bool(scheduled_structured_req_ids)
        if is_prompt:
            structured_output_req_ids = frozenset(
                req_id
                for row, req_id in enumerate(row_req_ids)
                if req_id in scheduled_structured_req_ids
                and (
                    intermediate_prefill_mask is None
                    or not bool(intermediate_prefill_mask[row])
                )
            )
        else:
            structured_output_req_ids = check_decode_structured_rows(
                scheduled_structured_req_ids,
                row_req_ids,
            )

        if is_prompt:
            perform_device_sampling = self.check_perform_device_sampling(
                is_decode=False,
                has_structured_outputs=has_scheduled_structured,
                sampling_rows=req_indices,
            )
        else:
            # The standing decode decision, made once before the block
            # (``_decode_device_sampled``, the structured-output rule
            # included); the overrides below are this submission's own.
            perform_device_sampling = device_sampled
        if intermediate_prefill_mask is not None and intermediate_prefill_mask.any():
            # Device sampling advances device RNG state for every row it reads,
            # which an intermediate chunk must not do. Host sampling can hand
            # those rows a generator clone instead.
            perform_device_sampling = False
        if spec_mode == ACCEPT_MODE_LOGITS:
            # The host walk samples from the logits this verify returns, so the
            # model must not sample on device, and the rows' generators have
            # to be the requests' own.
            perform_device_sampling = False
        defer_device_sampling = (
            perform_device_sampling and has_scheduled_structured and not is_prompt
        ) or token_mask

        # Populate prompt_tokens and output_tokens if penalties are needed
        # (decode only). Bad words need output_tokens too: the bad-words op
        # bans a word's last token only when this history ends with the rest of
        # the word.
        prompt_tokens = None
        output_tokens = None
        if input_batch.sampling.bad_words_token_ids and not is_prompt:
            output_tokens = input_batch.make_output_token_ids_tensor(req_indices)
        if (not input_batch.no_penalties) and not is_prompt:
            # Restrict to this build's requests. For lane builds ``req_indices``
            # selects one lane's rows out of the merged batch; passing them
            # keeps penalty history attributed to the right requests instead of
            # the merged batch's leading rows. Non-lane builds pass
            # ``range(num_reqs)``, so this is a no-op there.
            prompt_tokens = input_batch.make_prompt_token_ids_tensor(req_indices)
            output_tokens = input_batch.make_output_token_ids_tensor(req_indices)

            # Pad to the persistent batch capacity. A lane build carries only
            # its own lane's rows, so padding to the global capacity there would
            # over-send.
            if (
                self.tt_data_parallel_size == 1
                and prompt_tokens.shape[0] < input_batch.max_num_reqs
            ):
                batch_pad = input_batch.max_num_reqs - prompt_tokens.shape[0]
                prompt_tokens = torch.cat(
                    [
                        prompt_tokens,
                        torch.full(
                            (batch_pad, prompt_tokens.shape[1]), -1, dtype=torch.int32
                        ),
                    ]
                )
                output_tokens = torch.cat(
                    [
                        output_tokens,
                        torch.full(
                            (batch_pad, output_tokens.shape[1]), -1, dtype=torch.int32
                        ),
                    ]
                )

        # Build host-only sampling params from input_batch. The host sampler
        # interprets every per-request key/index as a row in the batch it is
        # handed, so each of these must be reindexed to this build's rows
        # (lane-local 0..num_reqs-1). ``req_indices`` is ``range(num_reqs)`` for
        # non-lane builds, so the remaps below are the identity there and only
        # do real work for lane builds.
        allowed_token_ids_mask = None
        if (
            not input_batch.no_allowed_token_ids
            and input_batch.sampling.allowed_token_ids_mask is not None
        ):
            # Gather already reindexes to lane-local rows.
            allowed_token_ids_mask = input_batch.sampling.allowed_token_ids_mask[
                req_indices
            ].clone()

        # Re-key the bad-words dict (req_index -> token id lists) to lane-local
        # rows. ``condense`` keeps the source keys aligned with active rows.
        src_bad_words = input_batch.sampling.bad_words_token_ids
        bad_words_token_ids = {
            local: src_bad_words[g]
            for local, g in enumerate(req_indices)
            if g in src_bad_words
        }
        src_logprob_token_ids = input_batch.sampling.logprob_token_ids
        logprob_token_ids = {
            local: src_logprob_token_ids[g]
            for local, g in enumerate(req_indices)
            if g in src_logprob_token_ids
        }

        # Builtin/custom logits processors hold per-row state over the whole
        # local batch, so the host sampler reuses them as-is.
        logitsprocs = input_batch.sampling.logitsprocs

        generators: dict[int, torch.Generator] = {}
        if not perform_device_sampling:
            generators = self._build_host_generators(
                input_batch, req_indices, intermediate_prefill_mask
            )
            # NOTE: Our sampling paths are different between host and device.
            # Whether a request is sampled on device or host
            # depends also on other requests in the batch.
            # This means sampling is not perfectly deterministic
            # whenever device sampling is enabled.

        block_tables_per_group = [bt.contiguous() for bt in block_tables_per_group]
        block_tables = block_tables_per_group[0]
        # State follows the request, not the row (``self._req_state_slot``), which
        # subsumes the batch's condense-move remap.
        input_batch.reset_slot_remap()
        prefill_empty_slots = None
        slot_remap = None
        if is_prompt:
            prefill_empty_slots = self._alloc_prefill_state_slots(row_req_ids)
        else:
            # Advances the ownership map to the post-gather layout, so the returned
            # remap has to reach the device: dropping it would leave the map claiming
            # a move that never happened.
            slot_remap = self._decode_state_slot_remap(row_req_ids)

        grammar_rows_per_request = self._spec_grammar_rows_per_request(scheduler_output)

        return TTModelInput(
            input_tokens=input_tokens,
            input_positions=input_positions,
            prompt_lens=prompt_lens,
            block_tables=block_tables,
            block_tables_per_group=block_tables_per_group,
            block_tables_per_layer=self._block_tables_per_layer(block_tables_per_group),
            unpadded_batch_size=num_reqs,
            row_req_ids=row_req_ids,
            stage_inputs=stage_inputs,
            tt_sampling_params=tt_sampling_params,
            multi_modal_kwargs=multi_modal_kwargs,
            perform_device_sampling=perform_device_sampling,
            grammar_bitmask=[None],
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            decode_layout_changed=decode_layout_changed,
            slot_remap=slot_remap,
            # Host-only sampling params - wrapped in lists for DP compatibility
            allowed_token_ids_mask_list=[allowed_token_ids_mask],
            bad_words_token_ids_list=[bad_words_token_ids],
            logprob_token_ids_list=[logprob_token_ids],
            max_num_logprobs=[input_batch.max_num_logprobs],
            logitsprocs_list=[logitsprocs],
            generators_list=[generators],
            # Destination state slot per row. Without it a stateful model falls
            # back to ``range(N)`` and a prefill overwrites a decoding request's
            # state. Stateless models ignore it.
            prefill_empty_slots=prefill_empty_slots,
            intermediate_prefill_mask=intermediate_prefill_mask,
            prefill_next_token_ids=next_token_ids,
            defer_device_sampling=defer_device_sampling,
            structured_output_req_ids=structured_output_req_ids,
            grammar_row_req_ids=tuple(row_req_ids)
            + (None,) * (input_tokens.shape[0] - len(row_req_ids)),
            # Already in post-remap row order: ``req_indices`` reads the
            # persistent batch after ``condense`` moved every surviving
            # request's speculative state down with it.
            num_valid_drafts=num_valid_drafts,
            accepted_counts=accepted_counts,
            draft_token_ids=spec_drafts,
            spec_mode=spec_mode if spec_drafts is not None else None,
            grammar_rows_per_request=grammar_rows_per_request,
            spec_min_tokens=spec_min_tokens,
            spec_token_mask=(
                step_static_token_mask(self, row_req_ids, spec_drafts, num_valid_drafts)
                if token_mask and chain is None
                else None
            ),
        )

    def _structured_drafts(
        self,
        row_req_ids: list[str],
        drafts: torch.Tensor,
        num_valid_drafts: torch.Tensor,
    ) -> dict[str, list[int]]:
        """The drafts a verify carries for its structured-output rows, by request.

        A row is structured when vLLM holds its grammar
        (``uses_structured_output``): vLLM builds a bitmask row for every such
        request, and ``_grammar_validated_drafts`` cuts the drafts of one whose
        drafts were not handed over.
        """
        structured: dict[str, list[int]] = {}
        for row, req_id in enumerate(row_req_ids):
            req_state = self.requests.get(req_id)
            valid = int(num_valid_drafts[row])
            if not uses_structured_output(req_state) or not valid:
                continue
            structured[req_id] = [int(token) for token in drafts[row, :valid]]
        return structured

    def _pending_min_tokens(
        self, row_req_ids: list[str]
    ) -> dict[int, tuple[int, tuple[int, ...]]]:
        """Per row, how many more tokens must pass before a stop token may.

        What ``MinTokensLogitsProcessor`` reads, from the same fields:
        ``min_tokens``, the request's own output list, and
        ``all_stop_token_ids``, which holds the end-of-sequence id even under
        ``ignore_eos``. Captured at build time, when every earlier step has
        committed because a verify drains them first, and because an
        asynchronous walk runs on the readback thread, where runner state is
        not the walk's to read.
        """
        pending: dict[int, tuple[int, tuple[int, ...]]] = {}
        for row, req_id in enumerate(row_req_ids):
            req_state = self.requests.get(req_id)
            params = getattr(req_state, "sampling_params", None)
            if params is None or not params.min_tokens:
                continue
            remaining = params.min_tokens - len(req_state.output_token_ids)
            if remaining > 0 and params.all_stop_token_ids:
                pending[row] = (remaining, tuple(sorted(params.all_stop_token_ids)))
        return pending

    def build_model_input(
        self,
        scheduler_output: SchedulerOutput,
        chain: ChainPlan | None = None,
    ) -> TTModelInput | None:
        """
        Update internal state with the scheduler output and build
        TTModelInput without executing the model.
        Returns None if there is no scheduled work in this step.

        For data parallel, this function is called by each DP rank to build
        TTModelInput from it's own scheduler output.

        ``chain`` builds a chained verify over the unread verify it names
        (``spec_chain``), whose commit is applied after the submission instead
        of before the build.
        """
        # Update scheduler-owned state before accepting any older async result.
        # Reject late results for request IDs already reported finished. The
        # result that finished the request was accepted earlier. Ordinary
        # preemption or resume keeps a completed token valid for replay. A
        # forced prefix-cache reset marks an in-flight result for discard. A
        # result submitted before its request was rebuilt from
        # ``scheduled_new_reqs`` (``SubmittedStepContext.rebuilt_req_ids``)
        # stays published but is not applied: the rebuilt record already holds
        # the tokens vLLM accepted.
        self._update_states(scheduler_output)
        self._zero_new_kv_cache_blocks(scheduler_output)
        if self._mamba_groups is not None:
            self._mamba_groups.forget(scheduler_output)
        if (
            self.async_decode.decode_input_update_contract_version() < 1
            and self._decode_layout_changed_since_last_decode
        ):
            # Preserve the legacy path's drain point: version-0 adapters still
            # own reload policy and receive reset_batch after batch mutation.
            self.async_decode.wait_for_all_pending_async_steps()
        if chain is None:
            self.async_decode.apply_completed_decode_steps_before_build(
                scheduler_output
            )
        if not scheduler_output.total_num_scheduled_tokens:
            return None

        # Prepare model inputs only
        model_input = self._prepare_model_inputs(scheduler_output, chain=chain)
        if chain is not None:
            # ``slot_remap`` stays: it names each row's predecessor row.
            if model_input.spec_mode is None:
                raise RuntimeError(
                    "a chained verify was built as another step: spec_mode "
                    f"{model_input.spec_mode!r}"
                )
            model_input = replace(
                model_input, spec_predecessor=chain.predecessor.verify_output
            )
        if self._mamba_groups is not None:
            # Group 0 can be a MambaSpec group, so ``page_table`` is the first
            # attention group's table instead.
            row_req_ids = model_input.row_req_ids or []
            batch = self.input_batch
            # A verify, and an ordinary decode after a multi-token commit,
            # carry each row's previous count; every other step's is 1.
            accepted_counts = model_input.accepted_counts
            model_input = replace(
                model_input,
                block_tables=model_input.block_tables_per_group[
                    self._mamba_groups.attention_group_index
                ],
                mamba_state=self._mamba_groups.step_state(
                    model_input.block_tables_per_group,
                    row_req_ids,
                    [
                        int(batch.num_computed_tokens_cpu[batch.req_id_to_index[r]])
                        for r in row_req_ids
                    ],
                    [scheduler_output.num_scheduled_tokens[r] for r in row_req_ids],
                    self.tt_max_batch_size,
                    accepted_counts=(
                        None
                        if accepted_counts is None
                        else accepted_counts[live_row_index(model_input)].tolist()
                    ),
                    intermediate_prefill_mask=(
                        None
                        if model_input.intermediate_prefill_mask is None
                        else model_input.intermediate_prefill_mask.tolist()
                    ),
                    chained=None if chain is None else [True] * len(row_req_ids),
                ),
            )
        return model_input

    def _zero_new_kv_cache_blocks(self, scheduler_output: SchedulerOutput) -> None:
        """Hand the model the blocks vLLM asks to zero before this step.

        With Mamba layers vLLM lists every block it newly allocated to an
        attention group in ``new_block_ids_to_zero``: the block can still hold
        recurrent-state bytes that read as NaN or Inf at positions attention
        has not written yet and masks. The upstream GPU runner zeroes them
        before the forward; the TT model owns the device buffers, so the runner
        passes the whole list to ``zero_kv_cache_blocks``, which
        ``initialize_kv_cache`` requires of a model with MambaSpec groups.
        Without MambaSpec groups nothing changes.
        """
        if self._mamba_groups is None:
            return
        self._mamba_groups.refuse_block_copies(scheduler_output.kv_cache_block_copies)
        block_ids = scheduler_output.new_block_ids_to_zero
        if block_ids:
            self.model.zero_kv_cache_blocks(
                kv_cache=self.kv_caches, block_ids=list(block_ids)
            )

    # All lane-specific input/output shaping lives in ``TTLaneInputBatch``
    # (``apply_step_plan`` / ``build_model_input`` / ``extract_output``) and the
    # merge/redistribute in ``TTLaneCoordinator``; this orchestration only wires
    # the device submission, async decode, and deferred state application -- the
    # genuinely runner/model-owned parts. A lane verify takes the same
    # submission and speculative tail as a front-packed verify: the block's
    # live rows are the scheduled slots, which ``TTModelInput.live_rows``
    # names, and every speculative consumer reads rows through it.

    @torch.no_grad()
    def _execute_lane_step(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | None:
        """Run the device forward for one merged lane-DP step.

        Invoked by ``execute_model`` when the lane scheduler attached a step
        plan. Returns ``None`` after enqueuing the lane sampler (the grammar
        bitmask is applied later in ``sample_tokens``); returns
        ``EMPTY_MODEL_RUNNER_OUTPUT`` only when there is nothing scheduled.
        """
        plan = get_tt_step_plan(scheduler_output)
        assert plan is not None, "lane step requires a scheduler-attached plan"

        # Lane-DP lays requests out at sparse stable slots. Request-specific
        # RoPE (mrope/vision models) instead assumes front-packed request rows,
        # so the two are incompatible until the RoPE delta mapping is made
        # slot-aware. No lane-DP model needs it.
        if self.request_specific_rope:
            raise NotImplementedError(
                "lane-DP does not support request-specific RoPE "
                "(mrope/vision models) yet"
            )

        lane_batch = self.lane_batch
        steady_decode_candidate = (
            self.async_decode.can_attempt_steady_lane_decode_from_scheduler(
                scheduler_output,
                decode_layout_changed=plan.decode_layout_changed,
            )
        )
        if self.async_decode.must_drain_pending_async_steps(
            steady_decode_candidate, scheduler_output
        ):
            self.async_decode.wait_for_all_pending_async_steps()

        # The model hears of every slot this step frees before the row is
        # reused, as ``_update_states`` does for the front-packed batch; here
        # the row is the slot, so the batch resolves it.
        release = getattr(self.model, "release_request", None)
        layout_changed = lane_batch.apply_step_plan(
            scheduler_output,
            plan,
            self.requests,
            self.encoder_cache,
            release_request=release if callable(release) else None,
        )
        assert layout_changed == plan.decode_layout_changed, (
            "lane scheduler and runner disagreed about decode layout change: "
            f"plan={plan.decode_layout_changed}, applied={layout_changed}"
        )
        if layout_changed:
            self._decode_layout_changed_since_last_decode = True
            if self.async_decode.decode_input_update_contract_version() < 1:
                self.async_decode.wait_for_all_pending_async_steps()
        self.async_decode.apply_completed_decode_steps_before_build(scheduler_output)

        if not scheduler_output.total_num_scheduled_tokens:
            return EMPTY_MODEL_RUNNER_OUTPUT
        scheduled_rows = list(plan.scheduled_rows)
        if not scheduled_rows:
            # Tokens were scheduled but no slot mapped to them; the engine still
            # calls sample_tokens, so enqueue an empty result to keep the
            # forward/sample calls balanced.
            self._pending_samples.append(lambda _grammar: EMPTY_MODEL_RUNNER_OUTPUT)
            return None

        model_input = lane_batch.build_model_input(self, scheduler_output, plan)
        if plan.is_decode:
            if model_input.defer_device_sampling and not steady_decode_candidate:
                self.async_decode.wait_for_all_pending_async_steps()
            if self.async_decode_scheduling and not model_input.defer_device_sampling:
                req_ids = [
                    model_input.grammar_row_req_ids[row] for row in scheduled_rows
                ]
                if any(req_id is None for req_id in req_ids):
                    raise RuntimeError(
                        "submitted lane row identity is missing scheduled request IDs: "
                        f"scheduled_rows={scheduled_rows}, row_req_ids={req_ids}"
                    )
                context = self.async_decode.capture_submitted_step_context(req_ids)
                wrapper = self.async_decode.submit_async_lane_decode(
                    model_input, context, scheduled_rows
                )
                self._pending_samples.append(
                    partial(
                        self._finish_async_decode,
                        wrapper=wrapper,
                        model_input=model_input,
                    )
                )
                return None
            if model_input.spec_mode is not None:
                # A verify answers with its mode's ``[B, 1+K]`` block, which
                # the accept walk reads whole, so it takes the front-packed
                # verify's own submission and tail: no selective readback of
                # the scheduled slots, and the speculative finish rather than
                # ``extract_output``. ``_finish_front_packed_sync`` routes a
                # ``spec_mode`` step to that tail before touching any
                # front-packed assumption.
                fwd = self._forward_with_model_input(model_input)
                self._pending_samples.append(
                    partial(self._finish_front_packed_sync, fwd=fwd)
                )
                return None
            submission = self.async_decode.submit_decode(
                model_input,
                read_from_device=not model_input.defer_device_sampling,
                async_read=False,
                sampling_rows=scheduled_rows,
            )
            if model_input.defer_device_sampling:
                tt_out = submission.tt_out
                tt_log_probs = None
            else:
                finalized = self.async_decode.finalize_decode(
                    submission, sampling_rows=scheduled_rows
                )
                assert finalized is not None
                tt_out = finalized.tt_out
                tt_log_probs = finalized.tt_log_probs
            is_decode = True
        else:
            submission = None
            tt_out = self.submit_prefill(model_input, model_input.unpadded_batch_size)
            lane_batch.note_prefill_completed(
                scheduled_rows, model_input.intermediate_prefill_mask
            )
            tt_log_probs = None
            assert isinstance(
                model_input.tt_sampling_params.enable_log_probs, torch.Tensor
            )
            if (
                model_input.perform_device_sampling
                and model_input.tt_sampling_params.enable_log_probs.any()
            ):
                assert isinstance(tt_out, tuple) and len(tt_out) == 2
                tt_out, tt_log_probs = tt_out
            elif isinstance(tt_out, tuple):
                tt_out, _ = tt_out
            is_decode = False

        # Forward done; defer the lane sampling tail to ``sample_tokens``.
        # model_input retains submitted row identities for sampling and any
        # deferred token readback.
        self._pending_samples.append(
            partial(
                self._finish_lane_sync,
                tt_out=tt_out,
                tt_log_probs=tt_log_probs,
                model_input=model_input,
                scheduled_rows=scheduled_rows,
                is_decode=is_decode,
                decode_submission=submission,
            )
        )
        return None

    def _finish_lane_sync(
        self,
        grammar_output: GrammarOutput | None,
        *,
        tt_out: Any,
        tt_log_probs: Any,
        model_input: TTModelInput,
        scheduled_rows: list[int],
        is_decode: bool,
        decode_submission: TTDecodeSubmission | None = None,
    ) -> ModelRunnerOutput | AsyncTTModelRunnerOutput:
        deferred = bool(getattr(model_input, "defer_device_sampling", False))
        try:
            return TTModelRunner._finish_lane_sync_impl(
                self,
                grammar_output,
                tt_out=tt_out,
                tt_log_probs=tt_log_probs,
                model_input=model_input,
                scheduled_rows=scheduled_rows,
                is_decode=is_decode,
                decode_submission=decode_submission,
            )
        except Exception:
            if deferred:
                self._poison_device_grammar()
            raise

    def _finish_lane_sync_impl(
        self,
        grammar_output: GrammarOutput | None,
        *,
        tt_out: Any,
        tt_log_probs: Any,
        model_input: TTModelInput,
        scheduled_rows: list[int],
        is_decode: bool,
        decode_submission: TTDecodeSubmission | None = None,
    ) -> ModelRunnerOutput | AsyncTTModelRunnerOutput:
        """Sample a lane forward, optionally deferring token readback."""
        model_input = self._apply_grammar_to_input(model_input, grammar_output)
        if getattr(model_input, "defer_device_sampling", False):
            if decode_submission is None:
                raise RuntimeError(
                    "deferred lane decode is missing its device submission"
                )

            if self.async_decode_scheduling:
                return self.async_decode.complete_deferred_device_sampling(
                    decode_submission,
                    model_input,
                    async_read=True,
                    scheduled_rows=scheduled_rows,
                )

            finalized = self.async_decode.complete_deferred_device_sampling(
                decode_submission,
                model_input,
            )
            tt_out = finalized.tt_out
            tt_log_probs = finalized.tt_log_probs
            model_input = replace(
                model_input,
                grammar_bitmask=[None],
                defer_device_sampling=False,
            )
        sampled, logprobs = self.lane_batch.extract_output(
            self, tt_out, tt_log_probs, model_input, scheduled_rows, is_decode=is_decode
        )
        # ``scheduled_rows`` are persistent slots; their req_ids in row order are
        # the canonical merged output order.
        submitted_row_ids = getattr(model_input, "grammar_row_req_ids", ())
        snapshot_covers_rows = bool(submitted_row_ids) and (
            not scheduled_rows or max(scheduled_rows) < len(submitted_row_ids)
        )
        if isinstance(model_input, TTModelInput) and not snapshot_covers_rows:
            raise RuntimeError(
                "submitted lane row identity does not cover scheduled rows: "
                f"scheduled_rows={scheduled_rows}, "
                f"row_identity_size={len(submitted_row_ids)}"
            )
        req_ids = (
            [submitted_row_ids[row] for row in scheduled_rows]
            if snapshot_covers_rows
            else [self.lane_batch.req_ids[row] for row in scheduled_rows]
        )
        if any(req_id is None for req_id in req_ids):
            raise RuntimeError(
                "submitted lane row identity is missing scheduled request IDs: "
                f"scheduled_rows={scheduled_rows}, row_req_ids={req_ids}"
            )

        if not is_decode and model_input.prompt_lens is not None:
            lane_batch = self.lane_batch
            prompt_lens = np.asarray(model_input.prompt_lens)
            num_tokens = np.array(
                [lane_batch.num_tokens[row] for row in scheduled_rows],
                dtype=np.int64,
            )
            intermediate_mask = prompt_lens < num_tokens
            if intermediate_mask.any():
                return self._build_chunked_prefill_output(
                    req_ids=req_ids,
                    sampled_token_ids=sampled,
                    logprobs=logprobs,
                    intermediate_mask=intermediate_mask,
                    defer_state_apply=TTModelRunner._uses_async_scheduler(self),
                )

        if TTModelRunner._uses_async_scheduler(self):
            return self.defer_state_apply_and_build_runner_output(
                sampled, logprobs, req_ids=req_ids
            )
        output = self.apply_and_build_runner_output(sampled, logprobs, req_ids=req_ids)
        if is_decode and self._num_speculative_tokens:
            # As after a front-packed ordinary decode: the proposer is asked
            # once per step. ``req_ids`` is the scheduled slots' order, which
            # is the order ``model_input.row_req_ids`` holds them in.
            self.propose_after_plain_step(model_input, sampled, req_ids)
        return output

    @torch.no_grad()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput | None:
        """Run this rank's front-packed or lane-DP device forward.

        Returns ``None`` after enqueuing a pending sampler; the engine computes
        the grammar bitmask while the forward runs and then calls
        ``sample_tokens``. Returns ``EMPTY_MODEL_RUNNER_OUTPUT`` only when
        nothing was scheduled (no sampler is enqueued). Standard multi-process
        DP reaches this entrypoint once per rank, each over its own mesh.
        """
        TTModelRunner._raise_if_device_grammar_poisoned(self)
        if getattr(self, "runs_pooling", False):
            return execute_pooling_step(self.model, scheduler_output)

        # Single-process lane-DP: the lane scheduler attaches a per-step plan to
        # the scheduler output. When present, the step runs over the merged lane
        # batch (``TTLaneInputBatch`` owns all the lane-specific input/output
        # shaping); the generic path below stays lane-agnostic.
        if get_tt_step_plan(scheduler_output) is not None:
            return self._execute_lane_step(scheduler_output)

        # Decide whether the next build can remain one step host-stale before
        # mutating the persistent batch. On a transition, finalize pending work
        # now but defer applying it until ``build_model_input`` has processed
        # lifecycle events and the forced-reset discard boundary.
        steady_decode_candidate = (
            self.async_decode.can_attempt_steady_decode_from_scheduler(scheduler_output)
        )
        # A step that continues the one unread verify row for row is built
        # over it rather than after it (``spec_chain``).
        chain, reason = plan_chain(self, scheduler_output)
        if chain is None and self.async_decode.must_drain_pending_async_steps(
            steady_decode_candidate, scheduler_output
        ):
            if prefill_over_pending(self, scheduler_output):
                self.async_decode._prefills_over_pending += 1
            else:
                if reason != "off":
                    self.async_decode._chain_drains[reason] += 1
                self.async_decode.wait_for_all_pending_async_steps()

        model_input = (
            self.build_model_input(scheduler_output)
            if chain is None
            else self.build_model_input(scheduler_output, chain=chain)
        )
        if model_input is None:
            if has_kv_transfer_group():
                # The KV connector can do loads and saves even
                # when there is no model input to run this step.
                return TTModelRunner.kv_connector_no_forward(
                    scheduler_output,
                    self.vllm_config,
                    model=getattr(self, "model", None),
                )
            return EMPTY_MODEL_RUNNER_OUTPUT

        is_decode = model_input.prompt_lens is None
        # A token-masked verify defers its sampling to ``sample_tokens`` but
        # still reads back on the asynchronous path (``_finish_async_decode``).
        async_decode = (
            self.async_decode_scheduling
            and is_decode
            and (
                not model_input.defer_device_sampling
                or model_input.spec_mode is not None
            )
        )
        if chain is not None and (
            not async_decode
            or (model_input.defer_device_sampling and not chains_token_masks(self))
        ):
            # Only the asynchronous decode path calls complete_chain, which
            # commits the predecessor verify into the chained rows, and a
            # chained verify defers its sampling only on a model that chains
            # token-masked verifies.
            raise RuntimeError(
                "plan_chain chained a step that builds for a path without "
                f"complete_chain: async_decode_scheduling="
                f"{self.async_decode_scheduling}, is_decode={is_decode}, "
                f"defer_device_sampling={model_input.defer_device_sampling}"
            )
        # A chained verify is submitted over its unread predecessor, which
        # complete_chain reads after the submission.
        if (
            model_input.defer_device_sampling
            and not steady_decode_candidate
            and chain is None
        ):
            self.async_decode.wait_for_all_pending_async_steps()
        if async_decode:
            steady_decode_fast_path = self.async_decode.can_use_steady_decode_fast_path(
                model_input
            )
            with TTModelRunner._kv_connector_step(self, scheduler_output) as kv_out:
                wrapper = self.async_decode.submit_async_decode(
                    model_input,
                    steady_decode_fast_path=steady_decode_fast_path,
                )
            wrapper.kv_connector_output = kv_out
            if chain is not None:
                try:
                    self.async_decode.complete_chain(chain, wrapper, scheduler_output)
                except Exception:
                    # A token-masked verify's forward has run, and the model
                    # holds its payload until sample_deferred_decode, which a
                    # failed fill never reaches.
                    if model_input.defer_device_sampling:
                        self.async_decode.fail_deferred_device_sampling()
                    raise
            self._pending_samples.append(
                partial(
                    self._finish_async_decode,
                    wrapper=wrapper,
                    model_input=model_input,
                )
            )
            return None

        # Prefill and deferred device sampling submit their forward here;
        # ``sample_tokens`` receives the grammar and chooses readback timing.
        with TTModelRunner._kv_connector_step(self, scheduler_output) as kv_out:
            fwd = self._forward_with_model_input(model_input)
        self._pending_samples.append(
            partial(self._finish_front_packed_sync, fwd=fwd, kv_out=kv_out)
        )
        return None

    @contextmanager
    def _kv_connector_step(
        self, scheduler_output: SchedulerOutput
    ) -> Generator[KVConnectorOutput | None, None, None]:
        """Run the KV connector around one prefill or decode forward.

        * Entering the context block starts the connector's KV loads.
        * Leaving it waits for the connector's KV saves and records which
          transfers finished in a ``KVConnectorOutput``.

        Yields that ``KVConnectorOutput`` or ``None`` when no connector is configured.

        NOTE: An async decode is still running on device when the block exits,
        so the KV it writes is not saved.
        """
        if not has_kv_transfer_group():
            yield None
            return
        with (
            set_forward_context(None, self.vllm_config),
            TTModelRunner.maybe_get_kv_connector_output(
                scheduler_output, model=getattr(self, "model", None)
            ) as kv_out,
        ):
            yield kv_out

    def _grammar_bitmask_for_input(
        self,
        grammar_output: GrammarOutput | None,
        model_input: TTModelInput,
        *,
        require_complete: bool = True,
    ) -> torch.Tensor | None:
        """Build the step's grammar mask in TT row order, or ``None``.

        Chooses ``unpack_spec_grammar_bitmask`` on a speculating launch and
        ``reorder_grammar_bitmask`` otherwise.

        Parameters
        ----------
        grammar_output : GrammarOutput or None
            vLLM's grammar for the step, delivered at sample time.
        model_input : TTModelInput
            The submitted step; supplies its row IDs, structured requests and
            speculative layout.
        require_complete : bool, optional
            Strict mode: every structured request in ``model_input`` must have
            a mask. ``False`` for async steps, whose requests can finish while
            in flight.

        Returns
        -------
        torch.Tensor or None
            The mask; ``None`` when vLLM sent no grammar and, in strict mode,
            the step has no structured request.

        Raises
        ------
        VTTRuntimeError
            Strict mode and vLLM sent no grammar for a step with structured
            requests; or raised by ``reorder_grammar_bitmask`` or
            ``unpack_spec_grammar_bitmask``.
        """
        if grammar_output is None or grammar_output.grammar_bitmask is None:
            if require_complete and model_input.structured_output_req_ids:
                raise VTTRuntimeError(
                    "sample-time grammar output is absent for TT batch request IDs: "
                    f"{sorted(model_input.structured_output_req_ids)}"
                )
            return None

        bitmask = torch.from_numpy(grammar_output.grammar_bitmask)
        row_req_ids = model_input.grammar_row_req_ids

        required_req_ids = (
            model_input.structured_output_req_ids if require_complete else None
        )
        if model_input.grammar_rows_per_request is not None:
            return unpack_spec_grammar_bitmask(
                bitmask=bitmask,
                bitmask_req_ids=grammar_output.structured_output_request_ids,
                filled_rows=model_input.grammar_rows_per_request,
                row_req_ids=row_req_ids,
                num_rows=len(row_req_ids),
                width=(
                    int(model_input.input_tokens.shape[1])
                    if model_input.spec_mode is not None
                    else None
                ),
                mask_stride=grammar_mask_stride(self._num_speculative_tokens),
                required_req_ids=required_req_ids,
            )

        # A launch that does not speculate: one row per structured request.
        return reorder_grammar_bitmask(
            bitmask=bitmask,
            bitmask_req_ids=grammar_output.structured_output_request_ids,
            row_req_ids=row_req_ids,
            num_rows=len(row_req_ids),
            required_req_ids=required_req_ids,
        )

    def _apply_grammar_to_input(
        self,
        model_input: TTModelInput,
        grammar_output: GrammarOutput | None,
    ) -> TTModelInput:
        """Attach the bitmask; async deferred steps keep only masked structured IDs.

        Under async scheduling vLLM may build the grammar after applying the
        previous step's output. A request that finished there has no grammar
        row: its row samples unrestricted and vLLM drops the token. Every other
        step requires a row for each structured request.
        """
        allow_finished_rows = (
            model_input.defer_device_sampling and self.scheduler_config.async_scheduling
        )
        bitmask = self._grammar_bitmask_for_input(
            grammar_output,
            model_input,
            require_complete=not allow_finished_rows,
        )
        if allow_finished_rows:
            grammar_req_ids = (
                grammar_output.structured_output_request_ids
                if grammar_output is not None
                else ()
            )
            model_input = replace(
                model_input,
                structured_output_req_ids=(
                    model_input.structured_output_req_ids.intersection(grammar_req_ids)
                ),
            )
        if bitmask is None:
            return model_input
        return replace(model_input, grammar_bitmask=[bitmask])

    def _finish_async_decode(
        self,
        grammar_output: GrammarOutput | None,
        *,
        wrapper: AsyncTTModelRunnerOutput,
        model_input: TTModelInput,
    ) -> AsyncTTModelRunnerOutput:
        """Attach the sample-time grammar bitmask to a deferred async decode.

        The reorder happens here on the engine thread (layout still matches the
        forward); the wrapper applies the bitmask when its read completes. A
        row finished by the preceding queued result may be absent from the new
        grammar output; it stays unrestricted here and late-output suppression
        discards its sampled token.

        A token-masked verify is sampled here instead
        (``AsyncTTSpecDecodeOutput.sample_deferred``). Its forward has run, so
        any failure from the reorder to the sample poisons the runner
        (docs/SPEC_DECODE_CONTRACT.md, section 4j).
        """
        deferred = (
            model_input.spec_mode is not None and model_input.defer_device_sampling
        )
        try:
            bitmask = self._grammar_bitmask_for_input(
                grammar_output,
                model_input,
                require_complete=False,
            )
            if deferred:
                # A chained verify's rows are its predecessor's commit, which
                # ``complete_chain`` filled into the wrapper's input.
                ran = wrapper.model_input
                wrapper.sample_deferred(
                    compose_token_mask(
                        ran.spec_token_mask, bitmask, vocab_size=self.vocab_size
                    ),
                    (
                        ran.num_valid_drafts
                        if bitmask is None
                        else self._grammar_validated_drafts(ran, grammar_output)
                    ),
                )
                return wrapper
        except Exception:
            if deferred:
                self._poison_device_grammar()
            raise
        if bitmask is None:
            return wrapper
        if model_input.spec_mode is None:
            wrapper.set_grammar_bitmask(bitmask)
            return wrapper
        wrapper.set_grammar_bitmask(
            bitmask,
            num_valid_drafts=self._grammar_validated_drafts(
                model_input, grammar_output
            ),
        )
        return wrapper

    def _sample_token_masked_verify(self, fwd: _SyncForward) -> _SyncForward:
        """Sample a token-masked verify on the synchronous tail and read it.

        The step's mask is its build-time controls (``spec_token_mask``) and
        the grammar bitmask ``_apply_grammar_to_input`` attached; the drafts
        are the scheduler's, which it validated against each grammar, so every
        submitted count stands.
        """
        model_input = fwd.model_input
        if fwd.decode_submission is None:
            raise RuntimeError("a token-masked verify is missing its device submission")
        submission = self.async_decode.complete_deferred_spec_sampling(
            fwd.decode_submission,
            model_input,
            compose_token_mask(
                model_input.spec_token_mask,
                model_input.grammar_bitmask[0],
                vocab_size=self.vocab_size,
            ),
            model_input.num_valid_drafts,
            async_read=False,
        )
        finalized = self.async_decode.finalize_decode(submission)
        if finalized is None:
            raise RuntimeError("a token-masked verify produced no output")
        return replace(
            fwd,
            tt_out=finalized.tt_out,
            tt_log_probs=finalized.tt_log_probs,
            decode_submission=submission,
            spec_hidden=submission.spec_hidden,
            model_input=replace(model_input, defer_device_sampling=False),
        )

    def _grammar_validated_drafts(
        self, model_input: TTModelInput, grammar_output: GrammarOutput
    ) -> torch.Tensor:
        """The drafts an asynchronous verify may walk, given how its bitmask was made.

        The scheduler fills a structured request's bitmask rows from the drafts
        it was scheduled with. Asynchronously those are ``-1`` placeholders,
        and only the deferred-sampling path replaces them with the drafts this
        step verified, through ``take_draft_token_ids``. A row whose drafts
        were handed over has a bitmask row per drafted column, and a draft the
        grammar rejects there has probability 0 and is rejected by the walk.
        A row whose drafts were not handed over has a trustworthy row 0 only:
        the placeholders left the drafted columns unconstrained. That row
        walks as if it had carried no drafts, which commits one token drawn
        from column 0, a sample of the grammar-masked target.
        """
        handed_over = self.__dict__.get("_grammar_handed_over_req_ids") or set()
        self._grammar_handed_over_req_ids = set()
        structured = set(grammar_output.structured_output_request_ids)
        num_valid = model_input.num_valid_drafts.clone()
        for row, req_id in zip(
            live_row_index(model_input).tolist(), model_input.row_req_ids, strict=True
        ):
            if req_id in structured and req_id not in handed_over:
                num_valid[row] = 0
        return num_valid

    def _finish_spec_decode(self, fwd: _SyncForward) -> ModelRunnerOutput:
        """Accept, commit and re-propose for one speculative decode step.

        The synchronous tail, where the forward has already completed: walk,
        commit and publish in one go. The asynchronous path splits the same
        three at the readback boundary, which is why the walk and the commit
        are separate methods rather than one.
        """
        walk = self.walk_spec_acceptance(fwd.model_input, fwd.tt_out, fwd.tt_log_probs)
        prefixes = self.spec_committed_prefixes(
            fwd.model_input, walk.committed, walk.counts
        )
        self.commit_spec_acceptance(
            fwd.model_input, walk.committed, walk.counts, fwd.spec_hidden
        )
        return self.build_spec_runner_output(
            fwd.model_input.row_req_ids,
            prefixes,
            self.spec_committed_logprobs(walk.logprobs, prefixes),
        )

    def walk_spec_acceptance(
        self,
        model_input: TTModelInput,
        tt_out: Any,
        logprobs: SpecLogprobs | None = None,
    ) -> SpecWalk:
        """Acceptance over one verify's return. Touches no runner state.

        Separate from the commit because the asynchronous path runs this on
        whichever thread resolves the readback, where the runner's own state is
        one step behind and must not be read or written. Everything this needs
        is the step's own: the block it submitted, the sampling it was built
        with, and what came back. ``tt_out`` is the tensor the step's mode
        returns, already unwrapped from its ``VerifyOutput``, and ``logprobs``
        the ``SpecLogprobs`` payload an ``argmax_ids`` verify returned with
        its ids, or ``None``.

        An ``argmax_ids`` walk is pure. A ``logits`` walk draws: it advances
        the generators of the step's seeded requests and the global torch
        stream, so it must run exactly once per step, which
        ``DeferredDecodeOutput`` guarantees on the asynchronous path.
        """
        row_req_ids = model_input.row_req_ids
        missing = [
            name
            for name in ("row_req_ids", "draft_token_ids", "num_valid_drafts")
            if getattr(model_input, name) is None
        ]
        if missing:
            raise RuntimeError(
                f"a speculative step in mode {model_input.spec_mode!r} reached "
                f"the accept walk without {missing}; the builder sets all three "
                "together whenever it sets spec_mode"
            )
        del row_req_ids

        if model_input.spec_mode == ACCEPT_MODE_LOGITS:
            return self._walk_sampled_acceptance(model_input, tt_out)
        if model_input.spec_mode == ACCEPT_MODE_FUSED_SAMPLE:
            # The device accepted already: its committed ids are the walk's
            # result, counted to the first placeholder (fused_sample_ids checked
            # them against the model's counts at the unwrap). The commit may run
            # past the drafts the runner sent -- a model running several
            # device steps per call -- up to the block's 1+K columns, which
            # the scheduler's lookahead reservation (effective_k + 1) covers.
            from vllm_tt_plugin.async_decode import (
                fused_sample_counts,
                refuse_empty_fused_rows,
            )

            ids = torch.as_tensor(tt_out).to(torch.int64)
            if model_input.max_num_logprobs[0] is not None:
                raise RuntimeError(
                    "a fused_sample verify carries a row that asked for "
                    "logprobs, which ids cannot answer; _spec_mode_for_step "
                    "asks for logits for such a row"
                )
            # Both dimensions against the submitted block: the commit and the
            # prefixes index the walk by the submitted row layout, so a
            # missing row would shift every row after it.
            rows, width = (int(size) for size in model_input.input_tokens.shape)
            if (
                ids.dim() != 2
                or int(ids.shape[0]) != rows
                or not 1 <= int(ids.shape[1]) <= width
            ):
                raise ValueError(
                    f"a fused_sample verify returns [{rows}, 1..{width}]: one row "
                    "per submitted row, each committing at least one and at most "
                    f"the block's {width} columns; got {tuple(ids.shape)}"
                )
            counts = fused_sample_counts(ids)
            # Checked here too: on the asynchronous path the walk reads what
            # the model's read_decode_output returned, after the unwrap's check.
            refuse_empty_fused_rows(counts)
            # Laid out as the argmax walk lays it out: [B, 1+K] at the block's
            # width, each row's committed prefix followed by placeholders.
            committed = torch.full(
                (int(ids.shape[0]), width), PLACEHOLDER_TOKEN_ID, dtype=torch.int64
            )
            cols = torch.arange(int(ids.shape[1])).unsqueeze(0)
            committed[:, : int(ids.shape[1])] = torch.where(
                cols < counts.unsqueeze(1), ids, committed[:, : int(ids.shape[1])]
            )
            return SpecWalk(committed.to(torch.int32), counts.to(torch.int32))
        if model_input.spec_mode != ACCEPT_MODE_ARGMAX_IDS:
            raise NotImplementedError(
                f"the runner drives no accept walk for spec_mode "
                f"{model_input.spec_mode!r}"
            )
        argmax_ids = tt_out
        if not isinstance(argmax_ids, torch.Tensor):
            raise TypeError(
                "a verify in argmax_ids mode must return a token id tensor, got "
                f"{type(argmax_ids).__name__}"
            )
        num_logprobs = spec_verify_num_logprobs(model_input)
        if (
            num_logprobs is None
            and model_input.max_num_logprobs[0] is not None
            and not self._declares_spec_device_logprobs()
        ):
            raise RuntimeError(
                "an argmax_ids verify carries a row that asked for logprobs, "
                "which ids cannot answer; _spec_mode_for_step asks for logits "
                "for such a row"
            )
        # The draft block is built at the full width K even on a narrow step,
        # where the model was handed one column because no row carried a draft.
        # The walk compares the two, so the drafts are trimmed to the width the
        # verify actually answered at.
        verified_drafts = int(argmax_ids.shape[1]) - 1
        # Walked over every row the verify answered for, padding rows included,
        # because a model-owned drafter is asked for the same rows the verify
        # ran on: its per-row state is indexed by row, and a device graph has
        # one shape. A padding row carries no draft, so the walk commits its
        # column 0 and counts 1, and only the live rows reach a request.
        walk = SpecWalk(
            *accept_greedy_drafts(
                argmax_ids,
                model_input.draft_token_ids[:, :verified_drafts],
                model_input.num_valid_drafts,
            )
        )
        if num_logprobs is None:
            return walk
        if logprobs is None:
            raise RuntimeError(
                "an argmax_ids verify sent spec_num_logprobs "
                f"{num_logprobs.tolist()} returned no SpecLogprobs payload with "
                "its ids; a model declaring supports_spec_device_logprobs "
                "returns one"
            )
        return walk._replace(
            logprobs=self._spec_payload_logprobs(
                model_input, walk, logprobs, num_logprobs
            )
        )

    @staticmethod
    def _spec_payload_logprobs(
        model_input: TTModelInput,
        walk: SpecWalk,
        payload: SpecLogprobs,
        num_logprobs: torch.Tensor,
    ) -> LogprobsTensors:
        """The committed tokens' logprobs, from an ``argmax_ids`` verify's
        ``SpecLogprobs`` payload, laid out as the ``logits`` walk lays them.

        The id walk commits ``argmax_ids[r, t]`` at every committed column
        ``t``, so column ``t`` of the payload is the committed token's. Rows
        are the live rows' committed columns, row-major in live-row order,
        each with the step's top ``N``, ``N`` the largest ``num_logprobs`` of
        its live rows: vLLM keeps each request's own count.
        """
        rows, width = (int(size) for size in walk.committed.shape)
        payload = check_spec_logprobs(payload, rows, width)
        live = live_row_index(model_input)
        counts = walk.counts[live].to(torch.int64)
        columns = torch.arange(width).unsqueeze(0)
        within = columns < counts.unsqueeze(1)
        flat = (live.unsqueeze(1) * width + columns)[within]
        result = build_device_logprobs(
            SpecLogprobs(
                *(value.reshape(rows * width, *value.shape[2:]) for value in payload)
            ),
            walk.committed.reshape(-1)[flat],
            flat,
            int(num_logprobs[live].max()),
        )
        return result._replace(cu_num_generated_tokens=[0, *counts.cumsum(0).tolist()])

    def _walk_sampled_acceptance(
        self, model_input: TTModelInput, logits: Any
    ) -> SpecWalk:
        """Rejection-sample one ``logits`` verify under the step's own sampling.

        The shape is checked against what was submitted rather than against
        itself, because a return that is internally consistent can still be
        wrong in a way the walk would not notice: a readback folded to fewer
        vocabulary columns samples from a truncated vocabulary, and a block
        narrower than the submitted one shifts the bonus column.
        """
        sampling = spec_sampling_inputs(model_input, int(self.vocab_size))
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise TypeError(
                "a verify in logits mode must return a floating point "
                f"[B, 1+K, V] tensor, got {type(logits).__name__}"
                + (
                    f" of dtype {logits.dtype}"
                    if isinstance(logits, torch.Tensor)
                    else ""
                )
            )
        rows, width = (int(size) for size in model_input.input_tokens.shape)
        expected = (rows, width, sampling.vocab_size)
        if tuple(logits.shape) != expected:
            raise ValueError(
                f"a verify in logits mode must return [B, 1+K, V] = {expected}: "
                "every submitted row, every candidate column, and the whole "
                f"vocabulary. Got {tuple(logits.shape)}; a narrower last "
                "dimension is a truncated or row-folded readback, which cannot "
                "be sampled as the vocabulary"
            )
        live = live_row_index(model_input)
        result = accept_sampled_drafts(
            logits[live],
            model_input.draft_token_ids[live],
            model_input.num_valid_drafts[live],
            sampling,
        )
        # A padding row carries no draft and is greedy, so it commits its own
        # column 0 argmax, which is what the greedy walk gives it too; the
        # drafter is called with every row, and no request reads these.
        committed = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        committed[:, 0] = logits[:, 0].argmax(dim=-1).to(torch.int32)
        committed[live] = result.committed_token_ids
        counts = torch.ones(rows, dtype=torch.int32)
        counts[live] = result.accepted_counts
        return SpecWalk(committed, counts, result.logprobs)

    @staticmethod
    def spec_committed_logprobs(
        logprobs: LogprobsTensors | None, prefixes: list[list[int]]
    ) -> LogprobsLists | None:
        """The walk's logprobs, cut to the prefixes the step publishes.

        A prefix the length cap shortened publishes fewer tokens than the walk
        committed, and vLLM slices a request's logprobs by the number of tokens
        it was published, so the rows past the prefix are dropped here rather
        than left to shift every later request's rows.
        """
        if logprobs is None:
            return None
        starts = logprobs.cu_num_generated_tokens
        if starts is None or len(starts) != len(prefixes) + 1:
            raise ValueError(
                "spec_committed_logprobs needs one cu_num_generated_tokens "
                f"boundary per published prefix plus one: got "
                f"{None if starts is None else len(starts)} boundaries for "
                f"{len(prefixes)} prefixes"
            )
        keep = [
            index
            for row, prefix in enumerate(prefixes)
            for index in range(starts[row], starts[row] + len(prefix))
        ]
        if len(keep) == starts[-1]:
            return logprobs.tolists()
        index = torch.tensor(keep, dtype=torch.int64)
        cut = [0]
        for prefix in prefixes:
            cut.append(cut[-1] + len(prefix))
        return LogprobsTensors(
            logprobs.logprob_token_ids[index],
            logprobs.logprobs[index],
            logprobs.selected_token_ranks[index],
            cu_num_generated_tokens=cut,
        ).tolists()

    def spec_committed_prefixes(
        self,
        model_input: TTModelInput,
        committed: torch.Tensor,
        counts: torch.Tensor,
    ) -> list[list[int]]:
        """Each live row's accepted prefix, as the step's published output.

        Read off the step's own tensors and the immutable model config, never
        off runner state, so this is safe on a readback thread.

        The length cap is applied here rather than left to the commit, so both
        paths publish the same thing. It can be: the block's own first column
        sits at the position the row had reached when the block was built, and
        a speculative step is drained before the next one is built, so that is
        still the row's length when the commit runs. Publishing more than fits
        would report tokens the commit then refuses to write, and the request's
        own history and the engine's would disagree about its text.
        """
        live = live_row_index(model_input)
        max_model_len = int(self.model_config.max_model_len)
        positions = model_input.input_positions
        first = (positions if positions.dim() == 1 else positions[:, 0])[live]
        block = committed[live].tolist()
        prefixes: list[list[int]] = []
        for row, count in enumerate(counts[live].tolist()):
            # One past the row's last committed token is where this step writes.
            start = int(first[row]) + 1
            room = max(0, max_model_len - start)
            keep = min(int(count), room)
            prefixes.append([int(token) for token in block[row][:keep]])
        return prefixes

    def commit_spec_acceptance(
        self,
        model_input: TTModelInput,
        committed: torch.Tensor,
        counts: torch.Tensor,
        spec_hidden: Any,
        *,
        skip_req_ids: set[str] | None = None,
        chain_successor: AsyncTTSpecDecodeOutput | None = None,
    ) -> dict[str, list[int]]:
        """Apply the accepted prefixes and publish the next proposal.

        Mutates runner state, so it runs on the engine thread only: on the
        synchronous path inside the sampling tail, and on the asynchronous path
        when the next step drains this one. ``skip_req_ids`` is how a forced
        prefix-cache reset drops a frame it has already accounted for.
        ``chain_successor`` is the chained verify that already ran this
        step's proposal (``spec_chain``): the proposal fills its rows.
        """
        row_req_ids = model_input.row_req_ids
        live = live_row_index(model_input)
        committed_by_req = self._apply_committed_spec_tokens_to_state(
            row_req_ids,
            committed[live],
            counts[live],
            skip_req_ids=skip_req_ids,
        )
        if getattr(self, "_spec_drafts_from_model", False):
            self._propose_model_drafts(
                committed,
                counts,
                model_input,
                spec_hidden,
                row_req_ids,
                skip_req_ids=skip_req_ids,
                chain_successor=chain_successor,
            )
        elif chain_successor is not None:
            raise RuntimeError("a chained verify follows a host-drafted verify")
        else:
            self._propose_ngram_drafts(
                committed_by_req, model_input.perform_device_sampling
            )
        return committed_by_req

    def propose_after_plain_step(
        self,
        model_input: TTModelInput,
        sampled_token_ids: torch.Tensor,
        row_req_ids: list[str],
        *,
        skip_req_ids: set[str] | None = None,
    ) -> None:
        """Publish the next proposal after a step that verified nothing.

        A speculating launch runs a step with nothing to verify as the ordinary
        decode it is, which is what lets it overlap. The proposal still has to
        happen: the drafts for the next step come from a proposer that is asked
        once per step, so a launch that skipped it on a draftless step would
        never draft again and would stay in plain decoding for the rest of the
        server's life, however the batch changed.

        The block is one column wide, that column being the token this step
        committed, and every count is 1. ``_propose_model_drafts`` pads the
        block to the uniform ``1+K`` a drafter is called with, so a drafter
        sees one call shape whatever produced the tokens.

        ``hidden`` is ``None``: a step that returned no ``VerifyOutput``
        produced no handle. ``resolve_speculative_plan`` keeps a drafter that
        is fed its hidden state through the runner off this path entirely.
        """
        skipped = set(skip_req_ids or ())
        sampled = _coerce_output_block(sampled_token_ids, len(row_req_ids), 1).to(
            torch.int32
        )
        # The drafter's rows are the step's rows, padding included, because its
        # state is indexed by row and a device graph has one shape. A padding
        # row's token is never read: what marks it as owned by no request is
        # its position, which ``_committed_positions`` leaves negative.
        rows = int(model_input.input_positions.shape[0])
        committed = torch.zeros((rows, 1), dtype=torch.int32)
        committed[live_row_index(model_input, row_req_ids)] = sampled
        counts = torch.ones(rows, dtype=torch.int32)
        if getattr(self, "_spec_drafts_from_model", False):
            self._propose_model_drafts(
                committed,
                counts,
                model_input,
                None,
                row_req_ids,
                skip_req_ids=skipped,
            )
            return
        sampled_np = sampled.numpy()
        self._propose_ngram_drafts(
            {
                req_id: [int(sampled_np[row, 0])]
                for row, req_id in enumerate(row_req_ids)
                if req_id not in skipped
            },
            model_input.perform_device_sampling,
        )

    def build_spec_runner_output(
        self,
        row_req_ids: list[str],
        prefixes: list[list[int]],
        logprobs: LogprobsLists | None = None,
    ) -> ModelRunnerOutput:
        """One speculative step's output, with its per-row committed prefixes.

        Not routed through ``_build_runner_output``: that coerces the sampled
        ids to one fixed width for every row, and a speculative step commits a
        width that differs per row. ``logprobs`` carries one row per published
        token, located per request by its ``cu_num_generated_tokens``.
        """
        return ModelRunnerOutput(
            req_ids=list(row_req_ids),
            sampled_token_ids=[list(prefix) for prefix in prefixes],
            logprobs=logprobs,
            prompt_logprobs_dict=dict.fromkeys(row_req_ids, None),
            pooler_output=[],
        )

    def _apply_committed_spec_tokens_to_state(
        self,
        row_req_ids: list[str],
        committed: torch.Tensor,
        counts: torch.Tensor,
        *,
        skip_req_ids: set[str] | None = None,
    ) -> dict[str, list[int]]:
        """Commit each row's accepted prefix and record its count.

        Separate from ``_apply_sampled_tokens_to_state`` rather than widening
        it. That function commits one fixed width for every row of every step
        of every model, twice over in two code paths, and a speculative step
        commits a length that differs per row. Sharing it would put a variable
        width through the one path that every non-speculating model depends on.

        Returns the committed ids per request, which the proposer needs and
        which become the step's output.
        """
        max_model_len = self.model_config.max_model_len
        committed_np = committed.numpy()
        skipped = set(skip_req_ids or ())
        committed_by_req: dict[str, list[int]] = {}
        for row, req_id in enumerate(row_req_ids):
            if req_id in skipped:
                # A forced prefix-cache reset already accounted for this frame.
                # Writing it would replay tokens the scheduler has discarded,
                # and proposing from it would draft a continuation of them.
                continue
            count = int(counts[row])
            block = [int(token) for token in committed_np[row, :count]]
            batch_row = self.input_batch.req_id_to_index.get(req_id)
            if batch_row is not None:
                start = int(self.input_batch.num_tokens[batch_row])
                end = min(start + len(block), max_model_len)
                block = block[: end - start]
                self.input_batch.token_ids_cpu[batch_row, start:end] = block
                self.input_batch.num_tokens[batch_row] = end
            # Exactly one extend: ``InputBatch.add_request`` stores the
            # request's own output list in ``req_output_token_ids``, so the two
            # are the same object while the request holds a row and extending
            # both would commit every token twice.
            req_state = self.requests.get(req_id)
            if batch_row is not None:
                output_token_ids = self.input_batch.req_output_token_ids[batch_row]
                if output_token_ids is None:
                    raise RuntimeError(
                        f"request {req_id} holds row {batch_row} of the "
                        "persistent batch but that row has no output token "
                        f"list, so its {len(block)} committed token(s) have "
                        "nowhere to go"
                    )
                output_token_ids.extend(block)
            elif req_state is not None:
                req_state.output_token_ids.extend(block)
            if batch_row is None and req_id not in self._req_state_slot:
                # Explicit preemption releases the request's model state slot.
                # The tokens remain valid for replay, but the accepted count
                # would select candidate state the model no longer holds.
                continue
            # The count the next verify reads, which is what selects the
            # candidate state this step left the model holding. Length-capped
            # rows record what they actually committed, never the full count.
            self._req_accepted_counts[req_id] = max(len(block), 1)
            committed_by_req[req_id] = block
        return committed_by_req

    def _finish_front_packed_sync(
        self,
        grammar_output: GrammarOutput | None,
        *,
        fwd: _SyncForward | None,
        kv_out: KVConnectorOutput | None = None,
    ) -> ModelRunnerOutput | AsyncTTModelRunnerOutput:
        deferred = bool(fwd is not None and fwd.model_input.defer_device_sampling)
        try:
            output = TTModelRunner._finish_front_packed_sync_impl(
                self,
                grammar_output,
                fwd=fwd,
            )
        except Exception:
            if deferred:
                self._poison_device_grammar()
            raise
        if kv_out is not None:
            output.kv_connector_output = kv_out
        return output

    def _finish_front_packed_sync_impl(
        self, grammar_output: GrammarOutput | None, *, fwd: _SyncForward | None
    ) -> ModelRunnerOutput | AsyncTTModelRunnerOutput:
        """Sample a front-packed forward, optionally deferring token readback.

        A synchronous lane verify lands here too: the speculative tail below
        reads its rows through ``TTModelInput.live_rows`` and assumes nothing
        front-packed, and it returns before the front-packed sampling does.
        """
        if fwd is None:
            return self.apply_and_build_runner_output(
                torch.tensor([], dtype=torch.int32), None
            )
        fwd = replace(
            fwd,
            model_input=self._apply_grammar_to_input(fwd.model_input, grammar_output),
        )
        if fwd.model_input.spec_mode is not None:
            if fwd.model_input.defer_device_sampling:
                fwd = self._sample_token_masked_verify(fwd)
            return self._finish_spec_decode(fwd)

        if (
            getattr(fwd.model_input, "defer_device_sampling", False)
            and self.async_decode_scheduling
        ):
            if fwd.decode_submission is None:
                raise RuntimeError("deferred decode is missing its device submission")

            return self.async_decode.complete_deferred_device_sampling(
                fwd.decode_submission, fwd.model_input, async_read=True
            )

        sampled_token_ids_per_dp, logprobs_per_dp = self._sample_sync_forward(fwd)
        sampled_token_ids = sampled_token_ids_per_dp[0]
        logprobs_tensors = logprobs_per_dp[0] if logprobs_per_dp else None
        logprobs = logprobs_tensors.tolists() if logprobs_tensors else None

        row_req_ids = fwd.model_input.row_req_ids

        assert row_req_ids is not None

        is_prefill = not fwd.is_decode and fwd.model_input.prompt_lens is not None

        if is_prefill:
            intermediate_mask = fwd.model_input.intermediate_prefill_mask

            assert intermediate_mask is not None
            if intermediate_mask.any():
                return self._build_chunked_prefill_output(
                    req_ids=row_req_ids,
                    sampled_token_ids=sampled_token_ids,
                    logprobs=logprobs,
                    intermediate_mask=intermediate_mask.numpy(),
                    defer_state_apply=TTModelRunner._uses_async_scheduler(self),
                )

        if TTModelRunner._uses_async_scheduler(self):
            return self.defer_state_apply_and_build_runner_output(
                sampled_token_ids,
                logprobs,
                req_ids=(
                    row_req_ids
                    if is_prefill
                    else list(self.input_batch.req_ids[: self.input_batch.num_reqs])
                ),
            )
        # Stage-output models run only here: they cannot declare async decode, so
        # their scheduling is never async.
        output = self.apply_and_build_runner_output(
            sampled_token_ids,
            logprobs,
            # Only a prefill build can filter rows. Decode rows are the front-packed
            # batch rows, so it keeps the vectorized state write.
            req_ids=row_req_ids if is_prefill else None,
            stage_outputs=(
                fwd.decode_submission.stage_outputs
                if fwd.decode_submission is not None
                else None
            ),
        )
        if not is_prefill and self._num_speculative_tokens:
            self.propose_after_plain_step(
                fwd.model_input, sampled_token_ids, row_req_ids
            )
        return output

    def _build_chunked_prefill_output(
        self,
        req_ids: list[str],
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None,
        intermediate_mask: np.ndarray,
        defer_state_apply: bool = False,
    ) -> ModelRunnerOutput:
        """Build a prefill output with intermediate rows suppressed.

        A request mid-prompt gets ``[]`` so the engine advances its computed
        tokens without appending output. Only final rows emit a token and reach
        runner state.
        """
        assert self._output_tokens_per_step == 1, (
            "Chunked-prefill output suppression assumes one sampled token per "
            "request; block-output models must disable chunked prefill"
        )
        emit_mask = np.asarray(
            [not bool(intermediate_mask[i]) for i in range(len(req_ids))],
            dtype=bool,
        )
        final_idx_np = np.where(emit_mask)[0]
        final_tokens = None
        final_req_ids: list[str] = []
        if final_idx_np.shape[0] > 0:
            final_idx_tensor = torch.from_numpy(final_idx_np.astype(np.int64))
            final_tokens = sampled_token_ids[final_idx_tensor]
            final_req_ids = [req_ids[int(i)] for i in final_idx_np]
            if not defer_state_apply:
                self._apply_sampled_tokens_to_state(final_tokens, req_ids=final_req_ids)

        num_reqs = len(req_ids)
        sampled_token_ids_np = sampled_token_ids.view(num_reqs).numpy()
        if sampled_token_ids_np.dtype != np.int32:
            sampled_token_ids_np = sampled_token_ids_np.astype(np.int32, copy=False)
        sampled_token_id_lists = [
            [int(sampled_token_ids_np[i])] if emit_mask[i] else []
            for i in range(num_reqs)
        ]

        runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_id_lists,
            logprobs=logprobs,
            prompt_logprobs_dict=dict.fromkeys(req_ids, None),
            pooler_output=[],
        )
        if defer_state_apply and final_tokens is not None:
            self._enqueue_deferred_state_apply(
                final_tokens, final_req_ids, runner_output
            )
        return runner_output

    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncTTModelRunnerOutput | None:
        """Sample the forward deferred by a preceding ``execute_model``.

        Pops the oldest pending forward (FIFO, matching the engine's
        oldest-first finalization), applies the now-ready grammar bitmask, and
        produces its output (or an async wrapper for overlapped decode). The
        engine calls this exactly once per ``execute_model`` that returned
        ``None``.

        If the preceding ``execute_model`` failed it enqueued no pending
        forward, so return ``None`` instead of raising ``IndexError`` on an
        empty deque. The engine treats ``None`` here as "the original
        execute_model failed" and re-raises that real exception (see
        ``EngineCore``'s ``if model_output is None`` path), so the true cause
        surfaces instead of being masked by the empty-popleft error.
        """
        TTModelRunner._raise_if_device_grammar_poisoned(self)
        if not self._pending_samples:
            return None
        finish = self._pending_samples.popleft()
        return finish(grammar_output)

    def check_perform_device_sampling(
        self,
        is_decode: bool,
        has_structured_outputs: bool,
        *,
        sampling_rows: list[int] | None = None,
        token_masks: bool = False,
        spec_verify: bool = False,
        spec_penalties: bool = False,
    ) -> bool:
        """Return whether this step's rows can be sampled on device.

        Structured outputs use the device only for decode. Async scheduling
        keeps the single traced logits buffer safe: the engine samples each
        forward before submitting the next. Stable device-sampled continuations
        can overlap readback; transitions requiring host state drain first.

        ``token_masks`` asks for a verify that carries a device token mask
        (``_decode_mask_sampled``): ``allowed_token_ids``, ``bad_words`` and
        ``min_tokens`` then do not keep the step on the host, because the mask
        applies them. The caller passes ``has_structured_outputs=False`` for
        the same reason.

        ``spec_verify`` asks for the decision of an ``argmax_ids`` verify:
        when the verify's payload serves every logprobs request among the
        rows (``_spec_payload_serves``), the device-logprobs rules, which
        describe the device sampler's own logprobs, do not apply; on a model
        declaring ``supports_spec_device_top_p``, on a launch whose plan offers
        no ``fused_sample``, a sampled row with top-k off and ``top_p`` below 1
        does not exceed ``max_device_top_k``.

        ``spec_penalties``: a decode step of a speculating launch whose model
        declares ``supports_spec_device_penalties``
        (``_decode_device_sampled``, ``_decode_mask_sampled``); the model
        applies the step's penalties itself, so they do not need
        ``supports_device_penalties``.
        """
        want_device_sampling = self.sample_on_device_mode == "all" or (
            self.sample_on_device_mode == "decode_only" and is_decode
        )
        if not want_device_sampling:
            return False

        # The loaded model can narrow the class capability when its mesh has
        # no device sampler, even if platform setup admitted this mode.
        if not self.model.model_capabilities.get("supports_sample_on_device", True):
            return False

        # Calculate number of devices per DP rank
        num_devices = self.num_devices // self.tt_data_parallel_size

        # Always host-only sampling params: min_p, bad_words, logit_bias,
        # allowed_token_ids, min_tokens require host sampling.
        input_batch = self.input_batch
        # Logprobs of the rows this forward samples. A lane prefill submits
        # only some of the resident requests; one it leaves out produces no
        # token here, so its logprobs request must not move the step to host.
        max_lp = (
            input_batch.max_num_logprobs
            if sampling_rows is None
            else input_batch.max_num_logprobs_for_rows(sampling_rows)
        )
        max_top_k = self.model.model_capabilities.get("max_device_top_k")
        if max_top_k is not None or self.seeded_sampling_policy == "host":
            sampling = input_batch.sampling
            # Prefill can submit only a subset of the resident lane requests.
            # An unscheduled decode request must not change its sampling route.
            # Steady decode omits the selection because it submits all occupants.
            rows = (
                list(input_batch.req_id_to_index.values())
                if sampling_rows is None
                else sampling_rows
            )
            # One forward has one sampler. Under the explicit host policy,
            # every submitted seeded request keeps host RNG ownership through
            # prefill and decode, including when its companions change.
            if (
                self.seeded_sampling_policy == "host"
                and (sampling.seed[rows] != SEED_NONE_SENTINEL).any()
            ):
                return False
        if max_top_k is not None:
            temperature = sampling.temperature[rows]
            top_k = sampling.top_k[rows]
            needs_unbounded_or_larger_k = (temperature != 0) & (
                (top_k < 1) | (top_k > max_top_k)
            )
            # A fused_sample verify, which a plan offering it asks for in
            # place of argmax_ids, carries no top-p certificate.
            if (
                spec_verify
                and _declares(self, SUPPORTS_SPEC_DEVICE_TOP_P)
                and ACCEPT_MODE_FUSED_SAMPLE
                not in getattr(self, "_spec_accept_modes", ())
            ):
                top_k_off = (top_k < 1) | (top_k >= self.vocab_size)
                needs_unbounded_or_larger_k &= ~(top_k_off & (sampling.top_p[rows] < 1))
            # A model with the exact full-vocabulary device sampler takes
            # unbounded rows too, when the whole batch fits that path.
            if needs_unbounded_or_larger_k.any() and not (
                self.model.model_capabilities.get(
                    "supports_device_full_vocab_sampling", False
                )
                and full_vocab_device_batch(
                    temperature,
                    top_k,
                    sampling.top_p[rows],
                    sampling.seed[rows],
                    self.vocab_size,
                    has_logprobs=max_lp is not None,
                )
            ):
                return False
        if (
            not input_batch.no_penalties
            and not spec_penalties
            and not self.model.model_capabilities.get("supports_device_penalties", True)
        ):
            return False
        has_always_host_only_sampling_params = (
            (
                not token_masks
                and (
                    not input_batch.no_allowed_token_ids  # allowed_token_ids set
                    or input_batch.sampling.bad_words_token_ids  # bad_words set
                )
            )
            # logprob_token_ids: the device sampler returns no full-vocab logprobs
            or input_batch.sampling.logprob_token_ids
            # min_p, logit_bias, custom logits processors, min_tokens (unless
            # the token mask carries it)
            or (
                input_batch.sampling.has_active_logitsprocs(include_min_tokens=False)
                if token_masks
                else input_batch.sampling.has_active_logitsprocs()
            )
        )
        if has_always_host_only_sampling_params:
            return False

        # Prefill stays on host so its first token is grammar-safe.
        if has_structured_outputs and (
            not is_decode or not self.supports_device_grammar
        ):
            return False

        # Logprobs on device require multi-device setups (num_devices in {8,32}).
        # On single device, all logprobs require host sampling.
        # https://github.com/tenstorrent/tt-metal/issues/34077
        #
        # Top-K logprobs (max_lp > 0) are only supported on device by models
        # that set use_topk_logprobs=True (e.g. gpt-oss-120b), which return
        # top-32 logprobs as a (logprobs, indices) tuple. Other models only
        # return the sampled token's logprob, so max_lp > 0 falls back to
        # host sampling to compute full top-N from logits.
        if has_structured_outputs and max_lp is not None:
            # Grammar-aware device logprob parity is not part of the initial
            # contract. Keep the host path rather than publish incomplete
            # or force-argmax placeholder metadata.
            return False
        if (
            max_lp is not None
            and spec_verify
            and self._spec_verify_serves_logprobs(sampling_rows)
        ):
            return True
        if max_lp is not None:
            if num_devices not in (8, 32):
                return False
            if max_lp > 0 and not self.supports_topk_logprobs:
                return False

        return True

    def _spec_verify_serves_logprobs(self, rows: list[int] | None) -> bool:
        """Whether an ``argmax_ids`` verify's payload serves every logprobs
        request among the persistent batch's ``rows`` (all rows for
        ``None``), on a model declaring ``supports_spec_device_logprobs``."""
        if not self._declares_spec_device_logprobs():
            return False
        batch = self.input_batch
        if rows is None:
            rows = list(batch.req_id_to_index.values())
        asking = [
            batch.req_ids[row]
            for row in rows
            if int(batch.sampling.num_logprobs[row]) >= 0
        ]
        return all(
            self._spec_payload_serves(req_id)
            for req_id in asking
            if req_id is not None and req_id in self.requests
        )

    def submit_prefill(
        self,
        model_input: TTModelInput,
        batch_size_per_dp: list[int],
    ) -> Any:
        """Submit a prefill step and return the raw TT output.

        Launches TT prefill and returns the raw TT output used by the
        synchronous extraction path.
        """
        kwargs = {
            "tokens": model_input.input_tokens,
            "page_table": model_input.block_tables,
            "kv_cache": self.kv_caches,
            "enable_trace": self.trace_mode in ["all"],
            "prompt_lens": model_input.prompt_lens,
            "start_pos": model_input.input_positions,
        }
        # Hybrid attention models route per-layer block tables; the
        # runner already expanded ``block_tables_per_group`` into a
        # per-layer list at submission time when the kv_cache_config has
        # multiple groups. Legacy/uniform models leave it as ``None``
        # and never see the kwarg.
        if model_input.block_tables_per_layer is not None:
            kwargs["page_tables_per_layer"] = model_input.block_tables_per_layer
        if model_input.mamba_state is not None:
            kwargs["mamba_state"] = model_input.mamba_state
        kwargs.update(model_input.multi_modal_kwargs)
        if model_input.stage_inputs is not None:
            kwargs["stage_inputs"] = model_input.stage_inputs
        if model_input.perform_device_sampling:
            sampling_params = model_input.tt_sampling_params
            sampling_param_dict = {
                field.name: (
                    getattr(sampling_params, field.name).tolist()
                    if getattr(sampling_params, field.name) is not None
                    else None
                )
                for field in fields(sampling_params)
            }
            sampling_param_dict["seed"] = [
                None if s == SEED_NONE_SENTINEL else s
                for s in sampling_param_dict["seed"]
            ]
            kwargs["sampling_params"] = TTSamplingParams(**sampling_param_dict)
        # The slots go to the model whenever the build supplied them: a stateful
        # model's ``range(N)`` default clobbers live state, DP=1 included.
        empty_slots = model_input.prefill_empty_slots
        if empty_slots is None and len(batch_size_per_dp) > 1:
            # TODO: the model should only require DP ranks, but passing
            # "global" user ids instead for backwards compatibility.
            stride = self.tt_per_lane_max_num_seqs
            empty_slots = []
            for dp_rank, sz in enumerate(batch_size_per_dp):
                for i in range(int(sz)):
                    empty_slots.append(dp_rank * stride + i)
        if empty_slots is not None:
            kwargs["empty_slots"] = list(empty_slots)
        if model_input.prefill_next_token_ids is not None:
            kwargs["next_token_ids"] = model_input.prefill_next_token_ids

        if self.request_specific_rope:
            tt_out, rope_deltas = self.model.prefill_forward(**kwargs)
            # Store rope_deltas for each prefilled request
            for i, req_id in enumerate(self.input_batch.req_ids):
                self.requests[req_id].mrope_position_delta = rope_deltas[i].item()
            self.async_decode.note_prefill_submitted()
            return tt_out
        tt_out = self.model.prefill_forward(**kwargs)
        self.async_decode.note_prefill_submitted()
        return tt_out

    def _forward_with_model_input(
        self,
        model_input: TTModelInput,
    ) -> _SyncForward | None:
        """Run the synchronous device forward for a prebuilt model input.

        Submits prefill or decode and finalizes the device read, but does not
        sample. Returns the materialized forward state, or ``None`` when the
        batch is empty (no rows to sample).
        """
        is_decode = model_input.prompt_lens is None

        batch_size_per_dp = model_input.unpadded_batch_size
        if not isinstance(batch_size_per_dp, list):
            batch_size_per_dp = [batch_size_per_dp]
        if not any(bs > 0 for bs in batch_size_per_dp):
            return None

        sampling_params = model_input.tt_sampling_params
        perform_device_sampling = model_input.perform_device_sampling
        tt_log_probs = None
        decode_submission = None

        # Execute model
        spec_hidden = None
        if not is_decode:
            tt_out = self.submit_prefill(model_input, batch_size_per_dp)
            # Prefill returns the raw model output: an optional
            # ``(tokens/logits, logprobs)`` tuple when device sampling ran.
            # Unpack it here. The decode branch below is already unpacked by
            # ``finalize_decode``, so re-running this would double-unpack and
            # assert on an already-extracted tensor.
            assert isinstance(sampling_params.enable_log_probs, torch.Tensor)
            if perform_device_sampling and sampling_params.enable_log_probs.any():
                assert isinstance(tt_out, tuple) and len(tt_out) == 2
                tt_out, tt_log_probs = tt_out
            elif isinstance(tt_out, tuple):
                tt_out, _ = tt_out
        else:
            decode_submission = self.async_decode.submit_decode(
                model_input, read_from_device=False, async_read=False
            )
            if model_input.defer_device_sampling:
                tt_out = decode_submission.tt_out
            else:
                finalized = self.async_decode.finalize_decode(decode_submission)
                assert finalized is not None
                # ``finalize_decode`` already unpacked ``(tt_out, tt_log_probs)``.
                tt_out = finalized.tt_out
                tt_log_probs = finalized.tt_log_probs
            batch_size_per_dp = decode_submission.batch_size_per_dp
            sampling_params = decode_submission.sampling_params
            perform_device_sampling = decode_submission.perform_device_sampling
            spec_hidden = decode_submission.spec_hidden

        return _SyncForward(
            tt_out=tt_out,
            tt_log_probs=tt_log_probs,
            sampling_params=sampling_params,
            model_input=model_input,
            batch_size_per_dp=batch_size_per_dp,
            perform_device_sampling=perform_device_sampling,
            is_decode=is_decode,
            decode_submission=decode_submission,
            spec_hidden=spec_hidden,
        )

    def _sample_sync_forward(
        self, fwd: _SyncForward
    ) -> tuple[list[torch.Tensor], list[LogprobsTensors | None]]:
        """Sample a forward produced by ``_forward_with_model_input``."""
        if getattr(fwd.model_input, "defer_device_sampling", False):
            if fwd.decode_submission is None:
                raise RuntimeError("deferred decode is missing its device submission")
            finalized = self.async_decode.complete_deferred_device_sampling(
                fwd.decode_submission,
                fwd.model_input,
            )
            fwd = replace(
                fwd,
                tt_out=finalized.tt_out,
                tt_log_probs=finalized.tt_log_probs,
                model_input=replace(
                    fwd.model_input,
                    grammar_bitmask=[None],
                    defer_device_sampling=False,
                ),
            )
        return self._get_output_tokens(
            tt_out=fwd.tt_out,
            tt_log_probs=fwd.tt_log_probs,
            sampling_params=fwd.sampling_params,
            model_input=fwd.model_input,
            batch_size_per_dp=fwd.batch_size_per_dp,
            perform_device_sampling=fwd.perform_device_sampling,
            is_decode=fwd.is_decode,
        )

    def _get_output_tokens(
        self,
        tt_out: torch.Tensor,
        tt_log_probs: torch.Tensor | None,
        sampling_params: TTSamplingParams,
        model_input: TTModelInput,
        batch_size_per_dp: list[int],
        perform_device_sampling: bool,
        is_decode: bool,
    ) -> tuple[list[torch.Tensor], list[LogprobsTensors | None]]:
        """Return sampled tokens per DP rank using concatenated model
        outputs, plus optional logprobs per DP rank.

        If perform_device_sampling is True, tokens are already sampled on
        device. Otherwise, sample on host using host_sampler.

        Args:
            tt_out: Model output (logits or tokens depending on sampling mode)
            tt_log_probs: Optional logprobs from device sampling

        Returns:
            Tuple of (sampled_token_ids_per_dp, logprobs_per_dp).
            Each element in logprobs_per_dp is None if logprobs were not
            requested for that DP rank.
        """
        sampled_token_ids_per_dp: list[torch.Tensor] = []
        logprobs_per_dp: list[LogprobsTensors | None] = []

        start = 0
        for dp_rank, sz in enumerate(batch_size_per_dp):
            if sz <= 0:
                sampled_token_ids_per_dp.append(
                    torch.empty((0, self._output_tokens_per_step), dtype=torch.int32)
                )
                logprobs_per_dp.append(None)
                if is_decode:
                    # Fixed stride segments per DP rank for decode
                    start += self.tt_per_lane_max_num_seqs
                continue

            # Active requests are packed at the front of each rank's segment,
            # so this rank's rows are the contiguous ``[start, start + sz)``
            # range.
            rows = torch.arange(start, start + sz, dtype=torch.long)

            def _take(tensor: torch.Tensor, _rows: torch.Tensor = rows) -> torch.Tensor:
                return tensor[_rows]

            # An adaptive block model's PREFILL emits one plain host-sampled
            # anchor token (its blocks come only from solo decode steps); any
            # other host-sampled block step cannot construct the canvas.
            if (
                not perform_device_sampling
                and self._is_block_output_model
                and not (self._is_adaptive_block_output and not is_decode)
            ):
                raise ValueError(
                    "Block-output step fell back to host sampling; "
                    "host sampling cannot construct a multi-token canvas"
                )

            if (
                not is_decode
                and model_input.intermediate_prefill_mask is not None
                and bool(model_input.intermediate_prefill_mask[rows].all())
            ):
                # Every row is mid-prompt; there is nothing to sample and the
                # placeholders are dropped when the output is built.
                assert self._output_tokens_per_step == 1, (
                    "Intermediate-prefill suppression assumes one sampled token "
                    "per request"
                )
                next_token_ids = torch.zeros(sz, dtype=torch.int32)
                logprobs_per_dp.append(None)
            elif not perform_device_sampling:
                self._check_host_logits(
                    tt_out,
                    rows_needed=start + sz,
                    live_rows=sz,
                    where="decode" if is_decode else "prefill",
                )
                logits = tt_out[rows, -1, :]

                grammar_bitmask = model_input.grammar_bitmask[dp_rank]

                if grammar_bitmask is not None:
                    # match shape of logits, which are now unpadded on batch dim
                    grammar_bitmask = grammar_bitmask[:sz, :]
                    self.apply_grammar_bitmask(logits, grammar_bitmask)

                # Extract sampling params for this DP rank from concatenated
                # tensors.
                assert isinstance(sampling_params.temperature, torch.Tensor)
                assert isinstance(sampling_params.top_k, torch.Tensor)
                assert isinstance(sampling_params.top_p, torch.Tensor)
                assert isinstance(sampling_params.presence_penalty, torch.Tensor)
                assert isinstance(sampling_params.frequency_penalty, torch.Tensor)
                assert isinstance(sampling_params.repetition_penalty, torch.Tensor)
                assert isinstance(sampling_params.seed, torch.Tensor)
                temperature = _take(sampling_params.temperature)
                top_k = _take(sampling_params.top_k)
                top_p = _take(sampling_params.top_p)
                top_k, top_p = drop_unbounded_top_k_top_p(top_k, top_p, self.vocab_size)
                presence_penalty = _take(sampling_params.presence_penalty)
                frequency_penalty = _take(sampling_params.frequency_penalty)
                repetition_penalty = _take(sampling_params.repetition_penalty)

                # Determine if all greedy (temperature == 0.0) or all random
                all_greedy = (temperature == 0.0).all().item()
                all_random = (temperature != 0.0).all().item()

                generators = model_input.generators_list[dp_rank]

                # Determine if penalties are needed
                no_penalties = (
                    (presence_penalty == 0.0).all().item()
                    and (frequency_penalty == 0.0).all().item()
                    and (repetition_penalty == 1.0).all().item()
                )

                # Output history as list[list[int]] (filter TT -1 padding).
                output_token_ids: list[list[int]] = []
                if is_decode and model_input.output_tokens is not None:
                    output_token_ids = penalty_history(_take(model_input.output_tokens))
                else:
                    output_token_ids = [[] for _ in range(sz)]

                # Prompt tokens for penalties: must be int64 and padded with a
                # valid index (vocab_size), not TT's -1 sentinel.
                prompt_token_ids: torch.Tensor | None = None
                if not no_penalties:
                    if is_decode and model_input.prompt_tokens is not None:
                        prompt_token_ids = penalty_prompt_ids(
                            _take(model_input.prompt_tokens), self.vocab_size
                        )
                    elif not is_decode:
                        prompt_token_ids = model_input.input_tokens[
                            start : start + sz
                        ].to(torch.int64)
                        assert model_input.prompt_lens is not None
                        prompt_lens_t = torch.as_tensor(
                            model_input.prompt_lens[start : start + sz],
                            dtype=torch.int64,
                        )
                        positions = torch.arange(
                            prompt_token_ids.shape[1],
                        ).unsqueeze(0)
                        pad_mask = positions >= prompt_lens_t.unsqueeze(1)
                        prompt_token_ids = prompt_token_ids.masked_fill(
                            pad_mask, self.vocab_size
                        )

                # Get host-only sampling params from model_input
                # (per-rank lists).
                # These are populated for both DP and non-DP cases.
                rank_max_num_logprobs = model_input.max_num_logprobs[dp_rank]
                allowed_token_ids_mask = model_input.allowed_token_ids_mask_list[  # noqa: E501
                    dp_rank
                ]
                if allowed_token_ids_mask is not None:
                    # Slice to actual batch size for this rank
                    allowed_token_ids_mask = allowed_token_ids_mask[:sz]

                bad_words_token_ids = model_input.bad_words_token_ids_list[dp_rank]
                logprob_token_ids = (
                    model_input.logprob_token_ids_list[dp_rank]
                    if model_input.logprob_token_ids_list is not None
                    else None
                )

                logitsprocs = model_input.logitsprocs_list[dp_rank]
                if logitsprocs is None:
                    logitsprocs = LogitsProcessors()

                # The output drops the tokens of intermediate prefill chunks.
                committed_rows = list(range(sz))
                if not is_decode and model_input.intermediate_prefill_mask is not None:
                    intermediate = model_input.intermediate_prefill_mask[rows].tolist()
                    committed_rows = [
                        row for row, skip in enumerate(intermediate) if not skip
                    ]

                # Create SamplingMetadata for this DP rank
                sampling_metadata = SamplingMetadata(
                    temperature=temperature if not all_greedy else None,
                    all_greedy=all_greedy,
                    all_random=all_random,
                    top_p=top_p,
                    top_k=top_k,
                    generators=generators,
                    max_num_logprobs=rank_max_num_logprobs,
                    logprob_token_ids=logprob_token_ids or None,
                    no_penalties=no_penalties,
                    prompt_token_ids=prompt_token_ids,
                    frequency_penalties=frequency_penalty,
                    presence_penalties=presence_penalty,
                    repetition_penalties=repetition_penalty,
                    output_token_ids=output_token_ids,
                    allowed_token_ids_mask=allowed_token_ids_mask,
                    bad_words_token_ids=bad_words_token_ids,
                    logitsprocs=logitsprocs,
                    committed_rows=committed_rows,
                )

                sampler_output = self.host_sampler(
                    logits=logits,
                    sampling_metadata=sampling_metadata,
                )
                next_token_ids = sampler_output.sampled_token_ids
                # Capture logprobs for this DP rank
                logprobs_per_dp.append(sampler_output.logprobs_tensors)
            else:  # sample on device
                assert model_input.grammar_bitmask[dp_rank] is None, (
                    "grammar bitmask is set but device sampling can't apply it"
                )

                output_shape = tuple(tt_out.shape)
                if not output_shape or output_shape[0] < start + sz:
                    raise ValueError(
                        f"TT device-sampled {'decode' if is_decode else 'prefill'} "
                        f"output has shape={output_shape}, but DP segment {dp_rank} "
                        f"requires rows [{start}, {start + sz}); "
                        f"batch_size_per_dp={batch_size_per_dp}, "
                        "submitted_request_ids="
                        f"{getattr(model_input, 'row_req_ids', None)}"
                    )

                next_token_ids = _take(tt_out).reshape(sz, -1)
                allowed_widths = (
                    (1, self._output_tokens_per_step)
                    if self._is_adaptive_block_output
                    else (self._output_tokens_per_step,)
                )
                if next_token_ids.shape[1] not in allowed_widths:
                    raise ValueError(
                        "Model output width violates output_tokens_per_step: "
                        f"{next_token_ids.shape[1]} not in {allowed_widths}"
                    )
                rank_max_num_logprobs = model_input.max_num_logprobs[dp_rank]
                # Extract logprobs if available from device sampling
                # Always tensors - turned into lists only when passing to model
                assert isinstance(sampling_params.enable_log_probs, torch.Tensor)
                rank_enable_lp = _take(sampling_params.enable_log_probs)
                if rank_enable_lp.any():
                    # Sanity check for if we correctly detect
                    # when logprobs are supported.
                    if next_token_ids.shape[1] != 1:
                        raise ValueError(
                            "Device logprobs support one output token per step; "
                            "block-output requests must reject logprobs"
                        )
                    if tt_log_probs is None:
                        raise ValueError(
                            "Model did not return device logprobs for a request "
                            "that enabled them"
                        )
                    logprobs_per_dp.append(
                        build_device_logprobs(
                            logprobs=tt_log_probs,
                            sampled_token_ids=next_token_ids.reshape(sz),
                            rows=rows,
                            max_num_logprobs=rank_max_num_logprobs or 0,
                        )
                    )
                else:
                    logprobs_per_dp.append(None)

            sampled_token_ids_per_dp.append(next_token_ids.reshape(sz, -1))

            if is_decode:
                # Fixed stride segments per DP rank for decode
                start += self.tt_per_lane_max_num_seqs
            else:
                # Prefill packed contiguously
                start += sz

        return sampled_token_ids_per_dp, logprobs_per_dp

    def _check_host_logits(
        self,
        tt_out: torch.Tensor,
        *,
        rows_needed: int,
        live_rows: int,
        where: str,
    ) -> None:
        """Refuse model logits the host sampler would read without noticing.

        Host sampling indexes rows into the first dimension and token ids into
        the last, and both succeed on any tensor that is merely large enough.
        A model that returns one row of a wide vocabulary reshaped into many
        narrow rows is therefore sampled with no error at all: the argmax runs
        over whichever slice of the vocabulary the narrow width covers, and the
        request answers with tokens that were never compared against the rest
        of the vocabulary. Mapping a device output onto ``[rows, 1, vocab]`` is
        the model adapter's work, so the plugin refuses what it cannot sample
        rather than adapting to it.

        ``rows_needed`` is the highest row the step reads plus one, which for a
        decode over a padded slot batch exceeds ``live_rows``.
        """
        width = int(tt_out.shape[-1])
        rows = int(tt_out.shape[0])
        if width == self.vocab_size and rows >= rows_needed:
            return
        seen = (
            f"TT model {type(self.model).__name__} returned {where} logits of "
            f"shape {tuple(tt_out.shape)} for {live_rows} live row(s)"
        )
        hint = (
            "The model adapter returned malformed logits; reshaping a device "
            "output into [rows, 1, vocab] belongs to the adapter, not to the "
            "plugin."
        )
        if width != self.vocab_size:
            raise ValueError(
                f"{seen}: its last dimension is {width}, but the vocabulary is "
                f"{self.vocab_size} wide. {hint}"
            )
        raise ValueError(
            f"{seen}: it holds {rows} rows, fewer than the {rows_needed} rows "
            f"the step reads (vocabulary {self.vocab_size}). {hint}"
        )

    def apply_grammar_bitmask(
        self, logits: torch.Tensor, grammar_bitmask: torch.Tensor
    ) -> None:
        """Apply structured output grammar constraints to logits in-place"""
        # The grammar bitmask is compressed as packed int32 values
        # where each bit represents one token. We need to unpack it
        # like the TPU model runner does.
        # Ones in the compressed bitmask represent tokens that are allowed.

        # TODO this is likely a quite inefficient way of doing it on host.

        # grammar_bitmask: (batch_size, bitmask_size)
        # logits: (batch_size, vocab_size)
        unpacked_bitmask = (
            torch.bitwise_right_shift(
                grammar_bitmask[:, :, None],
                self.structured_output_arange[None, None, :],
            )
            & 1
        ) == 0
        unpacked_bitmask = unpacked_bitmask.reshape(grammar_bitmask.shape[0], -1)[
            :, : logits.shape[-1]
        ]
        logits.masked_fill_(unpacked_bitmask, -float("inf"))

    def _build_runner_output(
        self,
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None = None,
        req_ids: list[str] | None = None,
        stage_outputs: dict[str, TTStageFrame] | None = None,
    ) -> ModelRunnerOutput:
        num_reqs = len(req_ids) if req_ids is not None else self.input_batch.num_reqs
        output_req_ids = (
            list(req_ids)
            if req_ids is not None
            else list(self.input_batch.req_ids[:num_reqs])
        )
        sampled_token_ids = _coerce_output_block(
            sampled_token_ids, num_reqs, self._tt_committed_width(sampled_token_ids)
        )

        sampled_token_ids_np = sampled_token_ids.numpy()
        if sampled_token_ids_np.dtype != np.int32:
            sampled_token_ids_np = sampled_token_ids_np.astype(np.int32, copy=False)

        prompt_logprobs_dict: dict[str, LogprobsTensors | None] = dict.fromkeys(
            (output_req_ids[i] for i in range(num_reqs)), None
        )
        sampled_token_id_lists = [
            [int(token_id) for token_id in row] for row in sampled_token_ids_np.tolist()
        ]

        output = ModelRunnerOutput(
            req_ids=output_req_ids,
            sampled_token_ids=sampled_token_id_lists,
            logprobs=logprobs,
            prompt_logprobs_dict=prompt_logprobs_dict,
            pooler_output=[],
        )
        set_tt_stage_outputs(output, stage_outputs)
        return output

    def _apply_sampled_tokens_to_state(
        self,
        sampled_token_ids: torch.Tensor,
        req_ids: list[str] | None = None,
        skip_req_ids: set[str] | None = None,
    ) -> None:
        # A deferred async step resolves its write row live from
        # ``req_id_to_index`` (below), not from the row it was submitted at. A
        # resume between submit and apply can move the request to another row;
        # lane mode, for example, re-places a resumed request wherever the
        # coordinator's free list sends it. The live row is still the right
        # target, because ``InputBatch.add_request`` re-derives ``num_tokens``
        # from the request state when it places the request. ``skip_req_ids``
        # (finished requests, forced-reset frames, and requests rebuilt since
        # the step was submitted) is checked before any row is resolved.
        use_captured_req_ids = req_ids is not None
        num_reqs = len(req_ids) if req_ids is not None else self.input_batch.num_reqs
        num_out_tokens = self._tt_committed_width(sampled_token_ids)
        sampled_token_ids = _coerce_output_block(
            sampled_token_ids, num_reqs, num_out_tokens
        )

        sampled_token_ids_np = sampled_token_ids.numpy()
        if sampled_token_ids_np.dtype != np.int32:
            sampled_token_ids_np = sampled_token_ids_np.astype(np.int32, copy=False)

        max_model_len = self.model_config.max_model_len

        if not use_captured_req_ids:
            rows = np.arange(num_reqs)
            start_idxs = self.input_batch.num_tokens[rows]
            end_idxs = start_idxs + num_out_tokens
            max_end = int(end_idxs.max()) if num_reqs > 0 else 0
            if max_end > max_model_len:
                if num_out_tokens == 1:
                    raise ValueError(
                        "Sampled token IDs exceed the max model length. "
                        f"Total number of tokens: {max_end} > max_model_len: "
                        f"{max_model_len}"
                    )
                # A block canvas is physical: a bypassed request admitted with
                # a zero-canvas budget still gets one full canvas back. Keep
                # only the slice that fits; the scheduler's stop check then
                # finishes the request length-capped through the normal output
                # path instead of this raise killing the engine.
                logger.warning(
                    "Block canvas exceeds max_model_len=%d for request(s) %s; "
                    "keeping only the slice that fits",
                    max_model_len,
                    ", ".join(
                        self.input_batch.req_ids[i]
                        for i in range(num_reqs)
                        if int(end_idxs[i]) > max_model_len
                    ),
                )
                end_idxs = np.maximum(np.minimum(end_idxs, max_model_len), start_idxs)

            for req_idx in range(num_reqs):
                start_idx = int(start_idxs[req_idx])
                end_idx = int(end_idxs[req_idx])
                block = sampled_token_ids_np[req_idx][: end_idx - start_idx]
                self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = block
                output_token_ids = self.input_batch.req_output_token_ids[req_idx]
                assert output_token_ids is not None
                output_token_ids.extend(int(token_id) for token_id in block)
            self.input_batch.num_tokens[rows] = end_idxs
            return

        assert req_ids is not None
        captured_req_ids = req_ids
        if num_out_tokens == 1:
            # Autoregressive overflow means scheduler accounting corrupted;
            # validate every live row before mutating any of them, so the
            # raise never leaves a partially applied batch. Block canvases
            # are clipped below instead of raising.
            for req_idx, req_id in enumerate(captured_req_ids):
                if skip_req_ids is not None and req_id in skip_req_ids:
                    continue
                req_state = self.requests.get(req_id)
                assert req_state is not None, (
                    "captured request missing from runner state while applying "
                    f"sampled tokens: req_id={req_id!r}"
                )
                current_row = self.input_batch.req_id_to_index.get(req_id)
                if current_row is not None:
                    end_idx = (
                        int(self.input_batch.num_tokens[current_row]) + num_out_tokens
                    )
                    if end_idx > max_model_len:
                        raise ValueError(
                            "Sampled token IDs exceed the max model length. "
                            f"Total number of tokens: {end_idx} > max_model_len: "
                            f"{max_model_len}"
                        )

        for req_idx, req_id in enumerate(captured_req_ids):
            if skip_req_ids is not None and req_id in skip_req_ids:
                continue
            req_state = self.requests.get(req_id)
            assert req_state is not None, (
                "captured request missing from runner state while applying sampled "
                f"tokens: req_id={req_id!r}"
            )
            current_row = self.input_batch.req_id_to_index.get(req_id)
            if current_row is not None:
                start_idx = int(self.input_batch.num_tokens[current_row])
                end_idx = start_idx + num_out_tokens
                if end_idx > max_model_len:
                    logger.warning(
                        "Block canvas exceeds max_model_len=%d for request %s; "
                        "keeping only the slice that fits",
                        max_model_len,
                        req_id,
                    )
                    end_idx = max(start_idx, max_model_len)
                block = sampled_token_ids_np[req_idx][: end_idx - start_idx]
                self.input_batch.token_ids_cpu[current_row, start_idx:end_idx] = block
                self.input_batch.num_tokens[current_row] = end_idx
            else:
                block = sampled_token_ids_np[req_idx]

            req_state.output_token_ids.extend(int(token_id) for token_id in block)

    def _tt_committed_width(self, sampled_token_ids: torch.Tensor) -> int:
        """Resolve one step's committed output width.

        Fixed at ``output_tokens_per_step``, except an ADAPTIVE block model's
        non-block steps (batched decodes and prefill anchors) emit exactly one
        valid token per request -- the scheduler reserved exactly one
        placeholder for those steps, so the emitted row length IS the step's
        contract. Any other width still fails _coerce_output_block.
        """
        if (
            self._is_adaptive_block_output
            and sampled_token_ids.dim() == 2
            and sampled_token_ids.shape[1] == 1
        ):
            return 1
        return self._output_tokens_per_step

    def apply_and_build_runner_output(
        self,
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None = None,
        req_ids: list[str] | None = None,
        stage_outputs: dict[str, TTStageFrame] | None = None,
    ):
        """Apply sampled tokens to runner state and build `ModelRunnerOutput`.

        Updates persistent runner state from sampled tokens and returns the
        `ModelRunnerOutput` consumed by the rest of vLLM.
        """
        self._apply_sampled_tokens_to_state(
            sampled_token_ids=sampled_token_ids,
            req_ids=req_ids,
        )
        return self._build_runner_output(
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
            req_ids=req_ids,
            stage_outputs=stage_outputs,
        )

    def _enqueue_deferred_state_apply(
        self,
        sampled_token_ids: torch.Tensor,
        req_ids: list[str],
        runner_output: ModelRunnerOutput,
    ) -> None:
        """Queue sampled host state until scheduler lifecycle is known.

        Final prefills are sampled synchronously, but under AsyncScheduler their
        published output is still protected by a placeholder. Queue them beside
        completed async decodes so a forced prefix reset can leave the published
        row intact for discard accounting without first appending its stale
        token to runner state.
        """
        now = time.perf_counter_ns()
        self.async_decode.enqueue_completed_decode_step(
            CompletedDecodeStep(
                sampled_token_ids=sampled_token_ids,
                logprobs=None,
                context=SubmittedStepContext(
                    req_ids=list(req_ids),
                    submit_time_ns=now,
                    request_states=tuple(self.requests.get(rid) for rid in req_ids),
                ),
                completion_time_ns=now,
                runner_output=runner_output,
            )
        )

    def defer_state_apply_and_build_runner_output(
        self,
        sampled_token_ids: torch.Tensor,
        logprobs: LogprobsLists | None = None,
        req_ids: list[str] | None = None,
    ) -> ModelRunnerOutput:
        assert req_ids is not None, "deferred synchronous output needs request IDs"
        runner_output = self._build_runner_output(
            sampled_token_ids=sampled_token_ids,
            logprobs=logprobs,
            req_ids=req_ids,
        )
        self._enqueue_deferred_state_apply(sampled_token_ids, req_ids, runner_output)
        return runner_output

    def warmup_model(self) -> None:
        # Two-phase warmup: eager preparation, then trace-enabled warmup.
        #
        # Phase 1 warms the eager prefill/decode paths without capturing
        # traces. Generators own preparation of the programs and persistent
        # buffers their traces need. Keep prefill first in Phase 2 because
        # some custom adapters defer its preparation to that call.
        #
        # Assumptions / limitations:
        #   1. Traced and non-traced code paths must use the same ops.
        #      If a model uses different operators when enable_trace=False
        #      vs True, Phase 1 will not compile the ops that Phase 2
        #      traces, and new compilations during trace capture will
        #      allocate corruptible buffers.
        #   2. Prefill warmup must cover all supported sequence lengths.
        #      If a new sequence length appears during inference, its
        #      first compilation will allocate new kernel cache entries
        #      (including reshape caches) that can corrupt active traces.
        #
        # See: https://github.com/tenstorrent/tt-metal/commit/5043de3df5
        trace_prefill_mode = self.trace_mode in ["all"]
        trace_decode_mode = self.trace_mode in ["all", "decode_only"]
        sample_on_device_mode = getattr(TTPlatform, "sample_on_device_mode", None)
        assert sample_on_device_mode in (None, "all", "decode_only")
        prefill_kwargs = dict(
            kv_cache=self.kv_caches,
            can_sample_on_device=sample_on_device_mode == "all",
        )
        decode_kwargs = dict(
            kv_cache=self.kv_caches,
            max_batch_size=self.tt_max_batch_size,
            num_blocks=self.max_num_blocks_per_req,
            can_sample_on_device=sample_on_device_mode in ("all", "decode_only"),
        )
        if self.supports_device_grammar:
            decode_kwargs["can_sample_device_grammar"] = True

        # Phase 1: eager warmup (no trace capture). tt-metal #55343 also
        # stages generic decode trace inputs here, using the profiled
        # num_blocks above, so Phase 2 can reuse their device allocations.
        self.model.warmup_model_prefill(enable_trace=False, **prefill_kwargs)
        self.model.warmup_model_decode(enable_trace=False, **decode_kwargs)

        # Reset prefill warmup flag so Phase 2 re-runs with tracing
        if hasattr(self.model, "already_warmed_up_prefill"):
            self.model.already_warmed_up_prefill = False

        # Phase 2: capture prefill before decode. Custom adapters such as
        # Qwen can defer persistent prefill allocations / compilation until
        # this trace-enabled warmup; they must not run behind decode traces.
        # Generic decode inputs are already staged by tt-metal #55343, so
        # restoring this order does not require allocating them after prefill
        # capture. Older tt-metal revisions lack that protection (see #122).
        if trace_prefill_mode:
            self.model.warmup_model_prefill(enable_trace=True, **prefill_kwargs)
        if trace_decode_mode:
            self.model.warmup_model_decode(enable_trace=True, **decode_kwargs)
