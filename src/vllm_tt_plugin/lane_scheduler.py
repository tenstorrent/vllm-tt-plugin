# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

"""Single-process, multi-lane scheduling for TT data-parallel execution.

TT Llama3 70B Galaxy model is single-weights and single-execute, but
keeps 4 data-parallel (DP) KV caches. In this layout,
one engine process drives all replicas: each replica is a
"lane" with its own slice of requests, but every step the lanes must execute in
lockstep against a single gathered batch on device.

This module bridges vLLM's single-queue scheduler to that layout:

- ``TTLaneCoordinator`` owns one independent :class:`TTScheduler` per lane (each
  with its own KV cache manager and request queues) and stitches the per-lane
  results into one engine-facing ``SchedulerOutput``. Because each lane drives a
  physically separate DP submesh KV cache, the per-lane schedulers allocate
  block IDs independently: block IDs repeat across lanes, which is correct since
  the model runner routes each lane's block table to its own submesh.
- ``merge_lane_scheduler_outputs`` performs that stitching.
- ``TTStepPlan`` rides along on the merged output so the model runner receives
  a device-row plan instead of lane internals.

Because the device executes all lanes together, every lane in a step must agree
on a single scheduling mode (all-prefill or all-decode); the coordinator
negotiates that mode before scheduling any lane.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    SchedulerOutput,
)
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats

from vllm_tt_plugin.config import (
    get_tt_config,
    get_tt_data_parallel_size,
    get_tt_per_lane_max_num_seqs,
    uses_tt_row_local_kv_cache,
)
from vllm_tt_plugin.frontend_load import FrontendLoadReader
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.refill_policy import RefillPolicy
from vllm_tt_plugin.scheduler import TTScheduler, TTSchedulingMode
from vllm_tt_plugin.spec_decode import merge_spec_decoding_stats

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

logger = init_tt_logger(__name__)


@dataclass(frozen=True)
class TTStepPlan:
    """Runner-facing physical layout for one single-process lane-DP step."""

    is_decode: bool
    capacity: int
    scheduled_req_ids: tuple[str, ...]
    scheduled_rows: tuple[int, ...]
    input_rows: tuple[int, ...]
    req_id_to_row: dict[str, int]
    batch_size_per_dp: tuple[int, ...]
    prefill_empty_slots: tuple[int, ...] | None
    # Prefill only: the rows other live requests hold (assigned rows minus the
    # ones being prefilled), so a model can tell whether a prefill has the
    # device to itself. ``None`` for decode.
    prefill_occupied_slots: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _LaneStepState:
    # The raw, unmerged output for each lane (empty for idle lanes), in lane
    # order. The coordinator's update paths read each lane's scheduled requests
    # back from it; the runner sees only ``plan``.
    lane_outputs: list[SchedulerOutput]
    plan: TTStepPlan
    # What each row this step prefills will hold once the device has run it
    # (``_row_kv`` entries), committed by ``update_from_output`` only: a step
    # that never comes back advertises nothing it did not write.
    row_kv_after: dict[int, tuple[list[int], int]] = field(default_factory=dict)
    # This prefill step's number (``TTLaneCoordinator._prefill_step``): a row
    # split forgets every other row a step numbered before it wrote.
    prefill_step: int = 0


# The coordinator stashes per-step lane state on the engine-facing
# ``SchedulerOutput`` so the runner sees only ``TTStepPlan`` while the
# coordinator's own update paths can still recover each lane's unmerged output.
# This relies on ``SchedulerOutput`` being a plain attrs-mutable dataclass with
# no ``__slots__``; the attribute is invisible in that class's definition, so
# every access goes through the two helpers below to keep the name in one place.
_TT_STEP_STATE_ATTR = "_tt_step_state"


def _set_tt_step_state(
    scheduler_output: SchedulerOutput, state: _LaneStepState
) -> None:
    setattr(scheduler_output, _TT_STEP_STATE_ATTR, state)


def _get_tt_step_state(scheduler_output: SchedulerOutput) -> _LaneStepState | None:
    return getattr(scheduler_output, _TT_STEP_STATE_ATTR, None)


def get_tt_step_plan(scheduler_output: SchedulerOutput) -> TTStepPlan | None:
    state = _get_tt_step_state(scheduler_output)
    return None if state is None else state.plan


# The runner marks the output of a prefill the model ran as a row split
# (capability ``exposes_row_split_decision``), for ``update_from_output``. Like
# the step state, an attribute the output's class does not define, so every
# access goes through the two helpers below.
_TT_ROW_SPLIT_ATTR = "_tt_row_split_prefill"


def mark_row_split_prefill(output: ModelRunnerOutput) -> ModelRunnerOutput:
    """A copy of ``output`` marked as a row-split prefill's (a copy: the
    runner's outputs may be shared constants)."""
    output = copy.copy(output)
    setattr(output, _TT_ROW_SPLIT_ATTR, True)
    return output


def is_row_split_prefill(output: ModelRunnerOutput | None) -> bool:
    return bool(getattr(output, _TT_ROW_SPLIT_ATTR, False))


def merge_lane_scheduler_outputs(
    lane_outputs: list[SchedulerOutput],
) -> SchedulerOutput:
    """Merge per-lane scheduler outputs into one engine-facing output.

    Each field is combined according to its kind: list fields are concatenated
    in lane order, per-request dicts are merged (request IDs are globally
    unique, so keys never collide), set fields are unioned, and booleans are
    OR-ed. ``num_common_prefix_blocks`` is the elementwise max across lanes,
    since the gathered batch must reserve the largest common prefix any lane
    needs.

    Block IDs carried in ``scheduled_cached_reqs`` / ``scheduled_new_reqs`` are
    lane-local and may repeat across lanes; this is intentional — each lane
    indexes its own submesh KV cache — so they are concatenated verbatim
    without any global remapping.
    """
    if not lane_outputs:
        return SchedulerOutput.make_empty()

    # The general merge below already handles the "no lane scheduled any tokens"
    # case correctly: every list/dict/set field aggregates to empty while
    # ``finished_req_ids`` and ``free_encoder_mm_hashes`` (the bookkeeping the
    # runner still needs to release that state) are unioned/extended as usual.
    # So there is no separate fast path -- one path covers both.
    scheduled_new_reqs: list = []
    cached = CachedRequestData.make_empty()
    num_scheduled_tokens: dict[str, int] = {}
    scheduled_spec_decode_tokens: dict[str, list[int]] = {}
    scheduled_encoder_inputs: dict[str, list[int]] = {}
    num_common_prefix_blocks: list[int] = []
    finished_req_ids: set[str] = set()
    free_encoder_mm_hashes: list[str] = []
    preempted_req_ids: set[str] | None = None
    has_structured_output_requests = False
    pending_structured_output_tokens = False
    num_invalid_spec_tokens: dict[str, int] | None = None

    for out in lane_outputs:
        scheduled_new_reqs.extend(out.scheduled_new_reqs)
        # ``CachedRequestData`` is a struct-of-arrays (parallel ``req_ids`` /
        # ``new_token_ids`` / ``new_block_ids`` / ... lists plus
        # ``resumed_req_ids`` and ``all_token_ids``); concatenate each field so
        # the merged object stays internally consistent. An idle lane returns a
        # ``CachedRequestData.make_empty()`` struct (all-empty arrays), so the
        # ``num_reqs > 0`` guard just skips lanes that would contribute nothing
        # -- it is a clarity/efficiency skip, not a correctness guard
        # (``make_empty()`` builds a fresh object each call, so there is no
        # shared instance to protect).
        lane_cached = out.scheduled_cached_reqs
        if lane_cached.num_reqs > 0:
            cached.req_ids.extend(lane_cached.req_ids)
            cached.resumed_req_ids |= lane_cached.resumed_req_ids
            cached.new_token_ids.extend(lane_cached.new_token_ids)
            cached.all_token_ids.update(lane_cached.all_token_ids)
            cached.new_block_ids.extend(lane_cached.new_block_ids)
            cached.num_computed_tokens.extend(lane_cached.num_computed_tokens)
            cached.num_output_tokens.extend(lane_cached.num_output_tokens)
        num_scheduled_tokens.update(out.num_scheduled_tokens)
        scheduled_spec_decode_tokens.update(out.scheduled_spec_decode_tokens)
        scheduled_encoder_inputs.update(out.scheduled_encoder_inputs)
        # Take the elementwise max so the merged batch reserves enough common
        # prefix blocks for the most demanding lane. All lanes share one
        # ``kv_cache_config`` and so report one entry per KV cache group, making
        # the per-lane lists equal length; ``strict=True`` turns any mismatch
        # into an error instead of silently dropping the extra groups.
        if out.num_common_prefix_blocks:
            if not num_common_prefix_blocks:
                num_common_prefix_blocks = list(out.num_common_prefix_blocks)
            else:
                num_common_prefix_blocks = [
                    max(a, b)
                    for a, b in zip(
                        num_common_prefix_blocks,
                        out.num_common_prefix_blocks,
                        strict=True,
                    )
                ]
        finished_req_ids |= out.finished_req_ids
        free_encoder_mm_hashes.extend(out.free_encoder_mm_hashes)
        # A lane can preempt a running request under its own KV pressure. Union
        # the per-lane sets (request IDs are globally unique); stay None unless
        # some lane reported a preemption, matching the base output's "absent"
        # representation rather than an empty set.
        if out.preempted_req_ids:
            if preempted_req_ids is None:
                preempted_req_ids = set()
            preempted_req_ids |= out.preempted_req_ids
        has_structured_output_requests |= out.has_structured_output_requests
        pending_structured_output_tokens |= out.pending_structured_output_tokens
        # Stays None unless some lane reported invalid spec tokens, matching the
        # base output's "absent" representation rather than an empty dict.
        if out.num_invalid_spec_tokens:
            if num_invalid_spec_tokens is None:
                num_invalid_spec_tokens = {}
            num_invalid_spec_tokens.update(out.num_invalid_spec_tokens)

    total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
    return SchedulerOutput(
        scheduled_new_reqs=scheduled_new_reqs,
        scheduled_cached_reqs=cached,
        num_scheduled_tokens=num_scheduled_tokens,
        total_num_scheduled_tokens=total_num_scheduled_tokens,
        scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
        scheduled_encoder_inputs=scheduled_encoder_inputs,
        num_common_prefix_blocks=num_common_prefix_blocks,
        finished_req_ids=finished_req_ids,
        free_encoder_mm_hashes=free_encoder_mm_hashes,
        preempted_req_ids=preempted_req_ids,
        has_structured_output_requests=has_structured_output_requests,
        pending_structured_output_tokens=pending_structured_output_tokens,
        num_invalid_spec_tokens=num_invalid_spec_tokens,
    )


# Prefix affinity in ``_pick_lane``: a request goes to the lane whose rows hold
# the longest prefix of its prompt while that lane's load score is at most this
# much above the least-loaded lane's (4 = one more queued request: waiting
# behind one prefill costs less than recomputing a long prefix elsewhere).
LANE_AFFINITY_SLACK = 4

# Prefix holds (``_update_holds``): a request whose prefix is on a row of its
# lane that is busy (or reserved for another request) waits for that row
# instead of recomputing the prefix, but at most this long.
PREFIX_HOLD_MAX_S = 60.0
# A request waits for a busy row only while the request on that row has fewer
# decode steps left than the row's prefix of its prompt has tokens / this: a
# decode step (~0.3 s at concurrency 32) costs about what recomputing a block
# of prefix tokens does (a 16K slot prefill: ~50 s). A row whose request has a long
# answer to finish frees too late: the prefix is recomputed elsewhere at once.
PREFIX_HOLD_TOKENS_PER_STEP = 128

# Gather (``_gather``): a prefill step runs only once no new request has
# arrived for GATHER_QUIET_S, so requests that come a few milliseconds apart
# share one prefill pass instead of the first arrivals' pass (a row split or a
# slot prefill, ~44 s at 17K prompts) leaving the rest for another. A waiting
# request is never held more than GATHER_MAX_S. Measured 2026-11-28 (unique 17K
# prompts at concurrency 8): stray pairs cost an extra ~44 s pass in 1 of 4
# waves; tools/prefill_sim.py simulates the policies (gather: the minimum pass
# count at concurrency 4-32, +1-2% at concurrency 1, worse than none when
# arrivals spread over more than the window: keep it above the measured spread,
# logged per arrival at debug level). Measured on the Galaxy 2026-11-28: gaps
# inside a burst up to 13 ms (load.py) and up to 100 ms (aiperf, p95 86 ms),
# so 200 ms; at 100 ms unique 17K prompts at concurrency 8 took 162.5 s (was
# 210 s), the minimum 4 passes on every seed.
GATHER_QUIET_S = 0.2
GATHER_MAX_S = 0.5
# A closed-loop client at concurrency 1 sends its next request a few
# milliseconds after the last one finished: nothing else is coming, yet the
# full quiet window cost every such request GATHER_QUIET_S of time to first
# token (the 1-user points of the 2026-12-01 speculative serving run; targets
# 0.3-0.7 s below 16K). A lone request on an idle mesh, after a wave of one,
# that arrives within GATHER_SUCCESSOR_S of the mesh's last busy step waits only
# GATHER_SINGLETON_S (additional_config tt.gather_singleton_ms). The first wave
# and a burst after an idle gap (a new benchmark point: seconds) keep the full
# window, so the first of a burst never goes alone.
GATHER_SINGLETON_S = 0.02
GATHER_SUCCESSOR_S = 1.0
GATHER_SINGLETON_MS_KEY = "gather_singleton_ms"
GATHER_SINGLETON_MAX_MS = (
    200  # the override's bound: never longer than the quiet window it shortens
)


def gather_singleton_s(vllm_config: VllmConfig) -> float:
    """The short gather window of a concurrency-1 successor (seconds): the
    additional_config tt.gather_singleton_ms override, else GATHER_SINGLETON_S.
    Between 0 and GATHER_SINGLETON_MAX_MS (the gather uses the shorter of it and
    the quiet window)."""
    value = get_tt_config(vllm_config).get(
        GATHER_SINGLETON_MS_KEY, GATHER_SINGLETON_S * 1000
    )
    bad = (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not 0 <= value <= GATHER_SINGLETON_MAX_MS
    )
    if bad:
        raise ValueError(
            f"additional_config tt.{GATHER_SINGLETON_MS_KEY} must be a number of "
            f"ms between 0 and {GATHER_SINGLETON_MAX_MS}, got {value!r}"
        )
    return value / 1000


# Requests the API server still holds (frontend_load.py): a burst of long
# prompts reaches the engine one request at a time, seconds apart (the API
# server tokenizes them one after the other, ~2.6 s per 1M-token prompt), far
# beyond GATHER_MAX_S, so the quiet window alone sends the first arrival into a
# prefill of its own and the rest pay another. While the API server has
# accepted more generation requests than have reached the engine (not counting
# the ones it refused), and slots are free for them, a wanted prefill waits for
# them while they keep coming: the wait ends once no request has reached the
# engine for GATHER_FRONTEND_IDLE_S (additional_config
# tt.gather_frontend_idle_ms), and at most GATHER_FRONTEND_MAX_S from the oldest
# waiting request (tt.gather_frontend_max_ms; 0: off). Requests are compared by
# count, so one whose response a slow client is still reading (it reached the
# engine long ago) is not waited for.
# The API server counts a request as on its way until it has served part of a
# response or refused it, so the count should not run ahead of the arrivals.
# Should it still do so (a request that ended in a way the API server could not
# classify), it corrects itself only when the API server holds no request, which
# never happens under steady load. A wait that gives up therefore writes off the
# requests that were already missing when the last request arrived: they have
# made no progress since. Requests accepted after that arrival stay counted (a
# burst that has just come in). A written-off request that arrives after all is
# counted back (more arrivals than accepted requests, ``_frontend_coming``).
# Off without the API server's middleware (no count), and with more than one API
# server process (--api-server-count): each would overwrite the others' counts.
# The bound leaves room for the longest burst (32 prompts of 1M tokens take
# ~83 s to tokenize alone, and the ones a prefill leaves behind wait for a whole
# further pass); the idle window is what ends a wait for requests that are not
# coming.
GATHER_FRONTEND_MAX_S = 300.0
# Longer than the gap between two arrivals of a burst the API server prepares
# in turn (upload, parsing, ~2.6 s of tokenization per 1M-token prompt).
GATHER_FRONTEND_IDLE_S = 10.0
GATHER_FRONTEND_MAX_MS_KEY = "gather_frontend_max_ms"
GATHER_FRONTEND_IDLE_MS_KEY = "gather_frontend_idle_ms"
GATHER_FRONTEND_MAX_MS_BOUND = 3_600_000


def _gather_frontend_s(vllm_config: VllmConfig, key: str, default_s: float) -> float:
    value = get_tt_config(vllm_config).get(key, default_s * 1000)
    bad = (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not 0 <= value <= GATHER_FRONTEND_MAX_MS_BOUND
    )
    if bad:
        raise ValueError(
            f"additional_config tt.{key} must be a number of "
            f"ms between 0 and {GATHER_FRONTEND_MAX_MS_BOUND}, got {value!r}"
        )
    return value / 1000


def gather_frontend_max_s(vllm_config: VllmConfig) -> float:
    """The longest a prefill waits for requests the API server holds (seconds):
    the additional_config tt.gather_frontend_max_ms override, else
    GATHER_FRONTEND_MAX_S. 0 turns the wait off."""
    return _gather_frontend_s(
        vllm_config, GATHER_FRONTEND_MAX_MS_KEY, GATHER_FRONTEND_MAX_S
    )


def gather_frontend_idle_s(vllm_config: VllmConfig) -> float:
    """How long a prefill keeps waiting for the API server's requests after
    the last one arrived (seconds): the additional_config
    tt.gather_frontend_idle_ms override, else GATHER_FRONTEND_IDLE_S."""
    return _gather_frontend_s(
        vllm_config, GATHER_FRONTEND_IDLE_MS_KEY, GATHER_FRONTEND_IDLE_S
    )


def frontend_load_reader(vllm_config: VllmConfig) -> FrontendLoadReader | None:
    """The API server's request count, or None with more than one API server
    process (--api-server-count): each would overwrite the others' counters."""
    api_servers = getattr(vllm_config.parallel_config, "_api_process_count", 1)
    if api_servers > 1:
        if gather_frontend_max_s(vllm_config):
            logger.info(
                "Gather: with %d API server processes a prefill does not wait"
                " for the API server's requests (their counts would overwrite"
                " each other); --api-server-count 1 keeps the wait",
                api_servers,
            )
        return None
    return FrontendLoadReader.from_env()


def sum_prefix_cache_stats(
    lane_stats: Iterable[PrefixCacheStats | None],
) -> PrefixCacheStats:
    """Add up the lanes' prefix-cache stats since the last report.

    vLLM counts a prefix-cache query and its hits in the KV cache manager that
    looks the request up, which is the lane's own; the engine-wide counters
    (``vllm:prefix_cache_queries`` / ``vllm:prefix_cache_hits``) are their sum.
    A lane without stats (``None``: stats are off) adds nothing.
    """
    total = PrefixCacheStats()
    for stats in lane_stats:
        if stats is None:
            continue
        total.reset |= stats.reset
        total.requests += stats.requests
        total.queries += stats.queries
        total.hits += stats.hits
        total.preempted_requests += stats.preempted_requests
        total.preempted_queries += stats.preempted_queries
        total.preempted_hits += stats.preempted_hits
    return total


def common_prefix_length(tokens, other, limit: int) -> int:
    """Length of the common prefix of two token sequences, at most ``limit``.

    Compares in slices, which Python does in C, and finds the first difference
    within the slice that has it; a 55K-token prompt costs microseconds.
    """
    limit = min(limit, len(tokens), len(other))
    step = 1024
    start = 0
    while start < limit:
        end = min(start + step, limit)
        if tokens[start:end] != other[start:end]:
            for i in range(start, end):
                if tokens[i] != other[i]:
                    return i
        start = end
    return limit


def _awaits_prompt_chunk(request: "Request") -> bool:
    """Whether a running request still needs a prefill step: a partial prefill
    with part of its prompt not scheduled yet. ``is_prefill_chunk`` alone is not
    enough: under async scheduling a request whose last prompt chunk is in
    flight can still carry it (vLLM counts a placeholder for its pending output
    token), and treating that as a partial prefill would let the next prefill
    past a refill hold."""
    return bool(request.is_prefill_chunk) and (
        request.num_computed_tokens < request.num_prompt_tokens
    )


class TTLaneCoordinator(SchedulerInterface):
    """Single-process multi-lane scheduler for TT gathered-batch execution.

    Owns one fully independent :class:`TTScheduler` per lane. Each lane
    scheduler has its own waiting/running queues and its own KV cache manager,
    so the coordinator behaves like several co-located DP engines: a
    request belongs to exactly one lane and only that lane's scheduler ever
    sees it. Every lane's KV cache manager is sized identically (the same
    ``kv_cache_config``) because each lane drives a physically separate, equally
    sized DP submesh cache; block IDs are therefore lane-local and repeat across
    lanes.

    The coordinator implements :class:`SchedulerInterface` by routing requests
    to their lane, negotiating the single shared scheduling mode each step,
    running every lane, and merging the per-lane results into one engine-facing
    ``SchedulerOutput`` tagged with :class:`TTStepPlan` so the runner only sees
    device rows and slots.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.structured_output_manager = structured_output_manager
        self.log_stats = log_stats
        self._block_size = block_size
        # Number of DP replicas (lanes) sharing this process.
        self.num_lanes = get_tt_data_parallel_size(vllm_config)
        # Max concurrent running requests a single lane may hold.
        self._per_lane_max = get_tt_per_lane_max_num_seqs(vllm_config)
        self._req_to_lane: dict[str, int] = {}
        self._req_to_row: dict[str, int] = {}
        self._free_slots_by_lane: list[list[int]] = [
            list(range(self._per_lane_max)) for _ in range(self.num_lanes)
        ]
        # No KV connector on TT; surfaced for engine-core attribute access.
        self.connector: KVConnectorBase_V1 | None = None

        # Each lane scheduler must cap its running set at the *per-lane*
        # capacity, not the global ``max_num_seqs`` the coordinator sees. The
        # base scheduler derives its hard running cap from
        # ``scheduler_config.max_num_seqs`` (``max_num_running_reqs``), so if
        # every lane saw the global value (``num_lanes * per_lane``) the lanes'
        # combined running set could reach ``num_lanes * max_num_seqs`` and
        # overflow the runner's merged persistent batch
        # (``req_index >= max_num_reqs``). Give each lane a config view whose
        # ``max_num_seqs`` is the per-lane cap so the running-cap derivation is
        # correct at construction, rather than mutating ``max_num_running_reqs``
        # after the fact. The coordinator keeps the original ``vllm_config`` so
        # the global capacity (used for KV/model sizing in the runner) is
        # untouched.
        per_lane_vllm_config = self._build_per_lane_vllm_config(vllm_config)

        # One independent scheduler per lane. Each gets the same kv_cache_config
        # (every submesh cache is the same size) and its own KV cache manager,
        # so lane block-ID spaces are independent. Lanes record stats when the
        # engine does (request events, and prefix-cache hits in each lane's KV
        # cache manager, where vLLM counts them) but never report them; the
        # coordinator adds them up in ``make_stats``.
        self.lanes: list[TTScheduler] = [
            TTScheduler(
                per_lane_vllm_config,
                kv_cache_config,
                structured_output_manager,
                block_size,
                hash_block_size,
                mm_registry,
                include_finished_set,
                log_stats=log_stats,
                report_stats=False,
            )
            for _ in range(self.num_lanes)
        ]

        # Prefix caching for a model that keeps its KV per row (see
        # ``_prefix_hit_limit``): the prompt tokens each row's KV holds, as
        # (tokens, number of leading tokens computed), the row each request
        # looked up this step claimed, which ``_assign_slot`` then gives it, and
        # the row a request was routed to by prefix affinity (``_pick_lane``),
        # kept for it until it gets a row.
        self._row_local_kv_cache = uses_tt_row_local_kv_cache(vllm_config)
        self._row_kv: dict[int, tuple[list[int], int]] = {}
        # Prefill steps are numbered as they are scheduled; each row records the
        # number of the step whose prefill wrote its KV (a commit, which only
        # extends that prefill's record, keeps it). Under async scheduling a
        # row split's output can come back after later steps were scheduled:
        # the number tells their prefills (they ran after the split) from the
        # earlier ones the split overwrote, whatever was committed since.
        self._prefill_step = 0
        self._row_step: dict[int, int] = {}
        self._claimed_rows: dict[str, tuple[int, int]] = {}
        self._affine_rows: dict[str, int] = {}
        # Batched slot refills (refill_policy.py; on with model-owned speculative
        # decoding): None refills each freed slot at once.
        self._refill: RefillPolicy | None = RefillPolicy.from_config(
            vllm_config, self.num_lanes * self._per_lane_max
        )
        # Prefix holds: when each held request was first held, the requests
        # whose hold timed out (never held again), and the clock (tests replace).
        self._hold_since: dict[str, float] = {}
        self._hold_expired: set[str] = set()
        self._now = time.monotonic
        # When each request reached the coordinator (``_gather``), while it
        # waits; and whether the current gather was logged.
        self._arrived: dict[str, float] = {}
        self._gathering = False
        # The concurrency-1 successor window (GATHER_SINGLETON_S): the last time
        # a request ran, and whether the last prefill took exactly one request.
        self._gather_singleton_s = gather_singleton_s(vllm_config)
        self._last_busy: float | None = None
        self._last_wave_singleton = False
        # The requests the API server holds (GATHER_FRONTEND_MAX_S), and since
        # when a prefill has waited for them (None: not waiting).
        self._frontend = frontend_load_reader(vllm_config)
        self._gather_frontend_max_s = gather_frontend_max_s(vllm_config)
        self._gather_frontend_idle_s = gather_frontend_idle_s(vllm_config)
        self._frontend_wait_since: float | None = None
        # Requests that reached the coordinator, when the last one did, how many
        # the API server's count still missed at that moment, and the correction
        # of that count (``_frontend_coming``).
        self._arrivals_total = 0
        self._last_arrival = 0.0
        self._frontend_missing = 0
        self._frontend_offset = 0
        # When each row's KV was last prefilled or reused (a counter): a
        # request without a hit is placed on an empty row first, then on the
        # least recently used one (``_overwrite_rank``), so it does not
        # overwrite a prefix other requests are about to reuse.
        self._row_used: dict[int, int] = {}
        self._row_tick = 0
        # Rows whose KV a row-split prefill wrote: the model saved no prefix
        # snapshot there (a split saves none on the way), so a request with the
        # same prefix resumes from a row filled by a slot prefill (with its
        # stride snapshots) and recomputes on a split row. Among rows holding
        # an equally long prefix, the others come first (``_reuse_rank``).
        self._split_rows: set[int] = set()
        if self._row_local_kv_cache:
            for lane, sched in enumerate(self.lanes):
                sched.set_prefix_hit_limit(
                    lambda request, lane=lane: self._prefix_hit_limit(lane, request)
                )

    def _build_per_lane_vllm_config(self, vllm_config: VllmConfig) -> VllmConfig:
        """Return a ``vllm_config`` view whose ``max_num_seqs`` is per-lane.

        Shallow-copies ``vllm_config`` and its ``scheduler_config`` so the
        per-lane ``max_num_seqs`` override does not leak back onto the shared
        config the coordinator and model runner read for global sizing. All
        lanes share this one view; the base scheduler only reads
        ``max_num_seqs`` from it (to set ``max_num_running_reqs``), never
        mutates it.
        """
        per_lane_vllm_config = copy.copy(vllm_config)
        per_lane_scheduler_config = copy.copy(vllm_config.scheduler_config)
        per_lane_scheduler_config.max_num_seqs = self._per_lane_max
        per_lane_vllm_config.scheduler_config = per_lane_scheduler_config
        return per_lane_vllm_config

    # ------------------------------------------------------------------
    # Lane selection / mode negotiation
    # ------------------------------------------------------------------

    def _pick_lane(self, request: Request | None = None) -> int:
        """Choose the lane for a newly arriving request.

        With a row-local KV cache, a request whose prompt starts with what a
        row of some lane holds goes there (``_affinity``): only that row can
        give it a prefix-cache hit. The row is reserved for it
        (``_affine_rows``) until it gets a row, so neither a later arrival nor
        another request's lookup takes it first. Otherwise, the least-loaded
        lane.
        """
        if self._row_local_kv_cache and request is not None:
            affine, wait, why = self._affinity(request)
            prompt = len(request.prompt_token_ids or ())
            if affine is not None:
                lane, row = affine
                self._affine_rows[request.request_id] = row
                logger.debug(
                    "Prefix route %s (%d prompt tokens): lane %d, row %d (%s)",
                    request.request_id,
                    prompt,
                    lane,
                    row,
                    why,
                )
                return lane
            if wait is not None:
                # Its prefix is on a busy row no other request is routed to:
                # only there can it hit, once the row is free (``_update_holds``
                # decides whether it waits for it). The row is reserved for it.
                lane, row, hit = wait
                self._affine_rows[request.request_id] = row
                logger.debug(
                    "Prefix route %s (%d prompt tokens): lane %d, waits for row %d"
                    " (holds %d tokens of its prompt; %s)",
                    request.request_id,
                    prompt,
                    lane,
                    row,
                    hit,
                    why,
                )
                return lane
            lane = self._least_loaded_lane()
            logger.debug(
                "Prefix route %s (%d prompt tokens): least-loaded lane %d (%s)",
                request.request_id,
                prompt,
                lane,
                why,
            )
            return lane
        return self._least_loaded_lane()

    def _lane_load(self, lane: int) -> int:
        sched = self.lanes[lane]
        return len(sched.waiting) * 4 + len(sched.running)

    def _held_rows(self, lane: int) -> set[int]:
        """The rows of ``lane`` its running requests hold, including the
        decodes a prefill-only pass hides from ``running``
        (``TTScheduler.hidden_decodes``). A request that finished or was
        preempted has left ``running`` and gives its row back in
        ``_build_step_plan``, before anything is placed there."""
        sched = self.lanes[lane]
        holders = [*sched.running, *getattr(sched, "hidden_decodes", ())]
        return {
            self._req_to_row[req_id]
            for r in holders
            if (req_id := getattr(r, "request_id", None)) in self._req_to_row
        }

    def _affinity(
        self, request: Request
    ) -> tuple[tuple[int, int] | None, tuple[int, int, int] | None, str]:
        """Where ``request``'s prefix is: (affine, wait, why).

        affine: the (lane, row) whose KV holds the longest prefix of its
        prompt. A row's KV keeps the last prompt prefilled there (``_row_kv``),
        but only a row no running request holds (``_held_rows``) can give a
        hit: the lookup takes free rows only. A row reserved for another
        pending request (``_affine_rows``) is skipped too: one row serves one
        hit at a time. Only a match of at least one KV block counts (vLLM's
        hits are whole blocks), and only in a lane whose load score is at most
        ``LANE_AFFINITY_SLACK`` above the least-loaded lane's, so one popular
        prefix cannot pile every request onto one lane.

        wait: when no row is affine, the (lane, row, hit) of the busy row that
        holds the longest prefix and that no other request is routed to yet.
        One request waits per row (a second would wait a whole turn of the row
        more, see ``_update_holds``): one with the prefix arriving after it
        goes to the least-loaded lane and prefills a copy there. Its lane's
        load does not count: waiting there for the row beats recomputing the
        prefix elsewhere (~50 s at 16K against a ~5 s resume).

        why: for the routing log, what the affine row holds, or why the row
        with the longest prefix was passed over (busy, reserved for another
        request, or its lane too loaded).

        Ties: a row a slot prefill filled (``_reuse_rank``), then the less
        loaded lane, then the lower lane and row.
        """
        tokens = request.prompt_token_ids
        if not tokens or not self._row_kv:
            return None, None, "no row holds a prompt"
        loads = [self._lane_load(lane) for lane in range(self.num_lanes)]
        limit = min(loads) + LANE_AFFINITY_SLACK
        reserved = {
            row
            for req_id, row in self._affine_rows.items()
            if req_id != request.request_id
        }
        busy: set[int] = set()
        for lane in range(self.num_lanes):
            busy |= self._held_rows(lane)
        # (hit, reuse, -load, -lane, -row)
        best: tuple[int, int, int, int, int] | None = None
        wait: tuple[int, int, int, int, int] | None = None
        passed: tuple[int, int, str] | None = None  # (hit, -row, why)
        for row, (row_tokens, num_computed) in self._row_kv.items():
            lane = row // self._per_lane_max
            if lane >= self.num_lanes:
                continue
            hit = common_prefix_length(tokens, row_tokens, num_computed)
            if hit < self._block_size:
                continue
            candidate = (hit, self._reuse_rank(row), -loads[lane], -lane, -row)
            if row in busy:
                why = "busy"
                if row not in reserved and (wait is None or candidate > wait):
                    wait = candidate
            elif row in reserved:
                why = "reserved for another request"
            elif loads[lane] > limit:
                why = f"lane {lane} load {loads[lane]} > limit {limit}"
            else:
                if best is None or candidate > best:
                    best = candidate
                continue
            if passed is None or (hit, -row) > passed[:2]:
                passed = (hit, -row, why)
        if best is not None:
            return (-best[3], -best[4]), None, f"holds {best[0]} tokens of its prompt"
        waits = None if wait is None else (-wait[3], -wait[4], wait[0])
        if passed is not None:
            hit, row, why = passed
            why = f"row {-row} holds {hit} tokens of its prompt but is {why}"
            return None, waits, why
        return None, None, "no row holds a block of its prompt"

    def _update_holds(self) -> None:
        """Decide which waiting requests sit the next prefill step out.

        A prefill step lasts as long as its longest prefill, and a prefix-cache
        miss recomputes its whole prompt (a 16K miss: ~50 s, a resume: ~5 s).
        Each waiting request is predicted, against the rows as they are now:
        - a hit: a free row of its lane holds a block or more of its prompt
          (one request per row: the next one with that prefix is not a hit);
        - an avoidable miss: only a busy row of its lane, or one reserved for
          another request, holds it: the row frees once that request is done;
        - a miss: no row of its lane holds it.
        An avoidable miss longer than every miss of the step would make the
        step longer: it waits for its row instead (held), at most
        ``PREFIX_HOLD_MAX_S``. One no longer than the step's longest miss
        prefills now, at no extra step time, and its row holds a second copy
        of the prefix. A lane whose waiting requests are all held does not
        ask for a prefill step, so decodes go on and the rows free up.
        """
        if not self._row_local_kv_cache:
            return
        now = self._now()
        reserved = {row: req_id for req_id, row in self._affine_rows.items()}
        # lane, request, kind, row, the row's prefix of the request's prompt
        predicted: list[tuple[int, Request, str, int, int]] = []
        for lane, sched in enumerate(self.lanes):
            busy = self._held_rows(lane)
            first = lane * self._per_lane_max
            rows = range(first, first + self._per_lane_max)
            taken: set[int] = set()
            for request in sched.waiting:
                tokens = request.prompt_token_ids or ()
                prefix = {
                    row: common_prefix_length(tokens, *self._row_kv.get(row, ((), 0)))
                    for row in rows
                }

                def rank(row: int, prefix=prefix) -> tuple[int, int]:
                    return prefix[row], self._reuse_rank(row)

                free = [
                    row
                    for row in rows
                    if row not in busy
                    and row not in taken
                    and reserved.get(row, request.request_id) == request.request_id
                ]
                hit_row = max(free, key=rank, default=None)
                if hit_row is not None and prefix[hit_row] >= self._block_size:
                    taken.add(hit_row)
                    predicted.append((lane, request, "hit", hit_row, 0))
                    continue
                others = [row for row in rows if row not in free]
                wait_row = max(others, key=rank, default=None)
                if wait_row is not None and prefix[wait_row] >= self._block_size:
                    predicted.append(
                        (lane, request, "avoidable", wait_row, prefix[wait_row])
                    )
                else:
                    predicted.append((lane, request, "miss", -1, 0))
        longest_miss = max(
            (r.num_prompt_tokens for _, r, kind, _, _ in predicted if kind == "miss"),
            default=0,
        )
        left = self._decode_left_by_row(predicted)
        held: list[set[str]] = [set() for _ in self.lanes]
        waited: set[int] = set()  # rows a held request waits for
        for lane, request, kind, row, prefix in predicted:
            req_id = request.request_id
            hold = kind == "avoidable" and request.num_prompt_tokens > longest_miss
            # The row frees only once its request has decoded its answer.
            too_long = hold and left.get(row, 0) * PREFIX_HOLD_TOKENS_PER_STEP >= prefix
            hold = hold and not too_long
            # One request waits per row (the first in the lane's queue): a
            # second one would wait a whole turn of the row more (a mesh step
            # each, ~50 s with a miss anywhere). It prefills now instead, on
            # an empty row (``_overwrite_rank``): a second copy of the prefix.
            queued = hold and row in waited
            hold = hold and not queued
            if hold and req_id not in self._hold_expired:
                since = self._hold_since.setdefault(req_id, now)
                if since == now:
                    logger.debug(
                        "Prefix hold %s: waits for row %d (%d prompt tokens,"
                        " the step's longest miss %d)",
                        req_id,
                        row,
                        request.num_prompt_tokens,
                        longest_miss,
                    )
                if now - since < PREFIX_HOLD_MAX_S:
                    held[lane].add(req_id)
                    waited.add(row)
                    continue
                self._hold_expired.add(req_id)
                logger.debug("Prefix hold %s: released, timed out", req_id)
            elif req_id in self._hold_since:
                reason = (
                    "its row is free"
                    if kind == "hit"
                    else f"another request already waits for row {row}"
                    if queued
                    else f"row {row}'s request has {left.get(row, 0)} tokens left"
                    if too_long
                    else "rides along with a longer miss"
                    if kind == "avoidable"
                    else "no row holds its prefix any more"
                )
                logger.debug("Prefix hold %s: released, %s", req_id, reason)
            self._hold_since.pop(req_id, None)
        waiting = {r.request_id for _, r, _, _, _ in predicted}
        self._hold_since = {k: v for k, v in self._hold_since.items() if k in waiting}
        self._hold_expired &= waiting
        for sched, ids in zip(self.lanes, held, strict=True):
            sched.set_held(ids)

    def _decode_left_by_row(self, predicted) -> dict[int, int]:
        """{row: tokens its request has left to decode before the row frees}:
        the running request on a busy row (``max_tokens`` minus its output so
        far), or for a row reserved for a waiting request, all of that one's
        ``max_tokens``. A request without ``max_tokens`` counts 0."""

        def left(request) -> int:
            max_tokens = getattr(request, "max_tokens", None)
            if max_tokens is None:
                return 0
            return max(0, max_tokens - (getattr(request, "num_output_tokens", 0) or 0))

        out: dict[int, int] = {}
        for sched in self.lanes:
            for request in [*sched.running, *getattr(sched, "hidden_decodes", ())]:
                row = self._req_to_row.get(getattr(request, "request_id", None))
                if row is not None:
                    out[row] = left(request)
        waiting = {r.request_id: r for _, r, _, _, _ in predicted}
        for req_id, row in self._affine_rows.items():
            if row not in out and req_id in waiting:
                out[row] = left(waiting[req_id])
        return out

    def _least_loaded_lane(self) -> int:
        """The least-loaded lane.

        Scores each lane ``waiting * 4 + running`` and picks the lowest
        (ties resolve to the lowest lane index). This is intentionally the same
        load score vLLM uses to route requests across DP engines
        (``DPLBAsyncMPClient.get_core_engine_for_request`` in
        ``vllm/v1/engine/core_client.py``): queued requests are weighted more
        heavily than running ones because each will cost a future prefill. The
        lane coordinator stands in for vLLM's multi-process DP load balancer, so
        it keeps the same policy.

        Assignment is static: a request is bound to one lane at admission
        (recorded in the coordinator's maps) and never migrates,
        exactly as vLLM DP binds each request to one engine at intake with no
        later migration. So a lane can sit idle while another has queued work,
        the same as an idle DP rank. Cross-lane rebalancing (e.g. work-stealing)
        is a possible future follow-up.
        """
        best_lane = 0
        best_score: int | None = None
        for lane in range(self.num_lanes):
            score = self._lane_load(lane)
            if best_score is None or score < best_score:
                best_score = score
                best_lane = lane
        return best_lane

    def _local_prefill_intent(self, sched: TTScheduler) -> int:
        """Whether this lane *wants* to prefill this step (1) or not (0).

        A lane wants to prefill when it has queued requests and either nothing
        running (so it must prefill to make progress) or spare capacity to admit
        more alongside its running decodes.

        A partial prefill continuation always wants to prefill, even with the
        lane at capacity: it already holds one of those slots and only a
        prefill step can advance it.

        ``skipped_waiting`` holds prefill requests blocked on grammar
        compilation. We want to try to schedule them, because otherwise the
        base scheduler won't revisit and promote them - decode intent hides
        that queue.
        """
        has_waiting = sched.has_admissible_waiting()
        has_running = bool(sched.running)
        has_partial_prefill = any(r.is_prefill_chunk for r in sched.running)
        has_capacity = len(sched.running) < self._per_lane_max
        return int(
            has_partial_prefill or (has_waiting and ((not has_running) or has_capacity))
        )

    def _negotiate_forced_mode(self) -> TTSchedulingMode:
        """Pick the single mode (prefill- or decode-only) all lanes will run.

        The device executes all lanes together and cannot mix prefill with
        decode, so the lanes must agree. If *any* lane wants to prefill, the
        whole step is prefill-only; otherwise it is decode-only. Lanes without
        work for the chosen mode simply contribute an empty batch.

        With a ``RefillPolicy`` (speculative decoding) a prefill the lanes ask
        for may be held, and the step decodes instead, while near-done requests
        drain so their slots refill together (``_refill_holds``).
        """
        intent = max(self._local_prefill_intent(sched) for sched in self.lanes)
        self._refill_gather_released = False
        if intent:
            was_gathering = self._refill is not None and getattr(
                self._refill, "gathering", False
            )
            if self._refill_holds():
                intent = 0
            elif was_gathering:
                # The refill policy already gathered this wave. Do not
                # charge it another ordinary arrival-gather window.
                self._refill_gather_released = True
        elif self._refill is not None:
            self._refill.reset()
        return TTSchedulingMode.from_prefill_intent(intent)

    def _refill_holds(self) -> bool:
        """Whether the refill policy holds this step's prefill (False without a
        policy). Counts, over the lanes, the free slots, the waiting requests
        (``waiting`` and grammar-blocked ``skipped_waiting``) a free slot of
        their own lane can take now (requests never move between lanes), the
        tokens each running decode has left to its ``max_tokens`` and the
        partial prefills (``_awaits_prompt_chunk``; a request whose last prompt
        chunk is in flight counts as a decode: it is fresh, never near done)."""
        if self._refill is None:
            return False
        free_slots = admissible = 0
        remaining: dict[str, int] = {}
        continuation = False
        for sched in self.lanes:
            held = getattr(sched, "held", ())
            queued = sum(
                getattr(request, "request_id", None) not in held
                for request in sched.waiting
            ) + len(getattr(sched, "skipped_waiting", ()) or ())
            free = max(0, self._per_lane_max - len(sched.running))
            free_slots += free
            admissible += min(queued, free)
            for request in sched.running:
                if _awaits_prompt_chunk(request):
                    continuation = True
                else:
                    remaining[request.request_id] = max(
                        0, request.max_tokens - request.num_output_tokens
                    )
        return self._refill.hold(free_slots, admissible, remaining, continuation)

    def _gather(self, forced_mode: TTSchedulingMode) -> TTSchedulingMode:
        """Turn a wanted prefill step into a decode step (empty when nothing
        decodes) while the newest waiting request arrived less than
        ``GATHER_QUIET_S`` ago, unless the oldest has waited ``GATHER_MAX_S``.

        A prefill step lasts as long as a whole pass whatever its size (every
        chip runs the same program), so requests that arrive a few milliseconds
        apart (a closed-loop client's successors, a burst) should share one;
        scheduled as they come, the first arrivals take a pass (or a row split)
        of their own and the rest pay another. A partial prefill never waits (a
        decode step cannot advance it). Only requests this step could admit
        count: not held for their row, on a lane with a free slot. A
        concurrency-1 successor waits GATHER_SINGLETON_S instead (see there).
        """
        now = self._now()
        busy = any(sched.running for sched in self.lanes)
        if busy:
            self._last_busy = now
        if forced_mode != TTSchedulingMode.PREFILL_ONLY:
            self._frontend_wait_since = None
            return forced_mode

        def partial(request) -> bool:
            # Under async scheduling a request whose whole prefill is in the
            # step in flight is still ``is_prefill_chunk`` (vLLM counts a
            # placeholder for its pending output token), yet it decodes next:
            # only tokens not yet scheduled make a partial prefill. Compare
            # with ``num_tokens`` (prompt plus real outputs, no placeholders):
            # a preempted request that has recomputed its prompt still has its
            # generated tokens to recompute.
            if not request.is_prefill_chunk:
                return False
            computed = getattr(request, "num_computed_tokens", None)
            tokens = getattr(request, "num_tokens", None)
            return computed is None or tokens is None or computed < tokens

        if any(partial(r) for sched in self.lanes for r in sched.running):
            self._gathering = False
            self._frontend_wait_since = None
            return forced_mode
        # Every waiting request keeps its arrival time while it waits (a held
        # request, or one on a full lane, is timed from when it arrived once it
        # can go). Only the ones this step could admit count: not held, on a
        # lane with a free slot. A request on a full lane cannot prefill with a
        # fresh one on another lane, so it neither cuts that gather short (its
        # old arrival against GATHER_MAX_S) nor extends it.
        waiting, admissible = set(), set()
        for sched in self.lanes:
            has_room = len(sched.running) < self._per_lane_max
            held = getattr(sched, "held", ())
            for req_id in (getattr(r, "request_id", None) for r in sched.waiting):
                if req_id is None:
                    continue
                waiting.add(req_id)
                if has_room and req_id not in held:
                    admissible.add(req_id)
        self._arrived = {k: v for k, v in self._arrived.items() if k in waiting}
        times = [self._arrived[k] for k in admissible if k in self._arrived]
        # Also after a refill gather released the wave: its short window ends
        # before the successors of long prompts are all tokenized.
        coming = self._frontend_coming(len(admissible))
        idle = now - self._last_arrival >= self._gather_frontend_idle_s
        expired = bool(times) and now - min(times) >= self._gather_frontend_max_s
        if times and coming and not idle and not expired:
            if self._frontend_wait_since is None:
                logger.debug(
                    "Gather: %d waiting request(s), %d more in the API server:"
                    " the prefill waits for them (until none arrives for %.0f s,"
                    " at most %.0f s)",
                    len(times),
                    coming,
                    self._gather_frontend_idle_s,
                    self._gather_frontend_max_s,
                )
                self._frontend_wait_since = now
            return TTSchedulingMode.DECODE_ONLY
        if self._frontend_wait_since is not None:
            gave_up = ""
            if times and coming:
                # The wait gave up on requests the count still says are coming.
                reason = "the bound" if expired else "no arrival"
                gave_up = (
                    f", {coming} still not here ({reason}),"
                    f" {self._frontend_write_off()} written off"
                )
            logger.debug(
                "Gather: waited %.0f ms for the API server's requests, %d waiting"
                " now%s",
                1e3 * (now - self._frontend_wait_since),
                len(times),
                gave_up,
            )
            self._frontend_wait_since = None
        quiet = GATHER_QUIET_S
        successor = (
            self._last_wave_singleton
            and len(admissible) == 1
            and not busy
            and self._last_busy is not None
            and now - self._last_busy < GATHER_SUCCESSOR_S
        )
        if successor:
            quiet = min(quiet, self._gather_singleton_s)
        if (
            not getattr(self, "_refill_gather_released", False)
            and times
            and now - max(times) < quiet
            and now - min(times) < GATHER_MAX_S
        ):
            if not self._gathering:
                logger.debug(
                    "Gather: %d waiting request(s), the newest %.0f ms ago:"
                    " waiting %.0f ms for more before the prefill",
                    len(times),
                    1e3 * (now - max(times)),
                    1e3 * quiet,
                )
                self._gathering = True
            return TTSchedulingMode.DECODE_ONLY
        if admissible:
            self._last_wave_singleton = len(admissible) == 1
        self._gathering = False
        return forced_mode

    def _frontend_coming(self, admissible: int) -> int:
        """Generation requests the API server accepted that have not reached
        the engine yet and that a prefill of the ``admissible`` waiting ones
        would leave a free slot for; 0 without the API server's count."""
        reader = self._frontend
        if reader is None or not self._gather_frontend_max_s:
            return 0
        counts = reader.counts()
        if counts is None:
            return 0
        on_the_way = self._frontend_on_the_way(counts)
        open_requests = counts[0] - counts[1]
        if open_requests <= 0 or on_the_way < 0:
            # Nothing can be on its way (the API server holds no request), or
            # more arrived than it accepted: the counts drifted, start afresh.
            self._frontend_offset += on_the_way
            self._frontend_missing = 0
            return 0
        free = sum(self._per_lane_max - len(sched.running) for sched in self.lanes)
        return max(0, min(on_the_way, open_requests, free - admissible))

    def _frontend_on_the_way(self, counts: tuple[int, int, int]) -> int:
        """Requests the API server accepted and did not refuse that have not
        reached the engine, by its ``counts``."""
        started, _, rejected = counts
        return started - rejected - self._arrivals_total - self._frontend_offset

    def _frontend_write_off(self) -> int:
        """Stop counting as on their way the requests that were already
        missing when the last request arrived -> how many. The ones accepted
        since then stay counted. One that arrives after all makes the arrivals
        exceed the count, which ``_frontend_coming`` corrects."""
        counts = self._frontend.counts()
        if counts is None:
            return 0
        stale = max(0, min(self._frontend_missing, self._frontend_on_the_way(counts)))
        self._frontend_offset += stale
        self._frontend_missing -= stale
        return stale

    def _note_arrival(self, request_id: str, now: float) -> None:
        """A request reached the engine: when, and how many the API server's
        count still misses at this moment (``_frontend_write_off``)."""
        self._arrived[request_id] = now
        self._arrivals_total += 1
        self._last_arrival = now
        counts = self._frontend.counts() if self._frontend is not None else None
        self._frontend_missing = (
            max(0, self._frontend_on_the_way(counts)) if counts is not None else 0
        )

    def _schedule_all_lanes(
        self, forced_mode: TTSchedulingMode
    ) -> list[SchedulerOutput]:
        """Run every lane scheduler under ``forced_mode``.

        Idle lanes are scheduled too (rather than short-circuited to an empty
        output) so each lane drains its own pending ``finished_req_ids`` for the
        runner's cleanup; an empty schedule for an idle lane is cheap.

        No ``try/finally`` is needed to restore ``DEFAULT`` mode. Every lane's
        forced mode is set here immediately before its ``schedule()`` call and
        read only by that one call, so it never persists in a meaningful way
        across coordinator steps: the next ``_schedule_all_lanes`` re-sets it
        before scheduling again. A mid-loop ``schedule()`` exception fails the
        whole engine step, and any lane left in ``forced_mode`` is harmless
        because it is overwritten before it is next read. The reset after each
        call simply keeps lanes in a tidy ``DEFAULT`` state between steps.
        """
        lane_outputs: list[SchedulerOutput] = []
        for sched in self.lanes:
            sched.set_forced_mode(forced_mode)
            lane_outputs.append(sched.schedule())
            sched.set_forced_mode(TTSchedulingMode.DEFAULT)
        return lane_outputs

    # ------------------------------------------------------------------
    # SchedulerInterface: scheduling
    # ------------------------------------------------------------------

    def _lane_for_req(self, req_id: str) -> int:
        return self._req_to_lane[req_id]

    def _prefix_hit_limit(self, lane: int, request: Request) -> int:
        """How many leading tokens of ``request`` its row's KV already holds.

        Called by the lane's KV cache manager when it looks the request up in
        the prefix cache (``TTScheduler.set_prefix_hit_limit``). vLLM's cache is
        per lane, but this model's KV is per row: a block another row computed
        does not help. So the request claims the free row of its lane whose KV
        shares the longest prefix with it, and the hit is capped there; vLLM
        then rounds the hit down to whole blocks.

        A row is free when no running request of the lane holds it: a request
        that finished or was preempted since the last step has already left
        ``running`` but gives its row back only in ``_build_step_plan``. The
        decodes a prefill-only pass hides from ``running`` while this lookup
        runs (``TTScheduler.hidden_decodes``) still hold theirs. A row claimed
        by an earlier lookup this step is taken. A row reserved for another
        pending request (``_affine_rows``) is taken only when no other row is
        free, so a request without a hit there does not prefill over the KV
        that request was routed for.
        """
        running = self._held_rows(lane)
        claimed = {row for row, _ in self._claimed_rows.values()}
        held = running | claimed
        first = lane * self._per_lane_max
        free_rows = [
            row for row in range(first, first + self._per_lane_max) if row not in held
        ]
        if not free_rows:
            logger.debug(
                "Prefix lookup %s: lane %d has no free row", request.request_id, lane
            )
            return 0
        tokens = request.all_token_ids

        def held_prefix(row: int) -> int:
            row_tokens, num_computed = self._row_kv.get(row, ((), 0))
            return common_prefix_length(tokens, row_tokens, num_computed)

        reserved = {
            row
            for req_id, row in self._affine_rows.items()
            if req_id != request.request_id
        }
        candidates = [row for row in free_rows if row not in reserved] or free_rows
        if any(held_prefix(row) >= self._block_size for row in candidates):
            # Ties: a row with the prefix's snapshots, then the lowest row.
            row = max(candidates, key=lambda r: (held_prefix(r), self._reuse_rank(r)))
        else:
            # No hit (vLLM's are whole blocks): the row cheapest to overwrite,
            # not one holding a prefix another request may still reuse.
            row = min(candidates, key=self._overwrite_rank)
        hit = held_prefix(row)
        self._claimed_rows[request.request_id] = (row, hit)
        affine = self._affine_rows.get(request.request_id)
        note = ""
        if affine is not None and affine != row:
            why = (
                "busy"
                if affine in running
                else "claimed by another request"
                if affine in claimed
                else "passed over"
            )
            note = f", routed for row {affine} ({held_prefix(affine)} tokens): {why}"
        logger.debug(
            "Prefix lookup %s: lane %d, row %d, hit %d%s",
            request.request_id,
            lane,
            row,
            hit,
            note,
        )
        return hit

    def _touch_row(self, row: int) -> None:
        self._row_tick += 1
        self._row_used[row] = self._row_tick

    def _reuse_rank(self, row: int) -> int:
        """1 for a row a slot prefill filled (it holds the prefix's snapshots),
        0 for one a row split filled: preferred among equally long prefixes."""
        return int(row not in self._split_rows)

    def _overwrite_rank(self, row: int) -> tuple[int, int]:
        """How cheap the row's KV is to overwrite (lower: cheaper): an empty
        row (no prompt recorded) first, then the least recently used."""
        return (int(row in self._row_kv), self._row_used.get(row, 0))

    def _record_row_kv(
        self, lane_outputs: list[SchedulerOutput]
    ) -> dict[int, tuple[list[int], int]]:
        """Note what each row this prefill step writes holds -> what it will
        hold once the step has run.

        Only the prompt is recorded: a hit never covers output tokens, so
        their KV is not tracked. A row's KV keeps a finished or preempted
        request's tokens until another request prefills over them, which is
        what makes a later hit on that row real.

        Until the device has run the step, the row holds only the tokens the
        request had before it (its resumed prefix, or its own earlier chunks):
        that is recorded now, as the device starts overwriting the rest. The
        tokens this step writes are returned, for ``update_from_output`` to
        commit when the step's output comes back. With async scheduling the
        next step is scheduled before that, so it may not hit them yet.
        """
        after: dict[int, tuple[list[int], int]] = {}
        self._prefill_step += 1
        for sched, lane_output in zip(self.lanes, lane_outputs, strict=True):
            for req_id, num_tokens in lane_output.num_scheduled_tokens.items():
                request = sched.requests.get(req_id)
                row = self._req_to_row.get(req_id)
                if request is None or row is None or request.prompt_token_ids is None:
                    continue
                # The base scheduler already advanced num_computed_tokens past
                # this step's tokens. A copy: vLLM extends a streaming session's
                # prompt in place (``Scheduler._update_request_as_session``), and
                # the record must stay what the row's KV holds.
                tokens = list(request.prompt_token_ids)
                end = request.num_computed_tokens
                start = end - num_tokens
                self._row_kv[row] = (tokens, min(start, request.num_prompt_tokens))
                self._row_step[row] = self._prefill_step
                self._split_rows.discard(row)  # a row split marks it again
                self._touch_row(row)
                after[row] = (tokens, min(end, request.num_prompt_tokens))
        return after

    def _commit_row_kv(self, row_kv_after: dict[int, tuple[list[int], int]]) -> None:
        """Advertise what a step that ran wrote. A row a later step has
        prefilled since (or ``reset_prefix_cache`` cleared) keeps that state:
        only a record this step made is extended."""
        for row, (tokens, num_computed) in row_kv_after.items():
            current = self._row_kv.get(row)
            if current is not None and current[0] is tokens:
                self._row_kv[row] = (tokens, num_computed)

    def _forget_overwritten_rows(self, state: _LaneStepState) -> None:
        """The step was a row-split prefill: the model ran its one request on
        every lane row, overwriting every row's KV, so only that request's row
        holds a prompt now. Forget every other row a step scheduled before this
        one wrote (committed since or not: its prefill ran before the split),
        keeping those a later step has prefilled since (they ran after it), and
        the affinity reservations of the rows forgotten: a request routed there
        would only find a miss."""
        forgotten = {
            row
            for row in self._row_kv
            if row not in state.row_kv_after
            and self._row_step.get(row, 0) < state.prefill_step
        }
        for row in forgotten:
            del self._row_kv[row]
            self._row_step.pop(row, None)
        self._split_rows |= set(state.row_kv_after)  # the split request's row
        self._affine_rows = {
            req_id: row
            for req_id, row in self._affine_rows.items()
            if row not in forgotten
        }

    def _assign_slot(self, req_id: str, lane: int) -> int:
        existing = self._req_to_row.get(req_id)
        if existing is not None:
            return existing
        # The request gets its row now: whatever its affinity reserved is done.
        self._affine_rows.pop(req_id, None)
        free_slots = self._free_slots_by_lane[lane]
        if not free_slots:
            raise ValueError(
                f"lane {lane} has no free slot (capacity {self._per_lane_max})"
            )
        # The row the request's prefix-cache lookup claimed: its hit was
        # checked against that row's KV, so with a hit it must land there.
        claim = self._claimed_rows.get(req_id)
        if claim is not None:
            row, hit = claim
            if row % self._per_lane_max in free_slots:
                free_slots.remove(row % self._per_lane_max)
                self._req_to_row[req_id] = row
                return row
            if hit > 0:
                raise RuntimeError(
                    f"request {req_id!r} has a {hit}-token prefix-cache hit on "
                    f"row {row}, which is not free"
                )
        # Any other request takes the lowest free row no other request of this
        # step claimed (one that skipped the prefix cache has no claim), so it
        # cannot take the row another request's hit depends on. There is always
        # one: the lane admits no more new requests than it has free rows (its
        # running cap is checked before each lookup), and ``_build_step_plan``
        # drops the claims of requests it did not schedule. Running out means
        # the rows and the lane's running set disagree: fail here rather than
        # give this request a row another request's hit depends on.
        claimed = {
            row % self._per_lane_max
            for other, (row, _) in self._claimed_rows.items()
            if other != req_id and row // self._per_lane_max == lane
        }
        unclaimed = [s for s in free_slots if s not in claimed]
        local_slot = min(
            unclaimed,
            key=lambda s: self._overwrite_rank(lane * self._per_lane_max + s),
            default=None,
        )
        if local_slot is None:
            raise RuntimeError(
                f"lane {lane} has no unclaimed free row for request {req_id!r}: "
                f"free {free_slots}, claimed by other requests {sorted(claimed)}"
            )
        free_slots.remove(local_slot)
        row = lane * self._per_lane_max + local_slot
        self._req_to_row[req_id] = row
        return row

    def _release_slot(self, req_id: str) -> None:
        row = self._req_to_row.pop(req_id, None)
        if row is None:
            return
        lane = row // self._per_lane_max
        local_slot = row % self._per_lane_max
        free_slots = self._free_slots_by_lane[lane]
        if local_slot not in free_slots:
            free_slots.append(local_slot)
            free_slots.sort()

    def _lane_of_scheduled_reqs(
        self, lane_outputs: list[SchedulerOutput]
    ) -> dict[str, int]:
        lane_of_req: dict[str, int] = {}
        for lane, lane_output in enumerate(lane_outputs):
            for req_id in lane_output.num_scheduled_tokens:
                lane_of_req[req_id] = lane
        return lane_of_req

    def _build_step_plan(
        self,
        lane_outputs: list[SchedulerOutput],
        merged: SchedulerOutput,
        is_decode: bool,
    ) -> TTStepPlan:
        lane_of_req = self._lane_of_scheduled_reqs(lane_outputs)
        for req_id in merged.finished_req_ids:
            self._release_slot(req_id)
            self._req_to_lane.pop(req_id, None)
            # Finished (or aborted) before it got a row.
            self._affine_rows.pop(req_id, None)

        # A preempted request gives its row back at once, because its running
        # slot is already back: ``Scheduler._preempt_request`` pops it from
        # ``running``, so the lane admits a replacement on the next prefill step
        # and ``_assign_slot`` finds no free row, killing the engine core.
        # Holding the row buys nothing, its KV having been freed and
        # ``num_computed_tokens`` reset, so the resume re-prefills and rewrites
        # whatever row it lands on. The lane binding stays: the request resumes
        # in the lane whose KV cache manager and queues still hold it.
        # ``TTLaneInputBatch.apply_step_plan`` releases the same row in this same
        # step, so the row is free on both sides before anything is placed there.
        # ``preempted_req_ids`` is typed optional, hence the ``or ()``.
        for req_id in merged.preempted_req_ids or ():
            self._release_slot(req_id)

        resumed_req_ids = set(merged.scheduled_cached_reqs.resumed_req_ids)
        for req_id in resumed_req_ids:
            self._release_slot(req_id)

        # A request looked up but not scheduled (its KV blocks did not fit, which
        # ends the lane's waiting loop) holds no row: its claim must not keep a
        # row from the requests that were scheduled.
        self._claimed_rows = {
            req_id: claim
            for req_id, claim in self._claimed_rows.items()
            if req_id in merged.num_scheduled_tokens
        }

        for req_id in merged.num_scheduled_tokens:
            lane = lane_of_req.get(req_id, self._req_to_lane.get(req_id))
            if lane is None:
                raise KeyError(f"no TT lane recorded for scheduled request {req_id!r}")
            self._req_to_lane[req_id] = lane
            self._assign_slot(req_id, lane)

        scheduled_pairs = [
            (req_id, self._req_to_row[req_id])
            for req_id in merged.num_scheduled_tokens
            if req_id in self._req_to_row
        ]
        scheduled_pairs.sort(key=lambda item: item[1])
        scheduled_req_ids = tuple(req_id for req_id, _ in scheduled_pairs)
        scheduled_rows = tuple(row for _, row in scheduled_pairs)
        capacity = self.num_lanes * self._per_lane_max
        input_rows = tuple(range(capacity)) if is_decode else scheduled_rows
        if is_decode:
            batch_size_per_dp = tuple([self._per_lane_max] * self.num_lanes)
            prefill_empty_slots = None
            prefill_occupied_slots = None
        else:
            per_lane_counts = [0] * self.num_lanes
            for row in scheduled_rows:
                per_lane_counts[row // self._per_lane_max] += 1
            batch_size_per_dp = tuple(per_lane_counts)
            prefill_empty_slots = scheduled_rows
            prefilling = set(scheduled_rows)
            prefill_occupied_slots = tuple(
                sorted(
                    row for row in self._req_to_row.values() if row not in prefilling
                )
            )
        return TTStepPlan(
            is_decode=is_decode,
            capacity=capacity,
            scheduled_req_ids=scheduled_req_ids,
            scheduled_rows=scheduled_rows,
            input_rows=input_rows,
            req_id_to_row=dict(self._req_to_row),
            batch_size_per_dp=batch_size_per_dp,
            prefill_empty_slots=prefill_empty_slots,
            prefill_occupied_slots=prefill_occupied_slots,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # Claims last one step: a request looked up but not scheduled looks
        # itself up again, against the rows as they are then.
        self._claimed_rows = {}
        self._update_holds()
        forced_mode = self._gather(self._negotiate_forced_mode())
        lane_outputs = self._schedule_all_lanes(forced_mode)
        merged = merge_lane_scheduler_outputs(lane_outputs)

        # Decode fallback: a forced prefill step can schedule zero tokens (KV
        # pressure means no prefill fits). If any lane has running decodes,
        # falling back to a decode-only step keeps them advancing - without
        # this the step makes no global progress and the engine livelocks.
        # Mirrors the base scheduler's DEFAULT-mode fallback, which the forced
        # mode bypasses. Partial prefills do not count: a decode step cannot
        # advance them, so falling back on their account would livelock too.
        if (
            forced_mode == TTSchedulingMode.PREFILL_ONLY
            and merged.total_num_scheduled_tokens == 0
            and any(
                any(not r.is_prefill_chunk for r in sched.running)
                for sched in self.lanes
            )
        ):
            # The discarded prefill pass already drained each lane's
            # finished/freed-encoder bookkeeping and may have preempted a
            # partial prefill (which a prefill pass keeps in ``running``, and
            # ``_preempt_request`` frees the KV of before this pass is thrown
            # away); carry all of it onto the decode pass so the runner still
            # releases that state and the preempted row.
            carried_finished = merged.finished_req_ids
            carried_free_encoder = merged.free_encoder_mm_hashes
            carried_preempted = merged.preempted_req_ids
            forced_mode = TTSchedulingMode.DECODE_ONLY
            lane_outputs = self._schedule_all_lanes(forced_mode)
            merged = merge_lane_scheduler_outputs(lane_outputs)
            merged.finished_req_ids |= carried_finished
            merged.free_encoder_mm_hashes = (
                carried_free_encoder + merged.free_encoder_mm_hashes
            )
            if carried_preempted:
                merged.preempted_req_ids = (
                    merged.preempted_req_ids or set()
                ) | carried_preempted

        is_decode = forced_mode == TTSchedulingMode.DECODE_ONLY
        plan = self._build_step_plan(lane_outputs, merged, is_decode)
        row_kv_after, prefill_step = {}, 0
        if self._row_local_kv_cache and not is_decode:
            row_kv_after = self._record_row_kv(lane_outputs)
            prefill_step = self._prefill_step
        _set_tt_step_state(
            merged,
            _LaneStepState(
                lane_outputs=lane_outputs,
                plan=plan,
                row_kv_after=row_kv_after,
                prefill_step=prefill_step,
            ),
        )
        return merged

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Mirrors the base scheduler, but over the union of every lane's
        # requests (request IDs are globally unique). Row order within the
        # bitmask is irrelevant: the runner remaps rows back to batch positions
        # by request ID via reorder_grammar_bitmask_for_tt_batch.
        requests: dict[str, Request] = {}
        for sched in self.lanes:
            requests.update(sched.requests)
        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := requests.get(req_id)) and req.use_structured_output
        ]
        if not structured_output_request_ids:
            return None
        bitmask = self.structured_output_manager.grammar_bitmask(
            requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    # ------------------------------------------------------------------
    # SchedulerInterface: output handling
    # ------------------------------------------------------------------

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        state = _get_tt_step_state(scheduler_output)
        if state is None:
            return {}

        # Each lane scheduler processes only its own SchedulerOutput. The merged
        # model_runner_output is passed through unchanged: its req_id_to_index
        # spans all lanes and the per-request dicts are keyed by (globally
        # unique) request ID, and the base update loop is driven by the lane's
        # num_scheduled_tokens, so a lane only ever touches its own requests.
        per_lane_outputs: list[dict[int, EngineCoreOutputs]] = [
            sched.update_from_output(lane_output, model_runner_output)
            for sched, lane_output in zip(self.lanes, state.lane_outputs, strict=True)
        ]
        merged = self._merge_engine_core_outputs(per_lane_outputs)
        # The step ran: its prefills' KV is on the rows now.
        if is_row_split_prefill(model_runner_output):
            self._forget_overwritten_rows(state)
        self._commit_row_kv(state.row_kv_after)

        # Lanes never report stats; attach the coordinator's aggregate stats
        # here, mirroring the base scheduler's placement.
        stats = self.make_stats()
        if stats is not None:
            eco = next(iter(merged.values()), None)
            if eco is None:
                merged[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats
        return merged

    @staticmethod
    def _merge_engine_core_outputs(
        per_lane_outputs: list[dict[int, EngineCoreOutputs]],
    ) -> dict[int, EngineCoreOutputs]:
        """Merge per-lane ``{client_index: EngineCoreOutputs}`` dicts.

        Concatenates each client's request outputs and unions its
        finished-request set. Lists/sets are rebound to fresh objects rather
        than mutated in place to avoid touching msgspec defaults.
        """
        merged: dict[int, EngineCoreOutputs] = {}
        for lane_dict in per_lane_outputs:
            for client_index, eco in lane_dict.items():
                existing = merged.get(client_index)
                if existing is None:
                    merged[client_index] = eco
                    continue
                if eco.outputs:
                    existing.outputs = existing.outputs + eco.outputs
                if eco.finished_requests:
                    if existing.finished_requests is None:
                        existing.finished_requests = set(eco.finished_requests)
                    else:
                        existing.finished_requests = (
                            existing.finished_requests | eco.finished_requests
                        )
        return merged

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for sched in self.lanes:
            sched.update_draft_token_ids(draft_token_ids)

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        state = _get_tt_step_state(scheduler_output)
        if state is None:
            return
        for sched, lane_output in zip(self.lanes, state.lane_outputs, strict=True):
            sched.update_draft_token_ids_in_output(draft_token_ids, lane_output)

    # ------------------------------------------------------------------
    # SchedulerInterface: request lifecycle
    # ------------------------------------------------------------------

    def add_request(self, request: Request) -> None:
        now = self._now()
        self._note_arrival(request.request_id, now)
        logger.debug("Arrival %s at %.3f s", request.request_id, now)
        # Bind the request before handing it to a lane scheduler. The binding is
        # coordinator-owned state; the shared vLLM Request object stays generic.
        lane = self._req_to_lane.get(request.request_id)
        if lane is None:
            lane = self._pick_lane(request)
            self._req_to_lane[request.request_id] = lane
        self.lanes[lane].add_request(request)

    def finish_requests(
        self,
        request_ids: str | Iterable[str],
        finished_status: RequestStatus,
    ) -> None:
        # Broadcast to every lane; a lane no-ops for IDs it does not hold, so no
        # request->lane map is needed.
        for sched in self.lanes:
            sched.finish_requests(request_ids, finished_status)

    # ------------------------------------------------------------------
    # SchedulerInterface: queries / lifecycle
    # ------------------------------------------------------------------

    def get_num_unfinished_requests(self) -> int:
        return sum(sched.get_num_unfinished_requests() for sched in self.lanes)

    def has_finished_requests(self) -> bool:
        return any(sched.has_finished_requests() for sched in self.lanes)

    def get_request_counts(self) -> tuple[int, int]:
        num_running = 0
        num_waiting = 0
        for sched in self.lanes:
            running, waiting = sched.get_request_counts()
            num_running += running
            num_waiting += waiting
        return num_running, num_waiting

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        results = [
            sched.reset_prefix_cache(reset_running_requests, reset_connector)
            for sched in self.lanes
        ]
        if all(results):
            # vLLM no longer holds those blocks; nothing may hit the rows' KV
            # until a prefill records it again.
            self._row_kv.clear()
            self._row_step.clear()
            self._split_rows.clear()
            self._affine_rows.clear()
        return all(results)

    def reset_encoder_cache(self) -> None:
        for sched in self.lanes:
            sched.reset_encoder_cache()

    @property
    def pause_state(self) -> PauseState:
        # Lanes advance in lockstep on one negotiated step, so their pause state
        # is uniform; report the first lane's.
        return self.lanes[0].pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        for sched in self.lanes:
            sched.set_pause_state(pause_state)

    def make_stats(self) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        num_running, num_waiting = self.get_request_counts()
        kv_cache_usage = sum(
            sched.kv_cache_manager.usage for sched in self.lanes
        ) / len(self.lanes)
        # Speculative decoding (model-owned drafts): each lane recorded its
        # requests' drafts and accepted tokens per position; report the sum.
        spec_decoding_stats = None
        for sched in self.lanes:
            take = getattr(sched, "take_spec_decoding_stats", None)
            lane_spec = take() if take is not None else None
            if lane_spec is not None:
                spec_decoding_stats = merge_spec_decoding_stats(
                    spec_decoding_stats, lane_spec
                )
        return SchedulerStats(
            num_running_reqs=num_running,
            num_waiting_reqs=num_waiting,
            kv_cache_usage=kv_cache_usage,
            prefix_cache_stats=sum_prefix_cache_stats(
                sched.kv_cache_manager.make_prefix_cache_stats() for sched in self.lanes
            ),
            spec_decoding_stats=spec_decoding_stats,
        )

    def shutdown(self) -> None:
        for sched in self.lanes:
            sched.shutdown()

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return None
