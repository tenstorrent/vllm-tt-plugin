# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

import os
import sys
import time
from enum import Enum
from typing import TYPE_CHECKING, cast

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_tt_plugin.config import (
    get_tt_adaptive_block_max_prompt_tokens,
    get_tt_block_kv_extent_tokens,
    get_tt_data_parallel_size,
    get_tt_decode_interleave_config,
    get_tt_max_partial_prefills,
    get_tt_output_tokens_per_step,
    get_tt_prefill_chunk_alignment,
    get_tt_prefill_first_step_tokens,
    get_tt_prefill_row_aware,
    get_tt_prefill_step_quantum,
    get_tt_prefill_step_unit,
    get_tt_prefill_zone_align,
    get_tt_prefill_zone_cut,
    get_tt_prefix_hit_policy,
    round_tt_prefix_hit,
    get_tt_spec_plan,
    is_tt_adaptive_block_output_model,
    is_tt_block_output_model,
    tt_requests_cannot_resume,
)
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.prefill_rows import prefill_row_capacity
from vllm_tt_plugin.prefill_policy import Cand as _PolicyCand
from vllm_tt_plugin.prefill_policy import Holder as _PolicyHolder
from vllm_tt_plugin.prefill_policy import PolicyKnobs
from vllm_tt_plugin.prefill_policy import choose as _policy_choose
from vllm_tt_plugin import admit_tl
from vllm_tt_plugin.prefix_hooks import (
    cancel_model_hit,
    model_tier_nonempty,
    peek_model_home,
    plan_model_hit,
    prepare_model_hit,
    reset_model_tiers,
    take_restarts,
    take_retries,
)
from vllm_tt_plugin.tier_gate import TierGateConnector, request_pin, tier_enabled, tier_min_tokens
from vllm_tt_plugin.spec_admission import MODEL_OWNED_DRAFT_METHOD

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_tt_logger(__name__)

_TIER_MARGIN = 128  # (the model's resume margin: a hit leaves at least this many tokens to compute)

# ``SchedulerOutput`` has no backend metadata field. Like lane step state, this
# TT-only signal is attached to the mutable output object and therefore follows
# it through the executor serialization boundary. Counts, rather than a set of
# request IDs, identify exactly how many newest in-flight frames a wholesale
# prefix-cache reset made stale.
_TT_FORCED_RESET_DISCARD_COUNTS_ATTR = "_tt_forced_reset_discard_counts"
_TT_OUTPUT_FRAME_REQ_IDS_ATTR = "_tt_output_frame_req_ids"


def _mm_hook_args(request) -> dict:
    """TT_MM_PREFIX_KEYS=1: what the model's prefix hook needs to key its chain like vLLM's block hashes: the image spans ``mm = [(offset, length, identifier)]`` (vLLM ``mm_position`` /
    ``identifier`` of every ``mm_features`` item, sorted by offset) and the request's ``cache_salt``. Empty (the old hook call) with the switch off."""
    if os.environ.get("TT_MM_PREFIX_KEYS", "0") != "1":
        return {}
    out = {}
    feats = getattr(request, "mm_features", None)
    if feats:
        out["mm"] = sorted(
            (int(f.mm_position.offset), int(f.mm_position.length), getattr(f, "identifier", None)) for f in feats
        )
    salt = getattr(request, "cache_salt", None)
    if salt:
        out["salt"] = salt
    return out


def set_tt_forced_reset_discard_counts(
    scheduler_output: SchedulerOutput, counts: dict[str, int]
) -> None:
    if counts:
        set_tt_scheduler_output_field(
            scheduler_output, _TT_FORCED_RESET_DISCARD_COUNTS_ATTR, dict(counts)
        )


# A successful ``reset_prefix_cache`` must also drop the model-owned prefix state (``model.reset_prefix_cache()``, e.g. the DeepSeek-V4.1 host snapshots): the worker is
# another process, so the flag rides on the next ``SchedulerOutput`` like the discard counts above.
_TT_PREFIX_CACHE_RESET_ATTR = "_tt_prefix_cache_reset"


def get_tt_prefix_cache_reset(scheduler_output: SchedulerOutput) -> bool:
    return bool(getattr(scheduler_output, _TT_PREFIX_CACHE_RESET_ATTR, False))


def get_tt_forced_reset_discard_counts(
    scheduler_output: SchedulerOutput,
) -> dict[str, int]:
    return dict(getattr(scheduler_output, _TT_FORCED_RESET_DISCARD_COUNTS_ATTR, {}))


# Per-step block-output reconciliation decisions, keyed by request id. Attached
# to the ``SchedulerOutput`` -- the ONLY object that re-associates a step's
# output with the scheduling decision that produced it: under async scheduling
# ``schedule()`` for step K+1 (which mutates per-``Request`` state) runs BEFORE
# ``update_from_output`` commits step K, so a single overwritten ``Request``
# slot would hand step K's commit the K+1 decision. The engine core holds each
# in-flight step's ``SchedulerOutput`` in its batch queue and passes it back to
# ``update_from_output``, so a map carried here always matches the output being
# committed (in sync mode the pairing is trivially the same step). Mirrors the
# forced-reset-count pattern above.
_TT_BLOCK_STEP_DECISIONS_ATTR = "_tt_block_step_decisions"


def set_tt_block_step_decisions(
    scheduler_output: SchedulerOutput, decisions: dict[str, bool]
) -> None:
    set_tt_scheduler_output_field(
        scheduler_output, _TT_BLOCK_STEP_DECISIONS_ATTR, dict(decisions)
    )


def get_tt_block_step_decisions(
    scheduler_output: SchedulerOutput,
) -> dict[str, bool]:
    return dict(getattr(scheduler_output, _TT_BLOCK_STEP_DECISIONS_ATTR, {}))


# The lane coordinator's per-step state; see ``lane_scheduler.py``.
_TT_STEP_STATE_ATTR = "_tt_step_state"

# Pre-bind (pone, TT_PREFILL_PREBIND=1, default off; ``TTScheduler._maybe_prebind``): ``[(request_id, user, hit_tokens, num_tokens)]`` on a decode step; the runner hands each
# to the model's ``pone_prebind`` before that step's decode forward (user -1: the model takes the user it reserved for the request in ``plan_hit``).
_TT_PONE_PREBIND_ATTR = "_tt_pone_prebind"
# Pre-bind cancels (``[(request_id, why)]``): a pre-bound request is index-bound in the model (user, pages, P's deferred plan), so its cancel and any re-plan
# go through the runner on the model thread (``model.pone_prebind_cancel``, before the step's pre-binds and forward), never through the scheduler-thread hook.
_TT_PONE_PREBIND_CANCEL_ATTR = "_tt_pone_prebind_cancel"


def get_tt_pone_prebind(scheduler_output: SchedulerOutput) -> list:
    return list(getattr(scheduler_output, _TT_PONE_PREBIND_ATTR, ()) or ())


def get_tt_pone_prebind_cancel(scheduler_output: SchedulerOutput) -> list:
    return list(getattr(scheduler_output, _TT_PONE_PREBIND_CANCEL_ATTR, ()) or ())

# Every attribute TT attaches to a ``SchedulerOutput`` beside its dataclass fields.
# Code that rebuilds a ``SchedulerOutput`` from those fields alone drops these, and
# carries them over with ``carry_tt_scheduler_output_fields``.
TT_SCHEDULER_OUTPUT_FIELDS = (
    _TT_FORCED_RESET_DISCARD_COUNTS_ATTR,
    _TT_OUTPUT_FRAME_REQ_IDS_ATTR,
    _TT_BLOCK_STEP_DECISIONS_ATTR,
    _TT_STEP_STATE_ATTR,
    _TT_PREFIX_CACHE_RESET_ATTR,
    _TT_PONE_PREBIND_ATTR,
    _TT_PONE_PREBIND_CANCEL_ATTR,
)


def set_tt_scheduler_output_field(
    scheduler_output: SchedulerOutput, name: str, value
) -> None:
    """Attach a TT field; ``carry_tt_scheduler_output_fields`` copies only these."""
    if name not in TT_SCHEDULER_OUTPUT_FIELDS:
        raise ValueError(
            f"TT SchedulerOutput field {name!r} is not in TT_SCHEDULER_OUTPUT_FIELDS "
            f"{TT_SCHEDULER_OUTPUT_FIELDS}"
        )
    setattr(scheduler_output, name, value)


def carry_tt_scheduler_output_fields(
    src: SchedulerOutput, dst: SchedulerOutput
) -> None:
    """Copy the TT fields set on ``src`` onto ``dst``."""
    for name in TT_SCHEDULER_OUTPUT_FIELDS:
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))


class TTSchedulingMode(Enum):
    DEFAULT = "default"
    DECODE_ONLY = "decode_only"
    PREFILL_ONLY = "prefill_only"

    @classmethod
    def from_prefill_intent(cls, prefill_intent: int) -> "TTSchedulingMode":
        if prefill_intent == 0:
            return cls.DECODE_ONLY
        if prefill_intent == 1:
            return cls.PREFILL_ONLY
        raise ValueError(f"Invalid TT scheduling intent: {prefill_intent}")


def spec_lookahead_tokens(plan, num_spec_tokens: int, method: str | None) -> int:
    """KV slots to reserve past a step's own tokens for a model-owned drafter.

    Such a drafter proposes for the next step inside the current one: after
    the accept walk commits, its fused body runs over the anchor plus every
    draft and writes K/V for those K+1 positions, none of which the current
    step's allocation covers. Upstream reserves lookahead only for the drafter
    methods it knows, and ``custom_class`` is not one of them, so without this
    reservation the rows that cross into the next block land in the null block
    and the first token that reads them diverges from plain decode.

    An ngram launch also carries an admitted plan, but its drafts come from the
    plugin and its target verifies them inside the step's own allocation, so it
    reserves nothing here.
    """
    if plan is None or num_spec_tokens <= 0 or method != MODEL_OWNED_DRAFT_METHOD:
        return 0
    return num_spec_tokens + 1


class TTDecodeInterleavePolicy:
    """Bounds how many consecutive prefill steps may stall running decodes.

    A TT step carries either prefill rows or decode rows, never both, so a
    prompt split into N chunks occupies N consecutive prefill steps and every
    running decode waits for all of them. This policy inserts decode-only steps
    into such a run. ``docs/SCHEDULING.md`` covers why, how the two counts
    interact, and what the defaults rest on.

    Three invariants the code depends on:

    - Reaching the decode allowance never forces prefill. It only stops the
      policy choosing decode; whether prefill then runs is up to the scheduler
      and to whether prefill work is pending.
    - ``has_running_decode`` must exclude partial-prefill continuations. A
      decode step cannot advance one, so interleaving on its account trades a
      productive prefill step for an empty one.
    - A decode step taken with no prefill pending is an ordinary decode, not
      part of an insertion, and clears both counters.
    """

    def __init__(self, vllm_config: "VllmConfig") -> None:
        (
            self._enabled,
            self._prefill_steps,
            self._decode_steps,
        ) = get_tt_decode_interleave_config(vllm_config)
        self._prefill_run = 0
        self._decode_run = 0

    def wants_decode_step(
        self, *, has_pending_prefill: bool, has_running_decode: bool
    ) -> bool:
        """Whether to spend this step on decode although prefill work is pending.

        ``has_running_decode`` must exclude partial-prefill continuations: a
        decode step cannot advance one, so interleaving on its account would
        trade a productive prefill step for an empty one.
        """
        if not self._enabled or not has_pending_prefill or not has_running_decode:
            return False
        return (
            self._prefill_run >= self._prefill_steps
            and self._decode_run < self._decode_steps
        )

    def record_step(self, *, is_decode: bool, prefill_pending: bool) -> None:
        """Advance the counters with the phase the step actually ran.

        Called for every step, including one that scheduled no tokens. A
        decode-only step that schedules nothing (upstream's running loop skips a
        request whose async placeholders have already reached ``max_tokens``)
        still consumes its decode allowance; leaving the counters untouched
        there would re-pick decode on every following step and livelock the
        engine on empty steps.

        ``prefill_pending`` says whether any prefill work existed when the step
        was chosen. A decode step taken with nothing pending is an ordinary
        decode, not part of an insertion, so it clears both counters: counting
        it would leave ``_prefill_run`` at its bound with part of the decode
        allowance already spent, and the next arriving prompt would then lose
        its first prefill step to an insertion it was never part of.
        """
        if not prefill_pending:
            self._prefill_run = 0
            self._decode_run = 0
            return
        if is_decode:
            self._decode_run += 1
            if self._decode_run >= self._decode_steps:
                # Allowance spent: require a fresh run of prefill steps before
                # the next insertion, which is what stops the policy from
                # holding the device in decode while a prompt waits.
                self._decode_run = 0
                self._prefill_run = 0
        else:
            self._prefill_run += 1
            self._decode_run = 0


def _row_match_count(sched, key: str, n: int = 1) -> None:
    """DSV41_ROW_MATCH_LOG=1 (default off): the row matcher's counters on ``sched`` (calls, cap_zero = no admission room this step, one_waiting,
    peek_none = no model answer, free_empty, kept = order unchanged, moves = requests moved ahead), one log line every 200 calls."""
    if os.environ.get("DSV41_ROW_MATCH_LOG", "0") != "1":
        return
    st = getattr(sched, "_row_match_stats", None)
    if st is None:
        st = dict(calls=0, cap_zero=0, one_waiting=0, peek_none=0, free_empty=0, kept=0, moves=0)
        try:
            sched._row_match_stats = st
        except AttributeError:
            return
    st[key] = st.get(key, 0) + n
    if key == "calls" and st["calls"] % 200 == 0:
        logger.info("TT scheduler: row-match stats %s", dict(st))


def zone_cut_piece_end(start: int, end: int, total: int, rows: int, unit: int, grid: int, align: bool = False) -> int:
    """Where a prefill piece ``[start, end)`` of a sequence of ``total`` tokens must end under the model's zone cut
    (capability ``prefill_zone_cut``: ``rows``, ``unit``, ``grid``). The model's tail zone is ``[total - rows, total)``;
    ``cut = floor(max(0, total - rows) / grid) * grid``. When the rest of the sequence does not fit one ``unit``
    (``total - start > unit``) and ``[cut, total)`` does, a piece that strictly contains the cut ends there, so the
    next piece ``[cut, total)`` is the zone as ONE unit. Otherwise ``end``, or with ``align`` (the capability's
    ``align``) ``unit_align_end``. Every cut lies on ``grid``.
    (DeepSeek-V4.1 P-only prefill: tt-metal ``p_tail.piece_end`` with ``PONE_TAIL_STAIR=split``.)"""
    if total - start <= unit:
        return end
    cut = max(0, total - rows) // grid * grid
    if start < cut < end and total - cut <= unit:
        return cut
    return unit_align_end(start, end, total, rows, unit, grid) if align else end


def unit_align_end(start: int, end: int, total: int, rows: int, unit: int, grid: int) -> int:
    """The zone cut's ``align`` (no zone cut applies; ``total - start > unit``): a piece that starts OFF the unit grid (a prefix hit
    at h with h mod unit != 0) ends at the next unit boundary ``b = ceil(start / unit) * unit`` when ``b`` lies inside it and the
    model then replays more units than the pieces this adds. The model replays only units that start on the grid, are full and do
    not end the sequence; from ``start`` none does. With ``b - start = r`` and ``total - b = q * unit + s``: one more piece when
    ``0 < s <= unit - r``; ``q`` full units, one fewer when ``s == 0`` (the last unit ends the sequence) or when the zone cut makes the
    unit at ``b + (q - 1) * unit`` partial, and the unit at ``b`` does not replay either (it follows the partial piece ``[start, b)``;
    the model replays a unit only after a whole one). Every later piece then starts on the grid. Otherwise ``end``.
    (tt-metal ``p_tail.align_end``, PONE_RESUME_ALIGN=1.)"""
    b = -(-start // unit) * unit
    if start % unit == 0 or not start < b < end:
        return end
    q, s = divmod(total - b, unit)
    extra = int(0 < s <= unit - (b - start))
    cut = max(0, total - rows) // grid * grid
    eats = s > 0 and q >= 1 and b + (q - 1) * unit < cut < total - s and total - cut <= unit
    replays = max(0, q - int(s == 0 or eats) - 1)
    return b if replays > extra else end


def _effective_prefill_step_limit(scheduler_config) -> tuple[int, str]:
    """The most tokens one scheduling step can hand a single new request, named.

    Resolved exactly as vLLM's ``Scheduler.__init__`` resolves its per-step
    token budget: ``max_num_scheduled_tokens`` when it is set, otherwise
    ``max_num_batched_tokens``. A positive ``long_prefill_token_threshold``
    then caps that limit. Returns ``(limit, name_of_the_binding_cap)``; the
    limit is ``sys.maxsize`` when nothing is configured.
    """
    scheduled = getattr(scheduler_config, "max_num_scheduled_tokens", None)
    if scheduled is not None:
        limit, name = int(scheduled), "max_num_scheduled_tokens"
    else:
        batched = int(getattr(scheduler_config, "max_num_batched_tokens", 0) or 0)
        limit, name = (
            (batched, "max_num_batched_tokens")
            if batched > 0
            else (
                sys.maxsize,
                "max_num_batched_tokens",
            )
        )
    threshold = int(getattr(scheduler_config, "long_prefill_token_threshold", 0) or 0)
    if 0 < threshold < limit:
        limit, name = threshold, "long_prefill_token_threshold"
    return limit, name


def _validate_prefill_chunk_alignment(align: int, scheduler_config) -> None:
    """Reject caps that can never let a new request reach the alignment grid.

    ``_align_prefill_chunk_end`` defers a new request whose chunk falls short
    of the grid; that only converges if a later step can offer a larger chunk.
    The binding cap is the one vLLM schedules with (``max_num_scheduled_tokens``
    when set, else ``max_num_batched_tokens``), further capped by a positive
    ``long_prefill_token_threshold``.
    """
    limit, name = _effective_prefill_step_limit(scheduler_config)
    if limit < align:
        raise ValueError(
            f"additional_config['tt']['prefill_chunk_alignment']={align} cannot be "
            f"reached: scheduler {name}={limit} is a permanent per-step cap "
            "below the "
            "alignment. Raise the cap to at least the alignment or set "
            "prefill_chunk_alignment to 0."
        )


class TTScheduler(AsyncScheduler):
    """Scheduler for the TT (Tenstorrent) platform.

    TT constraints:
    - No mixed prefill+decode batches: each batch is either all-prefill
      or all-decode.
    - Token-chunked prefill is allowed: a long prefill may be split across
      steps. After a partial chunk the base scheduler keeps the request in
      ``running`` with ``is_prefill_chunk=True``; later prefill steps schedule
      the next chunk until the prompt is fully computed. Those continuations
      count as prefill work here, never as decodes.

    The base scheduler holds temporarily blocked prefill requests (e.g. while
    a structured-output grammar compiles) in ``skipped_waiting`` rather than
    ``waiting``. Its prefill loop revisits that queue and promotes requests
    whose dependency is ready. Decode-only scheduling must hide both queues so
    that the base scheduler cannot admit a prefill into a decode step.

    Inherits from AsyncScheduler to get num_output_placeholders support.
    TT uses this scheduler in both sync and async execution modes:
    - with async_scheduling=False, it behaves as the single TT scheduler
      without execution overlap
    - with async_scheduling=True, placeholders allow decode requests to be
      re-scheduled before update_from_output processes the previous step's
      results, enabling host/device overlap
    - under async scheduling a preempted request keeps the tokens it had
      already scheduled but not yet received, and needs no TT-side handling
      for them. Those tokens are valid: the forward that produced them ran to
      completion before the preempt freed any block, device submits form a
      strict queue, and every async op is forced to complete before the next
      prefill, so no later write can reach the KV they were computed against.
      The base class marks them stale, appends them on arrival without
      touching the placeholder count, and keeps the request waiting until
      they drain, so the resumed prefill replays them instead of sampling
      against the old token history. Only the wholesale
      ``reset_prefix_cache`` teardown drops stale output
      (``Request.drop_stale_output``); wiring ordinary preemption into it
      drops valid tokens and silently truncates the response.

    Supports ``set_forced_mode`` for lane coordination:
    - ``TTSchedulingMode.DECODE_ONLY`` forces decode-only (even if waiting
      queue is non-empty).
    - ``TTSchedulingMode.PREFILL_ONLY`` forces prefill-only (and may return an
      empty batch when there is no pending prefill work).
    - ``TTSchedulingMode.DEFAULT`` uses the default policy: prefer prefill
      when pending prefill work exists, but fall back to decode-only if
      prefill cannot make progress and running decode requests exist.
    """

    waiting: RequestQueue
    running: list[Request]
    max_num_running_reqs: int

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._forced_mode = TTSchedulingMode.DEFAULT
        # Read only in DEFAULT mode. A lane coordinator sets a forced mode
        # before every one of its lanes' schedule() calls and owns the one
        # policy instance for the whole step, so this one stays dormant there.
        self._decode_interleave = TTDecodeInterleavePolicy(self.vllm_config)
        self._pending_forced_reset_discard_counts: dict[str, int] = {}
        self._pending_prefix_cache_reset = False
        self._max_partial_prefills = get_tt_max_partial_prefills(self.vllm_config)
        self._prefill_row_aware = get_tt_prefill_row_aware(self.vllm_config)
        self._prefix_hit_policy = get_tt_prefix_hit_policy(self.vllm_config)
        self._first_step_tokens = get_tt_prefill_first_step_tokens(self.vllm_config)
        # One model prefill unit per prefill step (capability ``prefill_step_tokens``, default 0 = off): see ``_pick_step_unit``.
        self._step_tokens, self._step_requests, self._step_pick = get_tt_prefill_step_unit(self.vllm_config)
        self._step_seq = 0
        self._step_stamp: dict[str, int] = {}
        self._step_waiting_bump = 0
        self._step_unit_stats = {"steps": 0, "empty": 0, "max_requests": 0, "max_tokens": 0, "switches": 0}
        # the pick's quantum (capability ``prefill_step_quantum`` / TT_PREFILL_STEP_QUANTUM, default 1): the partial prefill served last keeps the step for up to
        # ``quantum`` consecutive units (``_step_holder``, ``_step_run``) before rr may switch
        self._step_quantum = get_tt_prefill_step_quantum(self.vllm_config)
        # the switching policy knobs (vllm_tt_plugin.prefill_policy; user 12-04): srpt / time quantum / finish chunks / short max / aging. None = today's rr / fifo
        # code path below (the knobs unset); the policy path only with a step unit of one request
        _pk = PolicyKnobs.from_env(pick=self._step_pick, quantum=self._step_quantum, unit=max(int(self._step_tokens or 0), 1))
        self._policy = None if _pk.default() else _pk
        self._step_run_start = 0.0
        self._served_at: dict[str, float] = {}
        self._policy_hits: dict[str, tuple[int, int]] = {}  # request id -> (num_tokens, resident hit) from peek_model_home (the remaining prefill of a waiting one)
        self._policy_stats = {"picks": 0, "waiting_moved": 0, "kept_holder": 0, "switched": 0}
        self._step_holder: str | None = None
        self._step_run = 0
        # restart from position 0 (``prefix_hooks.request_restart_from_zero``): requests to preempt at the next schedule(), and those whose next prefix lookup is a miss
        self._restart_pending: set[str] = set()
        self._no_hit_once: set[str] = set()
        self._restart_count = 0
        # retry later (``prefix_hooks.request_retry_later``): requests to preempt at the next schedule() and re-queue at the back, hits ON
        self._retry_pending: set[str] = set()
        self._retry_count = 0
        # TT_PREFILL_RETRY_PIN=1 (default off; the rr smoke with one P slot): a retry means the model's slot holder cannot be parked; the request that last ran a
        # piece keeps the step until its prefill completes (no rr switch, no admission), so no more steps are spent on requests the model must refuse
        self._retry_pin = os.environ.get("TT_PREFILL_RETRY_PIN", "0") == "1"
        self._step_recent: list[str] = []  # (the last single-request prefill steps' request ids, newest last)
        self._retry_pins = 0
        # pre-bind (pone wire 12-04, store lever 4 / PONE_WIRE_DEFER_REBUILD; TT_PREFILL_PREBIND=1, default off; ``_maybe_prebind``): the waiting head's hit planned one
        # decode step before its first prefill step, so the store's view rebuild runs as pieces between D's replays; its admission reuses that plan
        self._prebind_on = os.environ.get("TT_PREFILL_PREBIND", "0") == "1" and self._prefix_hit_policy == "model"
        self._prebind_ttl = int(os.environ.get("TT_PREFILL_PREBIND_TTL", "16") or 16)
        # pre-unpark (TT_PREFILL_PREUNPARK=1, default off): ``_maybe_preunpark``
        self._preunpark_on = os.environ.get("TT_PREFILL_PREUNPARK", "0") == "1" and self._prefix_hit_policy == "model"
        self._preunparked: tuple[str, int] | None = None
        self._prebound: dict[str, tuple[int, int]] = {}  # request id -> (planned hit, schedule() call of the pre-bind)
        self._prebind_stats: dict[str, int] = {}
        self._prebind_cancels: list[tuple[str, str]] = []  # (to the runner on the next step's output: model.pone_prebind_cancel)
        self._prebind_cancel_at: dict[str, int] = {}  # request id -> schedule() call of its cancel: no plan / admission in that call (re-plan at the next one)
        # DSV41_ADMIT_* (default off, model-owned prefix cache only): admission work
        # moved under a decode round's device time. PREHASH: every schedule() hands
        # the model the first waiting requests' plan inputs, computed in the next
        # round's wait (``prepare_model_hit``, a hint). LEAD (with TT_PREFILL_PREBIND):
        # a prefill step that would admit a pre-bindable waiting request with P idle
        # becomes a decode step carrying that request's pre-bind (the plan the prefill
        # step would have made, made now); its first piece follows at the next step,
        # and the model binds it under that decode round (DSV41_ADMIT_SHADOW).
        model_hits = self._prefix_hit_policy == "model"
        env = os.environ.get
        self._admit_prehash = env("DSV41_ADMIT_PREHASH", "0") == "1" and model_hits
        self._admit_prehash_k = int(env("DSV41_ADMIT_PREHASH_K", "8") or 8)
        self._admit_prepared: dict[str, int] = {}  # request id -> its prepared length
        self._admit_lead = env("DSV41_ADMIT_LEAD", "0") == "1" and self._prebind_on
        self._admit_lead_min = int(env("DSV41_ADMIT_LEAD_MIN_HIT", "0") or 0)
        self._admit_led: dict[str, int] = {}  # request id -> schedule() call
        self._admit_stats: dict[str, int] = {}
        self._sched_calls = 0
        # DSV41_SCHED_KEEP_PREV=1 (default off): an empty prefill-only pass keeps
        # ``prev_step_scheduled_req_ids`` (see ``schedule``). Without it the decode
        # fallback after that pass copies every running request's whole token history
        # into ``CachedRequestData.all_token_ids`` (MRV1), which the TT runner never
        # reads: ~5 ns per history token per step while a full batch has a request
        # waiting.
        self._keep_prev_on_empty_prefill = (
            os.environ.get("DSV41_SCHED_KEEP_PREV", "0") == "1"
        )
        # Block-step decisions for the step currently being committed, read off
        # its SchedulerOutput in update_from_output so _update_request_with_output
        # sees the decision that produced THIS output (not a later schedule).
        self._committing_block_step_decisions: dict[str, bool] = {}
        # Request id that owns the adaptive model's SINGLE speculative
        # session, mirrored from scheduling-side facts (see
        # _mirror_spec_session). Only its owner can emit a block.
        self._spec_session_owner: str | None = None
        self._pending_async_output_frames: dict[str, int] = {}
        self._widest_decode_batch_size = 0
        self._prefill_chunk_alignment = (
            get_tt_prefill_chunk_alignment(self.vllm_config)
            if self.scheduler_config.enable_chunked_prefill
            else 0
        )
        if self._prefill_chunk_alignment > 1:
            _validate_prefill_chunk_alignment(
                self._prefill_chunk_alignment, self.scheduler_config
            )
            logger.info(
                "TT scheduler: partial prefill chunks end on %d-token boundaries",
                self._prefill_chunk_alignment,
            )
        if self._step_tokens > 0:
            self._validate_step_unit()
        # the model's zone cut (capability ``prefill_zone_cut``, default off): applied in ``_align_prefill_chunk_end``
        self._zone_cut = get_tt_prefill_zone_cut(self.vllm_config) if self._prefill_chunk_alignment > 1 else None
        self._zone_cuts = 0
        # the zone cut's ``align`` (``unit_align_end``, default off): a piece after an off-grid prefix hit ends on the unit grid
        self._zone_align = self._zone_cut is not None and get_tt_prefill_zone_align(self.vllm_config)
        self._unit_aligns = 0
        if self._zone_cut is not None:
            rows, unit, grid = self._zone_cut
            if grid % self._prefill_chunk_alignment:
                raise ValueError(
                    f"prefill_zone_cut grid {grid} is not a multiple of prefill_chunk_alignment={self._prefill_chunk_alignment}: "
                    "a cut piece would not end on the model's resume grid"
                )
            logger.info(
                "TT scheduler: zone cut on: a partial prefill piece ends at floor((total - %d) / %d) * %d when that makes the last %d-token unit hold the zone",
                rows, grid, grid, unit,
            )  # fmt: skip
            if self._zone_align:
                logger.info("TT scheduler: unit align on: a piece after an off-grid prefix hit ends at the next %d-token boundary when the model gains replays", unit)
        self._output_tokens_per_step = get_tt_output_tokens_per_step(self.vllm_config)
        self._is_block_output_model = is_tt_block_output_model(self.vllm_config)
        self._requests_cannot_resume = tt_requests_cannot_resume(self.vllm_config)
        # Adaptive: emit the block only on a solo decode step; batch >1 decodes
        # as plain baseline. Lets max_num_seqs>1 coexist with block-output.
        self._is_adaptive_block = is_tt_adaptive_block_output_model(self.vllm_config)
        # Prompt-length frontier for the block path (0 = none): a longer prompt
        # is served as plain baseline by the model for its whole lifetime, so
        # its steps reserve width-1 even when solo.
        self._adaptive_block_max_prompt = get_tt_adaptive_block_max_prompt_tokens(
            self.vllm_config
        )
        speculative_config = self.vllm_config.speculative_config
        self.num_lookahead_tokens = max(
            self.num_lookahead_tokens,
            spec_lookahead_tokens(
                get_tt_spec_plan(self.vllm_config),
                self.num_spec_tokens,
                speculative_config.method if speculative_config is not None else None,
            ),
        )
        if self._is_block_output_model:
            # KV pages for the WHOLE step, not just the one token upstream
            # counts. A block-output decode runs several internal verify
            # iterations against vLLM-owned KV before it returns, and those
            # iterations write past the position upstream allocated for:
            # schedule() calls allocate_slots with num_lookahead_tokens, which
            # is 0 here because there is no vLLM speculative_config, and
            # raising Request.num_output_placeholders afterwards accounts for
            # pending OUTPUT tokens without allocating anything. The model's
            # refresh_page_tables then pads the missing columns with zero and
            # the verify reads and writes the null block.
            #
            # Reserved as twice the emitted width: the committed block, plus
            # headroom for the final iteration's verify positions and for
            # accepted tokens carried past the emitted width. Both are bounded
            # by the packed-verify width, which is far below the block width
            # (6 against 64 at the shipped default), so this is generous and
            # costs a page or two per request.
            #
            # Twice the width is NOT a bound in general, though: it only covers
            # the physical extent while the block is at least as wide as the
            # verification. A model configured the other way round -- dFlash at
            # GEMMA4_DFLASH_SERVE_BLOCK=2 with GEMMA4_DFLASH_VERIFY=7 emits 2
            # tokens and writes 8 verification rows -- needs 2 + 8 while this
            # reserves 4, and the step then writes positions that have no
            # request block (vllm-tt-plugin#118 review, finding 2). So a model
            # may declare the extent it actually touches and we honour whichever
            # is larger.
            declared_extent = get_tt_block_kv_extent_tokens(self.vllm_config)
            self.num_lookahead_tokens = max(
                int(getattr(self, "num_lookahead_tokens", 0) or 0),
                2 * int(self._output_tokens_per_step),
                int(declared_extent),
            )
            assert self.num_sampled_tokens_per_step == 1, (
                "Block-output accounting requires upstream to reserve exactly "
                "one sampled-token placeholder"
            )
            assert not self.kv_cache_manager.enable_caching, (
                "Block-output models bypass the kv_cache_manager.cache_blocks "
                "call made by AsyncScheduler._update_request_with_output and "
                "must disable prefix caching"
            )
        self._init_tier()

    def _init_tier(self) -> None:
        """DSV41_TIER=1 (default off; ``tier_gate``): the model's host / SSD prefix tiers reach admission. Needs the model-owned prefix cache (policy ``model``, a resume grid) and
        one scheduler (not lane-DP: the model hook is one per process). On: ``self.connector`` is the duck-typed ``TierGateConnector`` (``get_kv_connector`` keeps returning None)."""
        self._tier_on = False
        self._tier_plan: dict[str, int] = {}  # request id -> the model's planned hit (tokens), from ``_get_local_prefix_cache_hit`` to the connector call of the same admission
        self._tier_ext: dict[str, int] = {}  # request id -> external (tier) tokens the request was admitted with; dropped when it finishes, is preempted or restarts
        self._tier_stats = {"asked": 0, "hits": 0, "ext_tokens": 0, "short": 0, "empty": 0, "skipped": 0}
        self._tier_stats_log_t = 0.0
        self._tier_wipe_failed = False  # (a failed ``reset_model_tiers``: the gate stays shut until a wipe succeeds)
        self._tier_min = 0
        if not tier_enabled():
            return
        if self._prefix_hit_policy != "model" or not getattr(self, "_prefill_chunk_alignment", 0) or not self.kv_cache_manager.enable_caching:
            logger.warning("TT scheduler: DSV41_TIER=1 needs the model-owned prefix cache (prefix_cache_hit_policy=model, prefix caching on): the tier gate is off")
            return
        if get_tt_data_parallel_size(self.vllm_config) > 1:
            logger.warning("TT scheduler: DSV41_TIER=1 is not supported with lane-DP (one model hook per process): the tier gate is off")
            return
        self._tier_on = True
        self._tier_min = tier_min_tokens()
        self.connector = TierGateConnector(self)
        self.connector.bind_kv_cache_manager(self.kv_cache_manager)
        if self.log_stats:
            from vllm.v1.metrics.stats import PrefixCacheStats

            self.connector_prefix_cache_stats = PrefixCacheStats()
        logger.info("TT scheduler: tiered prefix cache gate on (DSV41_TIER=1; model hits above vLLM's are external tokens; prompts >= %d tokens)", self._tier_min)

    def get_kv_connector(self):
        """None, also with the tier gate (EngineCore would run the worker handshake of a real connector)."""
        return None

    def set_forced_mode(self, mode: TTSchedulingMode) -> None:
        self._forced_mode = mode

    # Host-only sampling controls and their neutral values: any of these
    # forces the step onto host sampling (check_perform_device_sampling),
    # which cannot construct a multi-token canvas and kills the engine.
    # Penalties force host sampling only for a model that declares
    # supports_device_penalties=False. Otherwise a non-neutral value flips
    # InputBatch.no_penalties and makes every block decode step build (and
    # discard) penalty token tensors that grow with the committed session
    # length; the frontend neutralizes them, so mirror that here for
    # prebuilt requests that bypassed it.
    # The predicate's other request-driven triggers cannot fire for a
    # block-output model: _strip_unsupported_block_controls strips structured
    # outputs, the block-output InputBatch drops logprobs (disable_logprobs),
    # and the platform refuses seeded_sampling_policy="host" and
    # max_device_top_k for block output at config time.
    _BLOCK_HOST_ONLY_SAMPLING_NEUTRAL = (
        ("min_p", 0.0),
        ("min_tokens", 0),
        ("logit_bias", None),
        ("allowed_token_ids", None),
        ("bad_words", None),
        ("_bad_words_token_ids", None),
        ("presence_penalty", 0.0),
        ("frequency_penalty", 0.0),
        ("repetition_penalty", 1.0),
    )

    def add_request(self, request: Request) -> None:
        """Admit a request, first repairing a block-output request that skipped
        TT request validation.

        Block-output requests normally pass ``TTPlatform.validate_request``
        through the patched ``InputProcessor``, which rejects what a
        block-output model cannot serve. A prebuilt ``EngineCoreRequest``
        passed to ``AsyncLLM.add_request`` or ``LLMEngine.add_request`` (an
        API upstream deprecates), or sent through ``EngineCoreClient``, skips
        ``InputProcessor.process_inputs`` and so skips that validation. vLLM's
        own entrypoints never build such a request, and the platform refuses
        the Rust frontend for block-output models at startup, so this is a
        safety net for programmatic engine callers, not a path the served API
        reaches.

        An exception from ``add_request`` tears down EngineCore for every
        client. So instead of rejecting, the request repair layer
        (``_repair_unvalidated_block_request``) changes the request until it
        is servable, logs one warning per change, and lets the request finish
        normally; the caller is not told. Because the change is silent, the
        Rust frontend stays refused: it would send all traffic down this path
        instead of rejecting unsupported requests.
        """
        if self._is_block_output_model:
            existing = self.requests.get(request.request_id)
            if existing is not None and existing.streaming_queue is None:
                # A continuation (next input chunk or the closing sentinel) of
                # a session whose resumable flag _strip_unsupported_block_controls
                # scrubbed. The base scheduler asserts on the missing
                # streaming_queue, which would tear down EngineCore. The
                # session cannot accept more input, so drop the message; the
                # live request finishes and notifies its client on its own.
                logger.warning(
                    "Dropping streaming-input continuation for request %s: "
                    "block-output models do not support resumable sessions",
                    request.request_id,
                )
                return
            self._repair_unvalidated_block_request(request)
        super().add_request(request)

    def _repair_unvalidated_block_request(self, request: Request) -> None:
        """Make a block-output request that skipped validation servable.

        The prompt repairs run first, in this order, because each reads the
        prompt the previous one left. The max_tokens clamp needs the final
        prompt length. The control strip is independent of the prompt.
        """
        self._drop_unencodable_mm_features(request)
        self._replace_prompt_embeds_with_placeholders(request)
        self._pad_empty_prompt(request)
        self._truncate_overlong_prompt(request)
        self._clamp_max_tokens_to_whole_canvases(request)
        self._strip_unsupported_block_controls(request)

    def _drop_unencodable_mm_features(self, request: Request) -> None:
        if request.mm_features:
            # A text-only block model has a zero encoder budget: a feature at
            # offset 0 forces zero-token schedules forever (head-of-line
            # stall), and an interior offset carves a partial prefill chunk
            # that flips the step onto host sampling and kills the engine.
            # Dropped, the placeholder positions decode as ordinary tokens.
            logger.warning(
                "Request %s bypassed frontend validation with multimodal "
                "features a block-output model cannot encode; dropping them",
                request.request_id,
            )
            request.mm_features = []

    def _replace_prompt_embeds_with_placeholders(self, request: Request) -> None:
        if request.prompt_token_ids is None and request.num_prompt_tokens > 0:
            # The frontend rejects prompt_embeds for every TT model; admitted
            # bare, the worker's request-state builder raises
            # NotImplementedError out of execute_model. Replace with
            # placeholder tokens; an embeds-only Request already carries
            # [0] * num_prompt_tokens in _all_token_ids, so the replacement
            # keeps every derived view consistent.
            logger.warning(
                "Request %s bypassed frontend validation with a "
                "prompt_embeds-only prompt the TT backend does not support; "
                "replacing with %d placeholder tokens",
                request.request_id,
                request.num_prompt_tokens,
            )
            request.prompt_token_ids = [0] * request.num_prompt_tokens
            request.prompt_embeds = None
        if request.prompt_embeds is not None:
            # Mixed-mode prompts (token ids + embeds + prompt_is_token_ids
            # mask) carry placeholder ids at the embed positions, so the TT
            # model decodes them as ordinary tokens either way; scrub the
            # embeds so the prompt_len x hidden_size tensor is not pinned for
            # the request lifetime, and warn like the embeds-only branch.
            logger.warning(
                "Request %s bypassed frontend validation with mixed "
                "token/embeds prompt content the TT backend does not "
                "support; dropping the embeds (placeholder ids decode as "
                "ordinary tokens)",
                request.request_id,
            )
            request.prompt_embeds = None
            request.prompt_is_token_ids = None

    def _pad_empty_prompt(self, request: Request) -> None:
        if request.num_prompt_tokens == 0:
            # The frontend rejects empty prompts; admitted bare, the waiting
            # loop schedules zero new tokens and upstream's num_new_tokens
            # assert tears down the engine. Pad to one placeholder token so
            # the request schedules and finishes through the normal path.
            logger.warning(
                "Request %s bypassed frontend validation with an empty "
                "prompt; padding to one placeholder token",
                request.request_id,
            )
            request.prompt_token_ids = [0]
            request.prompt_embeds = None
            request._all_token_ids.append(0)
            request.num_prompt_tokens = 1

    def _truncate_overlong_prompt(self, request: Request) -> None:
        """Contain a bypassed prompt that leaves no room for a whole canvas.

        Frontend validation rejects such prompts; a prebuilt EngineCoreRequest
        skips it, and neither upstream EngineCore.add_request nor the base
        scheduler re-checks prompt length. Admitted untouched, the prompt
        either can never be scheduled (chunked prefill is disabled and the
        prompt exceeds the token budget: parked in WAITING forever,
        head-of-line blocking every later request), overflows the worker's
        max_model_len-wide token buffer, or, even when it fits
        max_model_len, trips the adapter's own canvas-capacity validation,
        which raises out of execute_model in eager (no-upfront-capture) mode
        where there is no graceful stop-canvas rejection. Truncate to the
        largest tile-aligned prompt that still fits one whole canvas below
        the tile-floored max_model_len, so every admitted request is
        genuinely servable and finishes through the normal notifying path.
        Prefix caching is disabled for block models (__init__ asserts it), so
        the request's stale block hashes stay inert.
        """
        from vllm_tt_plugin.platform import _TT_TOKEN_TILE_SIZE

        tile = _TT_TOKEN_TILE_SIZE
        max_model_len = int(self.vllm_config.model_config.max_model_len)
        aligned_max_model_len = max_model_len // tile * tile
        keep = (aligned_max_model_len - self._output_tokens_per_step) // tile * tile
        if request.num_prompt_tokens <= keep:
            return
        logger.warning(
            "Request %s bypassed frontend validation with a %d-token prompt "
            "that leaves no room for a whole %d-token canvas within "
            "max_model_len; truncating to %d tokens so the request can "
            "finish length-capped",
            request.request_id,
            request.num_prompt_tokens,
            self._output_tokens_per_step,
            keep,
        )
        if request.prompt_token_ids is not None:
            request.prompt_token_ids = request.prompt_token_ids[:keep]
        if getattr(request, "prompt_embeds", None) is not None:
            request.prompt_embeds = request.prompt_embeds[:keep]
        del request._all_token_ids[keep:]
        request.num_prompt_tokens = keep

    def _clamp_max_tokens_to_whole_canvases(self, request: Request) -> None:
        """Clamp max_tokens so a bypassed EngineCoreRequest cannot overshoot.

        Frontend validation rejects an oversized limit. Prebuilt requests skip
        that path; the last canvas would then be applied past max_model_len and
        kill the engine. Shrink the logical cap to the largest whole-canvas
        budget that still fits. Lane mode reaches this through each lane.
        """
        from vllm_tt_plugin.platform import _fit_block_output_max_tokens

        prompt_ids = request.prompt_token_ids
        if prompt_ids is None or request.sampling_params is None:
            return
        fitted = _fit_block_output_max_tokens(
            len(prompt_ids),
            request.max_tokens,
            self._output_tokens_per_step,
            int(self.vllm_config.model_config.max_model_len),
        )
        if fitted == request.max_tokens:
            return
        # _truncate_overlong_prompt leaves room for one whole canvas, and the
        # platform's startup floor (_min_block_output_max_model_len) makes
        # that room exist. Deliberate fail-fast for developers: it fires only
        # if the repair steps are reordered, never for a client request.
        if fitted <= 0:
            raise RuntimeError(
                f"Block-output max_tokens clamp for request {request.request_id} "
                f"left no budget: prompt_len={len(prompt_ids)}, "
                f"max_tokens={request.max_tokens}, fitted={fitted}, "
                f"output_tokens_per_step={self._output_tokens_per_step}, "
                f"max_model_len={self.vllm_config.model_config.max_model_len}"
            )
        logger.debug(
            "Clamping block-output max_tokens from %s to %s for request %s "
            "so physical canvases fit max_model_len",
            request.max_tokens,
            fitted,
            request.request_id,
        )
        request.max_tokens = fitted
        request.sampling_params.max_tokens = fitted

    def _strip_unsupported_block_controls(self, request: Request) -> None:
        """Strip controls a block-output model cannot honor from a bypassed
        request: host-sampling forcers, structured outputs, and resumable
        streaming-input sessions.

        Frontend validation rejects these; a prebuilt EngineCoreRequest skips
        it, and any of them flips the step to host sampling mid-flight (which
        cannot construct a multi-token canvas) or parks the request forever.
        Raising here is no safer: an add_request exception also tears down
        EngineCore, so neutralize instead, the way the sampling controls are
        neutralized at the frontend.
        """
        params = request.sampling_params
        if params is None:
            return
        stripped = []
        if request.structured_output_request is not None:
            request.structured_output_request = None
            stripped.append("structured_outputs")
            # Request.__init__ parked the request on grammar compilation; with
            # the structured-output request gone nothing would ever promote it
            # out of skipped_waiting, so restore schedulability.
            if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
                request.status = RequestStatus.WAITING
        if params.structured_outputs is not None:
            params.structured_outputs = None
        if request.resumable:
            # A resumable session parks the stopped request to wait for more
            # input instead of finishing it, permanently leaking the
            # model-owned state slot. The frontend rejects it for block models.
            request.resumable = False
            stripped.append("resumable")
        for field, neutral in self._BLOCK_HOST_ONLY_SAMPLING_NEUTRAL:
            if getattr(params, field, neutral) not in (neutral, [], {}):
                setattr(params, field, neutral)
                stripped.append(field.lstrip("_"))
        if stripped:
            logger.warning(
                "Request %s bypassed frontend validation; stripped "
                "controls unsupported by block-output models: %s",
                request.request_id,
                ", ".join(stripped),
            )

    def _has_pending_prefill(self) -> bool:
        """Whether any request still needs prefill work.

        A request in ``skipped_waiting`` still needs a future prefill pass:
        that is where the base scheduler retries promotion after its dependency
        becomes ready. In decode-only mode this check also ensures both waiting
        queues are hidden from the base scheduler.

        A running ``is_prefill_chunk`` request is a partial prefill whose next
        chunk can only be scheduled by a prefill step.
        """
        return (
            bool(self.waiting)
            or bool(getattr(self, "skipped_waiting", False))
            or any(request.is_prefill_chunk for request in self.running)
        )

    # vLLM runs ``_mamba_block_aligned_split`` on every prefill chunk when
    # ``need_mamba_block_aligned_split`` is set; the TT scheduler reuses that
    # hook so chunk ends can be aligned before any block is allocated.
    @property
    def need_mamba_block_aligned_split(self) -> bool:
        return bool(getattr(self, "_base_need_mamba_split", False)) or (
            getattr(self, "_prefill_chunk_alignment", 0) > 1
        )

    @need_mamba_block_aligned_split.setter
    def need_mamba_block_aligned_split(self, value: bool) -> None:
        self._base_need_mamba_split = bool(value)

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        if getattr(self, "_base_need_mamba_split", False):
            num_new_tokens = super()._mamba_block_aligned_split(
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        return self._align_prefill_chunk_end(request, start, num_new_tokens)

    def _align_prefill_chunk_end(
        self, request: Request, start: int, num_new_tokens: int
    ) -> int:
        """Round a *partial* prefill chunk down so it ends on the alignment grid.

        Chunks that finish the prompt, decode steps and multimodal prompts are
        left alone. A new request whose aligned chunk would be empty waits for
        the next step; a running request never gets an empty chunk.
        """
        align = getattr(self, "_prefill_chunk_alignment", 0)
        if align <= 1 or num_new_tokens <= 0:
            return num_new_tokens
        if getattr(self, "_zone_cut", None) is not None:
            num_new_tokens = self._cut_at_zone(request, start, num_new_tokens)
        end = start + num_new_tokens
        if end >= request.num_prompt_tokens:
            return num_new_tokens
        if getattr(request, "mm_features", None) or getattr(
            request, "has_encoder_inputs", False
        ):
            return num_new_tokens
        aligned_end = end // align * align
        if aligned_end <= start:
            if start != 0:
                return num_new_tokens
            # A new request waits only when this step's leftover budget is what
            # stopped it. If a full step could not reach the grid either (a
            # permanent cap below the alignment), it must still make progress.
            return (
                0 if num_new_tokens < self._full_step_prefill_cap() else num_new_tokens
            )
        return aligned_end - start

    def _cut_at_zone(self, request: Request, start: int, num_new_tokens: int) -> int:
        """The model's zone cut (capability ``prefill_zone_cut``; ``zone_cut_piece_end``) on a partial piece: it runs before the encoder caps and the
        block allocation, for running and new requests alike (``start`` includes the prefix hit). A piece that ends the sequence is left alone (one
        unit holds it under ``prefill_step_tokens``; a longer final piece is split at the same cut by the model). The sequence is ``num_tokens``
        (what the runner passes as ``prefill_total``)."""
        total = int(request.num_tokens)
        end = start + num_new_tokens
        if end >= total:
            return num_new_tokens
        rows, unit, grid = self._zone_cut
        cut = zone_cut_piece_end(start, end, total, rows, unit, grid)
        if cut < end:
            self._zone_cuts += 1
            return cut - start
        if getattr(self, "_zone_align", False):
            cut = zone_cut_piece_end(start, end, total, rows, unit, grid, align=True)
            if cut < end:
                self._unit_aligns += 1
                return cut - start
        return num_new_tokens

    def _full_step_prefill_cap(self) -> int:
        """Most prompt tokens one scheduling step can give a single new request."""
        cfg = getattr(self, "scheduler_config", None)
        if cfg is None:
            return sys.maxsize
        limit, _ = _effective_prefill_step_limit(cfg)
        return limit

    def _apply_restarts(self) -> None:
        """Requests the model asked to restart from position 0 (``prefix_hooks.request_restart_from_zero``, collected in ``update_from_output``): cancel the model's
        hit, preempt the request (its KV blocks and encoder inputs freed, ``num_computed_tokens`` 0, back at the front of the waiting queue; the runner releases the
        model state through ``preempted_req_ids``) and make its next prefix lookup a miss, so it is recomputed from 0 with every multimodal input."""
        pending = getattr(self, "_restart_pending", None)
        if not pending:
            return
        now = time.monotonic()
        for rid in sorted(pending):
            request = self.requests.get(rid)
            if request is None or request.is_finished():
                continue
            cancel_model_hit(rid)
            self._tier_forget(rid)
            self._no_hit_once.add(rid)
            if request in self.running and request.status == RequestStatus.RUNNING:
                self.running.remove(request)
                self._preempt_request(request, now)
            self._restart_count += 1
            logger.info("TT scheduler: request %s restarts from position 0 (model asked; restart #%d)", rid, self._restart_count)
        pending.clear()

    def _apply_retries(self) -> None:
        """Requests the model asked to retry later (``prefix_hooks.request_retry_later``, collected in ``update_from_output``): the model computed nothing
        for them (its one prefill slot is held by a request it cannot park). Cancel any reservation of the model, preempt the request (KV blocks freed
        except the published ones, ``num_computed_tokens`` 0; the runner releases the model state through ``preempted_req_ids``) and move it to the
        BACK of the waiting queue, so the slot holder progresses first. Unlike a restart its next prefix lookup stays ON: it resumes from its own
        published blocks through the model's hit."""
        pending = getattr(self, "_retry_pending", None)
        if not pending:
            return
        now = time.monotonic()
        for rid in sorted(pending):
            request = self.requests.get(rid)
            if request is None or request.is_finished():
                continue
            cancel_model_hit(rid)
            self._tier_forget(rid)
            if request in self.running and request.status == RequestStatus.RUNNING:
                self.running.remove(request)
                self._preempt_request(request, now)
            if request.status != RequestStatus.RUNNING and request in self.waiting:  # (preempted: re-queued at the front; the back instead)
                self.waiting.remove_request(request)
                self.waiting.add_request(request)
            if getattr(self, "_step_holder", None) == rid:  # (the rr quantum's holder gives the step up)
                self._step_holder, self._step_run = None, 0
                if getattr(self, "_retry_pin", False):
                    # (TT_PREFILL_RETRY_PIN=1: the model's slot holder is the request that last ran a piece and was not refused, still part-way: it keeps
                    #  the step until its prefill completes)
                    partial = {r.request_id for r in self.running if r.is_prefill_chunk}
                    pin = next((x for x in reversed(getattr(self, "_step_recent", [])) if x not in pending and x in partial), None)
                    if pin is not None:
                        self._step_holder, self._step_run = pin, -(1 << 40)
                        self._retry_pins += 1
            self._retry_count += 1
            logger.info("TT scheduler: request %s retries later (model's prefill slot busy; retry #%d)", rid, self._retry_count)
        pending.clear()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # NOTE: `throttle_prefills` accepted for interface compatibility with the base
        #        scheduler but unused - TT separates prefill/decode explicitly.
        self._sched_calls = getattr(self, "_sched_calls", 0) + 1
        self._admit_tl_t = time.perf_counter() if admit_tl.ON else None
        self._apply_restarts()
        self._apply_retries()
        has_pending_prefill = self._has_pending_prefill()
        # A partial prefill occupies ``running`` but cannot produce a decode
        # token, so it must not make the decode fallback below look viable.
        has_running_decode = any(
            not request.is_prefill_chunk for request in self.running
        )
        mode = self._forced_mode

        if mode == TTSchedulingMode.PREFILL_ONLY:
            # Forced mode is shared by every lane. Return an empty prefill
            # result unchanged so the coordinator can decide whether all lanes
            # should fall back to decode together.
            result = self._schedule_prefill_only()
            return self._finalize_scheduler_output(result, is_decode=False)
        if mode == TTSchedulingMode.DECODE_ONLY:
            if has_pending_prefill:
                # Hide the waiting queues and partial prefills so the base
                # scheduler cannot admit prefill work.
                result = self._schedule_decode_only()
                return self._finalize_scheduler_output(result, is_decode=True)
            # No pending prefill: base scheduler naturally runs decode-only.
            result = super().schedule()
            return self._finalize_scheduler_output(result, is_decode=True)

        # Default mode:
        # Prefer prefill whenever prefill work is pending, so new requests are
        # admitted and partial prefills advance.
        if has_pending_prefill:
            if self._decode_interleave.wants_decode_step(
                has_pending_prefill=True, has_running_decode=has_running_decode
            ):
                # A run of prefill steps has reached its bound. Spend this step
                # on the running decodes so their inter-token latency does not
                # scale with the pending prompt's length; the pending prefill
                # resumes on the next step.
                self._decode_interleave.record_step(
                    is_decode=True, prefill_pending=True
                )
                result = self._schedule_decode_only()
                self._maybe_prebind(result)
                return self._finalize_scheduler_output(result, is_decode=True)
            if getattr(self, "_admit_lead", False) and has_running_decode:
                lead = self._admit_lead_step()
                if lead is not None:
                    return lead
            keep = getattr(self, "_keep_prev_on_empty_prefill", False)
            keep_prev = (
                set(self.prev_step_scheduled_req_ids)
                if keep and has_running_decode
                else None
            )
            prefill_result = self._schedule_prefill_only()
            # If prefill cannot make progress (e.g. KV pressure), do not stall
            # decode. Fall back to decode-only so running requests can advance
            # and free capacity for a later prefill admission.
            if prefill_result.total_num_scheduled_tokens == 0 and has_running_decode:
                self._decode_interleave.record_step(
                    is_decode=True, prefill_pending=True
                )
                if keep_prev is not None:
                    # The empty pass's base schedule() reset the set to the
                    # nothing it scheduled, but its output never reaches the
                    # runner: the last executed step is still the previous one.
                    # Restored, the fallback sends each running request's
                    # history only when the plain path would.
                    self.prev_step_scheduled_req_ids.clear()
                    self.prev_step_scheduled_req_ids.update(keep_prev)
                result = self._schedule_decode_only()
                # Even an empty prefill pass drains upstream cleanup events.
                # The runner must receive them with the replacement decode.
                result.finished_req_ids |= prefill_result.finished_req_ids
                result.free_encoder_mm_hashes = (
                    prefill_result.free_encoder_mm_hashes
                    + result.free_encoder_mm_hashes
                )
                if prefill_result.preempted_req_ids:
                    result.preempted_req_ids = (
                        result.preempted_req_ids or set()
                    ) | prefill_result.preempted_req_ids
                return self._finalize_scheduler_output(result, is_decode=True)
            self._decode_interleave.record_step(is_decode=False, prefill_pending=True)
            return self._finalize_scheduler_output(prefill_result, is_decode=False)

        # No pending prefill work in default mode: run decode-only naturally.
        self._decode_interleave.record_step(is_decode=True, prefill_pending=False)
        result = super().schedule()
        return self._finalize_scheduler_output(result, is_decode=True)

    def _finalize_scheduler_output(
        self, scheduler_output: SchedulerOutput, *, is_decode: bool
    ) -> SchedulerOutput:
        if getattr(self, "_admit_prehash", False) or getattr(self, "_tier_on", False):
            self._admit_prepare_waiting()
        if admit_tl.ON and scheduler_output.total_num_scheduled_tokens:
            t_in = getattr(self, "_admit_tl_t", None)
            if is_decode:
                admit_tl.note_decode_step()
                if t_in is not None:
                    admit_tl.mark_at("sched_in_decode", t_in)
            else:
                admit_tl.open_record("prefill", t_open=t_in)
            admit_tl.mark("sched_out_decode" if is_decode else "sched_out_prefill")
        if is_decode:
            rows = len(scheduler_output.num_scheduled_tokens)
            if rows > getattr(self, "_widest_decode_batch_size", 0):
                self._widest_decode_batch_size = rows
                logger.info(
                    "TT scheduler: widest decode batch reached %d request row(s)",
                    rows,
                )
        cancels = getattr(self, "_prebind_cancels", None)
        if cancels:
            set_tt_scheduler_output_field(scheduler_output, _TT_PONE_PREBIND_CANCEL_ATTR, list(cancels))
            cancels.clear()
        if getattr(self, "_pending_prefix_cache_reset", False):
            set_tt_scheduler_output_field(
                scheduler_output, _TT_PREFIX_CACHE_RESET_ATTR, True
            )
            self._pending_prefix_cache_reset = False
        pending_reset_discards = getattr(
            self, "_pending_forced_reset_discard_counts", {}
        )
        if pending_reset_discards:
            set_tt_forced_reset_discard_counts(scheduler_output, pending_reset_discards)
            self._pending_forced_reset_discard_counts = {}
        return scheduler_output

    def _validate_step_unit(self) -> None:
        """Startup check of the prefill step unit (``prefill_step_tokens``): a non-final piece is ``min(unit, binding cap)`` tokens and must end on the alignment grid, or the
        alignment would shorten every piece of a prompt to an odd length the model cannot run as one unit."""
        align = getattr(self, "_prefill_chunk_alignment", 0)
        limit, name = _effective_prefill_step_limit(self.scheduler_config)
        piece = min(limit, self._step_tokens)
        if align > 1 and (self._step_tokens % align or piece % align):
            raise ValueError(
                f"prefill step unit {self._step_tokens} tokens (piece cap {piece}, {name}={limit}) is not a multiple of "
                f"prefill_chunk_alignment={align}: a prompt's pieces would not end on the model's resume grid"
            )
        if piece < self._step_tokens:
            logger.warning(
                "TT scheduler: %s=%d caps a prefill piece below the step unit of %d tokens: the model runs %d-token units",
                name, limit, self._step_tokens, piece,
            )  # fmt: skip
        logger.info(
            "TT scheduler: one prefill unit per prefill step: at most %d tokens and %d request(s) per step, pick %s (quantum %d), decode interleave %s",
            piece, self._step_requests, self._step_pick, getattr(self, "_step_quantum", 1), get_tt_decode_interleave_config(self.vllm_config),
        )  # fmt: skip

    def _pick_step_unit(self, partials: list[Request], n_decodes: int, waiting: bool = True) -> tuple[list[Request], int]:
        """Which pending prefill gets this step when the step holds one prefill unit (``prefill_step_tokens``). -> (the partial prefills to continue, the number of new requests the
        waiting queue may admit).

        Candidates: every partial prefill (a running request part-way through its prompt), and the waiting queue as one candidate while a request slot is free (the hidden partials
        hold their slots). ``rr`` (default): the candidate served least recently wins. Stamps count half steps: a request scheduled in step s is stamped 2s + 1, a new request first
        seen in step s is stamped 2s (it waited during that step), and the waiting queue carries the oldest stamp of its requests (raised to 2s + 1 when its turn admitted nothing). A
        short prompt that arrives behind a long one is served after at most one more unit of the long one, and a long prompt still advances one unit per round. ``fifo``: the partial
        prefills first, in admission order; new requests only when none is part-way. Up to ``prefill_step_requests`` candidates are taken, in that order. ``waiting=False``: the
        partial prefills only (the retry after an empty turn of the waiting queue).
        """
        self._step_seq += 1
        seq = self._step_seq
        stamp = self._step_stamp
        if waiting and getattr(self, "_admit_lead", False):
            pinned = self._admit_prebound_pick(partials, n_decodes)
            if pinned is not None:
                return pinned
        if getattr(self, "_policy", None) is not None and self._step_requests == 1:
            for rid in [r for r in stamp if r not in self.requests]:
                del stamp[rid]
            return self._pick_by_policy(partials, n_decodes, waiting, seq, stamp)
        for rid in [r for r in stamp if r not in self.requests]:
            del stamp[rid]
        free = (
            min(int(self.max_num_running_reqs), int(getattr(self, "max_num_active_reqs", self.max_num_running_reqs)))
            - n_decodes
            - len(partials)
        )
        queues = [q for q in (self.waiting, getattr(self, "kv_holding_waiting", None)) if q]
        quantum = getattr(self, "_step_quantum", 1)
        if quantum > 1 and self._step_requests == 1 and self._step_run < quantum:
            # the request served last keeps the step until it has had ``quantum`` consecutive units (a model that holds one request's state switches less);
            # the waiting requests still get their first-seen stamps, so they rank by arrival when the quantum ends
            held = next((r for r in partials if r.request_id == self._step_holder), None)
            if held is not None:
                for q in queues:
                    for r in q:
                        stamp.setdefault(r.request_id, 2 * seq)
                return [held], 0
        cands = [(stamp.setdefault(r.request_id, 2 * seq), 0, i) for i, r in enumerate(partials)]
        if waiting and queues and free > 0:
            oldest = min(stamp.setdefault(r.request_id, 2 * seq) for q in queues for r in q)
            cands.append((max(oldest, self._step_waiting_bump), 1, len(partials)))
        cands.sort(key=(lambda c: (c[1], c[2])) if self._step_pick == "fifo" else None)
        chosen: list[Request] = []
        admit = 0
        for _, kind, i in cands:
            if len(chosen) + admit >= self._step_requests:
                break
            if kind == 0:
                chosen.append(partials[i])
            else:
                admit = min(free, self._step_requests - len(chosen))
        return chosen, admit

    def _admit_prebound_pick(self, partials: list[Request], n_decodes: int):
        """DSV41_ADMIT_LEAD: the prefill step after a pre-bind admits the pre-bound
        request. The model gave it P's only slot at the pre-bind; a request that
        arrived since and now wins the policy would find P busy and be handed back
        (retry later) on every step until the pre-bind's TTL, while the pre-bound
        request waits behind it. Without the lead step the pre-bound request was
        the policy's pick at the prefill step the lead step replaced, so this keeps
        that admission order. -> ([], 1) with the request at the head of the
        waiting queue, or None (no pre-bound request waiting, no free slot)."""
        prebound = getattr(self, "_prebound", None)
        if not prebound or partials or not self.waiting:
            return None
        n_max = int(self.max_num_running_reqs)
        cap = min(n_max, int(getattr(self, "max_num_active_reqs", n_max)))
        if cap - n_decodes <= 0:
            return None
        r = next(
            (
                x
                for x in self.waiting
                if x.request_id in prebound
                and x.num_computed_tokens == 0
                and x.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            ),
            None,
        )
        if r is None:
            return None
        st = self._admit_stats
        if self.waiting.peek_request() is not r:
            self.waiting.remove_request(r)
            self.waiting.prepend_request(r)
            st["lead_pinned_moved"] = st.get("lead_pinned_moved", 0) + 1
        st["lead_pinned"] = st.get("lead_pinned", 0) + 1
        return [], 1

    def _pick_by_policy(self, partials: list[Request], n_decodes: int, waiting: bool, seq: int, stamp: dict, dry: bool = False):
        """``_pick_step_unit`` under the switching policy knobs (``vllm_tt_plugin.prefill_policy.choose``, the function the offline simulator runs): every
        partial prefill and the first 8 waiting requests are candidates; a waiting request's remaining prefill is its prompt minus the model's resident hit
        (``peek_model_home``, read-only, once per request) when srpt or short_max needs it. A waiting pick goes to the head of the waiting queue for this pass."""
        pol = self._policy
        now, wall = time.monotonic(), time.time()
        free = (
            min(int(self.max_num_running_reqs), int(getattr(self, "max_num_active_reqs", self.max_num_running_reqs)))
            - n_decodes
            - len(partials)
        )
        cands, by = [], {}
        for r in partials:
            rid = r.request_id
            cands.append(_PolicyCand(rid=rid, remaining=max(int(r.num_prompt_tokens) - int(r.num_computed_tokens), 0), stamp=stamp.setdefault(rid, 2 * seq),
                                     order=float(getattr(r, "arrival_time", 0.0) or 0.0), waited_s=now - self._served_at.get(rid, now), partial=True))
            by[rid] = (r, False)
        if waiting and free > 0 and self.waiting:
            need_hit = pol.pick == "srpt" or pol.short_max > 0
            for k, r in enumerate(self.waiting):
                if k >= 8:
                    break
                rid = r.request_id
                rem = int(r.num_tokens) - int(r.num_computed_tokens)
                if need_hit and r.num_computed_tokens == 0:
                    got = self._policy_hits.get(rid)
                    if got is None or got[0] != int(r.num_tokens):
                        tokens = getattr(r, "all_token_ids", None)
                        info = peek_model_home(rid, tokens if tokens is not None else r.prompt_token_ids, r.num_tokens,
                                               finished_ids=getattr(self, "finished_req_ids", None), **_mm_hook_args(r))
                        got = (int(r.num_tokens), int(info[0] or 0) if info else 0)
                        self._policy_hits[rid] = got
                    rem = max(int(r.num_tokens) - got[1], 1)
                cands.append(_PolicyCand(rid=rid, remaining=rem, stamp=max(stamp.setdefault(rid, 2 * seq), self._step_waiting_bump),
                                         order=float(getattr(r, "arrival_time", 0.0) or 0.0), waited_s=max(wall - float(getattr(r, "arrival_time", wall) or wall), 0.0),
                                         partial=False))
                by[rid] = (r, True)
        for rid in [x for x in self._policy_hits if x not in self.requests]:
            del self._policy_hits[rid]
        holder = _PolicyHolder(rid=self._step_holder if any(r.request_id == self._step_holder for r in partials) else None,
                               run_units=self._step_run, run_start=self._step_run_start)
        pick = _policy_choose(cands, holder, now, pol)
        if dry:  # (``_maybe_preunpark``: the next prefill step's pick, no side effects)
            return (by[pick.rid][0], by[pick.rid][1], holder.rid) if pick is not None else None
        pu = getattr(self, "_preunparked", None)
        if pu is not None:
            self._preunparked = None
            if pick is None or pick.rid != pu[0]:
                self._prebind_stats["preunpark_changed"] = self._prebind_stats.get("preunpark_changed", 0) + 1
        if pick is None:
            return [], 0
        st = self._policy_stats
        st["picks"] += 1
        key = "kept_holder" if pick.rid == holder.rid else ("switched" if holder.rid is not None else "picks_free")
        st[key] = st.get(key, 0) + 1
        if st["picks"] == 1 or st["picks"] % 500 == 0:
            logger.info("TT scheduler: prefill policy %s: %s", pol, dict(st))
        r, is_waiting = by[pick.rid]
        if not is_waiting:
            return [r], 0
        if self.waiting.peek_request() is not r:
            self.waiting.remove_request(r)
            self.waiting.prepend_request(r)
            self._policy_stats["waiting_moved"] += 1
        return [], 1 + self._pfshort_extras(r, free - 1)

    def _pfshort_batch(self) -> tuple[int, int]:
        """DSV41_PFSHORT_BATCH=<n> (default 0 = off): up to n new short prompts in one prefill step (``_pfshort_extras``); DSV41_PFSHORT_BATCH_TOKENS (default
        1024, the model's small prefill size): the longest prompt that counts as short. DSV41_PFSHORT_BATCH_FILE: a live switch, "0" = off (read per step).
        -> (n, tokens)"""
        n = int(os.environ.get("DSV41_PFSHORT_BATCH", "0") or 0)
        f = os.environ.get("DSV41_PFSHORT_BATCH_FILE")
        if n > 1 and f:
            try:
                with open(f) as fh:
                    if fh.read().strip() == "0":
                        n = 0
            except OSError:
                pass
        return n, int(os.environ.get("DSV41_PFSHORT_BATCH_TOKENS", "1024") or 1024)

    def _pfshort_extras(self, head: Request, room: int) -> int:
        """With the policy's pick ``head`` (a new request, at the head of the waiting queue) short, the next short new requests of the waiting queue join
        the same prefill step: one engine step and one model sync for all of them instead of one each, and the model enqueues the next prompt's work while
        the previous one runs. A short prompt is a whole prompt of at most DSV41_PFSHORT_BATCH_TOKENS tokens, no prefix computed, no images, not pre-bound
        and not marked for a restart / retry; the step's tokens stay within the step unit. The joiners move right behind the head (srpt ranks short work
        first anyway). -> the number of extra admissions (0 when off)"""
        n, short = self._pfshort_batch()
        if n <= 1 or room <= 0:
            return 0
        skip = set(getattr(self, "_prebound", {})) | set(getattr(self, "_restart_pending", ())) | set(getattr(self, "_retry_pending", ()))
        skip |= set(getattr(self, "_no_hit_once", ()))

        def ok(q):
            return (
                q.num_computed_tokens == 0
                and int(q.num_tokens) <= short
                and not getattr(q, "mm_features", None)
                and q.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                and q.request_id not in skip
            )

        if head.num_computed_tokens != 0 or int(head.num_tokens) > short or getattr(head, "mm_features", None):
            return 0
        budget = int(getattr(self, "_step_tokens", 0) or 0) or int(self.max_num_scheduled_tokens)
        used, picked = int(head.num_tokens), []
        for k, q in enumerate(self.waiting):
            if k > 8 or len(picked) >= min(n - 1, room):
                break
            if q is head or not ok(q):
                continue
            if used + int(q.num_tokens) > budget:
                break
            picked.append(q)
            used += int(q.num_tokens)
        if not picked:
            return 0
        for q in picked:
            self.waiting.remove_request(q)
        self.waiting.remove_request(head)
        for q in reversed(picked):
            self.waiting.prepend_request(q)
        self.waiting.prepend_request(head)
        st = self._policy_stats
        st["pfshort_steps"] = st.get("pfshort_steps", 0) + 1
        st["pfshort_extra"] = st.get("pfshort_extra", 0) + len(picked)
        return len(picked)

    def _note_step_unit(self, result: SchedulerOutput, chosen: list[Request], admit: int) -> None:
        """Stamp what this prefill pass served (``_pick_step_unit``); a chosen candidate that got nothing goes to the back of the round too."""
        served = 2 * self._step_seq + 1
        scheduled = result.num_scheduled_tokens
        chosen_ids = {r.request_id for r in chosen}
        for rid in set(scheduled) | chosen_ids:
            self._step_stamp[rid] = served
        if getattr(self, "_policy", None) is not None:
            t = time.monotonic()
            for rid in scheduled:
                self._served_at[rid] = t
            for rid in [x for x in self._served_at if x not in self.requests]:
                del self._served_at[rid]
        if admit and not any(rid not in chosen_ids for rid in scheduled):
            self._step_waiting_bump = served  # (the waiting queue's turn admitted nothing: the partials go first next time)
        if len(scheduled) == 1:  # (the quantum: consecutive units of one request; any other request served = a switch)
            (rid,) = scheduled
            recent = getattr(self, "_step_recent", None)
            if recent is not None:
                recent.append(rid)
                del recent[:-8]
            if rid == getattr(self, "_step_holder", None):
                self._step_run += 1
            else:
                if getattr(self, "_step_holder", None) is not None:
                    self._step_unit_stats["switches"] += 1
                self._step_holder, self._step_run = rid, 1
                self._step_run_start = time.monotonic()

    def _schedule_prefill_only(self) -> SchedulerOutput:
        """Schedule prefill work: waiting requests and partial continuations.

        Temporarily hides the running *decode* requests so the base scheduler's
        running loop only advances partial prefills, and its waiting loop
        admits new ones.  Adjusts max_num_running_reqs so the waiting loop
        respects the true capacity with the decodes hidden.

        With a prefill step unit (``prefill_step_tokens``) the step holds at
        most one unit: the budget is capped at the unit and only the requests
        ``_pick_step_unit`` chooses are visible (the other partial prefills are
        hidden like the decodes and keep their request slots). A turn of the
        waiting queue that admits nothing (a held or blocked head, KV pressure)
        gives the step to the partial prefills in the same step.
        """
        held = self._prebind_hold() if getattr(self, "_prebind_on", False) else []
        try:
            return self._schedule_prefill_only_inner()
        finally:
            if held:
                self.waiting.prepend_requests(held)

    def _schedule_prefill_only_inner(self) -> SchedulerOutput:
        pure_decodes = [r for r in self.running if not r.is_prefill_chunk]
        partial_prefills = [r for r in self.running if r.is_prefill_chunk]
        if int(getattr(self, "_step_tokens", 0) or 0) <= 0:
            return self._schedule_prefill_pass(pure_decodes, partial_prefills, partial_prefills, 0, False)
        chosen, admit = self._pick_step_unit(partial_prefills, len(pure_decodes))
        result = self._schedule_prefill_pass(pure_decodes, partial_prefills, chosen, admit, True)
        self._note_step_unit(result, chosen, admit)
        if result.total_num_scheduled_tokens == 0 and admit and not chosen and partial_prefills:
            chosen, admit = self._pick_step_unit(partial_prefills, len(pure_decodes), waiting=False)
            retry = self._schedule_prefill_pass(pure_decodes, partial_prefills, chosen, admit, True)
            self._note_step_unit(retry, chosen, admit)
            # (the empty pass drained upstream cleanup events: they ride on the step that runs)
            retry.finished_req_ids |= result.finished_req_ids
            retry.free_encoder_mm_hashes = result.free_encoder_mm_hashes + retry.free_encoder_mm_hashes
            if result.preempted_req_ids:
                retry.preempted_req_ids = (retry.preempted_req_ids or set()) | result.preempted_req_ids
            result = retry
        self._step_unit_stats["steps"] += 1
        self._step_unit_stats["empty"] += int(result.total_num_scheduled_tokens == 0)
        self._step_unit_stats["max_requests"] = max(self._step_unit_stats["max_requests"], len(result.num_scheduled_tokens))
        self._step_unit_stats["max_tokens"] = max(self._step_unit_stats["max_tokens"], int(result.total_num_scheduled_tokens))
        return result

    def _schedule_prefill_pass(
        self, pure_decodes: list[Request], partial_prefills: list[Request], chosen: list[Request], admit: int, step_unit: bool
    ) -> SchedulerOutput:
        """One base-scheduler pass over the prefill work: the running loop sees ``chosen`` (all partial prefills without a step unit), the waiting loop admits up to ``admit`` requests
        with a step unit (without one: up to the free slots)."""
        hidden = [r for r in partial_prefills if not any(r is c for c in chosen)]

        # First step of an IDLE engine: the step blocks the engine loop for its whole duration and requests that arrive meanwhile (a few ms apart) can only join the next one, so a lone request that
        # takes the whole budget as its first step delays the others by that step (4 concurrent 32k prompts: the first one's 8192-token step = 5 s head start). Cap that one step
        # (model capability ``prefill_first_step_tokens``, one chunk): everyone who arrives within it shares the next step. Never applies while anything runs.
        first = int(getattr(self, "_first_step_tokens", 0) or 0)
        saved_budget = getattr(self, "max_num_scheduled_tokens", None)
        if first > 0 and saved_budget is not None and not self.running and self.waiting:
            self.max_num_scheduled_tokens = min(saved_budget, first)
        if step_unit and saved_budget is not None:
            self.max_num_scheduled_tokens = min(self.max_num_scheduled_tokens, self._step_tokens)

        saved_max = self.max_num_running_reqs
        # vLLM >= 0.31 admits waiting requests against ``max_num_active_reqs`` (a copy of max_num_seqs made at construction), not ``max_num_running_reqs``: both have to shrink by the hidden
        # decodes, or a queue longer than max_num_seqs admits past the slot count and trips ``assert len(self.running) <= self.max_num_running_reqs`` (engine dead on the 5th concurrent
        # request of a B=4 server; the 0.31 port did not hit it because no test sent more concurrent requests than slots).
        saved_active = getattr(self, "max_num_active_reqs", None)
        self.running = cast(list[Request], list(chosen))
        if step_unit:
            # the visible partials + the admissions of this step (hidden partials and decodes keep their slots)
            self.max_num_running_reqs = len(chosen) + max(0, admit)
            if saved_active is not None:
                self.max_num_active_reqs = len(chosen) + max(0, admit)
        else:
            self.max_num_running_reqs = max(0, saved_max - len(pure_decodes))
            if saved_active is not None:
                self.max_num_active_reqs = max(0, saved_active - len(pure_decodes))
        held_back: list = []
        held_home: list = []
        try:
            held_back = self._hold_back_partial_prefills(list(chosen))
            held_home = self._hold_for_home_row() if (admit or not step_unit) else []
            self._match_waiting_to_free_rows()
            result = super().schedule()
        finally:
            if held_home:  # (back in front of what is left of the queue, in their FIFO order)
                self.waiting.prepend_requests(reversed(held_home))  # (extendleft reverses)
            if saved_budget is not None:
                self.max_num_scheduled_tokens = saved_budget
            for request in held_back:
                self.waiting.add_request(request)
            if hidden:
                # (the step's own requests first, then the hidden partials, then the decodes)
                self.running.extend(hidden)
            self.running.extend(pure_decodes)
            self.max_num_running_reqs = saved_max
            if saved_active is not None:
                self.max_num_active_reqs = saved_active
        return result

    def _home_row_hold_params(self):
        """-> (T seconds max hold, H_min tokens, cost factor, cold prefill tokens/s) or None when the hold is off. Env ``DSV41_HOME_ROW_HOLD_S`` (0 / unset = off); the live switch file
        ``DSV41_HOME_ROW_HOLD_FILE`` (content "0" = off, "1" = on, anything else / missing = the env decides) lets one boot A/B it."""
        t = float(os.environ.get("DSV41_HOME_ROW_HOLD_S", "0") or 0)
        f = os.environ.get("DSV41_HOME_ROW_HOLD_FILE")
        if f:
            try:
                with open(f) as fh:
                    v = fh.read().strip()
                if v == "0":
                    return None
            except OSError:
                pass
        if t <= 0:
            return None
        return (
            t,
            int(os.environ.get("DSV41_HOME_ROW_HOLD_MIN", "32768")),
            float(os.environ.get("DSV41_HOME_ROW_HOLD_FACTOR", "0.4")),
            max(float(os.environ.get("DSV41_HOME_ROW_HOLD_RATE", "2000")), 1.0),
        )

    def _hold_for_home_row(self, now: float | None = None) -> list[Request]:
        """Bounded hold of a request whose resident prefix sits on a mesh row with no free user (busy-row loss, DSV41 paged APC).

        Without it the model plans such a request cold on a row that has a free user and recomputes the whole prefix (a 300k-700k conversation turn: minutes of prefill instead of seconds).
        A waiting request that has not started (``num_computed_tokens == 0``) is taken out of the queue for this step while the model says (``peek_model_home``, read-only) that it holds
        ``>= H_min`` tokens of the prompt on a row with no free user. The hold is bounded by ``min(T, factor * hit / rate)`` seconds from the first time the request was seen (the cold prefill the
        hit saves, at ``rate`` tokens/s, discounted by ``factor``), after which it is admitted cold as today and never held again (no starvation); it ends early when the home row has a free user
        (the request is then planned on it) or the prefix is gone. Other requests are not delayed by it. -> the held requests in FIFO order (the caller puts them back in front of the queue).
        Off (default): nothing is read, nothing changes."""
        params = self._home_row_hold_params()
        if params is None or not self.waiting:
            return []
        t_max, h_min, factor, rate = params
        now = time.monotonic() if now is None else now
        state = getattr(self, "_home_hold", None)
        if state is None:
            state = self._home_hold = {}  # request id -> [first seen, "done" once the bound is over, held at least once, time of the last peek, its answer]
        waiting = []
        while self.waiting:
            waiting.append(self.waiting.pop_request())
        held: list[Request] = []
        taken: dict[int, int] = {}  # home row -> free users that earlier requests of this step will reserve
        keep = create_request_queue(self.policy)
        live = {r.request_id for r in waiting}
        for rid in [k for k in state if k not in live]:
            del state[rid]
        for request in waiting:
            hold = False
            if request.num_computed_tokens == 0:
                st = state.setdefault(request.request_id, [now, None, False, None, None])
                if st[1] != "done":
                    if st[3] is not None and now - st[3] < 0.25 and not getattr(self, "finished_req_ids", None):
                        info = st[4]  # (the peek hashes the whole prompt: not on every spin of an otherwise idle loop)
                    else:
                        token_ids = getattr(request, "all_token_ids", None)
                        info = peek_model_home(
                            request.request_id,
                            token_ids if token_ids is not None else request.prompt_token_ids,
                            request.num_tokens,
                            finished_ids=getattr(self, "finished_req_ids", None),
                            touch=True,
                            **_mm_hook_args(request),
                        )
                        st[3], st[4] = now, info
                    if info is not None:
                        hit, home, free = int(info[0]), int(info[1]), list(info[2])
                        # a free user of the home row that a request ahead in the queue is about to reserve (it hits there too) is not free for this one: planning goes in queue order within the step
                        avail = free[home] - taken.get(home, 0) if 0 <= home < len(free) else 0
                        if hit >= h_min and 0 <= home < len(free) and avail <= 0:
                            limit = min(t_max, factor * hit / rate)
                            if now - st[0] < limit:
                                hold = True
                                if not st[2]:
                                    st[2] = True
                                    logger.info(
                                        "TT scheduler: hold %s for its home row %d (resident hit %d of %d tokens, free users per row %s, up to %.1f s)",
                                        request.request_id, home, hit, request.num_tokens, free, limit,
                                    )
                            else:
                                st[1] = "done"  # the bound is over: cold from now on
                                logger.info(
                                    "TT scheduler: hold of %s over after %.1f s (home row %d, hit %d): admitted cold",
                                    request.request_id, now - st[0], home, hit,
                                )
                        else:
                            if hit > 0 and avail > 0:
                                taken[home] = taken.get(home, 0) + 1
                        if st[2] and not hold and st[1] != "done":
                            st[1] = "done"
                            logger.info("TT scheduler: hold of %s ends after %.1f s (home row has a free user or the prefix is gone)", request.request_id, now - st[0])
            if hold:
                held.append(request)
            else:
                keep.add_request(request)
        self.waiting = keep
        return held

    def _row_match_params(self):
        """-> (K window, W seconds a head may be passed over, delta seconds a candidate must save over the head) or None when the row-matching admission is off. Env ``DSV41_ROW_MATCH_K`` (0 / unset = off), ``DSV41_ROW_MATCH_WAIT_S`` (60),
        ``DSV41_ROW_MATCH_DELTA_S`` (0.3); the live switch file ``DSV41_ROW_MATCH_FILE`` (content "0" = off, "1" = on, anything else / missing = the env decides)."""
        k = int(os.environ.get("DSV41_ROW_MATCH_K", "0") or 0)
        f = os.environ.get("DSV41_ROW_MATCH_FILE")
        if f:
            try:
                with open(f) as fh:
                    v = fh.read().strip()
                if v == "0":
                    return None
                if v == "1" and k <= 1:
                    k = 8
            except OSError:
                pass
        if k <= 1:
            return None
        return k, float(os.environ.get("DSV41_ROW_MATCH_WAIT_S", "60")), float(os.environ.get("DSV41_ROW_MATCH_DELTA_S", "0.3"))

    def _match_waiting_to_free_rows(self, now: float | None = None) -> None:
        """Row-matching admission (default off, ``DSV41_ROW_MATCH_K``): which waiting request gets the free users of this step.

        Measured on the AgentX hour (program/rowaffine): 94 % of the cross-row copies happen when the batch is nearly full and the queue is not empty: the request at the head takes the single user that just freed, on
        whatever row, and its prefix lives elsewhere (a copy blocks the whole engine thread: 16 % of the hour at B=16). Here the first K waiting requests are looked at (``peek_model_home``, read-only): a request
        whose resident prefix sits on a row that has a free user costs nothing, one whose prefix sits on a row with no free user costs the copy (about 0.25 s + 23.5 ms per 1000 tokens). The free users of this step
        (the capacity left by the running requests) go greedily to the requests with the cheapest placement, a request other than the head only when it saves more than ``delta`` seconds; a head that has been waiting for
        ``W`` seconds is never passed over (no starvation) and nothing is ever delayed when no user is free for it anyway (the queue order only decides who gets the users that are free NOW). The picked requests are
        moved to the front of the queue in pick order; the base scheduler then admits in queue order. Everything else keeps its FIFO order."""
        params = self._row_match_params()
        if params is None or not self.waiting or getattr(self, "policy", SchedulingPolicy.FCFS) != SchedulingPolicy.FCFS:
            return
        k_win, w_max, delta = params
        cap = int(self.max_num_running_reqs) - len(self.running)
        _row_match_count(self, "calls")
        if cap <= 0 or len(self.waiting) < 2:
            _row_match_count(self, "cap_zero" if cap <= 0 else "one_waiting")
            return
        now = time.monotonic() if now is None else now
        state = getattr(self, "_row_match_state", None)
        if state is None:
            state = self._row_match_state = {}  # request id -> [first seen, time of the last peek, its answer]
        waiting = []
        while self.waiting:
            waiting.append(self.waiting.pop_request())
        live = {r.request_id for r in waiting}
        for rid in [x for x in state if x not in live]:
            del state[rid]
        try:
            window = waiting[:k_win]
            infos = {}
            for r in window:
                st = state.setdefault(r.request_id, [now, None, None])
                if r.num_computed_tokens != 0:
                    infos[r.request_id] = None
                    continue
                if st[1] is not None and now - st[1] < 0.25 and not getattr(self, "finished_req_ids", None):
                    infos[r.request_id] = st[2]
                    continue
                token_ids = getattr(r, "all_token_ids", None)
                info = peek_model_home(
                    r.request_id,
                    token_ids if token_ids is not None else r.prompt_token_ids,
                    r.num_tokens,
                    finished_ids=getattr(self, "finished_req_ids", None),
                    touch=True,
                    **_mm_hook_args(r),
                )
                st[1], st[2] = now, info
                infos[r.request_id] = info
            free = None
            for r in window:
                i = infos.get(r.request_id)
                if i is not None:
                    free = list(i[2])
                    break
            if free is None:
                _row_match_count(self, "peek_none")
                return
            if not free:  # [] (peek_home returns (0, -1, []) for a request it cannot key): nothing to match against
                _row_match_count(self, "free_empty")
                logger.warning(
                    "DSV41-PATCH row-match skipped: empty free-users list. running=%d waiting=%d window=%s",
                    len(self.running), len(waiting),
                    [(r.request_id[-12:], r.num_tokens, r.num_computed_tokens, (infos.get(r.request_id) or ('-', '-', '-'))[:2],
                      len(getattr(r, 'prompt_token_ids', None) or []), bool(getattr(r, 'mm_features', None))) for r in window],
                )
                return
            taken = [0] * len(free)

            def cost(r):
                i = infos.get(r.request_id)
                if i is None or r.num_computed_tokens != 0:
                    return 0.0, -1
                hit, home = int(i[0]), int(i[1])
                if hit < 2048 or home < 0 or home >= len(free) or free[home] - taken[home] > 0:
                    return 0.0, home
                return 0.25 + 0.0235 * hit / 1000.0, home

            def book(r, home, c):
                nonlocal taken
                if c == 0.0 and home >= 0 and free[home] - taken[home] > 0 and infos.get(r.request_id) is not None and int(infos[r.request_id][0]) >= 2048:
                    taken[home] += 1
                    return
                rem = [free[x] - taken[x] - (1 if (c > 0 and x == home) else 0) for x in range(len(free))]
                if c > 0 and 0 <= home < len(rem):
                    rem[home] = -1  # a copy goes to another row
                if not rem:
                    logger.warning("DSV41-PATCH book() skipped: empty rem. free=%s taken=%s home=%s c=%s req=%s", free, taken, home, c, r.request_id[-12:])
                    return
                j = max(range(len(rem)), key=lambda x: rem[x])
                taken[j] += 1

            pool = list(window)
            picks = []
            for _ in range(min(cap, len(pool))):
                head = pool[0]
                hc, hh = cost(head)
                pick, pc, ph = head, hc, hh
                if now - state[head.request_id][0] < w_max and hc > delta:
                    for r in pool[1:]:
                        c, h = cost(r)
                        if c < pc - delta:
                            pick, pc, ph = r, c, h
                book(pick, ph, pc)
                picks.append(pick)
                pool.remove(pick)
            if picks != waiting[: len(picks)]:
                moved = [r.request_id for r in picks if r is not waiting[picks.index(r)]]
                rest = [r for r in waiting if r not in picks]
                waiting = picks + rest
                if moved:
                    _row_match_count(self, "moves", len(moved))
                    logger.info(
                        "TT scheduler: row-matching admission moved %d of the first %d waiting request(s) ahead (free users per row %s): %s",
                        len(moved), len(window), free, moved,
                    )
            else:
                _row_match_count(self, "kept")
        finally:
            for r in waiting:
                self.waiting.add_request(r)

    def _get_local_prefix_cache_hit(self, request: Request):
        """vLLM's prefix-cache hit, rounded down to what the model can resume from (``prefix_cache_hit_policy``).

        A model that reuses a prefix through host snapshots at chunk boundaries (DeepSeek-V4.1) can honor only hits on its snapshot grid. An arbitrary block hit would make it recompute the
        whole prompt in ONE call (the scheduler believes only the tail is left, so it would not split the prompt: the decodes starve, measured 31 s inter-token gap behind a 32k prompt).
        Rounded hits keep the piece the scheduler hands out bounded by the budget. Also covers same-step phantom hits (vLLM registers blocks at schedule time).
        """
        blocks, num_local, boundary, diverged = super()._get_local_prefix_cache_hit(request)
        no_hit = getattr(self, "_no_hit_once", None)
        if no_hit and request.request_id in no_hit:
            # a restart from position 0 (``_apply_restarts``): no vLLM hit and no model hit this once
            no_hit.discard(request.request_id)
            cancel_model_hit(request.request_id)
            return self.kv_cache_manager.empty_kv_cache_blocks, 0, boundary, diverged
        if os.environ.get("VLLM_TT_PREFIX_DEBUG", "0") == "1":
            # Debug (default off): vLLM's raw local hit before the model hook. The model hook runs only ``if num_local`` (a cold prompt never asks the model for a lookup).
            logger.info(
                "TT prefix debug: req=%s num_tokens=%d num_local=%d",
                request.request_id,
                request.num_tokens,
                num_local,
            )
        policy = getattr(self, "_prefix_hit_policy", "")
        align = getattr(self, "_prefill_chunk_alignment", 0)
        if policy == "model" and align:
            # The model owns the cache: its answer replaces vLLM's hit semantics (``prefix_hooks``). vLLM's own hit is only the upper bound (the blocks it can hand out); no hook, no hit.
            hit = 0
            pre = self._prebound.get(request.request_id) if getattr(self, "_prebound", None) else None
            tier_ask = pre is None and self._tier_gate_open(request)
            if pre is not None and num_local and pre[0] <= num_local:
                # the pre-bind's plan (``_maybe_prebind``): the model holds its reservation and the bound store; no second plan_hit (same user, same hit)
                del self._prebound[request.request_id]
                hit = pre[0]
                self._prebind_stats["used"] = self._prebind_stats.get("used", 0) + 1
            elif pre is not None:
                # vLLM's own hit vanished (or fell below the pre-bind's after ``_prebind_hold``'s check): cancel through the runner (before this step's forward)
                # and compute from 0; never plan_hit / cancel a pre-bound request in this thread
                self._prebind_cancel(request.request_id, "hit_vanished" if not num_local else "replan_late")
            elif num_local or tier_ask:
                token_ids = getattr(request, "all_token_ids", None)
                hook_args = _mm_hook_args(request)
                if tier_ask:
                    # DSV41_TIER=1: the model may hold more than vLLM's blocks (host / SSD tier, or a device block whose vLLM hash was evicted): ask for everything it has
                    max_hit = max(num_local, request.num_tokens - _TIER_MARGIN)
                    pin = request_pin(request)
                    if pin:
                        hook_args["pin"] = pin
                else:
                    max_hit = num_local
                hit = plan_model_hit(
                    request.request_id,
                    token_ids if token_ids is not None else request.prompt_token_ids,
                    request.num_tokens,
                    max_hit=max_hit,
                    finished_ids=getattr(self, "finished_req_ids", None),
                    **hook_args,
                )
                hit = hit // align * align
            else:
                cancel_model_hit(request.request_id)  # (a reservation of an earlier step that vLLM's own hit no longer backs)
            if hit > num_local:
                # (only with the tier gate) the model's hit goes beyond vLLM's blocks: vLLM keeps its own blocks, and the difference is passed to it as external tokens by the
                # connector call that follows in the same admission (``TierGateConnector.get_num_new_matched_tokens``)
                self._tier_plan[request.request_id] = hit
                return blocks, num_local, boundary, diverged
            if hit == num_local:
                return blocks, num_local, boundary, diverged
            if hit:
                blocks = self.kv_cache_manager.truncate_computed_blocks(blocks, hit)
            else:
                blocks = self.kv_cache_manager.empty_kv_cache_blocks
            return blocks, hit, boundary, diverged
        if not (policy and align and num_local):
            return blocks, num_local, boundary, diverged
        rounded = round_tt_prefix_hit(num_local, request.num_tokens, align, policy)
        if rounded == num_local:
            return blocks, num_local, boundary, diverged
        if rounded:
            blocks = self.kv_cache_manager.truncate_computed_blocks(blocks, rounded)
        else:
            blocks = self.kv_cache_manager.empty_kv_cache_blocks
        return blocks, rounded, boundary, diverged

    def _tier_closed_why(self, request: Request) -> str | None:
        """Why the tier gate does not ask the model beyond vLLM's own hit for this request (the ``_tier_stats`` key), None when it does. Pure: the only hook call is the cheap
        ``tier_nonempty``, and it comes last."""
        if self._tier_wipe_failed or self._pending_prefix_cache_reset:
            return "skipped"  # (a pending reset: vLLM's hashes are gone and the model's device reset has not run yet: the tier counts as empty until it has)
        if request.num_tokens < self._tier_min:
            return "short"
        if getattr(request, "skip_reading_prefix_cache", False):
            return "skipped"
        if getattr(request, "mm_features", None) and os.environ.get("TT_MM_PREFIX_KEYS", "0") != "1":
            return "skipped"
        if not model_tier_nonempty(getattr(request, "cache_salt", None)):
            return "empty"
        return None

    def _tier_eligible(self, request: Request) -> bool:
        return getattr(self, "_tier_on", False) and self._tier_closed_why(request) is None

    def _tier_gate_open(self, request: Request) -> bool:
        """``_tier_eligible`` with the gate's counters (``_tier_stats``); False at once with the tier off."""
        if not getattr(self, "_tier_on", False):
            return False
        why = self._tier_closed_why(request)
        self._tier_stats["asked" if why is None else why] += 1
        now = time.monotonic()
        if now - self._tier_stats_log_t >= 60.0:  # (the gate's own counters next to the model's stats line: why a request was or was not asked)
            self._tier_stats_log_t = now
            logger.info("DSV4.1 tier gate counters: %s", self._tier_stats)
        return why is None

    def _tier_admitted(self, request: Request, ext: int) -> None:
        """``TierGateConnector.update_state_after_alloc``: the request got its blocks with ``ext`` external (tier) tokens."""
        rid = request.request_id
        self._tier_ext[rid] = ext
        st = self._tier_stats
        st["hits"] += 1
        st["ext_tokens"] += ext
        if st["hits"] in (1, 10) or st["hits"] % 100 == 0:
            logger.info(
                "TT scheduler: tier hit %s: %d of %d prompt tokens external (vLLM local %d); tier counters %s",
                rid, ext, request.num_tokens, request.num_computed_tokens, dict(st),
            )  # fmt: skip

    def _tier_forget(self, rid: str) -> None:
        self._tier_plan.pop(rid, None)
        self._tier_ext.pop(rid, None)

    def tier_stats(self) -> dict:
        """The tier gate's counters: asked (model consulted past vLLM's hit), hits / ext_tokens (admitted with external tokens), short / empty / skipped (gate shut)."""
        return dict(self._tier_stats)

    def _free_request(self, request: Request, *args, **kwargs):
        if getattr(self, "_tier_on", False):
            self._tier_forget(request.request_id)
        return super()._free_request(request, *args, **kwargs)

    def _preempt_request(self, request: Request, *args, **kwargs) -> None:
        if getattr(self, "_tier_on", False):
            self._tier_forget(request.request_id)  # (it re-plans at its next admission)
        return super()._preempt_request(request, *args, **kwargs)

    def has_finished_requests(self) -> bool:
        if getattr(self, "_tier_on", False):
            # the base class, with a connector, also reports requests that stay in ``self.requests`` for a delayed connector cleanup: the tier gate has none
            return bool(self.finished_req_ids)
        return super().has_finished_requests()

    def _connector_finished(self, request: Request):
        if getattr(self, "_tier_on", False):
            return False, None  # (the base class would drop skipped blocks and assert a single KV cache group for a connector that holds nothing)
        return super()._connector_finished(request)

    def _hold_back_partial_prefills(self, partial_prefills: list[Request]) -> list[Request]:
        """Keep a new prompt out of a prefill step that cannot hold all of it.

        The base scheduler gives each waiting prompt as much of the token budget
        as is left after the earlier ones, so a prompt that does not fit is
        prefilled in pieces over several steps. A model whose prefill state
        lives in a slot another prompt can take over between the pieces (the
        DeepSeek-V4.1 adapter: one prefill slot per mesh row) restarts such a
        prompt from position 0 at every piece, which costs quadratic work in the
        prompt length (measured: 16 prompts of 131072 tokens, 33 minutes to the
        first token). When the budget holds a whole prompt (``max_num_batched_tokens
        >= max_model_len``) no prompt ever needs to be split, so the waiting
        queue is cut to the longest FIFO prefix whose remaining prompt tokens fit
        the budget after the running partial prefills (always at least its first
        request); the rest wait for the next prefill step. -> the held back
        requests, in order (the caller puts them back behind what is left of the
        admitted prefix)."""
        if not self.waiting or getattr(self, "max_num_scheduled_tokens", None) is None:
            return []
        if self.max_num_scheduled_tokens < int(
            self.vllm_config.model_config.max_model_len
        ):
            if getattr(self, "_prefill_chunk_alignment", 0) and getattr(
                self, "_max_partial_prefills", 0
            ):
                return self._hold_back_beyond_partial_cap(partial_prefills)
            return []
        budget = self.max_num_scheduled_tokens - sum(
            r.num_tokens - r.num_computed_tokens for r in partial_prefills
        )
        admitted = create_request_queue(self.policy)
        held: list[Request] = []
        used = 0
        while self.waiting:
            request = self.waiting.pop_request()
            need = request.num_tokens - request.num_computed_tokens
            if held or (admitted and used + need > budget):
                held.append(request)
                continue
            admitted.add_request(request)
            used += need
        self.waiting = admitted
        return held

    def _hold_back_beyond_partial_cap(
        self, partial_prefills: list[Request]
    ) -> list[Request]:
        """Split regime (the budget cannot hold a whole prompt): cap the prompts part-way through prefill.

        A model with one resumable prefill state per slot (``max_partial_prefills``
        > 0) loses the state of a prompt whose slot another prompt takes over, and
        that prompt then restarts from position 0. Here a prompt is split on
        purpose, so the waiting queue is cut to the longest FIFO prefix that
        leaves at most ``max_partial_prefills`` prompts part-way: a waiting
        prompt that fits the budget left after the running continuations
        finishes this step and takes no slot; one that does not will be split
        and takes one. The first prompt that would exceed the cap and everything
        behind it waits for a later step (FIFO is kept). -> the held back
        requests, in order.
        """
        cap = getattr(self, "_max_partial_prefills", 0)
        if not getattr(self, "_prefill_chunk_alignment", 0) or cap <= 0:
            return []
        slots = cap - len(partial_prefills)
        left = self.max_num_scheduled_tokens - sum(
            r.num_tokens - r.num_computed_tokens for r in partial_prefills
        )
        # Row-aware admission (``prefill_rows``, default off): the model reports the mesh rows
        # that can still take a prompt into prefill (no in-progress prompt there, a free user);
        # every admitted prompt, a split one or one that fits the budget left, prefills in such a
        # row, so no more than that many are admitted. None = no limit (the model does not say).
        rows_left = (
            prefill_row_capacity()
            if getattr(self, "_prefill_row_aware", False)
            else None
        )
        admitted = create_request_queue(self.policy)
        held: list[Request] = []
        while self.waiting:
            request = self.waiting.pop_request()
            need = request.num_tokens - request.num_computed_tokens
            if held or (rows_left is not None and rows_left <= 0):
                held.append(request)
            elif need <= left:
                admitted.add_request(request)
                left -= need
                rows_left = None if rows_left is None else rows_left - 1
            elif slots > 0:
                admitted.add_request(request)
                slots -= 1
                left = 0
                rows_left = None if rows_left is None else rows_left - 1
            else:
                held.append(request)
        self.waiting = admitted
        return held

    def _maybe_prebind(self, result: SchedulerOutput) -> None:
        """Pre-bind (TT_PREFILL_PREBIND=1, default off; pone wire 12-04, store lever 4): on a decode step taken while prefill is pending (the decode interleave), with P
        idle (no partial prefill: the next prefill step admits the waiting head) and the head a resume, plan the head's hit NOW (``plan_model_hit``: the model pins the
        blocks and reserves the user) and put ``[(rid, -1, hit, num_tokens)]`` on this step; the runner calls the model's ``pone_prebind`` before the decode forward,
        so the store's view rebuild runs as pieces between D's replays (``rebuild_tick``) instead of all at once in the first P chunk. The head's admission reuses
        the plan (``_get_local_prefix_cache_hit``: no second ``plan_hit``, so the same user and the same hit).

        Placement quality: only when the head's home row (``peek_model_home``) has a free user now: the plan then lands on the home row as a plan at the next step
        would (a hit picks its row; users freed during this decode step could only matter for a busy home row, which is skipped). A cold head (no resident hit)
        is never pre-bound: its user is placed by the model's own rule (ctx / count, ctxhome) at its first prefill step. One pre-bind at a time (P has one slot);
        one that is not admitted within TT_PREFILL_PREBIND_TTL schedule() calls (16) is cancelled. Every cancel of a pre-bound request (abort while waiting, TTL,
        hit vanished, re-plan) goes through the runner on the model thread (``_prebind_cancel`` -> ``model.pone_prebind_cancel``), never the scheduler-thread hook.
        """
        pre_on, unp_on = getattr(self, "_prebind_on", False), getattr(self, "_preunpark_on", False)
        if not (pre_on or unp_on):
            return
        st = self._prebind_stats
        now = self._sched_calls

        def count(key):
            st[key] = st.get(key, 0) + 1

        for rid, (_hit, at) in list(self._prebound.items()):
            req = self.requests.get(rid)
            if req is None:
                self._prebind_cancel(rid, "gone")
                continue
            if req.num_computed_tokens > 0 or req.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                del self._prebound[rid]
                continue
            if now - at > self._prebind_ttl:
                self._prebind_cancel(rid, "ttl")
                count("expired")
        for rid in [r for r, at in self._prebind_cancel_at.items() if at < now - 1]:
            del self._prebind_cancel_at[rid]
        if self._prebound:
            return
        if any(r.is_prefill_chunk for r in self.running):
            if unp_on:
                self._maybe_preunpark(result, count)
                return
            count("skip_partial")
            return
        align = getattr(self, "_prefill_chunk_alignment", 0)
        if not pre_on or not align or not self.waiting:
            return
        cap = min(int(self.max_num_running_reqs), int(getattr(self, "max_num_active_reqs", self.max_num_running_reqs)))
        if len(self.running) >= cap:
            count("skip_full")
            return
        head = self.waiting.peek_request()
        if getattr(self, "_policy", None) is not None and self._step_requests == 1:
            # (the switching policy decides which waiting request the next prefill step admits (srpt: not necessarily the head): pre-bind that one;
            #  coordinator 12-04 ~07:50Z: both pre-bind kinds follow the policy's choice)
            got = self._pick_by_policy([], sum(1 for r in self.running if not r.is_prefill_chunk), True, self._step_seq + 1, dict(self._step_stamp), dry=True)
            if got is None or not got[1]:
                count("skip_policy_none")
                return
            head = got[0]
        rid = head.request_id
        if (
            head.num_computed_tokens > 0
            or head.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            or rid in getattr(self, "_no_hit_once", ())
            or rid in getattr(self, "_restart_pending", ())
            or rid in getattr(self, "_retry_pending", ())
            or self._prebind_cancel_at.get(rid, -1) >= now
        ):
            count("skip_state")
            return
        if getattr(head, "mm_features", None):
            count("skip_image")  # (the model declines image requests: their restore path re-plans through the encoder)
            return
        tokens = getattr(head, "all_token_ids", None)
        tokens = tokens if tokens is not None else head.prompt_token_ids
        # (the users of requests finished up to this step count as free: this step's output carries them (``result.finished_req_ids``, the base scheduler moved
        #  them there) and the runner releases them before it hands the pre-bind over (``model_runner.hand_prebinds``))
        finished = set(getattr(result, "finished_req_ids", ()) or ()) | set(getattr(self, "finished_req_ids", ()) or ())
        mm = _mm_hook_args(head)
        info = peek_model_home(rid, tokens, head.num_tokens, finished_ids=finished, **mm)
        if info is None:
            count("skip_no_peek")
            return
        resident, home, free = info[:3]
        if int(resident or 0) < align:
            count("skip_cold")
            return
        if self._tier_prebind_skip(head, info):
            count("skip_tier")  # (a hit beyond vLLM's blocks is admitted through the tier gate, planned at admission)
            return
        if home is None or int(home) < 0 or int(home) >= len(free) or not free[int(home)]:
            count("skip_home_busy")
            return
        hit = plan_model_hit(rid, tokens, head.num_tokens, max_hit=None, finished_ids=finished, **mm) // align * align
        if hit <= 0:
            cancel_model_hit(rid)
            count("skip_no_hit")
            return
        self._prebound[rid] = (hit, now)
        count("emitted")
        set_tt_scheduler_output_field(result, _TT_PONE_PREBIND_ATTR, [(rid, -1, int(hit), int(head.num_tokens))])
        if st["emitted"] in (1, 10) or st["emitted"] % 100 == 0:
            logger.info("TT scheduler: pre-bind %s (hit %d of %d, home row %d); pre-bind counters %s", rid, hit, head.num_tokens, int(home), dict(st))
        return True

    def _admit_prepare_waiting(self) -> None:
        """DSV41_ADMIT_PREHASH: hand the model the plan inputs of the first waiting
        requests not yet prepared at their current length (``prepare_model_hit``: a
        hint computed in the next decode round's wait; no scheduler state reads it).

        Also the tier gate's (DSV41_TIER=1): its ``plan_hit`` on a long cold prompt hashes the whole chain, so the hash is prepared here, in a decode round's device wait, instead of
        on every admission pass; with DSV41_ADMIT_PREHASH off only the requests the gate would ask the model about are handed over."""
        prepared = self._admit_prepared
        tier_only = not getattr(self, "_admit_prehash", False)
        for rid in [r for r in prepared if r not in self.requests]:
            del prepared[rid]
        for k, r in enumerate(self.waiting):
            if k >= self._admit_prehash_k:
                break
            rid = r.request_id
            if r.num_computed_tokens > 0 or prepared.get(rid) == int(r.num_tokens):
                continue
            if tier_only and not self._tier_eligible(r):
                continue
            tokens = getattr(r, "all_token_ids", None)
            if tokens is None:
                tokens = r.prompt_token_ids
            ok = prepare_model_hit(rid, tokens, r.num_tokens, **_mm_hook_args(r))
            prepared[rid] = int(r.num_tokens)
            key = "prehash_handed" if ok else "prehash_declined"
            self._admit_stats[key] = self._admit_stats.get(key, 0) + 1

    def _admit_lead_candidate(self):
        """the request the next prefill step would admit, when it is pre-bindable now
        (``_maybe_prebind``'s rules; read-only: the peek plans and pins nothing)
        -> (request, resident hit) or None"""
        running = self.running
        partial = any(r.is_prefill_chunk for r in running)
        if self._prebound or not self.waiting or partial:
            return None
        align = getattr(self, "_prefill_chunk_alignment", 0)
        n_max = int(self.max_num_running_reqs)
        cap = min(n_max, int(getattr(self, "max_num_active_reqs", n_max)))
        if not align or len(running) >= cap:
            return None
        head = self.waiting.peek_request()
        if getattr(self, "_policy", None) is not None and self._step_requests == 1:
            n_dec = sum(1 for r in running if not r.is_prefill_chunk)
            stamp = dict(self._step_stamp)
            seq = self._step_seq + 1
            got = self._pick_by_policy([], n_dec, True, seq, stamp, dry=True)
            if got is None or not got[1]:
                return None
            head = got[0]
        rid = head.request_id
        now = self._sched_calls
        if (
            rid in self._admit_led
            or head.num_computed_tokens > 0
            or head.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            or rid in getattr(self, "_no_hit_once", ())
            or rid in getattr(self, "_restart_pending", ())
            or rid in getattr(self, "_retry_pending", ())
            or self._prebind_cancel_at.get(rid, -1) >= now
            or getattr(head, "mm_features", None)
        ):
            return None
        tokens = getattr(head, "all_token_ids", None)
        if tokens is None:
            tokens = head.prompt_token_ids
        finished = set(getattr(self, "finished_req_ids", ()) or ())
        info = peek_model_home(
            rid, tokens, head.num_tokens, finished_ids=finished, **_mm_hook_args(head)
        )
        if info is None:
            return None
        resident, home, free = info[:3]
        if int(resident or 0) < max(align, self._admit_lead_min):
            return None
        if self._tier_prebind_skip(head, info):
            return None
        if home is None or not 0 <= int(home) < len(free) or not free[int(home)]:
            return None
        return head, int(resident)

    def _admit_lead_step(self) -> SchedulerOutput | None:
        """DSV41_ADMIT_LEAD: the decode step that carries the pre-bind of the request
        the next prefill step admits (see ``__init__``), or None when there is no
        candidate (the prefill step runs as without the flag). One lead per request."""
        st = self._admit_stats
        for rid in [r for r in self._admit_led if r not in self.requests]:
            del self._admit_led[rid]
        cand = self._admit_lead_candidate()
        if cand is None:
            return None
        head, _resident = cand
        self._admit_led[head.request_id] = self._sched_calls
        self._decode_interleave.record_step(is_decode=True, prefill_pending=True)
        result = self._schedule_decode_only()
        emitted = bool(self._maybe_prebind(result))
        key = "lead_emitted" if emitted else "lead_no_prebind"
        st[key] = st.get(key, 0) + 1
        if st[key] in (1, 10) or st[key] % 100 == 0:
            logger.info(
                "TT scheduler: admission lead step for %s (%s); admit counters %s",
                head.request_id,
                key,
                dict(st),
            )
        return self._finalize_scheduler_output(result, is_decode=True)

    def _maybe_preunpark(self, result: SchedulerOutput, count) -> None:
        """TT_PREFILL_PREUNPARK=1 (default off; needs the switching policy knobs and wire's c6 PPrefill.preunpark, PONE_WIRE_DEFER_REBUILD=1): on a decode step
        with partial prefills, when the policy's pick for the next prefill step is a PARKED partial (a switch away from the holder), put
        ``[(rid, -1, its position, its prompt length)]`` on this step: the model parks the holder now and binds the parked request with its rebuild deferred to
        D's replays (``rebuild_tick``), so the switch costs no P time at the next step. A pick that changes before the step (a new arrival) wastes one
        switch (the model unparks the holder again); counted as preunpark_changed at the next prefill step."""
        if getattr(self, "_policy", None) is None or self._step_requests != 1:
            count("preunpark_no_policy")
            return
        partials = [r for r in self.running if r.is_prefill_chunk]
        n_decodes = sum(1 for r in self.running if not r.is_prefill_chunk)
        got = self._pick_by_policy(partials, n_decodes, True, self._step_seq + 1, dict(self._step_stamp), dry=True)
        if got is None:
            return
        req, is_waiting, holder_rid = got
        if is_waiting or holder_rid is None or req.request_id == holder_rid:
            count("preunpark_none")  # (no switch to a parked partial at the next step)
            return
        rid = req.request_id
        set_tt_scheduler_output_field(result, _TT_PONE_PREBIND_ATTR, [(rid, -1, int(req.num_computed_tokens), int(req.num_prompt_tokens))])
        self._preunparked = (rid, self._sched_calls)
        count("preunpark_emitted")

    def _tier_prebind_skip(self, head: Request, info) -> bool:
        """DSV41_TIER=1: a head whose model hit goes beyond vLLM's own blocks (a tier hit, or a device block whose vLLM hash is gone) is not pre-bound: its admission plans it through the
        tier gate, and a pre-bind above vLLM's hit would only be cancelled (``_prebind_hold``). ``info``: ``peek_model_home``'s answer; a hook that reports a tier hit puts it in a 4th
        element."""
        if not getattr(self, "_tier_on", False):
            return False
        if len(info) > 3 and info[3]:
            return True
        vh = self._prebind_vllm_hit(head)
        return vh is not None and vh < int(info[0] or 0) and self._tier_eligible(head)

    def _prebind_cancel(self, rid: str, why: str) -> None:
        """Cancel a pre-bound request through the runner (model thread): ``(rid, why)`` rides on the next step's output (``_finalize_scheduler_output``) and the
        runner calls ``model.pone_prebind_cancel`` before that step's pre-binds and forward. The scheduler thread never calls ``plan_hit`` / ``cancel`` for it
        (the hook's cancel drops planned reservations only, and a re-plan's drop would free pages P's store binding still maps); it is not planned or admitted
        again in this schedule() call (``_prebind_hold``), at the next one at the earliest."""
        self._prebound.pop(rid, None)
        self._prebind_cancels.append((rid, why))
        self._prebind_cancel_at[rid] = self._sched_calls
        key = f"cancel_{why}"
        self._prebind_stats[key] = self._prebind_stats.get(key, 0) + 1

    def _prebind_vllm_hit(self, request: Request) -> int | None:
        """vLLM's own local hit of ``request`` (tokens), read-only (no prefix-cache stats): the bound a pre-bind's hit must stay under. None when unknown."""
        try:
            kvm = self.kv_cache_manager
            if not kvm.prefix_cache_lookup_enabled(request):
                return 0
            _, n, *_ = kvm.coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
            return int(n)
        except Exception:  # noqa: BLE001
            return None

    def _prebind_hold(self) -> list[Request]:
        """Before a prefill pass: the pre-bound head whose vLLM hit no longer backs its pre-bind's hit is cancelled through the runner (``replan``); every request
        cancelled in this schedule() call is taken out of the waiting queue for the pass (planned again at the next call at the earliest). -> the held requests
        (the caller puts them back at the front)."""
        if not getattr(self, "_prebind_on", False) or not self.waiting:
            return []
        now = self._sched_calls
        for rid, (hit, _at) in list(self._prebound.items()):
            req = self.requests.get(rid)
            if req is None or not any(r is req for r in self.waiting):
                continue
            vh = self._prebind_vllm_hit(req)
            if vh is not None and vh < hit:
                self._prebind_cancel(rid, "replan")
        ids = {rid for rid, at in self._prebind_cancel_at.items() if at >= now}
        held = [r for r in self.waiting if r.request_id in ids] if ids else []
        for r in held:
            self.waiting.remove_request(r)
        return held

    def _schedule_decode_only(self) -> SchedulerOutput:
        """Schedule only running decode requests.

        Temporarily hides both the ``waiting`` and ``skipped_waiting`` queues
        so the base scheduler's waiting loop is a no-op and cannot promote a
        grammar-ready structured-output request into this decode step, and
        hides partial prefills so their next chunk is not scheduled into it
        either.  Any requests that get preempted during decode scheduling are
        merged back into the original queues afterwards.
        """
        partial_prefills = [r for r in self.running if r.is_prefill_chunk]

        saved_waiting = self.waiting
        saved_skipped = getattr(self, "skipped_waiting", None)
        self.waiting = create_request_queue(self.policy)
        if saved_skipped is not None:
            self.skipped_waiting = create_request_queue(self.policy)
        if partial_prefills:
            self.running = [r for r in self.running if not r.is_prefill_chunk]
        try:
            result = super().schedule()
        finally:
            if self.waiting:
                saved_waiting.prepend_requests(self.waiting)
            if saved_skipped is not None:
                if self.skipped_waiting:
                    saved_skipped.prepend_requests(self.skipped_waiting)
                self.skipped_waiting = saved_skipped
            self.waiting = saved_waiting
            if partial_prefills:
                self.running.extend(partial_prefills)
        return result

    def finish_requests(self, request_ids, finished_status):
        """Abort / finish by id. Under ``prefix_cache_hit_policy = "model"`` a request aborted while it waits holds a reservation in the model (pinned blocks, a reserved user): hand it back."""
        if getattr(self, "_prefix_hit_policy", "") == "model":
            if request_ids is not None and not isinstance(request_ids, str):
                request_ids = list(request_ids)  # (an iterator would be consumed below)
            ids = list(self.requests) if request_ids is None else [request_ids] if isinstance(request_ids, str) else request_ids
            prebound = [rid for rid in ids if rid in getattr(self, "_prebound", {})]
            for rid in prebound:  # (a pre-bound request aborted while it waits: cancelled through the runner, not the hook)
                self._prebind_cancel(rid, "abort")
            cancel_model_hit([rid for rid in ids if rid not in prebound])
        return super().finish_requests(request_ids, finished_status)

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Backstop against a stale-canvas resume vLLM's AR reset cannot represent.

        The engine layer (``_install_block_output_reset_abort_patch``) aborts
        running block requests and notifies their clients before delegating,
        so a reset requested through ``EngineCoreProc`` succeeds. Live block
        requests reach this guard only from engines that cannot notify the
        owning clients (a bare in-process ``EngineCore``) or callers that
        bypassed the engine layer; refusing here beats silently removing a
        request someone is still waiting on.
        """
        if self._requests_cannot_resume and reset_running_requests and self.running:
            message = (
                "Cannot reset prefix cache while a request that cannot resume "
                "(block output or stage outputs) is running; finish or abort the "
                "request first."
            )
            # pause_generation(mode="keep") reaches this through an unguarded
            # idle-state callback while intentionally retaining live requests.
            # Returning False preserves them without letting an exception
            # escape EngineCore and strand the callback's Future.
            if self.pause_state == PauseState.PAUSED_ALL:
                logger.error("%s", message)
                return False
            raise RuntimeError(message)
        # Upstream preempts these requests in drop mode and discards their stale
        # output itself. TT receives one output frame for a speculative
        # reservation of 1+K tokens, so publish frame counts to the runner,
        # which must keep those frames out of request state before
        # resumed-prefill inputs are built.
        reset_candidates = (
            [
                (
                    request,
                    self._pending_async_output_frames.get(request.request_id, 0),
                )
                for request in self.running
                if request.num_output_placeholders > 0
            ]
            if reset_running_requests
            else []
        )
        try:
            ok = super().reset_prefix_cache(reset_running_requests, reset_connector)
            if ok:
                self._pending_prefix_cache_reset = True
                if getattr(self, "_tier_on", False):
                    # The model's tiers are wiped HERE, synchronously on the scheduler thread: the device part of the reset only reaches the model with the next step's output, and
                    # vLLM's hash map is already empty, so without this an admission between now and that step would plan a tier hit against data the caller asked to drop
                    # (tenant wipe). A failed wipe keeps the gate shut until one succeeds, and the reset reports False (callers retry; vLLM's part is idempotent).
                    self._tier_plan.clear()
                    self._tier_ext.clear()
                    self._tier_wipe_failed = not reset_model_tiers()
                    ok = not self._tier_wipe_failed
            return ok
        finally:
            for request, frame_count in reset_candidates:
                if request.status == RequestStatus.PREEMPTED and frame_count > 0:
                    pending = self._pending_forced_reset_discard_counts
                    pending[request.request_id] = (
                        pending.get(request.request_id, 0) + frame_count
                    )

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """Reserve the physical output each scheduled step will commit.

        The platform removes the upstream diffusion marker, so vLLM reserves its
        normal one sampled-token placeholder. A plain block-output model commits
        a K-token canvas on every step, so reserve the remaining K-1 positions.
        An adaptive block-output model commits K only on a step that satisfies
        the ``block_step`` predicate below, and one token on every other step,
        so the extra reservation is per step. Each step's decision is recorded
        on its own SchedulerOutput because update_from_output must reconcile a
        commit against the decision that produced it.
        """
        super()._update_after_schedule(scheduler_output)
        output_frame_req_ids = tuple(
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if not self.requests[req_id].is_prefill_chunk
        )
        # The parent computes whether this chunk produces output. Retain that
        # decision on this step because a later schedule changes the request.
        set_tt_scheduler_output_field(
            scheduler_output, _TT_OUTPUT_FRAME_REQ_IDS_ATTR, output_frame_req_ids
        )
        pending = getattr(self, "_pending_async_output_frames", None)
        if pending is None:
            pending = self._pending_async_output_frames = {}
        for req_id in output_frame_req_ids:
            pending[req_id] = pending.get(req_id, 0) + 1
        if self.num_spec_tokens and not self.scheduler_config.async_scheduling:
            # ``AsyncScheduler`` leaves every scheduled request holding
            # ``[-1] * num_spec_tokens``, which upstream's GPU runner
            # overwrites from its own state in ``_prepare_input_ids``. On a
            # synchronous launch the TT runner has no such step: it verifies
            # whatever the scheduler delivers, so a placeholder surviving here
            # becomes a draft the accept walk compares against, matches (the
            # model is handed the same placeholder), and commits as an output
            # token.
            #
            # Cleared rather than restored to the ids just scheduled: a
            # proposal is handed over once, so a request whose row proposed
            # nothing this step must speculate on nothing next step rather
            # than replay a spent proposal. Drafts reach a request only
            # through ``update_draft_token_ids``.
            #
            # Left standing on an asynchronous launch, because there they are
            # the only lookahead reservation the request gets: upstream stops
            # routing drafts through the scheduler (``EngineCore.post_step``
            # skips ``take_draft_token_ids``), the next schedule budgets
            # ``1 + len(spec_token_ids)`` positions for the request, and
            # ``TTModelRunner._drafts_to_verify`` reads the placeholders as
            # that reservation and verifies the proposal the runner holds.
            for req_id in scheduler_output.num_scheduled_tokens:
                self.requests[req_id].spec_token_ids = []
        if not self._is_block_output_model:
            return
        extra_placeholders = (
            self._output_tokens_per_step - self.num_sampled_tokens_per_step
        )
        # Adaptive: the model emits its block ONLY on a SOLO DECODE step; every
        # other step (batched decodes, and the prefill that host-samples the
        # anchor) commits exactly one plain token and reserves one placeholder.
        # This MUST match the model's own gate, which runs the spec block in
        # decode_forward when batch == 1 and a plain token otherwise:
        #   - solo == batch 1 (exactly one request scheduled this step);
        #   - decode == the prompt was fully computed BEFORE this step (see the
        #     decode test below, which subtracts this step's scheduled tokens).
        # The decision is attached to THIS step's SchedulerOutput (not a Request
        # slot): under async the next step's schedule() overwrites Request state
        # before this step's output commits, but the engine core hands the
        # matching SchedulerOutput back to update_from_output, so the map always
        # pairs with the output being committed.
        solo = len(scheduler_output.num_scheduled_tokens) == 1
        if self._is_adaptive_block:
            self._mirror_spec_session(scheduler_output, solo)
        decisions: dict[str, bool] = {}
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue
            if self._is_adaptive_block:
                # num_computed_tokens is already advanced by THIS step's
                # scheduled tokens here, so subtract them back out: a step is a
                # decode iff the prompt was fully computed BEFORE it. This is a
                # pure scheduling-side quantity -- output-commit timing (which
                # differs between sync tests and the pipelined engine loop)
                # cannot skew it. A resumed replay scheduling prompt+output
                # tokens lands back below the prompt boundary and correctly
                # stays a non-block step.
                scheduled = scheduler_output.num_scheduled_tokens[req_id]
                is_decode = (
                    request.num_computed_tokens - scheduled >= request.num_prompt_tokens
                )
                # Owning the model's single spec session is the whole gate:
                # the model serves a solo decode as plain baseline whenever it
                # has no session for THAT request, so reserving a block for a
                # non-owner would reserve a width the model cannot emit (see
                # _mirror_spec_session). The capture frontier is deliberately
                # NOT re-derived here -- it is a property of the PREFILL that
                # armed the session, already recorded in the ownership mirror,
                # and re-deriving it from the request's CURRENT length would
                # flip a live session's reservation to width 1 mid-generation
                # while the model keeps emitting blocks.
                block_step = solo and is_decode and self._spec_session_owner == req_id
            else:
                block_step = True
            if block_step:
                request.num_output_placeholders += extra_placeholders
            decisions[req_id] = block_step
        set_tt_block_step_decisions(scheduler_output, decisions)

    def _spec_frontier_ok(self, measured_len: int) -> bool:
        """Whether the model arms a session for a prefill of ``measured_len``.

        The model measures its capture frontier against the ``prompt_lens`` the
        runner hands it, which is ``input_positions + chunk_lens`` -- the tokens
        computed INCLUDING this step. On a replay resumed from preemption that
        spans the generated output too, so it is NOT ``num_prompt_tokens``:
        measuring the prompt alone let a resumed request cross the frontier on
        the model side only, which drops the session while this scheduler still
        reserved a block, and the width check then kills the engine core
        (vllm-tt-plugin#118.2). The caller passes ``num_computed_tokens``, which
        ``_update_after_schedule`` has already advanced by this step.
        """
        return (
            self._adaptive_block_max_prompt == 0
            or measured_len <= self._adaptive_block_max_prompt
        )

    def _mirror_spec_session(self, scheduler_output, solo: bool) -> None:
        """Track which request owns the adaptive model's SINGLE spec session.

        The model keeps one global session: drafter taps are captured during a
        request's own prefill, and only the request that owns them can emit a
        multi-token block. Every transition of that session is driven by the
        shape of a step, so the scheduler can mirror it exactly without asking
        the model -- and that is what keeps the width this scheduler RESERVES
        equal to the width the model EMITS:

        * a PREFILL step re-seats the session. The model captures taps only for
          a solo, spec-eligible prefill and drops the session on any other
          prefill (batched, or a prompt over the capture frontier).
        * a BATCHED decode step destroys it. The model releases the decoder and
          serves plain baseline from then on, and it never re-arms, because
          taps only ever come from a prefill. This is the case that made a
          benchmark sweep fail: as concurrency drains back to one request, that
          request is solo and eligible but no longer owns a session.
        * a SOLO decode by the OWNER leaves ownership alone -- it bootstraps
          its pending taps and keeps the session for the rest of its life.
        * a SOLO decode by ANY OTHER request destroys it. Async scheduling can
          skip the owner once it has reached max_tokens (upstream guards that
          skip on num_output_placeholders), leaving a different request alone
          on the next step while the session is still armed. The model releases
          the session on that step for the same reason -- it would otherwise
          speculate from the owner's residual taps -- and this mirrors that
          release, so the reserved width stays 1 for the non-owner
          (vllm-tt-plugin#118.1).

        A TT step is never mixed prefill+decode (docs/SCHEDULING.md), so the
        first scheduled request classifies the whole step.
        """
        owner = self._spec_session_owner
        # A finished or aborted owner no longer holds the session: the model
        # clears it in release_request, and the id is gone from self.requests.
        if owner is not None and owner not in self.requests:
            owner = None
        scheduled_tokens = scheduler_output.num_scheduled_tokens
        first_id = next(iter(scheduled_tokens), None)
        if first_id is not None:
            request = self.requests[first_id]
            step_is_decode = (
                request.num_computed_tokens - scheduled_tokens[first_id]
                >= request.num_prompt_tokens
            )
            if not step_is_decode:
                # num_computed_tokens is advanced by this step already, so it is
                # exactly the prompt_lens the model measures its frontier on.
                owner = (
                    first_id
                    if (solo and self._spec_frontier_ok(request.num_computed_tokens))
                    else None
                )
            elif not solo or first_id != owner:
                owner = None
        self._spec_session_owner = owner

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        """Bind this step's block-step decisions before the base loop commits
        its outputs, so ``_update_request_with_output`` reads the decision that
        produced THIS output rather than a later schedule's overwrite, and
        consume only the output frames this scheduled step reserved."""
        if self._is_block_output_model:
            self._committing_block_step_decisions = get_tt_block_step_decisions(
                scheduler_output
            )
        self._collect_restarts(model_runner_output)
        if admit_tl.ON:
            admit_tl.mark("upd_in")
        try:
            return super().update_from_output(scheduler_output, model_runner_output)
        finally:
            self._committing_block_step_decisions = {}
            self.tt_release_output_frames(scheduler_output)
            if admit_tl.ON:
                admit_tl.mark("upd_out")
                admit_tl.close_if_done()

    def _collect_restarts(self, model_runner_output: ModelRunnerOutput) -> None:
        """The model asked (during the step being committed) to restart requests from position 0: their rows of this step produced nothing usable, so their
        sampled tokens are dropped before the base commits them (a final piece would otherwise commit the model's placeholder token); preempted at the next schedule()."""
        restarts = take_restarts()
        retries = take_retries()
        if retries:
            rp = getattr(self, "_retry_pending", None)
            if rp is None:
                rp = self._retry_pending = set()
                self._retry_count = 0
            rp |= retries
        if not restarts and not retries:
            return
        pending = getattr(self, "_restart_pending", None)
        if pending is None:
            pending = self._restart_pending = set()
            self._no_hit_once, self._restart_count = set(), 0
        pending |= restarts
        restarts = restarts | retries  # (both: the row of this step produced nothing usable, its token is dropped below)
        index = getattr(model_runner_output, "req_id_to_index", None) or {}
        toks = getattr(model_runner_output, "sampled_token_ids", None)
        if toks is None or not len(toks):
            return
        toks = list(toks)
        for rid in restarts:
            i = index.get(rid)
            if i is not None and i < len(toks):
                toks[i] = []
        model_runner_output.sampled_token_ids = toks

    def tt_release_output_frames(self, scheduler_output: SchedulerOutput) -> None:
        """Release the output frames ``scheduler_output`` reserved.

        Call it exactly once per committed step, as ``update_from_output`` does from
        its ``finally``. A subclass whose ``update_from_output`` does not reach this
        class's must call it the same way.
        """
        pending = self._pending_async_output_frames
        for req_id in getattr(scheduler_output, _TT_OUTPUT_FRAME_REQ_IDS_ATTR, ()):
            count = pending.get(req_id, 0)
            if count <= 1:
                pending.pop(req_id, None)
            else:
                pending[req_id] = count - 1

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        """Commit one block and reconcile its full physical reservation."""
        if not self._is_block_output_model:
            return super()._update_request_with_output(
                request, new_token_ids, is_stale=is_stale
            )
        # Adaptive: a request that decoded batched (or over-frontier) this step
        # committed a single baseline token (no block was reserved) -> plain
        # reconciliation. The decision is read from THIS step's SchedulerOutput
        # (set in _update_after_schedule), which the engine core pairs with this
        # output even when async scheduling has already run a later schedule().
        if self._is_adaptive_block:
            block_step = self._committing_block_step_decisions.get(request.request_id)
            if block_step is None:
                raise RuntimeError(
                    "adaptive block-output request committed output without a "
                    f"scheduling decision: req_id={request.request_id!r}"
                )
            if not block_step:
                # The scheduler stamped this step width 1, so the model owes
                # exactly one token. Check before delegating: super() appends
                # whatever it is handed, so a model that returned a BLOCK here
                # would commit extra tokens against a single reserved
                # placeholder and the mismatch would surface later as a
                # placeholder leak or a corrupted continuation, far from its
                # cause. This is the mirror of the block-width check below.
                if len(new_token_ids) != self.num_sampled_tokens_per_step:
                    raise ValueError(
                        "Model output width violates the scheduled baseline "
                        f"width: got {len(new_token_ids)}, expected "
                        f"{self.num_sampled_tokens_per_step} "
                        f"(req_id={request.request_id!r}); the scheduler "
                        "stamped this step width 1 (batched, or a prompt over "
                        "the spec frontier), so the model must return a single "
                        "baseline token -- the scheduler and model block gates "
                        "disagree"
                    )
                return super()._update_request_with_output(
                    request, new_token_ids, is_stale=is_stale
                )
        if is_stale:
            # The request was preempted after this block was submitted, and
            # preemption zeroed the K placeholders the block would reconcile.
            # Block requests are never reset-preempted (reset_prefix_cache
            # raises while one runs) and solo spec steps are not KV-preempted,
            # so this must not happen -- fail loudly rather than commit a block
            # against a reservation that no longer exists.
            raise RuntimeError(
                "A stale async output reached block serving for a block step; "
                "block-output frames cannot be discarded (reset/preempt of a "
                "running block request is unsupported)"
            )
        if len(new_token_ids) != self._output_tokens_per_step:
            raise ValueError(
                "Model output width violates output_tokens_per_step: "
                f"{len(new_token_ids)} != {self._output_tokens_per_step} "
                f"(req_id={request.request_id!r}); the scheduler reserved a "
                "block but the model returned a different width -- the "
                "scheduler and model block gates disagree"
            )

        # Scheduler appends token-by-token and trims at EOS, stop tokens,
        # max_tokens, or max_model_len. The reservation is physical, so consume
        # all K placeholders even when the client-visible block is trimmed.
        # Calling Scheduler directly intentionally skips AsyncScheduler's
        # cache_blocks hook. Platform validation disables prefix caching for
        # block-output models, and __init__ asserts that invariant.
        new_token_ids, stopped = Scheduler._update_request_with_output(
            self, request, new_token_ids
        )
        request.num_output_placeholders -= self._output_tokens_per_step
        if request.num_output_placeholders < 0:
            raise RuntimeError(
                "Output placeholders underflowed after block-output reconciliation"
            )
        return new_token_ids, stopped
