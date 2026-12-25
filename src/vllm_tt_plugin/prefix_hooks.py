# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Model-owned prefix cache: the scheduler asks the model for the hit of a new request (``prefix_cache_hit_policy = "model"``).

A model that keeps its own block-paged prefix cache on the device (DeepSeek-V4.1-Flash, ``DSV41_APC_PAGED``) decides what a request can reuse: only it knows which 512-token blocks and
halo records are resident, on which mesh row, and whether a user is free there. The scheduler and the model runner live in one process (uniproc executor), so a module-level registry is
the hand-over, like ``prefill_rows``. The model registers an object with

    plan_hit(request_id, prompt_token_ids, num_tokens, max_hit=None) -> (hit_tokens, row)    # pins the cached blocks and reserves a user on ``row``
    cancel(request_id)                                                                       # drop a reservation that was never bound (abort)

Tiered prefix cache (``DSV41_TIER=1``, ``tier_gate``), all optional on the hook: ``plan_hit(..., pin=<seconds>)``, ``tier_nonempty(salt=None) -> bool``, ``reset_tiers()``. With the tier on, the
scheduler asks ``plan_hit`` also when vLLM's own hit is 0, with ``max_hit = num_tokens - 128``: a hit above vLLM's is restored by the model at bind (the scheduler passes the difference to
vLLM as external tokens). ``peek_home``'s resident depth stays the DEVICE depth (a tier hit has no home row; no hold is made for it).

``hit_tokens`` is a multiple of the model's grid and at most ``max_hit`` (vLLM's own hit: the blocks vLLM can hand out). The model recognises the reservation when ``prefill_forward``
receives the request: the runner passes ``request_ids=[...]`` (one per prefill row) and ``start_pos`` = the hit. No hook registered (another model, the model's switch off, a worker in
another process): the hit is 0 and the request is computed from position 0. Stdlib only: importable without vLLM.
"""

from __future__ import annotations

import threading

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

_lock = threading.Lock()
_hook = None
_errors = 0


def set_prefix_hook(hook) -> None:
    """Register (or, with None, remove) the model's hook object."""
    global _hook
    with _lock:
        _hook = hook


def get_prefix_hook():
    with _lock:
        return _hook


def plan_model_hit(request_id, prompt_token_ids, num_tokens: int, max_hit: int | None = None, finished_ids=None, mm=None, salt=None, pin=None) -> int:
    """The model's prefix hit for a new request, in tokens (0 = none, no hook, or a failing hook: a broken model hook must not stop the scheduler).

    ``pin`` (DSV41_TIER=1, the request's ``tt_pin`` hint in seconds): forwarded only when given, so a hook without the kwarg keeps working."""
    global _errors
    hook = get_prefix_hook()
    if hook is None or num_tokens <= 0 or (max_hit is not None and max_hit <= 0):
        return 0
    try:
        extra = {"finished_ids": list(finished_ids)} if finished_ids else {}  # (requests the scheduler finished that the model has not been told about yet: their users are free for the reservation)
        if mm:  # [(offset, length, identifier)] of the request's images and its cache_salt (TT_MM_PREFIX_KEYS=1): the model keys its chain like vLLM's block hashes
            extra["mm"] = mm
        if salt:
            extra["salt"] = salt
        if pin:
            extra["pin"] = int(pin)
        hit, _row = hook.plan_hit(request_id, prompt_token_ids, int(num_tokens), max_hit=max_hit, **extra)
    except Exception:  # noqa: BLE001
        _errors += 1
        if _errors <= 3:
            logger.exception("model prefix hook failed for %s: treating as a miss", request_id)
        return 0
    hit = int(hit or 0)
    if max_hit is not None:
        hit = min(hit, int(max_hit))
    return max(hit, 0)


def cancel_model_hit(request_ids) -> None:
    """Tell the model that these requests will never be bound (aborted while waiting): it drops their reservations (a bound request is released by the model itself)."""
    hook = get_prefix_hook()
    cancel = getattr(hook, "cancel", None)
    if cancel is None:
        return
    for rid in [request_ids] if isinstance(request_ids, str) else list(request_ids):
        try:
            cancel(rid)
        except Exception:  # noqa: BLE001
            logger.exception("model prefix hook cancel failed for %s", rid)


def peek_model_home(request_id, prompt_token_ids, num_tokens: int, finished_ids=None, touch: bool = False, mm=None, salt=None):
    """Read-only look at where the model holds this request's prefix: ``(resident_hit_tokens, home_row, free_users_per_row)`` or None (no hook, a hook without ``peek_home``, a failure).

    Nothing is pinned, reserved or counted (``plan_hit`` does that); ``touch`` refreshes the LRU position of the resume point so a held request does not lose it to eviction. Used by the bounded home-row hold of the scheduler (``DSV41_HOME_ROW_HOLD_S``)."""
    hook = get_prefix_hook()
    peek = getattr(hook, "peek_home", None)
    if peek is None or num_tokens <= 0:
        return None
    try:
        extra = {"finished_ids": list(finished_ids)} if finished_ids else {}
        if touch:
            extra["touch"] = True
        if mm:
            extra["mm"] = mm
        if salt:
            extra["salt"] = salt
        return peek(request_id, prompt_token_ids, int(num_tokens), **extra)
    except Exception:  # noqa: BLE001
        logger.exception("model prefix hook peek_home failed for %s", request_id)
        return None


def model_tier_nonempty(salt=None) -> bool:
    """Cheap gate of the tiered prefix cache (DSV41_TIER=1): does the model hold any tier entry (host DRAM / SSD) that a request with this ``cache_salt`` could hit?

    False: no hook, or the hook says its tiers are empty. True: the hook says so, or the hook has no ``tier_nonempty`` (the scheduler cannot tell: ask the model). A failing hook
    answers False (a broken hook must not make every cold request pay a lookup)."""
    hook = get_prefix_hook()
    if hook is None:
        return False
    fn = getattr(hook, "tier_nonempty", None)
    if fn is None:
        return True
    try:
        return bool(fn(salt=salt) if salt else fn())
    except Exception:  # noqa: BLE001
        logger.exception("model prefix hook tier_nonempty failed: treating the tier as empty")
        return False


def reset_model_tiers() -> bool:
    """Wipe the model's host / SSD prefix tiers, synchronously, on the caller's thread (``TTScheduler.reset_prefix_cache``: tenant wipe, weight update).

    The model's ``reset_tiers()`` drops its tier index under the tier lock before it returns (files are unlinked by its tier thread afterwards), so no later ``plan_hit`` can return a
    tier hit. -> True when nothing is left to read (no hook, a hook without ``reset_tiers``, or the wipe returned); False when the hook failed (the caller must not trust the tiers)."""
    hook = get_prefix_hook()
    fn = getattr(hook, "reset_tiers", None)
    if fn is None:
        return True
    try:
        fn()
        return True
    except Exception:  # noqa: BLE001
        logger.exception("model prefix hook reset_tiers failed")
        return False


def prepare_model_hit(
    request_id, prompt_token_ids, num_tokens: int, mm=None, salt=None
) -> bool:
    """Ask the model to compute ahead what its coming ``plan_hit`` for this waiting
    request needs (DSV41_ADMIT_PREHASH: key tokens and the hashed chain, in a decode
    round's device wait). A hint only: nothing is planned, pinned or reserved, and
    ``plan_model_hit`` returns the same without it. -> True when the model queued
    the work (False: no hook, a hook without ``prepare``, a failure)."""
    hook = get_prefix_hook()
    prep = getattr(hook, "prepare", None)
    if prep is None or request_id is None or num_tokens <= 0:
        return False
    try:
        extra = {}
        if mm:
            extra["mm"] = mm
        if salt:
            extra["salt"] = salt
        return bool(prep(request_id, prompt_token_ids, int(num_tokens), **extra))
    except Exception:  # noqa: BLE001
        logger.exception("model prefix hook prepare failed for %s", request_id)
        return False


# ---- restart from position 0 (pone, coordinator 12-03) -----------------------------------------------------------------------------------------------------
# A model may find, inside its prefill call, that it cannot serve a request from the start the scheduler gave it: DeepSeek-V4.1's P-only prefill with an image
# request whose vLLM prefix hit it cannot honour (vLLM stripped the pixels of images inside the hit, and the model would have to compute them: the 10-31 bug).
# The model computes nothing for that row and calls ``request_restart_from_zero``; the scheduler drops the row's output of that step, cancels the model's
# hit, preempts the request and re-admits it from position 0 with no prefix hit once, so vLLM sends every image again (``TTScheduler._apply_restarts``).
_restarts: set = set()


def request_restart_from_zero(request_id) -> None:
    """Model side (inside ``prefill_forward``): restart this request from position 0 with all its multimodal inputs (idempotent)."""
    if request_id is None:
        raise ValueError("request_restart_from_zero needs a request id (model capability prefill_request_ids)")
    with _lock:
        _restarts.add(request_id)


def take_restarts() -> set:
    """Scheduler side: the request ids the model asked to restart since the last call (cleared)."""
    with _lock:
        out = set(_restarts)
        _restarts.clear()
    return out


# Retry later (pone wire 12-04, rr with one P slot): the model could not start or continue a request's prefill this step (its only prefill slot is
# held by a request that cannot be parked) and computed nothing for it. The scheduler drops that row's token, preempts the request (its blocks freed
# except the published / model-held ones, ``num_computed_tokens`` 0) and re-queues it at the BACK of the waiting queue with prefix hits ON: it
# resumes from its published blocks through the model's hit (``TTScheduler._apply_retries``).
_retries: set = set()


def request_retry_later(request_id) -> None:
    """Model side (inside ``prefill_forward``): this request found no prefill slot; preempt it and admit it again later, hits on (idempotent)."""
    if request_id is None:
        raise ValueError("request_retry_later needs a request id (model capability prefill_request_ids)")
    with _lock:
        _retries.add(request_id)


def take_retries() -> set:
    """Scheduler side: the request ids the model asked to retry later since the last call (cleared)."""
    with _lock:
        out = set(_retries)
        _retries.clear()
    return out
