# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Tiered prefix cache, plugin side (release 0.30.1; ``DSV41_TIER=1``, default off).

The model (DeepSeek-V4.1-Flash ``apc_paged``) keeps prefix blocks on the device and, with its tier on, in host DRAM and on NVMe. vLLM's own block pool has exactly the model's page
count and its own LRU, so a block the model still holds (host / SSD tier, or on the device after vLLM evicted its hash) is invisible to vLLM's ``get_computed_blocks``. Two things are
needed for such a hit to reach admission:

1. ``TTScheduler._get_local_prefix_cache_hit`` asks the model also when vLLM's local hit is 0, with ``max_hit = num_tokens - 128`` (the gate; ``DSV41_TIER_MIN_TOKENS`` and the model's
   ``tier_nonempty`` bound the cost of the extra call);
2. vLLM must count the tokens beyond its own blocks as computed: the only path in the waiting loop is ``connector.get_num_new_matched_tokens``. ``TierGateConnector`` is a scheduler-role
   object with that one job: it reports ``hit - num_local`` synchronously (``load_kv_async=False``); the model restores the bytes at ``bind`` as it does for a device hit, so nothing is
   loaded by vLLM. vLLM then allocates real pool blocks for the external range and counts it in ``PrefillStats.num_external_cached_tokens``, so ``cached_tokens`` of the usage object
   includes tier hits with no further code.

The connector is duck-typed on purpose: ``KVConnectorBase_V1.__init__`` raises without a ``kv_transfer_config`` and an instance would make EngineCore run the worker handshake
(``TTScheduler.get_kv_connector`` keeps returning None). ``EngineCore`` does read ``scheduler.connector`` once (``init_kv_output_aggregator`` -> ``get_finished_count``).

Pin hint: a request asks to keep its prefix for a time with ``vllm_xargs={"tt_pin": ...}`` (or a top-level ``prompt_cache_retention`` string, mirrored into it by
``install_retention_mirror``). ``parse_pin`` normalizes both to a number of seconds. The pin is NOT part of ``cache_salt`` (the salt enters the block hash: a pin tag in it would
partition the cache). Stdlib only (vLLM is imported lazily by the installer).
"""

from __future__ import annotations

import os
import re

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

PIN_EXTRA_KEY = "tt_pin"
_PATCHED_ATTR = "_dsv41_tier_retention_patched"
_FLAG_WORDS = ("1", "true", "yes", "on", "pin", "pinned")
_OFF_WORDS = ("", "0", "false", "no", "off", "none", "null", "in_memory", "in-memory")
_DURATION = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhdw]?)$")
_UNIT_S = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def tier_enabled() -> bool:
    return os.environ.get("DSV41_TIER", "0") == "1"


def tier_min_tokens() -> int:
    """Shortest prompt (tokens) for which the scheduler asks the model beyond vLLM's own hit."""
    return int(os.environ.get("DSV41_TIER_MIN_TOKENS", "2048") or 2048)


def pin_default_s() -> int:
    return int(os.environ.get("DSV41_TIER_PIN_DEFAULT_S", "3600") or 3600)


def pin_max_s() -> int:
    return int(os.environ.get("DSV41_TIER_PIN_MAX_S", str(7 * 86400)) or 7 * 86400)


def parse_pin(value) -> int | None:
    """A pin hint (``vllm_xargs["tt_pin"]`` or ``prompt_cache_retention``) -> seconds to keep the request's prefix (None: no pin, or not understood).

    True, ``1``, ``"1"`` and the words pin/true/yes/on: the default retention (``DSV41_TIER_PIN_DEFAULT_S``, 3600). A duration string (``"30m"``, ``"1h"``, ``"24h"``, ``"7d"``, a bare
    number of seconds) or a number above 1: that many seconds. False, 0, ``in_memory`` and the like: no pin. Everything is capped at ``DSV41_TIER_PIN_MAX_S`` (7 days)."""
    cap = pin_max_s()
    if isinstance(value, bool):
        return min(pin_default_s(), cap) if value else None
    if isinstance(value, (int, float)):
        if value != value or value <= 0:  # (NaN, zero, negative)
            return None
        if value == 1:
            return min(pin_default_s(), cap)
        return min(int(value), cap) if value < float("inf") else cap
    if isinstance(value, str):
        word = value.strip().lower()
        if word in _OFF_WORDS:
            return None
        if word in _FLAG_WORDS:
            return min(pin_default_s(), cap)
        m = _DURATION.match(word)
        if m is None:
            return None
        secs = float(m.group(1)) * _UNIT_S[m.group(2)]
        if secs <= 0:
            return None
        return min(max(int(secs), 1), cap)
    return None


def request_pin(request) -> int | None:
    """The pin (seconds) a request carries in ``sampling_params.extra_args["tt_pin"]``, validated, or None."""
    ea = getattr(getattr(request, "sampling_params", None), "extra_args", None)
    if not ea or PIN_EXTRA_KEY not in ea:
        return None
    return parse_pin(ea[PIN_EXTRA_KEY])


def normalize_pin_extra_args(params) -> None:
    """Platform side (request clone): replace ``extra_args["tt_pin"]`` by its validated seconds, or drop it when it is not a pin (an invalid hint is ignored, never an error)."""
    ea = getattr(params, "extra_args", None)
    if not ea or PIN_EXTRA_KEY not in ea:
        return
    pin = parse_pin(ea[PIN_EXTRA_KEY])
    rest = {k: v for k, v in ea.items() if k != PIN_EXTRA_KEY}
    if pin is None:
        logger.debug("tt_pin %r is not a pin hint: ignored", ea[PIN_EXTRA_KEY])
    else:
        rest[PIN_EXTRA_KEY] = pin
    params.extra_args = rest or None


class TierGateConnector:
    """Scheduler-role stand-in for a KV connector (see the module docstring). ``get_num_new_matched_tokens`` returns the external tokens of the plan the scheduler's
    ``_get_local_prefix_cache_hit`` just made (``sched._tier_plan``): ``(hit - num_local, False)``. Everything else is the inert half of the connector contract the scheduler calls
    when ``self.connector is not None``."""

    # the attributes vLLM's scheduler / engine read on a connector
    supports_divergent_local_hybrid_hits = False
    requires_kv_delivery = False

    def __init__(self, scheduler) -> None:
        self._sched = scheduler

    # -- the one working method ------------------------------------------------------------------------------------------------------------------------------------
    def get_num_new_matched_tokens(self, request, num_computed_tokens: int):
        hit = self._sched._tier_plan.pop(request.request_id, 0)
        return (max(int(hit) - int(num_computed_tokens), 0), False)

    def update_state_after_alloc(
        self, request, blocks, num_external_tokens: int
    ) -> None:
        """Called once the request got its blocks (a request that does not fit never reaches it): the external range is admitted."""
        if num_external_tokens:
            self._sched._tier_admitted(request, int(num_external_tokens))

    # -- inert -----------------------------------------------------------------------------------------------------------------------------------------------------
    def build_connector_meta(self, scheduler_output):
        return None

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        pass

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        pass

    def on_new_request(self, request) -> None:
        pass

    def update_connector_output(self, connector_output) -> None:
        pass

    def request_finished(self, request, block_ids):
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return False, None

    def register_finished_partial_tail(self, request, block_ids, tails) -> bool:
        return False

    def take_events(self):
        return ()

    def has_pending_block_frees(self) -> bool:
        return False

    def has_pending_push_work(self) -> bool:
        return False

    def get_finished_count(self):
        return None  # (``KVOutputAggregator.from_connector``: the world size)

    def get_kv_connector_stats(self):
        return None

    def reset_cache(self) -> bool:
        """vLLM's ``reset_prefix_cache(reset_connector=True)``: the tier wipe itself is done by ``TTScheduler.reset_prefix_cache`` (synchronously, on success only)."""
        return True

    def shutdown(self) -> None:
        pass


def install_retention_mirror() -> bool:
    """Copy a top-level ``prompt_cache_retention`` of a chat / completion request into ``extra_args["tt_pin"]`` (API-server process; ``DSV41_TIER=1`` only).

    vLLM 0.31 accepts the unknown field (``OpenAIBaseModel`` allows extras) and drops it. An explicit ``vllm_xargs["tt_pin"]`` wins. -> True when installed."""
    if not tier_enabled():
        return False
    try:
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    except Exception as exc:  # noqa: BLE001
        logger.debug("prompt_cache_retention mirror not installed: %s", exc)
        return False
    for cls in (ChatCompletionRequest, CompletionRequest):
        original = cls.to_sampling_params
        if getattr(original, _PATCHED_ATTR, False):
            continue
        cls.to_sampling_params = _wrap_to_sampling_params(original)
    return True


def _wrap_to_sampling_params(original):
    def to_sampling_params(self, *args, **kwargs):
        params = original(self, *args, **kwargs)
        try:
            extra = getattr(self, "__pydantic_extra__", None) or {}
            retention = extra.get("prompt_cache_retention")
            if retention is not None and PIN_EXTRA_KEY not in (params.extra_args or {}):
                pin = parse_pin(retention)
                if pin is not None:
                    params.extra_args = {
                        **(params.extra_args or {}),
                        PIN_EXTRA_KEY: pin,
                    }
        except Exception:  # noqa: BLE001  (a malformed hint must never fail the request)
            logger.debug("prompt_cache_retention mirror failed", exc_info=True)
        return params

    setattr(to_sampling_params, _PATCHED_ATTR, True)
    to_sampling_params.__wrapped__ = original
    return to_sampling_params
