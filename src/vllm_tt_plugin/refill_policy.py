# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Batched slot refills for speculative decoding.

A TT step is either all-prefill or all-decode, so every prefill step stops the
decode of every running request. With plain decoding at a fixed output length
the running requests finish on the same step and their slots refill in one
prefill. With speculative decoding each request advances by its own number of
accepted tokens per step, so they finish a few steps apart, and refilling each
freed slot at once turns one prefill per batch into one per finisher. On the
Galaxy (Qwen3.8-Flash-Next, ISL 1024 / OSL 128, 96 requests at concurrency 32,
k = 3) that was 41 prefill steps instead of 12, about 2 s each, and the decode
throughput fell from 325 (plain) to 114 tok/s.

``RefillPolicy`` makes the lane coordinator
(``TTLaneCoordinator._negotiate_forced_mode``) hold a prefill a lane asks for,
and keep decoding, so the freed slots refill together. A hold episode starts at
the first held step. It lasts:

- while any request that was within ``drain_tokens`` of its ``max_tokens``
  when the episode started still decodes (the drain). Its bound is work, not
  time: each of those requests emits at least one token per step, so the drain
  ends within ``drain_tokens`` decode steps. Requests further from done (a
  long-running request) are not waited for, and requests that come close to
  done during the episode do not extend it, so a stream of long requests cannot
  hold the free slots forever;
- after the drain, while fewer than ``min_batch`` slots are free and the
  episode is younger than ``max_wait_s`` (a short settle for finishers that are
  not near-done ones, e.g. long requests finishing one at a time).

An episode does not start when more requests wait for a free slot than it
would wait for (the near-done requests, or every decoding one for the settle):
a burst of arrivals next to one decoding request (e.g. the first of the burst,
prefilled alone on an idle mesh) is not held for that request's whole output.
On the Galaxy (1M, ISL 1024 / OSL 128, 32 requests at concurrency 32, k = 3)
the 31 later arrivals waited ~5.7 s for the first request's 128 tokens: mean
TTFT 11.0 s against 5.4 s plain.

``min_batch`` free slots normally end a hold. A drained wave with
fewer than ``min_batch`` admissible successors gets a final bounded gather
(``gather_s``, additional_config tt.spec_refill_gather_ms, default
DEFAULT_GATHER_MS): its last successors may still be travelling from the
closed-loop client. The gather ends immediately when the batch is ready,
or at its timeout. It does not extend a fresh burst's ordinary gather.

A partial prefill and a step with no admissible requests never wait.
Without an existing drain, a prefill is not held when nothing decodes.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm_tt_plugin.config import get_tt_config
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.spec_decode import model_owned_spec_tokens

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_tt_logger(__name__)

# additional_config {"tt": {...}} keys.
MIN_BATCH_KEY = "spec_refill_min_batch"
MAX_WAIT_MS_KEY = "spec_refill_max_wait_ms"
DRAIN_TOKENS_KEY = "spec_refill_drain_tokens"
GATHER_MS_KEY = "spec_refill_gather_ms"
# The settle after the drain: how long a hold episode may wait for min_batch
# free slots once no near-done request decodes. Speculative requests started
# together finish within ~2.5 s of one another at OSL 128 (34-58 steps for 127
# tokens at k = 3, ~106 ms per step, measured on the Galaxy); the drain, not
# this cap, covers that spread. 2 s bounds the extra wait of a refill no
# near-done request will join. An estimate.
DEFAULT_MAX_WAIT_MS = 2000
# A request within this many tokens of its max_tokens when a hold starts is
# drained: its slot refills together with the slots already free. The M0
# harness runs OSL 128 with ignore_eos, so 128 makes every live request a
# near-done one and the policy drains each wave completely (simulated c=32 /
# 128 requests, k = 3: TPOT 39-43 ms at ISL 1K-64K, the same as an unbounded
# drain; 64 tokens leaves 6.4 prefills instead of 5 and 103 ms TPOT at 8K,
# because a wave's stragglers are up to ~60 tokens from done when its first
# request finishes with greedy acceptance, more with sampled acceptance). A
# drain lasts at most this many decode steps (one token per step), ~47 steps
# (~5 s) at k = 3's 2.7 tokens/step, against a prefill of at least ~2.2 s that
# stalls every live request. A request with a larger max_tokens (e.g. 4096) is
# waited for only in its last 128 tokens.
DEFAULT_DRAIN_TOKENS = 128

# A closed-loop client's last successors arrive only after the last
# predecessors finish. Give them a short window after a drained wave,
# independent of how long its earlier arrivals have already waited. On the
# Galaxy (1M, c=32, k=3, 2026-12-01) 200 ms filled every refill at ISL 1K and
# 8K but none at 64K (passes of 19-28 requests), where successors arrive
# further apart: a longer window there trades the waiting requests' TTFT
# against fewer prefill passes (not measured yet). 0 turns the gather off.
DEFAULT_GATHER_MS = 200


def _validated_ms(key: str, value) -> float:
    bad = not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0
    if bad:
        raise ValueError(
            f"additional_config tt.{key} must be a number >= 0, got {value!r}"
        )
    return value


def _validated_int(key: str, value, minimum: int) -> int:
    bad = not isinstance(value, int) or isinstance(value, bool) or value < minimum
    if bad:
        raise ValueError(
            f"additional_config tt.{key} must be an integer >= {minimum}, got {value!r}"
        )
    return value


@dataclass
class RefillPolicy:
    """Hold prefills while near-done requests drain, then until ``min_batch``
    slots are free for at most ``max_wait_s`` per hold episode."""

    min_batch: int
    max_wait_s: float
    drain_tokens: int = DEFAULT_DRAIN_TOKENS
    gather_s: float = DEFAULT_GATHER_MS / 1000.0
    clock: Callable[[], float] = time.monotonic
    _held_since: float | None = field(default=None, init=False)
    _draining: frozenset[str] = field(default=frozenset(), init=False)
    _gather_since: float | None = field(default=None, init=False)

    @classmethod
    def from_config(
        cls, vllm_config: "VllmConfig", total_slots: int
    ) -> "RefillPolicy | None":
        """The server's policy, or None (refill each slot at once, the default
        scheduling).

        On by default with model-owned speculative decoding: min_batch = every
        slot of the server, drain DEFAULT_DRAIN_TOKENS, settle
        DEFAULT_MAX_WAIT_MS. Off by default without speculative decoding: plain
        requests of one output length finish on the same step and refill
        together anyway, and holding a refill for requests of mixed lengths has
        not been measured (it trades the waiting requests' TTFT against fewer
        decode stalls). The defaults can be overridden with additional_config
        {"tt": {"spec_refill_min_batch": N, "spec_refill_max_wait_ms": M,
        "spec_refill_drain_tokens": T, "spec_refill_gather_ms": G}}; min_batch 1
        turns the policy off, drain_tokens 0 turns the drain off (min_batch /
        max wait only), gather_ms 0 turns the final gather after a drained
        wave off."""
        tt_config = get_tt_config(vllm_config)
        spec_on = model_owned_spec_tokens(vllm_config) > 0
        min_batch = _validated_int(
            MIN_BATCH_KEY,
            tt_config.get(MIN_BATCH_KEY, total_slots if spec_on else 1),
            minimum=1,
        )
        drain_tokens = _validated_int(
            DRAIN_TOKENS_KEY,
            tt_config.get(DRAIN_TOKENS_KEY, DEFAULT_DRAIN_TOKENS),
            minimum=0,
        )
        max_wait_ms = _validated_ms(
            MAX_WAIT_MS_KEY, tt_config.get(MAX_WAIT_MS_KEY, DEFAULT_MAX_WAIT_MS)
        )
        gather_ms = _validated_ms(
            GATHER_MS_KEY, tt_config.get(GATHER_MS_KEY, DEFAULT_GATHER_MS)
        )
        if min_batch <= 1:
            return None
        min_batch = min(min_batch, total_slots)
        logger.info(
            "Batched refills: a prefill waits while requests within %d tokens "
            "of done drain, then until %d slots are free, at most %d ms; a "
            "drained wave waits up to %d ms for its last successors",
            drain_tokens,
            min_batch,
            max_wait_ms,
            gather_ms,
        )
        return cls(
            min_batch=min_batch,
            max_wait_s=max_wait_ms / 1000.0,
            drain_tokens=drain_tokens,
            gather_s=gather_ms / 1000.0,
        )

    @property
    def gathering(self) -> bool:
        """Whether a drained wave is waiting for its last successors."""
        return self._gather_since is not None

    def reset(self) -> None:
        """Discard an episode when there is no prefill left to hold."""
        self._end_episode("no prefill intent")

    def _end_episode(self, reason: str = "released", refill: int | None = None) -> bool:
        """End a hold episode (no-op without one) -> False (do not hold).
        refill: the slots the released prefill fills (logged)."""
        if self._held_since is not None:
            refilled = "" if refill is None else f", refilling {refill} slot(s)"
            logger.debug(
                "Refill hold ended: %s, held %.0f ms%s",
                reason,
                1e3 * (self.clock() - self._held_since),
                refilled,
            )
        self._held_since = None
        self._draining = frozenset()
        self._gather_since = None
        return False

    def hold(
        self,
        free: int,
        admissible: int,
        remaining: Mapping[str, int],
        continuation: bool,
    ) -> bool:
        """Whether to run a decode step instead of the prefill a lane asks for.

        free: free slots. admissible: waiting requests that can take a free slot
        now (per lane: min(waiting, free slots)). remaining: request id ->
        tokens left to its max_tokens, for every running request in decode
        (exact with ignore_eos, an upper bound without). continuation: a
        partial prefill waits for its next chunk."""
        if continuation or admissible == 0:
            return self._end_episode("continuation or no admissible requests")

        if free >= self.min_batch:
            if admissible >= self.min_batch:
                return self._end_episode("batch ready", min(admissible, free))

            # Only a previously held drain gets a final gather. A fresh
            # burst on an idle mesh keeps the ordinary gather policy.
            if (
                self._held_since is not None
                and self._draining
                and self._draining.isdisjoint(remaining)
            ):
                now = self.clock()
                if self._gather_since is None:
                    self._gather_since = now
                    logger.debug(
                        "Refill gather: %d/%d successors ready, waiting %.0f ms",
                        admissible,
                        self.min_batch,
                        1e3 * self.gather_s,
                    )
                if now - self._gather_since < self.gather_s:
                    return True
                return self._end_episode("refill gather timeout", min(admissible, free))

            return self._end_episode("enough free slots", min(admissible, free))

        if not remaining:
            return self._end_episode("nothing decoding")

        now = self.clock()
        if self._held_since is None:
            draining = frozenset(
                request_id
                for request_id, left in remaining.items()
                if left <= self.drain_tokens
            )
            # The requests a hold would wait for: the near-done ones, else (the
            # settle) any decoding one. A hold pays only when they are at least
            # as many as the waiting requests it delays: a burst of arrivals
            # beside one or a few decoding requests prefills at once instead of
            # waiting out their drain.
            waited_for = len(draining) if draining else len(remaining)
            if admissible > waited_for:
                return self._end_episode()
            self._held_since = now
            self._draining = draining
            logger.debug(
                "Refill hold started: free=%d admissible=%d draining=%d",
                free,
                admissible,
                len(draining),
            )
        still_draining = not self._draining.isdisjoint(remaining)
        if still_draining:
            return True
        if now - self._held_since < self.max_wait_s:
            return True
        return self._end_episode("settle timeout")
