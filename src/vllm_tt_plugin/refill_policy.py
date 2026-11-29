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
and keep decoding, until ``min_batch`` slots are free to refill together, or
until the hold has lasted ``max_wait_s``. It counts free slots, not waiting
requests: a client that keeps a fixed number of requests in flight (vllm bench
serve --max-concurrency, AIPerf) sends a new request only when one finishes, so
the server's queue holds one request per finished slot, never a batch. It never
holds a prefill when nothing is decoding (the step would make no progress) or
when a partial prefill waits for its next chunk.
"""

import time
from collections.abc import Callable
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
# The longest a refill waits for more slots to free. Speculative requests
# started together finish within ~1-2 s of one another at OSL 128 (accepted
# tokens per step ~1.6-2.6 per request at k = 3, ~100 ms per step), so 2 s lets
# a whole batch refill together while bounding the extra wait of the first
# request in the queue. An estimate: tune it on the Galaxy with the vLLM spec
# bench (q32).
DEFAULT_MAX_WAIT_MS = 2000


@dataclass
class RefillPolicy:
    """Hold prefills until ``min_batch`` slots are free, for at most
    ``max_wait_s`` per hold."""

    min_batch: int
    max_wait_s: float
    clock: Callable[[], float] = time.monotonic
    _held_since: float | None = field(default=None, init=False)

    @classmethod
    def from_config(
        cls, vllm_config: "VllmConfig", total_slots: int
    ) -> "RefillPolicy | None":
        """The server's policy, or None (refill each slot at once, the default
        scheduling).

        On by default with model-owned speculative decoding: min_batch = every
        slot of the server, max wait DEFAULT_MAX_WAIT_MS. Off by default without
        speculative decoding: plain requests of one output length finish on the
        same step and refill together anyway, and holding a refill for requests
        of mixed lengths has not been measured (it trades the waiting requests'
        TTFT against fewer decode stalls). Either default can be overridden
        with additional_config {"tt": {"spec_refill_min_batch": N,
        "spec_refill_max_wait_ms": M}}; min_batch 1 turns the policy off."""
        tt_config = get_tt_config(vllm_config)
        spec_on = model_owned_spec_tokens(vllm_config) > 0
        min_batch = tt_config.get(MIN_BATCH_KEY, total_slots if spec_on else 1)
        max_wait_ms = tt_config.get(MAX_WAIT_MS_KEY, DEFAULT_MAX_WAIT_MS)
        bad_min_batch = (
            not isinstance(min_batch, int)
            or isinstance(min_batch, bool)
            or min_batch < 1
        )
        if bad_min_batch:
            raise ValueError(
                f"additional_config tt.{MIN_BATCH_KEY} must be an integer >= 1, "
                f"got {min_batch!r}"
            )
        bad_max_wait = (
            not isinstance(max_wait_ms, (int, float))
            or isinstance(max_wait_ms, bool)
            or max_wait_ms < 0
        )
        if bad_max_wait:
            raise ValueError(
                f"additional_config tt.{MAX_WAIT_MS_KEY} must be a number >= 0, "
                f"got {max_wait_ms!r}"
            )
        if min_batch <= 1:
            return None
        min_batch = min(min_batch, total_slots)
        logger.info(
            "Batched refills: a prefill waits until %d slots are free, at most %d ms",
            min_batch,
            max_wait_ms,
        )
        return cls(min_batch=min_batch, max_wait_s=max_wait_ms / 1000.0)

    def hold(
        self, free: int, admissible: int, decoding: int, continuation: bool
    ) -> bool:
        """Whether to run a decode step instead of the prefill a lane asks for.

        free: free slots. admissible: waiting requests that can take a free slot
        now (per lane: min(waiting, free slots)). decoding: running requests in
        decode. continuation: a partial prefill waits for its next chunk."""
        must_prefill = continuation or decoding == 0 or admissible == 0
        if must_prefill or free >= self.min_batch:
            self._held_since = None
            return False
        now = self.clock()
        if self._held_since is None:
            self._held_since = now
        if now - self._held_since >= self.max_wait_s:
            self._held_since = None
            return False
        return True
