# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Which multi-chunk prefills one TT prefill step advances.

A request is *multi-chunk* when the part of its prompt that is not cached
needs more than one prefill chunk. vLLM's ``Scheduler.schedule`` gives every
running partial prefill and every admitted waiting request a chunk in each
step, so several long prompts on one engine advance together and all reach
their first token late, while every running decode waits for each of those
steps (a TT step cannot mix prefill and decode rows).
``additional_config['tt']['max_concurrent_partial_prefills']`` sets a limit
``L``. ``PartialPrefillLimit.select`` then picks the requests a prefill step
holds back:

- at most ``L`` multi-chunk requests advance, oldest first: running partial
  prefills in ``running`` order, then waiting requests in queue order;
- a request that fits in one chunk is never held back;
- a waiting request that vLLM's waiting loop would skip this step, such as
  one whose structured-output grammar still compiles, is no candidate:
  ``TTScheduler`` leaves it out of the waiting requests it passes, so it takes
  no place and makes no multi-chunk request wait for it;
- while a multi-chunk request that has a place under ``L`` waits next to
  waiting single-chunk requests, it is held back so that they go first, for
  at most ``SHORT_FIRST_MAX_STEPS`` consecutive prefill steps that admit one.

``TTScheduler._schedule_prefill_only`` decides which request is multi-chunk,
hides the selected requests from its base ``schedule()`` pass, restores them
before it returns, and then reports to ``PartialPrefillLimit.record`` which
waiting requests the pass admitted. This module does not touch scheduler
queues.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

from vllm.v1.request import Request

# Consecutive prefill steps in which waiting single-chunk requests go ahead of
# a waiting multi-chunk request. A bound, so that a steady stream of short
# prompts cannot starve a long one.
SHORT_FIRST_MAX_STEPS = 8


@dataclass(frozen=True)
class HeldPrefills:
    """Requests one prefill step holds back.

    Attributes
    ----------
    running
        Running partial prefills, in ``running`` order.
    waiting
        Waiting requests, in queue order.
    placed
        Waiting multi-chunk requests that have a place under the limit, in
        queue order.
    short_first
        Whether the step holds ``placed`` back so that waiting single-chunk
        requests go first.
    """

    running: tuple[Request, ...] = ()
    waiting: tuple[Request, ...] = ()
    placed: tuple[Request, ...] = ()
    short_first: bool = False


class PartialPrefillLimit:
    """Selects the multi-chunk prefills each prefill step holds back.

    Parameters
    ----------
    limit
        Multi-chunk requests one prefill step advances, at least 1.

    Notes
    -----
    The owning ``TTScheduler`` calls ``select`` before each prefill pass and
    ``record`` after it. The instance counts the consecutive passes that held
    a waiting multi-chunk request back and admitted a waiting request ahead of
    it. A pass that admits nothing, because no running slot is free, the
    scheduler is paused or KV blocks run short, leaves the count as it is.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError(f"a partial prefill limit must be at least 1, got {limit}")
        self.limit = limit
        self._short_first_steps = 0

    def select(
        self,
        partial_prefills: Sequence[Request],
        waiting: Sequence[Request],
        is_multi_chunk: Callable[[Request], bool],
    ) -> HeldPrefills:
        """Pick the requests this prefill step holds back.

        Parameters
        ----------
        partial_prefills
            Running requests whose prompt is partly computed, in ``running``
            order.
        waiting
            The waiting requests that the base ``schedule()`` pass can admit
            now, in queue order.
        is_multi_chunk
            Whether a request's uncached remainder needs more than one chunk.

        Returns
        -------
        HeldPrefills
            The requests to hide from this step's base ``schedule()`` pass.
            ``select`` changes no state; ``record`` counts the step.
        """
        slots = self.limit
        held_running = []
        for request in partial_prefills:
            if is_multi_chunk(request):
                if slots:
                    slots -= 1
                else:
                    held_running.append(request)
        multi_chunk_waiting = []
        held_waiting = []
        placed = []
        has_single_chunk = False
        for request in waiting:
            if not is_multi_chunk(request):
                has_single_chunk = True
                continue
            multi_chunk_waiting.append(request)
            if slots:
                slots -= 1
                placed.append(request)
            else:
                held_waiting.append(request)
        short_first = (
            bool(placed)
            and has_single_chunk
            and self._short_first_steps < SHORT_FIRST_MAX_STEPS
        )
        if short_first:
            held_waiting = multi_chunk_waiting
        return HeldPrefills(
            tuple(held_running), tuple(held_waiting), tuple(placed), short_first
        )

    def record(self, held: HeldPrefills, admitted: Collection[str]) -> None:
        """Count the prefill step that ``select`` chose ``held`` for, after
        its base ``schedule()`` pass has run.

        Parameters
        ----------
        held
            What ``select`` returned for the step.
        admitted
            Request ids of the waiting requests the pass admitted.

        Notes
        -----
        A step that held its placed multi-chunk requests back counts towards
        ``SHORT_FIRST_MAX_STEPS`` only if a waiting request went ahead of them.
        The count starts again once a placed multi-chunk request is admitted,
        or when no waiting multi-chunk request has a place. A pass that admits
        nothing changes neither, so the bound counts only steps that let a
        request go first, and a step that lets the long request through but
        has no slot for it keeps letting it through.
        """
        if held.short_first:
            if admitted:
                self._short_first_steps += 1
        elif not held.placed or any(r.request_id in admitted for r in held.placed):
            self._short_first_steps = 0
