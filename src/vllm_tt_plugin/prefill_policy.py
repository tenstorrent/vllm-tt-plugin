# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Which pending prefill gets the next prefill unit on a model with ONE prefill slot (DeepSeek-V4.1's P-only prefill): the switching policy knobs (pone, user
12-04: optimize and parameterize rr switching; a switch costs a park of the holder and a rebind / view rebuild / carry restore of the next, ~50-150 ms [E]).
Stdlib only: the scheduler (``TTScheduler._pick_step_unit``) and the offline simulator (relpf/pone/audit_sched/drivers/rr_sim.py) call the same ``choose``.

Knobs (``PolicyKnobs.from_env``; unset = today's behaviour):
  TT_PREFILL_STEP_PICK        rr (default) | fifo | srpt   srpt: the candidate with the shortest remaining prefill, a candidate waiting longer than the aging cap first
  TT_PREFILL_STEP_QUANTUM     (alias TT_PREFILL_RR_QUANTUM) units the holder keeps the slot before a switch is allowed (1 = switch every unit, today's default)
  TT_PREFILL_RR_QUANTUM_MS    a time quantum instead: the holder keeps the slot for this much wall time since it took it (0 = off)
  TT_PREFILL_RR_FINISH_CHUNKS never preempt a holder with at most this many units left (0 = off)
  TT_PREFILL_RR_SHORT_MAX     switch away from the holder only to a candidate whose remaining prefill is <= this many tokens (0 = off: any candidate)
  TT_PREFILL_RR_AGE_S         srpt's aging cap in seconds (a candidate waiting longer than this is served first, oldest first; 0 = no cap)
  TT_PREFILL_RR_MIN_GAIN_MS   preempt a holder only when the switch saves more than this: (holder's units left - the candidate's units left) x
                              TT_PREFILL_RR_UNIT_MS (default 250, a P unit's served wall time [E]) > min gain (set it to the switch cost: park + unpark; 0 = off)
A holder is the request that ran the last unit and is still part-way; the policy decides only at unit boundaries (one unit per prefill step)."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass
class PolicyKnobs:
    pick: str = "rr"
    quantum: int = 1
    quantum_ms: float = 0.0
    finish_chunks: int = 0
    short_max: int = 0
    age_s: float = 0.0
    unit: int = 5120
    min_gain_ms: float = 0.0
    unit_ms: float = 250.0

    @classmethod
    def from_env(cls, pick: str = "rr", quantum: int = 1, unit: int = 5120, env=None) -> "PolicyKnobs":
        e = os.environ if env is None else env
        q = e.get("TT_PREFILL_RR_QUANTUM") or e.get("TT_PREFILL_STEP_QUANTUM")
        return cls(
            pick=(e.get("TT_PREFILL_STEP_PICK") or pick).strip().lower(),
            quantum=max(1, int(q)) if q else max(1, int(quantum)),
            quantum_ms=float(e.get("TT_PREFILL_RR_QUANTUM_MS", "0") or 0),
            finish_chunks=int(e.get("TT_PREFILL_RR_FINISH_CHUNKS", "0") or 0),
            short_max=int(e.get("TT_PREFILL_RR_SHORT_MAX", "0") or 0),
            age_s=float(e.get("TT_PREFILL_RR_AGE_S", "0") or 0),
            unit=int(unit),
            min_gain_ms=float(e.get("TT_PREFILL_RR_MIN_GAIN_MS", "0") or 0),
            unit_ms=float(e.get("TT_PREFILL_RR_UNIT_MS", "250") or 250),
        )

    def default(self) -> bool:
        return self.quantum_ms <= 0 and self.finish_chunks <= 0 and self.short_max <= 0 and self.min_gain_ms <= 0 and self.pick in ("rr", "fifo")


@dataclass
class Cand:
    rid: str
    remaining: int  # prefill tokens left (a waiting request: its prompt minus its expected prefix hit)
    stamp: int  # rr order: the half-step it was last served (or first seen); lower = served longer ago
    order: int  # admission / arrival order (fifo)
    waited_s: float = 0.0  # seconds since it was last served (or arrived)
    partial: bool = False  # part-way through its prefill (a running request)


@dataclass
class Holder:
    rid: Optional[str] = None
    run_units: int = 0  # consecutive units it has had
    run_start: float = 0.0  # when it took the slot (seconds, the caller's clock)


def units_left(c: Cand, unit: int) -> int:
    return max(1, math.ceil(max(int(c.remaining), 0) / max(int(unit), 1)))


def _rank(c: Cand, k: PolicyKnobs):
    if k.pick == "srpt":
        aged = k.age_s > 0 and c.waited_s >= k.age_s
        return (0, c.order) if aged else (1, int(c.remaining), c.order)
    if k.pick == "fifo":
        return (0 if c.partial else 1, c.order)
    return (c.stamp, 0 if c.partial else 1, c.order)  # rr: served longest ago first


def choose(cands: Sequence[Cand], holder: Holder, now: float, k: PolicyKnobs) -> Optional[Cand]:
    """the candidate that gets the next unit (None: no candidate). ``holder``: the request that ran the last unit, if it is still part-way (it is one of
    ``cands``). Keeping the holder: the quantum (units or ms) is not used up, or it has <= finish_chunks units left, or no other candidate qualifies
    (short_max), or fifo; otherwise the policy ranks every candidate (the holder included: srpt may keep it when it is the shortest)."""
    if not cands:
        return None
    h = next((c for c in cands if holder.rid is not None and c.rid == holder.rid), None)
    if h is not None:
        if k.pick == "fifo" or holder.run_units < 0:  # (a negative run = pinned: the model's slot holder cannot be parked, TT_PREFILL_RETRY_PIN)
            return h
        if k.finish_chunks > 0 and units_left(h, k.unit) <= k.finish_chunks:
            return h
        if k.quantum_ms > 0:
            if (now - holder.run_start) * 1e3 < k.quantum_ms:
                return h
        elif holder.run_units < k.quantum:
            return h
        others = [c for c in cands if c is not h and (k.short_max <= 0 or int(c.remaining) <= k.short_max)]
        if not others:
            return h
        pick = min(others + [h], key=lambda c: _rank(c, k)) if k.pick == "srpt" else min(others, key=lambda c: _rank(c, k))
        aged = k.pick == "srpt" and k.age_s > 0 and pick.waited_s >= k.age_s  # (an aged candidate is never held back by the gain rule)
        if pick is not h and not aged and k.min_gain_ms > 0 and (units_left(h, k.unit) - units_left(pick, k.unit)) * k.unit_ms <= k.min_gain_ms:
            return h  # (the switch would not save its own cost)
        return pick
    return min(cands, key=lambda c: _rank(c, k))
