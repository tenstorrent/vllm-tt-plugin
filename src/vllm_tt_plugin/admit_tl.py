# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Admission timeline (DSV41_ADMIT_TL=1, default off).

perf_counter marks of the engine-thread phases of a prefill round. A record opens
when the scheduler hands out a prefill step and closes once that step's output and
the following decode step's output are applied. One ``TT ADMIT_TL plugin`` line per
record: marks in ms from the record's start, and the start as an absolute
perf_counter value. The model logs its own marks on the same clock (the uniproc
executor runs the scheduler and the model in one process). Stdlib only.
"""

from __future__ import annotations

import json
import os
import time

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

ON = os.environ.get("DSV41_ADMIT_TL", "0") == "1"
_rec: list | None = None
_state = {"decode_seen": False, "updates": 0}


def open_record(kind: str, t_open: float | None = None) -> None:
    """``t_open``: perf_counter of the schedule() call that made the step"""
    global _rec
    if not ON:
        return
    if _rec is not None and kind == "prefill":
        _flush("next prefill")
    if kind == "prefill" and _rec is None:
        _rec = [("open", time.perf_counter() if t_open is None else t_open)]
        _state["decode_seen"] = False
        _state["updates"] = 0


def mark_at(name: str, t: float) -> None:
    if ON and _rec is not None:
        _rec.append((name, t))


def mark(name: str) -> None:
    if ON and _rec is not None:
        _rec.append((name, time.perf_counter()))


def note_decode_step() -> None:
    if ON and _rec is not None:
        _state["decode_seen"] = True


def close_if_done() -> None:
    """after ``update_from_output``: log the record once the prefill step's and the
    following decode step's outputs are applied"""
    if ON and _rec is not None:
        _state["updates"] += 1
        if _state["decode_seen"] and _state["updates"] >= 2:
            _flush("decode output")


def _flush(why: str) -> None:
    global _rec
    rec, _rec = _rec, None
    if not rec:
        return
    t0 = rec[0][1]
    marks = [(n, round(1e3 * (t - t0), 3)) for n, t in rec[1:]]
    payload = {"t0": round(t0, 6), "why": why, "marks": marks}
    logger.info("TT ADMIT_TL plugin %s", json.dumps(payload, separators=(",", ":")))
