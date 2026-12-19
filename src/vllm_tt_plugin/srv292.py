# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_SRV292_PREP=1 (default off): less host work in the decode input build.

- A model whose ``model_capabilities["page_table_unread"]`` is true never reads the page table of a decode step, so its decode steps get one
  zero table per KV group, built once per shape and reused, instead of a fresh slice, live-column mask, pad and copy of every row's block
  table, and the async controller keeps that table instead of cloning it each step. Prefill steps keep the real tables.
- The padded decode's sampling rows skip the unpadded slice they replace, and take their padding defaults from one cached set.
The model gets the same tokens, positions and sampling values either way.
"""

from __future__ import annotations

import os
import time

import torch

FLAG = "DSV41_SRV292_PREP"
SWITCH = "DSV41_SRV292_SWITCH"  # a file whose first byte turns the flag on ('1') or off at run time (re-read at most every 0.5 s): an in-boot A/B
_SW = {"t": -1.0, "v": None}


def prep_on() -> bool:
    sw = os.environ.get(SWITCH)
    if sw:
        t = time.monotonic()
        if t - _SW["t"] > 0.5:
            _SW["t"] = t
            try:
                with open(sw, "rb") as f:
                    _SW["v"] = f.read(1) == b"1"
            except OSError:
                _SW["v"] = None
        if _SW["v"] is not None:
            return _SW["v"]
    return os.environ.get(FLAG, "0") == "1"


def page_table_unread(model) -> bool:
    caps = getattr(model, "model_capabilities", None) or {}
    return bool(caps.get("page_table_unread", False))


class ConstTables:
    """Zero page tables per (rows, width, dtypes), shared by every decode step of that shape."""

    def __init__(self):
        self._by_key: dict[tuple, list[torch.Tensor]] = {}
        self._ids: set[int] = set()

    def get(self, rows: int, width: int, dtypes: tuple[torch.dtype, ...]) -> list[torch.Tensor]:
        key = (rows, width, dtypes)
        t = self._by_key.get(key)
        if t is None:
            t = [torch.zeros(rows, width, dtype=dt) for dt in dtypes]
            self._by_key[key] = t
            self._ids.update(id(x) for x in t)
        return t

    def owns(self, tables) -> bool:
        return bool(tables) and all(id(x) in self._ids for x in tables)


def default_tensors(sample_params) -> dict[str, torch.Tensor]:
    """``sample_params.create_default_tensors()`` built once per sampling state (only read: the padding takes a ``torch.cat`` copy)."""
    d = getattr(sample_params, "_srv292_defaults", None)
    if d is None:
        d = sample_params.create_default_tensors()
        sample_params._srv292_defaults = d
    return d
