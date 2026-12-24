# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_SRV292_PREP=1 (default off): less host work in the decode input build.

- A model whose ``model_capabilities["page_table_unread"]`` is true never reads the page table of a decode step, so its decode steps get one
  zero table per KV group, built once per shape and reused, instead of a fresh slice, live-column mask, pad and copy of every row's block
  table, and the async controller keeps that table instead of cloning it each step. Prefill steps keep the real tables.
- The padded decode's sampling rows skip the unpadded slice they replace, and take their padding defaults from one cached set.
The model gets the same tokens, positions and sampling values either way.

DSV41_SRV292_TOKCACHE=1 (default off): the API server's DSV4.1 chat tokenization (DSV41_PARSER_LITERAL_TEXT path) keeps the token ids of
every text span between two control tokens it encoded (LRU, DSV41_SRV292_TOKCACHE_MB, default 256), so a multi-turn request re-encodes
only its new messages instead of the whole history (~1.2 us per token, ~120 ms for 100k tokens on one core). A span is encoded on its
own by the reference encoder, so the same span text gives the same ids.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict

import torch

FLAG = "DSV41_SRV292_PREP"
SWITCH = "DSV41_SRV292_SWITCH"  # a file whose first byte turns both flags (PREP, TOKCACHE) on ('1') or off at run time (re-read at most every 0.5 s): an in-boot A/B
_SW = {"t": -1.0, "v": None}


def _switch():
    """The switch file's value (True / False), None without one."""
    sw = os.environ.get(SWITCH)
    if not sw:
        return None
    t = time.monotonic()
    if t - _SW["t"] > 0.5:
        _SW["t"] = t
        try:
            with open(sw, "rb") as f:
                _SW["v"] = f.read(1) == b"1"
        except OSError:
            _SW["v"] = None
    return _SW["v"]


def prep_on() -> bool:
    v = _switch()
    return v if v is not None else os.environ.get(FLAG, "0") == "1"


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


TOKCACHE_FLAG = "DSV41_SRV292_TOKCACHE"
_MIN_CHARS = 256  # (shorter spans encode in microseconds)


def tokcache_on() -> bool:
    v = _switch()
    return v if v is not None else os.environ.get(TOKCACHE_FLAG, "0") == "1"


class SpanCache:
    """text span -> token ids, LRU by bytes (text + ids), one per literal tokenizer object."""

    def __init__(self, budget_bytes: int):
        self.budget = budget_bytes
        self.used = 0
        self.d: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self.lock = threading.Lock()
        self.stats = dict(hit=0, miss=0, hit_chars=0, miss_chars=0)

    def get(self, text: str):
        with self.lock:
            ids = self.d.get(text)
            if ids is not None:
                self.d.move_to_end(text)
                self.stats["hit"] += 1
                self.stats["hit_chars"] += len(text)
            return ids

    def put(self, text: str, ids) -> None:
        cost = len(text) + 4 * len(ids)
        if cost > self.budget:
            return
        with self.lock:
            self.stats["miss"] += 1
            self.stats["miss_chars"] += len(text)
            if text in self.d:
                return
            self.d[text] = tuple(ids)
            self.used += cost
            while self.used > self.budget and self.d:
                k, v = self.d.popitem(last=False)
                self.used -= len(k) + 4 * len(v)


_CACHES: dict[int, tuple[object, SpanCache]] = {}
_CACHES_LOCK = threading.Lock()


def _cache_for(plain) -> SpanCache:
    with _CACHES_LOCK:
        ent = _CACHES.get(id(plain))
        if ent is None or ent[0] is not plain:
            mb = int(os.environ.get("DSV41_SRV292_TOKCACHE_MB", "256"))
            ent = (plain, SpanCache(mb << 20))
            _CACHES[id(plain)] = ent
        return ent[1]


def tokenize_prompt_cached(prompt, tokenizer) -> list[int]:
    """``deepseek_v41_encoding_1214.tokenize_prompt`` with the plain encode of each long span looked up in / added to a SpanCache."""
    from vllm_tt_plugin import deepseek_v41_encoding_1214 as enc

    if not isinstance(prompt, enc._Prompt):
        raise TypeError("Use the intact prompt returned by encode_messages() or encode_case()")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise TypeError("tokenize_prompt requires a Hugging Face fast tokenizer")
    plain, special_ids = enc._literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    cache = _cache_for(plain)

    from vllm_tt_plugin import tokpar

    def text_ids(seg: str):
        if len(seg) < _MIN_CHARS:
            return plain.encode(seg, add_special_tokens=False).ids
        ids = cache.get(seg)
        if ids is None:
            # DSV41_PH_TOKPAR: a long new span (a tool result, a pasted document) is encoded as safe-cut pieces, same ids
            ids = tokpar.encode_ids(plain, seg) if tokpar.enabled() else None
            if ids is None:
                ids = plain.encode(seg, add_special_tokens=False).ids
            cache.put(seg, ids)
        return ids

    token_ids: list[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start > cursor:
            token_ids.extend(text_ids(prompt[cursor:start]))
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f"Tokenizer does not define control token {token!r}")
        token_ids.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        token_ids.extend(text_ids(prompt[cursor:]))
    return token_ids
