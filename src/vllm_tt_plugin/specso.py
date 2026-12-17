# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Structured outputs that speculate on the masked verify (mode ``m3``).

Switch ``DSV41_SPECSO=1`` (default off), on a launch whose model declares
``supports_verify_grammar_draft_masks`` and a live ``verify_grammar_draft_masks``.

Why a runner-side copy of the grammar: a model-owned drafter answers the
scheduler with placeholders (``DSV41_LAZY_DRAFT``) and writes its real drafts
into the verify block inside the model call, so the per-position bitmask the
scheduler computes from the scheduled drafts covers column 0 only. The masks of
columns ``1..g`` need the grammar advanced over the drafts the device really
verifies, and those exist only inside the model call. ``GrammarMirror`` keeps
one matcher per structured request, advanced over the request's committed
output, and fills the masks there, with the same rules as vLLM's
``StructuredOutputManager.grammar_bitmask``: column ``j`` is the grammar after
the first ``j`` drafts, and the columns after a draft the grammar rejects copy
the last valid column. The model asks for them while its verify forward runs,
so the grammar work stays off the device's critical path.

Exactness: a draft the grammar rejects can never equal the masked sample of the
column before it, so the device's exact-match accept stops there by itself;
every committed token is a sample of a masked column. The scheduler's own
grammar still checks every committed token (``accept_tokens``), and the
scheduler's column 0 is compared with the copy's every round; a disagreement
serves that row as ``m1`` (no drafts accepted, scheduler mask) for the round and
rebuilds its copy.

Reasoning: before a request's reasoning ends the scheduler leaves column 0
unrestricted and so does this module. Such a row may accept drafts, but never a
draft that ends the reasoning (``reasoning_end_token_ids`` of the launch's
reasoning parser), so no token after the end is committed in the same round
without a mask. Without known end ids, an unrestricted structured row accepts no
drafts.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

FLAG = "DSV41_SPECSO"
CAPABILITY = "supports_verify_grammar_draft_masks"
ALL_ONES = -1


def specso_enabled() -> bool:
    return os.environ.get(FLAG, "0") == "1"


@dataclass
class _Req:
    """The fields of an engine ``Request`` that ``grammar_init`` reads."""

    request_id: str
    sampling_params: Any
    structured_output_request: Any

    @property
    def use_structured_output(self) -> bool:
        return self.structured_output_request is not None


@dataclass
class _Entry:
    req: _Req
    params_id: int
    start: int | None = (
        None  # output index where the grammar starts (after the reasoning end)
    )
    seen: int = 0  # output tokens from ``start`` the matcher has accepted
    last: int | None = None  # the last of them, to notice a rewritten output
    broken: bool = False
    stats: dict = field(default_factory=dict)


class GrammarMirror:
    """One grammar matcher per structured request, owned by the runner."""

    def __init__(
        self, vllm_config: Any = None, *, max_drafts: int, manager: Any = None
    ):
        if manager is None:
            from vllm.v1.structured_output import StructuredOutputManager

            manager = StructuredOutputManager(vllm_config)
        self.mgr = manager
        self.max_drafts = int(max_drafts)
        self.entries: dict[str, _Entry] = {}
        self.end_ids = self._reasoning_end_ids()
        self.stats = {
            "rounds": 0,
            "rows": 0,
            "fills": 0,
            "fallback": 0,
            "rebuilds": 0,
            "ms": 0.0,
        }

    def _reasoning_end_ids(self) -> frozenset[int] | None:
        """Token ids that end the reasoning; None when unknown (a parser without
        ``reasoning_end_token_ids``)."""
        cls = getattr(self.mgr, "reasoner_cls", None)
        if cls is None or getattr(self.mgr, "enable_in_reasoning", False):
            return frozenset()
        try:
            ids = getattr(
                cls(tokenizer=self.mgr.tokenizer), "reasoning_end_token_ids", None
            )
        except Exception as e:  # noqa: BLE001  (an unknown parser only disables drafts in the reasoning phase)
            logger.warning("specso: reasoning parser %s gave no end ids (%r)", cls, e)
            return None
        return frozenset(int(t) for t in ids) if ids else None

    def _new_entry(self, req_id: str, sampling_params: Any) -> _Entry:
        from vllm.v1.structured_output.request import StructuredOutputRequest

        sor = StructuredOutputRequest.from_sampling_params(sampling_params)
        req = _Req(req_id, sampling_params, sor)
        if sor is not None:
            self.mgr.grammar_init(req)
        return _Entry(req=req, params_id=id(sampling_params))

    def entry(self, req_id: str, sampling_params: Any) -> _Entry:
        e = self.entries.get(req_id)
        if e is None or e.params_id != id(sampling_params):
            e = self.entries[req_id] = self._new_entry(req_id, sampling_params)
        return e

    def prune(self, live: Sequence[str] | set[str]) -> None:
        live = set(live)
        for req_id in [r for r in self.entries if r not in live]:
            del self.entries[req_id]

    @staticmethod
    def _grammar(e: _Entry):
        sor = e.req.structured_output_request
        if sor is None:
            return None
        g = sor.grammar  # None while the compile future runs
        return None if g is None or isinstance(g, Exception) else g

    def _rebuild(self, e: _Entry) -> None:
        self.stats["rebuilds"] += 1
        fresh = self._new_entry(e.req.request_id, e.req.sampling_params)
        e.req, e.start, e.seen, e.last, e.broken = fresh.req, None, 0, None, False

    def _start_of(self, output: Sequence[int]) -> int:
        """Where the grammar starts in a row the scheduler already restricts:
        after the first reasoning end in the output, else 0."""
        if self.end_ids:
            for k, t in enumerate(output):
                if int(t) in self.end_ids:
                    return k + 1
        return 0

    def sync(self, e: _Entry, output: Sequence[int]) -> bool:
        """Advance the matcher over the committed output it has not seen.
        False = not usable this round."""
        if e.broken:
            self._rebuild(e)
        g = self._grammar(e)
        if g is None:
            return False
        if e.start is None:
            e.start = self._start_of(output)
        n = len(output) - e.start
        if n < e.seen or (e.seen and int(output[e.start + e.seen - 1]) != e.last):
            self._rebuild(
                e
            )  # preempted / rewritten output: start over (compiled grammars are cached)
            g = self._grammar(e)
            if g is None:
                return False
            e.start = self._start_of(output)
            n = len(output) - e.start
        if n > e.seen:
            new = [int(t) for t in output[e.start + e.seen :]]
            if not g.accept_tokens(e.req.request_id, new):
                e.broken = True
                return False
            e.seen, e.last = n, new[-1]
        return True

    def fill(self, e: _Entry, drafts: Sequence[int], out: torch.Tensor) -> int | None:
        """Masks of columns ``0..len(drafts)`` into ``out[: len(drafts) + 1]``
        (vLLM's per-position rules); the matcher is left where it was.
        Returns the index of the first draft the grammar rejects (None: all valid)."""
        g = self._grammar(e)
        adv, failed = 0, None
        for j in range(len(drafts) + 1):
            if failed is not None:
                out[j] = out[failed]
                continue
            if g.is_terminated():
                out[j] = ALL_ONES
            else:
                g.fill_bitmask(out, j)
                self.stats["fills"] += 1
            if j < len(drafts):
                if not g.is_terminated() and g.accept_tokens(
                    e.req.request_id, [int(drafts[j])]
                ):
                    adv += 1
                else:
                    failed = j
        if adv:
            g.rollback(adv)
        return failed


class SpecSOMasks:
    """What a masked verify of mode ``m3`` hands the model as ``grammar_bitmask``.

    ``engine_block`` int32 ``[W, width, words]`` is the scheduler's bitmask in the
    TT batch layout: column 0 of a structured row is the grammar at its committed
    output, all ones while the row is unrestricted (reasoning) and for rows
    without a grammar. The model calls ``free_caps`` and ``active_rows`` before
    its verify forward and ``build`` while it runs. ``mirror=None`` (no copy on
    this launch) serves every structured row as ``m1``: caps 0, the scheduler's
    column 0.
    """

    specso = True

    def __init__(
        self,
        mirror: GrammarMirror | None,
        engine_block: torch.Tensor,
        row_req_ids: Sequence[str | None],
        requests: Mapping[str, Any],
    ):
        self.mirror = mirror
        self.engine_block = engine_block
        self.row_req_ids = list(row_req_ids)
        self.requests = requests
        self.structured = {}
        for i, req_id in enumerate(self.row_req_ids):
            st = requests.get(req_id) if req_id is not None else None
            sp = getattr(st, "sampling_params", None)
            if sp is not None and getattr(sp, "structured_outputs", None) is not None:
                self.structured[i] = (req_id, st)
        self.restricted = {
            i
            for i in self.structured
            if i < engine_block.shape[0]
            and bool((engine_block[i, 0] != ALL_ONES).any())
        }
        # a new request's compile starts now, ahead of the verify forward
        for i in self.restricted if mirror is not None else ():
            req_id, st = self.structured[i]
            try:
                mirror.entry(req_id, st.sampling_params)
            except Exception as ex:  # noqa: BLE001  (build serves the row as m1)
                logger.warning("specso: request %s: no grammar copy (%r)", req_id, ex)
        self.caps: dict[int, int] = {}
        self.build_ms = 0.0

    @property
    def shape(self):
        return self.engine_block.shape

    def active_rows(self, live: Sequence[int]) -> list[int]:
        """Live structured rows the grammar restricts now (the round needs the
        masked sampler when there is one)."""
        return [i for i in live if i in self.restricted]

    def free_caps(self, drafts_by_row: Mapping[int, Sequence[int]]) -> dict[int, int]:
        """Accept caps of the unrestricted structured rows: stop before the
        first draft that ends the reasoning."""
        caps = {}
        end = None if self.mirror is None else self.mirror.end_ids
        for i, ds in drafts_by_row.items():
            if i not in self.structured or i in self.restricted or not len(ds):
                continue
            if end is None:
                caps[i] = 0
                continue
            for k, t in enumerate(ds):
                if int(t) in end:
                    caps[i] = k
                    break
        self.caps.update(caps)
        return caps

    def build(
        self, drafts_by_row: Mapping[int, Sequence[int]], width: int
    ) -> tuple[torch.Tensor, dict[int, int]]:
        """Per-position masks ``[W, width, words]`` (all ones outside the
        restricted rows) and the caps of the rows served as ``m1`` this round."""
        t0 = time.perf_counter()
        eb = self.engine_block
        W, words = int(eb.shape[0]), int(eb.shape[2])
        block = torch.full((W, width, words), ALL_ONES, dtype=torch.int32)
        caps: dict[int, int] = {}
        m = self.mirror
        if m is None:
            for i in self.restricted:
                block[i, 0] = eb[i, 0]
                caps[i] = 0
            self.caps.update(caps)
            return block, caps
        m.prune(set(self.requests))
        m.stats["rounds"] += 1
        for i in sorted(self.restricted):
            req_id, st = self.structured[i]
            ds = list(drafts_by_row.get(i, ()))[: max(width - 1, 0)]
            ok = False
            e = None
            try:
                e = m.entry(req_id, st.sampling_params)
                if m.sync(e, st.output_token_ids):
                    ds = ds[: m.max_drafts]
                    m.fill(e, ds, block[i])
                    ok = torch.equal(block[i, 0], eb[i, 0])
                    if not ok:
                        e.broken = True
                        logger.warning(
                            "specso: request %s: the copy's column 0 differs "
                            "from the scheduler's; no drafts this round",
                            req_id,
                        )
            except Exception as ex:  # noqa: BLE001  (the row falls back to m1; the scheduler still checks every token)
                if e is not None:
                    e.broken = True
                logger.warning(
                    "specso: request %s: grammar copy failed (%r); "
                    "no drafts this round",
                    req_id,
                    ex,
                )
            m.stats["rows"] += 1
            if not ok:
                m.stats["fallback"] += 1
                block[i] = ALL_ONES
                block[i, 0] = eb[i, 0]
                caps[i] = 0
            elif len(ds) < len(drafts_by_row.get(i, ())):
                caps[i] = len(ds)
        self.caps.update(caps)
        self.build_ms = 1e3 * (time.perf_counter() - t0)
        m.stats["ms"] += self.build_ms
        return block, caps


def wait_compiled(mirror: GrammarMirror, timeout: float = 30.0) -> None:
    """Tests / warm-up: block until every pending compile is done."""
    for e in list(mirror.entries.values()):
        sor = e.req.structured_output_request
        g = getattr(sor, "_grammar", None)
        if isinstance(g, Future):
            g.result(timeout=timeout)
