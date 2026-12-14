# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The device-owner thread of the serving loop: admission into the KV store, the one workbench prefill, the
decode rows, and the choice of the next atomic pass (``policy.py``). Everything that touches the engine, the
``KvStore`` or the ``PrefixIndex`` runs on this thread; other threads only ``submit`` and ``cancel``.

A request's states:  kv (waits for room in the pool)  ->  [restore (its rows come back from the host tier)]  ->
prefill (needs chunk passes)  ->  ready (prefilled, waits for a decode row)  ->  decode (bound to a row)  ->  done.
A request in decode may be PARKED for a while (``Scheduler._park``): bound as before, no row of the pass.

The KV tiers' device work (the store's push and pull jobs) runs in slices of whole frames between passes, within a
budget of device time before each pass (``_tier_budget``, ``_tier_step``); none runs while a pass is in flight.
"""

from __future__ import annotations

import bisect
import hashlib
import threading
import time
from collections import deque
from typing import Callable, Optional

import numpy as np

from vllm_tt_plugin.hy4.store import FRAME_BANK_BYTES, FRAME_TOKENS, LAYER_BANK_BYTES, UNMAPPED, KvStore, PrefixIndex
from vllm_tt_plugin.hy4 import policy as pol
from vllm_tt_plugin.hy4.config import ServeConfig, gains
from vllm_tt_plugin.hy4.engine import Block


def salt_seed(cache_salt: Optional[str]) -> bytes:
    """Where a request's chain starts: b"" without a salt (the chain as it always was), else a digest of the salt
    (vLLM's ``cache_salt``: an empty one is none, as in vLLM's block hashes). Prompts under different salts then
    share no block digest, so the store never reuses one's rows for the other."""
    if not cache_salt:
        return b""
    return hashlib.blake2b(b"hy4-cache-salt\0" + cache_salt.encode("utf-8"), digest_size=16).digest()


def block_chain(
    ids: np.ndarray, block: int = 4096, reuse: Optional[list] = None, reuse_tokens: int = 0, seed: bytes = b""
) -> list:
    """``PrefixIndex.chain`` for an int32 / uint32 array, digest for digest; ``reuse``: the chain of a prompt
    whose first ``reuse_tokens`` tokens are the same (its digests of whole shared blocks are taken as they are; it
    must have the same ``seed``); ``seed``: ``salt_seed`` of the request's salt (b"": none)."""
    out = list(reuse[: min(reuse_tokens // block, len(ids) // block)]) if reuse else []
    h = out[-1] if out else seed
    raw = np.ascontiguousarray(ids, dtype=np.uint32)
    for k in range(len(out), len(raw) // block):
        m = hashlib.blake2b(h, digest_size=16)
        m.update(raw[k * block : (k + 1) * block].tobytes())
        h = m.digest()
        out.append(h)
    return out


class ChainIndex(PrefixIndex):
    """The store's ``PrefixIndex`` fed with chains computed elsewhere (the host workers), so the device thread
    only does dictionary lookups."""

    def register_chain(self, key, chain: list) -> None:
        self.remove(key)
        self._chains[key] = chain
        for blocks, h in enumerate(chain, start=1):
            self._owner[h] = (key, blocks)

    def match_chain(self, chain: list) -> tuple:
        best = (None, 0, 0)
        for h in chain:
            hit = self._owner.get(h)
            if hit is None:
                break
            best = (hit[0], hit[1] * self.block, len(self._chains[hit[0]]))
        return best


def max_pool_frames(draft_layer: bool = False) -> int:
    """Frames a pool can have: a table entry is a frame's byte offset inside a DRAM bank as uint32, so the offset
    of the last frame must stay below 2**32 - 1 for the widest pool tensor (``store.FRAME_BANK_BYTES`` a frame:
    2,445 frames = 20.0 M tokens with 78 latent layers). ``draft_layer``: the pool of a model with verify blocks,
    whose frames have one more layer slot for the draft layer's cache (``store.LAYER_BANK_BYTES`` more a frame:
    2,414 frames = 19.8 M tokens). Only an emulated pool is sized by this; an engine on the device reports its
    ``pool_frames``."""
    frame = FRAME_BANK_BYTES + (LAYER_BANK_BYTES if draft_layer else 0)
    return (UNMAPPED - 1) // frame + 1


STALL_MS = (1, 2, 5, 8, 12, 20, 50, 100, float("inf"))  # upper bounds of the tier stall histograms
RESTORE_MS = (10, 30, 100, 300, 1000, 3000, float("inf"))  # ... of the restore histogram
RETURN_GAP_S = (1, 3, 10, 30, 100, 300, 1000, float("inf"))  # ... of the return gaps (seconds)
RETURN_TIERS = {  # store.state of a returning conversation -> the tier it was found in
    "pool": "pool", "pushing": "pool", "pulling": "pool", "host": "host", "spilling": "host", "disk": "disk",
    "loading": "disk", "none": "lost",
}  # fmt: skip


class Hist:
    """Counts by upper bound (milliseconds, or the unit the caller adds in) and the largest value seen."""

    def __init__(self, bounds):
        self.bounds, self.counts, self.max = bounds, [0] * len(bounds), 0.0

    def add(self, ms: float) -> None:
        self.counts[bisect.bisect_left(self.bounds, ms)] += 1
        self.max = max(self.max, ms)

    def describe(self) -> dict:
        return {"hist": {str(b): n for b, n in zip(self.bounds, self.counts)}, "max": round(self.max, 3)}


def common_prefix(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    if n == 0:
        return 0
    differ = np.nonzero(a[:n] != b[:n])[0]
    return int(differ[0]) if differ.size else n


class Request:
    """One chat completion on its way through the device. ``emit(token_id, finish)``: called on the device
    thread for every token (``finish`` None) and once at the end (``token_id`` None, ``finish`` = "length" /
    "stop" / "cancelled" / "error: ...")."""

    _seq = 0

    def __init__(
        self, ids: np.ndarray, max_new: int, emit: Callable, ignore_eos: bool = False, chain=None, host=None,
        cache_salt: Optional[str] = None,
    ):  # fmt: skip
        Request._seq += 1
        self.rid = Request._seq
        self.ids = ids
        self.n = len(ids)
        self.max_new = max_new
        self.emit = emit
        self.ignore_eos = ignore_eos
        # vLLM's cache_salt as the chain's seed (salt_seed; b"": none): part of the request's identity in the store.
        # A chain handed in (server.py: the encoder's, unsalted) is only taken without a salt.
        self.salt = salt_seed(cache_salt)
        assert chain is None or not self.salt, "a salted request's chain is computed at admission"
        self.chain = chain
        self.host = host or {}  # host costs of this request, for the log
        self.cancelled = False
        self.state = "new"
        self.key = None
        self.kind = None  # new | continue | fork | evicted
        self.shared = 0  # prompt tokens found in the store
        self.restart = 0
        self.pf_pos = 0  # prefill progress: [restart, pf_pos) is written (workbench or pool)
        self.saved = 0  # ... of which [restart, saved) is in the pool
        self.passes = 0
        self.swaps = 0
        self.admit_seq = 0
        self.row = None
        self.row_passes = 0
        self.rebinds = 0
        self.generated = 0
        self.next_token = None
        self.drafts = ()  # the drafter's tokens behind next_token (verify blocks), from the pass before
        self.width = 1  # rows of a pass the layout gives the request
        self.block_rows = ()  # ... and which
        self.passes_decode = 0
        # parked (Scheduler._park): in decode, bound, and without a row of the pass; park_since / park_hold: the
        # rule's state (policy.park_rows); parks, parked_s: how often and for how long so far
        self.parked = False
        self.park_since = self.park_hold = None
        self.parks = 0
        self.parked_s = 0.0
        # the KV tiers (H3): t_tier, when the request's current uninterrupted wait for a tier began (set by the first
        # refusal of the store that is not for pool room, cleared by one for pool room and when the request is not
        # reached behind a held line: Scheduler._tier_clock); patience_bound, its last refusal was a wait that only
        # patience ends ("tier" or "host" while patient: Scheduler._patience_at); load_waited, the request has waited
        # for a load of its conversation (counted once)
        self.t_tier = None
        self.patience_bound = False
        self.load_waited = False
        # counted once: fork_waited, a fork from it waited for its source (pulled back, loaded); fork_missed, it shared
        # a start with a conversation whose rows were in no tier; returned, its return gap was recorded;
        # patience_out, it ran out of patience (H3) and was tried without it
        self.fork_waited = self.fork_missed = self.returned = self.patience_out = False
        # the host tier: job, the pull of its conversation's rows it waits for in state "restore"; popped_prompt,
        # the conversation's stored prompt, given back if it is cancelled there; t_grant, restore_s: its admission
        # and how long its rows took to come back
        self.job = None
        self.popped_prompt = None
        self.t_grant = None
        self.restore_s = None
        self.t_submit = time.perf_counter()
        self.t_admit = self.t_pf_start = self.t_ready = self.t_bound = self.t_first = self.t_done = None
        self.chunk = 4096

    @property
    def passes_left(self) -> int:
        return -(-(self.n - self.pf_pos) // self.chunk)


class Scheduler:
    def __init__(self, cfg: ServeConfig, engine, eos_id: Optional[int] = None, on_done: Optional[Callable] = None):
        self.cfg, self.engine, self.eos_id, self.on_done = cfg, engine, eos_id, on_done
        self.policy = pol.make(cfg.policy, cfg.policy_k, cfg.max_wait_s, cfg.prefill_cap)
        self.queue = cfg.queue  # the prefill queue's order (set_policy(queue=) changes it while serving)
        # The wait in force (set_policy(max_wait_s=) changes it with the policy's): a request that has waited this
        # long for room in the store has nothing admitted past it (_admit), and one that has waited this long in the
        # prefill queue goes before every younger one (_pick_prefill)
        self.max_wait_s = float(cfg.max_wait_s)
        assert (engine.rows, engine.chunk) == (cfg.rows, cfg.chunk), (engine.rows, engine.chunk, cfg.rows, cfg.chunk)
        # an engine on the device says how many frames its pool has and how long a conversation may be (its key
        # store and workbench); the emulated one takes the configuration's
        self.max_context = min(cfg.max_context, getattr(engine, "max_context", cfg.max_context))
        pool_frames = getattr(engine, "pool_frames", None)
        # the host tier: frames of host memory behind the pool that the engine pushes evicted conversations to
        # (store.KvStore(host_frames=)); 0: an eviction drops the rows
        self.host_frames = int(getattr(engine, "host_frames", 0) or 0)
        assert not self.host_frames or (hasattr(engine, "host_push") and hasattr(engine, "host_pull")), engine
        # the disk tier behind it: frames host threads spill parked conversations to and load them back from
        # (store.KvStore(disk_frames=)); its jobs are handed to the engine by _tier_io
        self.disk_frames = int(getattr(engine, "disk_frames", 0) or 0)
        assert not self.disk_frames or (
            self.host_frames and hasattr(engine, "disk_start") and hasattr(engine, "disk_poll")
        ), engine
        self._tickets: dict = {}  # ticket -> job id
        self._ticket_of: dict = {}  # job id -> ticket
        # where a prefill may restart: the engine's grid (a continued conversation re-does keep % grid tokens)
        self.grid = int(getattr(engine, "grid", 0) or cfg.chunk)
        tiers = dict(
            host_frames=self.host_frames,
            disk_frames=self.disk_frames,
            host_low_frames=int(cfg.host_low_tokens) // FRAME_TOKENS or None,
            disk_jobs=cfg.disk_jobs,
            retain=cfg.host_retain,
            # (an engine that can compare a freed pool frame with the host frame that keeps its rows: a content model)
            on_clean=getattr(engine, "host_same", None),
            clean_frames=int(cfg.pool_clean_tokens) // FRAME_TOKENS,
            disk_retain=cfg.disk_retain,
        )
        if pool_frames is None:
            # what a row's table can address (an engine with verify blocks: frames with the draft layer's slot)
            drafts = hasattr(engine, "decode_blocks") and getattr(engine, "max_block", 1) > 1
            budget = min(cfg.kv_tokens, max_pool_frames(drafts) * FRAME_TOKENS)
            self.store = KvStore.for_budget(budget, rows=cfg.rows, on_evict=self._evicted, grid=self.grid, **tiers)
        else:
            self.store = KvStore(int(pool_frames), rows=cfg.rows, on_evict=self._evicted, grid=self.grid, **tiers)
        self.index = ChainIndex(cfg.chunk)
        self.prompts = {}  # key -> ids of the prompt whose rows are valid in the pool
        self.salts = {}  # key -> the salt seed of the prompt registered for it (beside the index's chain)
        self._keys = 0
        self._incoming = deque()
        self._wake = threading.Event()
        self._stop = False
        self.wait_kv = deque()
        self.restoring = []  # admitted requests whose pull is not done (state "restore")
        self.pfq = []
        self.ready = deque()
        self.rows = [None] * cfg.rows
        self.bench = None  # the request whose rows are in the workbench
        self._tables_written = self.store.table_version
        self._admit_seq = 0
        self._kv_dirty = True
        self._changes_seen = self.store.changes  # (_kv_pending: the store's changes the last admission saw)
        # (_kv_pending: the earliest time a request the last admission tried runs out of patience; None: none can)
        self._patience_at = None
        self._decode_since_prefill = 0
        self._prefill_since_decode = 0
        # tier moves: device seconds of them before a decode pass (a prefill pass) while a row was bound, per pass
        # that had any; per restored request, its grant to its place in the prefill queue or among the ready ones
        self.tier_stall = Hist(STALL_MS)
        self.tier_stall_prefill = Hist(STALL_MS)
        self.restore_hist = Hist(RESTORE_MS)
        self._tier_ran = False
        # the working set at the grain of conversations: per returning conversation, the seconds since its last
        # request ended, by the tier it was found in (RETURN_TIERS); _ended: key -> when its last request ended
        self.return_gap = {tier: Hist(RETURN_GAP_S) for tier in ("pool", "host", "disk", "lost")}
        self._ended = {}
        # a file (line buffered) or None: one line BEFORE every device call of a prefill pass, so that after a device
        # timeout the last line names the call that did not come back (the server opens <out>/prefill_passes.log)
        self.pass_log = None
        self._passes_since_tables = 0
        self.t_start = time.perf_counter()
        self.fatal = None
        # verify blocks: an engine that has them (max_block > 1, decode_blocks, pass_cost) and a configuration that
        # asks for them; the marginal commits of a block's 2nd, 3rd, 4th row for the layout's rule
        self.block_max = min(cfg.block_max, getattr(engine, "max_block", 1)) if hasattr(engine, "decode_blocks") else 1
        self._block_max_next = None  # set_block_max: applied by the loop before its next decode pass
        self._clear_asked = False  # clear_store: applied by the loop when nothing is being served
        # The work area's books (an engine on the device: BoardEngine.work_area; the host's allocator books, no device
        # program): the last answer, shown by stats() as "work_area". Read again only when asked (ask_work_area), by
        # the loop between two device calls; the build's answer until then.
        self._work_area_asked = False
        self.work_area = getattr(engine, "work_area_built", None)
        self._policy_next = None  # set_policy: applied by the loop before its next choice
        self._grid_next = None  # set_grid: applied by the loop with the clear of the store it asks for
        hist = cfg.hist()  # (the rule's gains: of the histogram the configuration names or gives)
        # (one a draft of the histogram's blocks, padded with 0 to the deepest block the engine can have: 3 for the
        # MTP form's histograms, 6 for the DFly2 drafter's)
        self._accept_ge = gains(hist, max(3, getattr(engine, "max_block", 1) - 1))
        # The DFly2 drafter (an engine with ``drafts_on_device``; tt-metal#68939, spec 3.7): the pass makes a block's
        # drafts, a block carries none, and its rows behind the first are DRAFT rows. A request's block may be wider
        # than one row only while its conversation's draft state is valid (R3): it ran in the immediately preceding
        # decode pass whose results were used; its source row there (``Block.src``) is that pass's first row of it +
        # the drafts accepted. _sources: request.rid -> that row (the serial, not id(): a finished request's address is
        # reused by a later Request, which must not inherit the row), rewritten by every decode pass whose results are
        # used (a prefill pass, a copy, a tier move leave it), emptied by a pass that ran for nobody (drop_flight).
        self._dfly = getattr(engine, "drafts_on_device", False) is True
        self._sources = {}
        self._rotate = 0
        # Rows for the short answers when the pass is crowded (_park; policy.park_rows): (K, the limit of a short
        # answer, the longest stretch without a row in seconds); K 0: off. set_park changes it while serving.
        self.park = (int(cfg.park_rows), int(cfg.park_short), float(cfg.park_max_s))
        self._park_next = None  # set_park: applied by the loop before its next choice
        self._parked = 0  # requests parked now
        # An engine that walks the blocks on the device (BoardEngine.walk; fused/model/walk.py): _decode_pass_walk
        # in place of _decode_pass, a decode pass queued ahead of this loop (engine.in_flight). _walk_why: why the
        # last decode pass did not queue the next one ahead (None: it did)
        self._walk = getattr(engine, "walk", False) is True
        self._walk_why = "first"
        # A host that steps this loop (``turn``) and holds what arrives BETWEEN two turns in a queue of its own (the
        # vLLM adapter: the engine reads its input queue between two steps): a function that says whether something
        # waits there. _walk_still asks it, as it asks for ``_incoming``: no pass is queued ahead past it.
        self.pending = None
        # a decode pass by (conversations decoding, rows in use): passes, the engine's seconds, committed tokens
        self.joint = {}
        self.c = {  # counters
            "submitted": 0, "admitted": 0, "done": 0, "cancelled": 0, "rejected": 0, "tokens": 0, "prompt_tokens": 0,
            "prefill_tokens": 0, "prefill_passes": 0, "decode_passes": 0, "rows_served": 0, "table_writes": 0,
            "swaps": 0, "forks": 0, "new": 0, "continued": 0, "after_eviction": 0, "kv_waits": 0, "rebinds": 0,
            "idle_s": 0.0, "draft_rows": 0, "drafts_accepted": 0, "layouts": 0, "stale_rows": 0,
            "parks": 0, "park_changes": 0, "parked_s": 0.0, "kv_passed": 0, "prefill_aged": 0, "load_waits": 0,
            "fork_waits": 0, "fork_missed": 0, "patience_out": 0,
        }  # fmt: skip
        self.thread = threading.Thread(target=self._run, name="device-owner", daemon=True)
        if self.disk_frames and hasattr(engine, "disk_notify"):
            # (the end of a disk job wakes the loop; through self, because the vLLM adapter replaces _wake later)
            engine.disk_notify(lambda: self._wake.set())

    # ---- other threads -------------------------------------------------------------------------------------------
    def start(self) -> None:
        self.thread.start()

    def run_here(self) -> None:
        """The loop in the CALLING thread (the one that built the engine and owns the device) until ``request_stop``;
        requests still in flight are then ended with an error."""
        self.thread = threading.current_thread()
        self._run()
        for req in list(self._incoming) + list(self.wait_kv) + list(self.restoring) + list(self.pfq) + list(self.ready) + [r for r in self.rows if r is not None]:
            req.emit(None, "error: the server is stopping")

    def request_stop(self) -> None:
        self._stop = True
        self._wake.set()

    def stop(self) -> None:
        self._stop = True
        self._wake.set()
        self.thread.join(timeout=30)
        for req in list(self._incoming) + list(self.wait_kv) + list(self.restoring) + list(self.pfq) + list(self.ready) + [r for r in self.rows if r is not None]:
            req.emit(None, "error: the server is stopping")  # so that no HTTP handler waits for ever

    def submit(self, req: Request) -> None:
        if self.fatal is not None or self._stop:  # nobody would take it: answer now
            req.emit(None, "error: the device loop has ended")
            return
        req.chunk = self.cfg.chunk
        self._incoming.append(req)
        self._wake.set()

    def cancel(self, req: Request) -> None:
        req.cancelled = True
        self._wake.set()

    def stats(self) -> dict:
        now = time.perf_counter()
        e = self.engine
        wall = now - self.t_start
        busy = sum(e.busy_s.values())
        out = dict(self.c)
        out.update(
            wall_s=wall, engine_s=dict(e.busy_s), engine_count=dict(e.count), frames_copied=e.frames_copied,
            engine_late_s=getattr(e, "late_s", 0.0),
            loop_s=wall - busy - self.c["idle_s"], waiting_kv=len(self.wait_kv), waiting_prefill=len(self.pfq),
            waiting_restore=len(self.restoring), tier_jobs=len(self.store.device_jobs()),
            tier_stall_ms=self.tier_stall.describe(), tier_stall_prefill_ms=self.tier_stall_prefill.describe(),
            restore_ms=self.restore_hist.describe(),
            tiers=self._tier_stats(),
            waiting_row=len(self.ready), rows_bound=sum(r is not None for r in self.rows),
            prefill_grid=self.grid,
            kv_used_tokens=self.store.used_tokens, kv_capacity_tokens=self.store.capacity_tokens,
            host_used_tokens=self.store.host_used_tokens, host_capacity_tokens=self.store.host_capacity_tokens,
            host_conversations=self.store.host_conversations,
            disk_used_tokens=self.store.disk_used_tokens, disk_capacity_tokens=self.store.disk_capacity_tokens,
            disk_conversations=self.store.disk_conversations, disk_jobs=len(self._tickets),
            disk_state="none" if self.store.disk is None else "on" if self.store.disk_off is None else f"off: {self.store.disk_off}",
            kv_conversations=sum(1 for c in self.store.conversations.values() if c.frames),
            store=vars(self.store.stats).copy(), policy=self.policy.describe(), queue=self.queue,
            block_max=self.block_max, rows_in_passes=getattr(e, "rows_in_passes", None),
            drafts_on_device=self._dfly, dfly2=bool(self.cfg.dfly2),
            blocks_by_rows={str(k): v for k, v in sorted(getattr(e, "block_rows", {}).items())},
            blocks_drafts_accepted={f"{k}:{a}": v for (k, a), v in sorted(getattr(e, "accepted", {}).items())},
            # "<conversations>x<rows in use>": [decode passes, the engine's seconds in them, tokens they committed]
            passes_by_users_rows={f"{u}x{r}": [v[0], round(v[1], 4), v[2]] for (u, r), v in sorted(self.joint.items())},
            # park: the rule in force; parks: stretches without a row so far; park_changes: passes at which the set
            # of parked requests changed (a table write each); parked_s: seconds without a row, the open stretches too
            park=dict(rows=self.park[0], short=self.park[1], max_s=self.park[2]), parked_now=self._parked,
        )  # fmt: skip
        for since in [r.park_since for r in list(self.rows) if r is not None and r.parked]:
            out["parked_s"] += now - since if since is not None else 0.0
        if self._walk:  # (the walk on the device: the engine's counters beside the loop's walk_* ones above)
            out["walk"] = e.walk_stats()
        if self.work_area is not None:  # (the cached answer: nothing is read here)
            out["work_area"] = dict(self.work_area, pending=self._work_area_asked)
        if getattr(e, "clock", None) is not None:
            out["pass_clock"] = e.clock.snapshot()
        if getattr(e, "probes", None):
            out["pass_probes"] = e.probe_summary()
        return out

    def _tier_stats(self) -> dict:
        """stats()["tiers"]: the host and disk tiers' books, the moves between the pool and the host tier, the
        histograms of the stalls they cost and of the restores, the return gaps, and the waits for a tier
        (tier_stats.py makes /metrics lines and a run's paragraph from it)."""
        st, s, e = self.store, self.store.stats, self.engine
        jobs = st.device_jobs()
        disk_io = e.disk_stats() if self.disk_frames and hasattr(e, "disk_stats") else {}
        in_pool = [c for c in st.conversations.values() if c.frames and c.job is None]
        return dict(
            host=dict(
                capacity_tokens=st.host_capacity_tokens, used_tokens=st.host_used_tokens,
                conversations=st.host_conversations,
                # (positions of conversations in the pool that the host tier also holds: their clean prefixes)
                clean_prefix_tokens=sum(c.host_cached for c in in_pool),
                overflow=s.host_overflow, overflow_tokens=s.host_overflow_tokens,
            ),
            disk=dict(
                capacity_tokens=st.disk_capacity_tokens, used_tokens=st.disk_used_tokens,
                conversations=st.disk_conversations,
                state="none" if st.disk is None else "on" if st.disk_off is None else f"off: {st.disk_off}",
                jobs=len(self._tickets),
                mode=disk_io.get("mode", "none" if st.disk is None else "emulated"),
                bytes_written=disk_io.get("bytes_written", 0), bytes_read=disk_io.get("bytes_read", 0),
                aborted=s.disk_spills_aborted, full=s.disk_full,
            ),
            moves=dict(
                pushed_frames=self.c.get("host_pushed_frames", 0), pulled_frames=self.c.get("host_pulled_frames", 0),
                push_s=self.c.get("host_push_s", 0.0), pull_s=self.c.get("host_pull_s", 0.0),
                jobs_queued=len(jobs), jobs_urgent=sum(1 for j in jobs if j.urgent),
                aborted=s.host_restores_aborted + s.host_pushes_aborted,
                walk_host_move=self.c.get("walk_host_move", 0),
            ),
            tier_stall_ms=self.tier_stall.describe(), tier_stall_prefill_ms=self.tier_stall_prefill.describe(),
            restore_ms=self.restore_hist.describe(),
            return_gap_s={tier: h.describe() for tier, h in self.return_gap.items()},
            # tier: reserve calls that waited for a spill (H1) or for their victims' pushes; io: begin calls that
            # waited for a load; patience: requests that ran out of patience (H3) and were tried without it
            waits=dict(tier=s.tier_waits + s.push_waits, push=s.push_waits, io=s.io_waits, patience=self.c["patience_out"]),
        )  # fmt: skip

    # ---- the device thread ---------------------------------------------------------------------------------------
    def _run(self) -> None:
        try:
            self._loop()
        except BaseException:  # nothing else owns the device: say so and fail what is in flight
            import traceback

            self.fatal = traceback.format_exc()
            print(self.fatal, flush=True)
            for req in list(self.wait_kv) + list(self.restoring) + list(self.pfq) + list(self.ready) + [r for r in self.rows if r is not None]:
                req.emit(None, "error: the device thread stopped")

    def set_policy(self, name: str, k: Optional[int] = None, max_wait_s: Optional[float] = None, queue: Optional[str] = None) -> None:
        """From any thread: how the loop chooses between a prefill pass and a decode pass, from its next choice on
        (policy.make's names; k and max_wait_s default to the configuration's); queue: the prefill queue's order
        (fifo | srpt | sjf; None: as it is)."""
        if queue is not None:
            assert queue in ("fifo", "srpt", "sjf"), queue
            self.queue = str(queue)
        self._policy_next = (str(name), self.cfg.policy_k if k is None else int(k),
                             self.cfg.max_wait_s if max_wait_s is None else float(max_wait_s))  # fmt: skip
        self._wake.set()

    def set_park(self, rows: int, short: Optional[int] = None, max_s: Optional[float] = None) -> None:
        """From any thread: rows for the short answers when the pass is crowded (policy.park_rows), from the loop's
        next decode pass on: at most ``rows`` requests have a row while an answer of at most ``short`` tokens decodes
        (0: off: whoever is parked returns in that pass); short and max_s default to what is in force."""
        k, s, cap = self.park
        self._park_next = (max(0, int(rows)), s if short is None else int(short), cap if max_s is None else float(max_s))
        self._wake.set()

    def ask_work_area(self) -> None:
        """From any thread: the engine's work-area books read again by the loop at its next iteration that is not
        inside a walk (between two device calls, in the device's thread); stats()["work_area"] then holds the new
        answer ("pending": true until it does). Nothing is read unless this is called."""
        if getattr(self.engine, "work_area", None) is not None:
            self._work_area_asked = True
            self._wake.set()

    def _apply_work_area(self) -> None:
        self._work_area_asked = False
        try:
            self.work_area = self.engine.work_area("asked")
        except Exception as error:  # (a report: never the reason the loop ends)
            self.work_area = {"when": "asked", "time": time.time(), "error": repr(error)[:300]}

    def clear_store(self) -> None:
        """From any thread: forget every stored conversation as soon as no request is being served (a second
        measurement in the same process starts as the first did: nothing cached, nothing known)."""
        self._clear_asked = True
        self._wake.set()

    def set_grid(self, grid: int) -> None:
        """From any thread: prefill passes restart on ``grid`` (a divisor of the chunk on the 32-row tile; 512 is
        equal in every bit to the period on the device, kv_store / PrefillDecodeModel(prefill_grid=)) from the next
        clear of the store on, which this asks for: the store is cleared as soon as no request is being served, and
        the grid changes with it (stored conversations were planned on the old grid). ``stats()["prefill_grid"]``
        shows the grid in force."""
        grid = int(grid)
        if not (grid >= 32 and grid % 32 == 0 and self.cfg.chunk % grid == 0):
            raise ValueError(f"prefill grid {grid}: a divisor of {self.cfg.chunk} that is a multiple of 32")
        self._grid_next = grid
        self.clear_store()

    def _apply_clear(self) -> None:
        if any(r is not None for r in self.rows) or self.pfq or self.ready or self.wait_kv or self.restoring:
            return  # (requests in flight: when they are done)
        if self.bench is not None:
            return
        if self._tickets:
            return  # (disk jobs in flight: when they have ended)
        for conv in list(self.store.conversations.values()):
            if conv.pins or conv.row is not None:
                return
        for key in list(self.store.conversations):
            self.store.evict(key)
            self.store.forget(key)
        self.index = ChainIndex(self.cfg.chunk)
        self.prompts = {}
        self._ended = {}
        self.salts = {}
        self._clear_asked = False
        self._kv_dirty = True
        if self._grid_next is not None:  # (set_grid: with the store empty; the engine first: its own check)
            grid, self._grid_next = self._grid_next, None
            if hasattr(self.engine, "set_grid"):
                self.engine.set_grid(grid)
            self.store.set_grid(grid)
            self.grid = grid
        self.c["store_clears"] = self.c.get("store_clears", 0) + 1

    def _loop(self) -> None:
        while not self._stop:
            self._wake.clear()
            if self._turn() == pol.IDLE:
                t0 = time.perf_counter()
                # (disk jobs in flight or queued: their end is looked for every 5 ms, or at once with disk_notify)
                self._wake.wait(timeout=0.005 if self._tickets or self.store.take_io() else 0.5)
                self.c["idle_s"] += time.perf_counter() - t0
        self._rest()

    def _tier_io(self) -> None:
        """The disk tier's jobs, no device call: finished tickets into the books, new spills planned, queued jobs
        started, aborts passed on. Called from _turn only (an exception of disk_start is a books error: it ends
        the loop, it is not one request's error), and a job is marked running only once disk_start returned."""
        if not self.disk_frames:
            return
        for ticket, error in self.engine.disk_poll():
            job_id = self._tickets.pop(ticket)
            self._ticket_of.pop(job_id, None)
            self.store.io_done(job_id, error)
        self.store.plan_spills()
        for job in self.store.take_io():
            ticket = self.engine.disk_start(job.kind, job.pairs)
            self.store.io_started(job)
            self._tickets[ticket], self._ticket_of[job.id] = job.id, ticket
        for job_id in self.store.take_aborted():
            if job_id in self._ticket_of and hasattr(self.engine, "disk_abort"):
                self.engine.disk_abort(self._ticket_of[job_id])

    def _kv_pending(self) -> bool:
        """May a request waiting for room fit now? Something arrived or ended (_kv_dirty), the store changed since
        the last admission (frames given back, a job ended), or a request the last admission tried and refused a
        wait for a tier while patient has waited tier_patience_s for it (H3: it is tried once more, without). Only
        requests the last admission reached count (_patience_at): one behind a held line is not tried again, so its
        clock must not keep this True turn after turn."""
        if self._kv_dirty or self.store.changes != self._changes_seen:
            return True
        return self._patience_at is not None and time.perf_counter() >= self._patience_at

    def _turn(self) -> str:
        """One iteration of the loop: what arrived, the orders of other threads, the admission, the policy's choice
        and AT MOST ONE pass on the device. Returns what it ran (policy.PREFILL / DECODE; IDLE: nothing to run)."""
        self._take_incoming()
        self._tier_io()
        if self._walk and self.engine.in_flight:
            # (a decode pass is queued ahead of this loop: it is the next device call, as it is. Cancels, the
            # admission (a copy inside the pool is a device call), a clear and the policy wait one iteration)
            self._decode_pass_walk()
            return pol.DECODE
        if self._clear_asked:
            self._apply_clear()
        if self._work_area_asked:
            self._apply_work_area()
        if self._policy_next is not None:
            asked, self._policy_next = self._policy_next, None
            self.policy = pol.make(*asked, self.cfg.prefill_cap)
            self.max_wait_s = float(asked[2])
            self._decode_since_prefill = 0
        if self._park_next is not None:
            self.park, self._park_next = self._park_next, None
        self._drop_cancelled()
        self._admit()
        self._tier_io()
        if not self.wait_kv:  # (nobody waits for room: the evictions' pushes in flight become write-behind)
            self.store.relax()
        # (write-behind: the next idle conversation from the least recently used made clean in the host tier, by a
        # push that runs only in the "other jobs" budget of _tier_budget)
        self.store.plan_writeback()
        restoring = len(self.restoring)
        self._restored()
        view = self._view()
        what = self.policy.choose(view)
        bound = any(r is not None for r in self.rows)
        spent = self._tier_step(*self._tier_budget(what))
        if spent and bound:
            if what == pol.DECODE:
                self.tier_stall.add(1e3 * spent)
            elif what == pol.PREFILL:
                self.tier_stall_prefill.add(1e3 * spent)
        # (a pull that ended in this slice: its request into the prefill queue or among the ready ones before the
        # pass, which binds it if it is a decode pass)
        self._restored()
        if what == pol.PREFILL:
            self._prefill_pass()
        elif what == pol.DECODE:
            if self._walk:
                self._decode_pass_walk()
            else:
                self._decode_pass()
        elif self._tier_ran or len(self.restoring) != restoring:
            return pol.TIER  # (no pass, but the tiers moved: the loop goes on without its idle wait)
        return what

    def _tier_budget(self, what: str) -> tuple:
        """(device seconds for urgent jobs, device seconds for the others) before the pass ``what``. None: no limit.
        The second is a bound on all moves of the turn (urgent ones included): the others run only in what the
        urgent ones left of it.
          host_slice_s <= 0:          urgent: whole; others: whole when nothing runs (IDLE), else none
          a row bound, DECODE:        host_slice_s; others: with the walk what is left of it, without none
          a row bound, PREFILL:       host_slice_prefill_s; others: what is left of it
          no row bound:               host_slice_idle_s (the urgent work is needed before anyone's first token);
                                      others: none while any request waits (line, restore, prefill, ready), else
                                      host_slice_prefill_s"""
        cfg = self.cfg
        if cfg.host_slice_s <= 0:
            return None, (None if what == pol.IDLE else 0.0)
        if any(r is not None for r in self.rows):
            if what == pol.PREFILL:
                return cfg.host_slice_prefill_s, cfg.host_slice_prefill_s
            return cfg.host_slice_s, (cfg.host_slice_s if self._walk else 0.0)
        waiting = self.wait_kv or self.restoring or self.pfq or self.ready
        return cfg.host_slice_idle_s, (0.0 if waiting else cfg.host_slice_prefill_s)

    def _tier_step(self, urgent_s, other_s) -> float:
        """Slices of the store's queued pushes and pulls within the budgets (``_tier_budget``), urgent jobs first.
        A slice is the most whole frames whose estimated cost (``engine.host_cost``, else ``cfg.host_cost``) fits
        what is left of the budget; an urgent job advances by one frame a turn at least. Returns the device seconds
        spent (the engine's busy_s["host"] around each call; an engine that reports none, as an emulated one with
        every latency at zero: the estimate)."""
        self._tier_ran = False
        if not self.host_frames:
            return 0.0
        jobs = self.store.device_jobs()
        if not jobs:
            return 0.0
        e = self.engine
        cost = getattr(e, "host_cost", None) or self.cfg.host_cost
        spent = 0.0
        for job in jobs:
            limit = urgent_s if job.urgent else other_s
            pull = job.kind == "pull"
            rest = len(job.pairs) - job.done
            if limit is None:
                n = rest
            else:
                n = 0
                while n < rest and spent + cost(n + 1, pull) <= limit:
                    n += 1
                if n == 0 and job.urgent and not self._tier_ran:
                    n = 1
            if n == 0:
                continue
            pairs = job.pairs[job.done : job.done + n]
            before = e.busy_s.get("host", 0.0)
            if pull:
                e.host_pull(pairs)
            else:
                e.host_push(pairs)
            took = e.busy_s.get("host", 0.0) - before
            took = took if took > 0 else cost(n, pull)
            spent += took
            self._tier_ran = True
            self.store.job_progress(job, n)
            name = "host_pulled_frames" if pull else "host_pushed_frames"
            self.c[name] = self.c.get(name, 0) + n
            name = "host_pull_s" if pull else "host_push_s"
            self.c[name] = self.c.get(name, 0.0) + took
            self.c["host_slices"] = self.c.get("host_slices", 0) + 1
        return spent

    def _restored(self) -> None:
        """Requests whose pull is done leave ``restoring`` for the prefill queue or the ready ones."""
        if not self.restoring:
            return
        now = time.perf_counter()
        for req in [r for r in self.restoring if r.job.state == "done"]:
            self.restoring.remove(req)
            req.restore_s = now - req.t_grant
            self.restore_hist.add(1e3 * req.restore_s)
            self._enqueue(req)

    def _rest(self) -> None:
        if self._walk and self.engine.in_flight:  # (stopped with a pass queued ahead: the device at rest before the close)
            self.c["walk_dropped"] = self.c.get("walk_dropped", 0) + 1
            self.engine.drop_flight()

    # ---- the loop driven from outside (a host that owns the thread of the device and steps it: the vLLM adapter) ----
    def turn(self) -> str:
        """``_turn`` for a caller that IS the device's thread and has no ``start`` / ``run_here`` loop of this class
        running: one iteration, at most one device pass. The caller calls it again at once unless it returns
        policy.IDLE (then: when it has submitted or cancelled something, or after a short wait). An exception of
        the pass ends the requests in flight with an error, as the loop's thread does, and is raised to the caller."""
        if self.fatal is not None:
            return pol.IDLE
        self.thread = threading.current_thread()
        self._wake.clear()
        try:
            return self._turn()
        except BaseException:
            import traceback

            self.fatal = traceback.format_exc()
            print(self.fatal, flush=True)
            for req in list(self.wait_kv) + list(self.restoring) + list(self.pfq) + list(self.ready) + [r for r in self.rows if r is not None]:
                req.emit(None, "error: the device thread stopped")
            raise

    def rest(self) -> None:
        """The outside driver's end: no pass stays queued ahead (the walk), the requests in flight end with an error."""
        self._stop = True
        if self.fatal is None:
            self._rest()
        for req in list(self._incoming) + list(self.wait_kv) + list(self.restoring) + list(self.pfq) + list(self.ready) + [r for r in self.rows if r is not None]:
            req.emit(None, "error: the server is stopping")

    def _view(self) -> pol.View:
        # (a parked request is bound: it counts as a row that decodes, in rows_active and in ``decoding``. It is in
        # decode and has its row again in the first decode pass behind the short answers it waits for, so the loop
        # never idles and never runs prefill-only beside it, and the cap on consecutive prefill passes holds for it)
        now = time.perf_counter()
        bound = sum(r is not None for r in self.rows)
        want = bound + len(self.ready)
        active = min(self.cfg.rows, want)
        return pol.View(
            prefill_waiting=len(self.pfq),
            oldest_wait_s=max((now - q.t_admit for q in self.pfq), default=0.0),
            rows_active=active,
            rows_free=self.cfg.rows - active,
            ready=want - active,
            decode_since_prefill=self._decode_since_prefill,
            next_prefill_passes=self._pick_prefill(now).passes_left if self.pfq else 0,
            prefill_since_decode=self._prefill_since_decode,
            unbound=min(len(self.ready), self.cfg.rows - bound),
            decoding=tuple((r.max_new, r.generated) for r in self.rows if r is not None),
        )

    def _take_incoming(self) -> None:
        while self._incoming:
            req = self._incoming.popleft()
            self.c["submitted"] += 1
            if req.n < 1 or req.max_new < 1 or req.n + req.max_new > self.max_context:
                self.c["rejected"] += 1
                req.state = "done"
                req.emit(None, f"error: prompt {req.n} + max_tokens {req.max_new} is not within 1..{self.max_context}")
                continue
            req.state = "kv"
            self.wait_kv.append(req)
            self._kv_dirty = True

    def _drop_cancelled(self) -> None:
        for req in [q for q in self.wait_kv if q.cancelled]:
            self.wait_kv.remove(req)
            self.store.unwant(req.rid)
            self._finish(req, "cancelled", cached=None)
        for req in [q for q in self.restoring if q.cancelled]:
            self.restoring.remove(req)
            if req.job.state != "done":  # (A1: its rows stay in the host tier, the conversation as it was)
                self.store.abort(req.key)
                if req.popped_prompt is not None:
                    self.prompts[req.key] = req.popped_prompt
                if req.kind == "fork":  # (a fork's destination holds nothing now: forgotten, as a failed new one)
                    self.store.forget(req.key)
                self._finish(req, "cancelled", cached=None, end=False)
            else:
                self._finish(req, "cancelled", cached=req.shared)  # (as from the prefill queue)
        for req in [q for q in self.pfq if q.cancelled]:
            self.pfq.remove(req)
            if self.bench is req:
                self.bench = None
            self._finish(req, "cancelled", cached=req.shared)  # the pool still holds what was shared
        for req in [q for q in self.ready if q.cancelled]:
            self.ready.remove(req)
            self._finish(req, "cancelled", cached=req.n)
        for row, req in enumerate(self.rows):
            if req is not None and req.cancelled:
                self._unbind(row)
                self._finish(req, "cancelled", cached=req.n)

    # ---- admission -----------------------------------------------------------------------------------------------
    def _evicted(self, conv) -> None:
        self.prompts.pop(conv.key, None)  # the chain stays in the index: a later prompt is counted as prefilled again

    def _resolve(self, req: Request):
        """Which conversation of the store the request continues. Returns False when it has to wait for room (also
        while its victims' pushes run: the store's two-phase eviction), "tier" when it waits for a job of its
        conversation (a load; a fork's source being pulled back: it does not hold the line). No device call: the
        tier moves the books queue run in slices between passes (_tier_step)."""
        return self._resolve_books(req)

    def _resolve_books(self, req: Request):
        # (the conversation a waiting request wants is kept in the host and disk tiers: store.want; a request with
        # patience may wait for a tier, one without takes the lossy way: store H3)
        self.store.unwant(req.rid)
        now = time.perf_counter()
        patient = req.t_tier is None or now - req.t_tier < self.cfg.tier_patience_s
        if not patient and not req.patience_out:  # (H3: tried once more without patience; counted once a request)
            req.patience_out = True
            self.c["patience_out"] += 1
        req.patience_bound = False
        if req.chain is None:
            req.chain = block_chain(req.ids, self.cfg.chunk, seed=req.salt)
        key, shared, stored_blocks = self.index.match_chain(req.chain)
        if key is not None and self.salts.get(key, b"") != req.salt:
            # (the salt seeds the chain, so this is never met short of a digest collision: a stored conversation is
            # continued or forked, and its prompt confirmed token by token, only under the salt it was stored with)
            key, shared, stored_blocks = None, 0, 0
        conv = self.store.conversation(key) if key is not None else None
        total = req.n + req.max_new
        if conv is not None and conv.pins == 0 and conv.row is None and shared // self.cfg.chunk >= stored_blocks:
            # the next turn of a stored conversation (or of one an eviction dropped: the store counts the re-prefill)
            if not req.returned:  # (the working set: how long it was away, and in which tier it was found)
                req.returned = True
                ended = self._ended.get(key)
                if ended is not None:
                    self.return_gap[RETURN_TIERS[self.store.state(key)]].add(now - ended)
            known = self.prompts.get(key)
            exact = common_prefix(known, req.ids) if known is not None else shared
            grant = self.store.begin(key, total, shared_prefix=exact, patient=patient)
            if grant is None:
                self._tier_clock(req, patient, now)
                self.store.want(key, req.rid)
                return "tier" if self.store.pending(key) is not None else False
            req.kind = "evicted" if grant.reprefill else "continue"
            req.key, req.shared, req.restart = key, grant.keep, grant.restart
            req.job = grant.job
            req.popped_prompt = self.prompts.pop(key, None)
            return True
        self._keys += 1
        new_key = self._keys
        if conv is not None and self.store.cached(key) >= self.cfg.chunk and shared >= self.cfg.chunk:
            # shares a start with a conversation that goes on, is in flight, or is in the host or disk tier: copy the
            # shared frames (inside the pool, or by a pull from the source's host frames: grant.job). The store
            # protects the source itself, and reserves the whole request at the fork (begin then takes no frame)
            pairs = self.store.fork(key, new_key, shared, total=total, patient=patient)
            if pairs is None:
                self._tier_clock(req, patient, now)
                self._keys -= 1
                self.store.want(key, req.rid)
                pending = self.store.pending(key)
                if self.store.refused in ("pull", "load", "host") and not req.fork_waited:
                    req.fork_waited = True
                    self.c["fork_waits"] += 1
                return "tier" if pending is not None else False
            grant = self.store.begin(new_key, total, patient=patient)
            assert grant is not None, f"fork {new_key}: begin after a fork that reserved the request"
            if pairs:  # (into free frames: a frame a push still reads is its victim's until the push is done)
                self.engine.copy_pool(pairs)
            req.job = grant.job  # (a fork from the host tier: its pull, followed in state restore)
            req.kind = "fork"
        else:
            if key is not None and shared >= self.cfg.chunk and not req.fork_missed:
                req.fork_missed = True  # (it shares a start with a known conversation whose rows are in no tier)
                self.c["fork_missed"] += 1
            grant = self.store.begin(new_key, total, shared_prefix=0, patient=patient)
            if grant is None:
                self._tier_clock(req, patient, now)
                if new_key in self.store.conversations:
                    self.store.forget(new_key)
                self._keys -= 1
                return False
            req.kind = "new"
        req.key, req.shared, req.restart = new_key, grant.keep, grant.restart
        return True

    def _tier_clock(self, req: Request, patient: bool, now: float) -> None:
        """H3's clock after the store refused the request (store.refused says why): a refusal for pool room ends a
        tier wait (the clock stops); any other starts one if none runs. patience_bound: patience is what ends this
        wait ("tier": a spill for host room, H1; "host": a load waits for host room); a load queued or in flight
        ends by itself."""
        why = self.store.refused
        if why is None or why == "room":
            req.t_tier, req.patience_bound = None, False
            return
        if req.t_tier is None:
            req.t_tier = now
        req.patience_bound = patient and why in ("tier", "host")

    def _admit(self) -> None:
        """Room in the store for the waiting requests, in the order they arrived. A request that does not fit now
        (``_resolve``: nothing is evicted for it and nothing changes) stays where it is in the line and the requests
        behind it are tried, so a small request does not wait behind a large one. Not for ever: once a waiting
        request has waited ``max_wait_s`` since it was submitted nothing is admitted past it, and the frames that
        the requests in flight give back are its own."""
        if not self._kv_pending():
            return
        now = time.perf_counter()
        waiting = False  # a request ahead in the line does not fit now
        patience_at = None  # (_kv_pending: the earliest end of patience among the requests tried here)
        line = list(self.wait_kv)
        for i, req in enumerate(line):
            try:
                ok = self._resolve(req)
            except ValueError as e:  # more frames than the pool or a row's table has
                self.wait_kv.remove(req)
                self.store.unwant(req.rid)
                self.c["rejected"] += 1
                req.state = "done"
                req.emit(None, f"error: {e}")
                continue
            if ok is not True and req.patience_bound:
                end = req.t_tier + self.cfg.tier_patience_s
                patience_at = end if patience_at is None else min(patience_at, end)
            if ok == "tier":  # (its conversation is being loaded: it waits without holding the line)
                if not req.load_waited:
                    req.load_waited = True
                    self.c["load_waits"] += 1
                continue
            if ok is False:
                if not waiting:
                    self.c["kv_waits"] += 1
                waiting = True
                if now - req.t_submit >= self.max_wait_s:
                    # (nothing behind it is tried: those wait for the line now, not for a tier; H3's clock stops)
                    for behind in line[i + 1 :]:
                        behind.t_tier, behind.patience_bound = None, False
                    break
                continue
            self.wait_kv.remove(req)
            if waiting:
                self.c["kv_passed"] += 1
            self._admit_seq += 1
            req.admit_seq = self._admit_seq
            req.t_admit = time.perf_counter()
            req.pf_pos = req.saved = req.restart
            if req.shared >= req.n:  # the whole prompt is in the pool already
                req.pf_pos = req.saved = req.n
            self.c["admitted"] += 1
            self.c[{"new": "new", "continue": "continued", "fork": "forks", "evicted": "after_eviction"}[req.kind]] += 1
            self.c["prompt_tokens"] += req.n
            self.c["prefill_tokens"] += req.n - req.pf_pos
            req.t_grant = req.t_admit
            if req.job is not None and req.job.state != "done":  # (its rows come back from the host tier first)
                req.state = "restore"
                self.restoring.append(req)
            else:
                self._enqueue(req)
        self._kv_dirty = False
        self._changes_seen = self.store.changes
        self._patience_at = patience_at

    def _enqueue(self, req: Request) -> None:
        """An admitted request whose rows are in the pool: into the prefill queue, or ready for a row."""
        if req.pf_pos < req.n:
            req.state = "prefill"
            self.pfq.append(req)
        else:
            self._to_ready(req)

    # ---- prefill -------------------------------------------------------------------------------------------------
    def _to_ready(self, req: Request) -> None:
        req.state = "ready"
        req.t_ready = time.perf_counter()
        req.next_token = int(req.ids[-1])  # decode runs the last prompt token itself, at position n - 1
        self.ready.append(req)

    def _note_pass(self, what: str, req, start: int, end: int) -> None:
        """One line to ``pass_log`` before a device call of a prefill pass: the time (UTC), the call, the request and
        its conversation, the positions, the prompt's length, the pass's ordinal since the last decode pass and since
        the server was ready, the decode passes so far, the rows that decode."""
        f = self.pass_log
        if f is None:
            return
        t = time.time()
        f.write(
            f"{time.strftime('%H:%M:%S', time.gmtime(t))}.{int(t % 1 * 1000):03d} {what} rid {req.rid} key {req.key} "
            f"positions {start} .. {end} of {req.n} (grid {self.grid}); prefill pass {self._prefill_since_decode + 1} "
            f"since the last decode pass, {self.c['prefill_passes'] + 1} since ready; decode passes {self.c['decode_passes']}; "
            f"rows decoding {sum(r is not None for r in self.rows)}\n"
        )

    def _pick_prefill(self, now: float) -> Request:
        """The request of the prefill queue that gets the next pass: the queue's order, behind the requests that
        have waited ``max_wait_s`` since their admission (policy.pick_prefill)."""
        return pol.pick_prefill(self.pfq, self.queue, now, self.max_wait_s)

    def _prefill_pass(self) -> None:
        now = time.perf_counter()
        req = self._pick_prefill(now)
        if now - req.t_admit >= self.max_wait_s > 0 and req is not pol.pick_prefill(self.pfq, self.queue):
            self.c["prefill_aged"] += 1  # (passes the queue's order would have given to a younger request)
        e = self.engine
        if self.bench is not req:
            other = self.bench
            if other is not None and other.pf_pos > other.saved:  # put a long prefill aside at a chunk boundary
                self._note_pass("copy_out (aside)", other, other.saved, other.pf_pos)
                e.copy_out(self.store.copy_out(other.key, other.saved, other.pf_pos))
                other.saved = other.pf_pos
                other.swaps += 1
                self.c["swaps"] += 1
            pairs = self.store.copy_in(req.key, req.pf_pos)
            if pairs:
                self._note_pass("copy_in", req, 0, req.pf_pos)
                e.copy_in(pairs)
            self.bench = req
        if req.t_pf_start is None:
            req.t_pf_start = time.perf_counter()
        end = min(req.pf_pos + self.cfg.chunk, req.n)
        self._note_pass("prefill", req, req.pf_pos, end)
        try:
            e.prefill_pass(req.pf_pos, end, req.ids)
        except ValueError as error:
            # the engine refused this request's tokens before any device work (a vision token the text-only engine
            # does not run): the request ends with an error, the loop goes on. The workbench holds nothing of it
            # that counts (bench None: the next pass copies its own request in); the pool keeps what was shared,
            # as for a cancel from the prefill queue.
            self.pfq.remove(req)
            self.bench = None
            self.c["prefill_refused"] = self.c.get("prefill_refused", 0) + 1
            self._finish(req, f"error: {error}", cached=req.shared)
            return
        req.pf_pos = end
        req.passes += 1
        self.c["prefill_passes"] += 1
        self._decode_since_prefill = 0
        self._prefill_since_decode += 1
        self.c["prefill_run_max"] = max(self.c.get("prefill_run_max", 0), self._prefill_since_decode)
        if end == req.n:
            self._note_pass("copy_out", req, req.saved, req.n)
            e.copy_out(self.store.copy_out(req.key, req.saved, req.n))
            req.saved = req.n
            self.bench = None
            self.pfq.remove(req)
            self._to_ready(req)

    # ---- decode --------------------------------------------------------------------------------------------------
    def _bind(self, row: int, req: Request) -> None:
        self.store.bind(row, req.key)
        self.rows[row] = req
        req.row, req.row_passes, req.state = row, 0, "decode"
        if req.t_bound is None:
            req.t_bound = time.perf_counter()

    def _unbind(self, row: int) -> None:
        req = self.rows[row]
        if req.parked:  # (a cancel, or a hand-over of its place: its stretch without a row ends with its binding)
            self._unpark(req, time.perf_counter())
        req.park_since = req.park_hold = None
        self.store.unbind(row)
        self.rows[row] = None
        req.row = None

    def _park(self) -> bool:
        """Rows for the short answers when the pass is crowded: policy.park_rows over the bound requests, before a
        host-written decode pass, behind its bindings. A parked request stays bound (its place, its conversation's
        frames and table, its state "decode"): the layout deals it no row (_layout), the tables written for the pass
        carry no row for it, it is in no pass and gets no token; its drafts are dropped (its first block afterwards
        is one row, as a request's first block is). When the set changes the tables are written again by the pass
        that follows, in the ONE write that also carries that pass's joins and leaves; so the requests parked for a
        short answer return in the write in which the last short answer leaves. Returns whether the set changed.
        Without verify blocks nobody is parked (a request has one row and one token a pass whoever else decodes)."""
        k, short, cap = self.park
        if (k <= 0 or self.block_max <= 1) and not self._parked:
            return False  # (off, and nobody to bring back: today's pass)
        if self.block_max <= 1:
            k = 0
        bound = [r for r in self.rows if r is not None]
        now = time.perf_counter()
        state = pol.park_rows([(r.max_new, r.t_first is not None, r.park_since, r.park_hold) for r in bound], k, short, cap, now)
        changed = False
        for r, (parked, since, hold) in zip(bound, state):
            if parked and not r.parked:
                r.parked, r.drafts, r.width, r.block_rows = True, (), 0, ()
                r.parks += 1
                self.c["parks"] += 1
                self._parked += 1
                changed = True
            elif r.parked and not parked:
                self._unpark(r, now)
                changed = True
            r.park_since, r.park_hold = since, hold
        if changed:
            self._tables_written = None  # (written before the pass: the rows of the new layout)
            self.c["park_changes"] += 1
        return changed

    def _unpark(self, req: Request, now: float) -> None:
        spent = now - req.park_since
        req.parked, req.park_since = False, None
        req.drafts, req.width, req.block_rows = (), 1, (req.row,)  # (the layout deals its rows before its next pass)
        req.parked_s += spent
        self.c["parked_s"] += spent
        self._parked -= 1

    def _park_differs(self, reqs, now: float) -> bool:
        """Would policy.park_rows over ``reqs`` at ``now`` park another set than the one parked? For _walk_ahead:
        behind the pass that is about to be read every request of it has had its first token."""
        k, short, cap = self.park
        if (k <= 0 or self.block_max <= 1) and not self._parked:
            return False
        if self.block_max <= 1:
            k = 0
        state = pol.park_rows([(r.max_new, True, r.park_since, r.park_hold) for r in reqs], k, short, cap, now)
        return any(parked != r.parked for r, (parked, _, _) in zip(reqs, state))

    def set_block_max(self, value: int) -> None:
        """From any thread: verify blocks of up to ``value`` rows from the loop's next decode pass on (1: none; at
        most what the engine has). The requests in decode keep their place; their drafts are dropped and the tables
        written again (by the rows of the new layout)."""
        self._block_max_next = int(value)
        self._wake.set()

    def _apply_block_max(self) -> None:
        value, self._block_max_next = self._block_max_next, None
        limit = getattr(self.engine, "max_block", 1) if hasattr(self.engine, "decode_blocks") else 1
        value = max(1, min(value, limit))
        if value == self.block_max:
            return
        self.block_max = value
        self._sources = {}  # (the blocks start again from one row: R3's state is the device's, the rule the loop's)
        for r in self.rows:
            if r is not None:
                r.drafts, r.width, r.block_rows = (), 1, (r.row,)
        self._tables_written = None  # (written before the next pass: by slot, or by the rows of a layout)

    def _decode_pass(self) -> None:
        if self._block_max_next is not None:
            self._apply_block_max()
        q = self.cfg.row_quantum
        burst = self.cfg.first_burst
        full = all(r is not None for r in self.rows)
        if burst > 0:
            want, key = pol.rows_wanted([r for r in self.rows if r is not None], self.ready, self.cfg.rows, burst,
                                        short=self.cfg.short_first)  # fmt: skip
            if self.ready and full and self._passes_since_tables >= max(q, 1):
                keep = {id(r) for r in want}
                for req in [r for r in self.rows if id(r) not in keep]:  # newcomers in, the youngest holders out
                    self._unbind(req.row)
                    req.state = "ready"
                    req.rebinds += 1
                    self.c["rebinds"] += 1
                    self.ready.append(req)
            for row in range(self.cfg.rows):
                if self.rows[row] is None and self.ready:
                    req = min(self.ready, key=key)
                    self.ready.remove(req)
                    self._bind(row, req)
        elif q > 0 and self.ready and self._passes_since_tables >= q and full:
            # every row is taken and requests wait: hand rows over, longest holder first. All hand-overs of a
            # round go into ONE table write, and a round starts no sooner than a quantum after the last write.
            holders = sorted((r for r in self.rows if r.row_passes >= 1), key=lambda r: -r.row_passes)
            for req in holders[: len(self.ready)]:
                self._unbind(req.row)
                req.state = "ready"
                req.rebinds += 1
                self.c["rebinds"] += 1
                self.ready.append(req)
        for row in range(self.cfg.rows):
            if self.rows[row] is None and self.ready:
                self._bind(row, self.ready.popleft())
        self._park()
        if self._tables_written != self.store.table_version:
            tables = self.store.tables()
            if self.block_max > 1:  # the rows of a pass dealt again: only here, where the tables are written anyway
                self._layout()
                bound = {r.row: r for r in self.rows if r is not None and not r.parked}
                tables["blocks"] = {slot: r.block_rows for slot, r in bound.items()}
                by_row = [[] for _ in range(self.cfg.rows)]
                for slot, r in bound.items():
                    for row in r.block_rows:
                        by_row[row] = tables["frames"][slot]
                tables["frames_by_row"] = by_row  # every row of a block has its conversation's frames
            self.engine.write_tables(tables)
            self._tables_written = self.store.table_version
            self._passes_since_tables = 0
            self.c["table_writes"] += 1
        active = [r for r in self.rows if r is not None and not r.parked]
        if self.block_max > 1:
            # a block: the rows the layout gave, cut to the drafts there are and to the tokens the request may still
            # take (so that no row writes above position n + max_new - 1: the frames reserved at admission)
            blocks = [self._block(r) for r in active]
            results = self.engine.decode_blocks(blocks)
            committed = [res.tokens for res in results]
            self._used(active, blocks, results)
            for r, b, res in zip(active, blocks, results):
                assert 1 <= len(res.tokens) == res.accepted + 1 <= len(b.rows), (res.accepted, len(res.tokens), len(b.rows))
                r.drafts = tuple(res.drafts)
                self.c["draft_rows"] += len(b.rows) - 1
                self.c["drafts_accepted"] += res.accepted
                self.c["stale_rows"] += len(b.rows) - 1 - res.accepted
            live = sum(len(b.rows) for b in blocks)
        else:
            steps = [(r.row, r.next_token, r.n - 1 + r.generated) for r in active]
            committed = [(tok,) for tok in self.engine.decode_pass(steps)]
            self._sources = {}  # (no blocks: nothing drafts)
            live = len(active)
        now = time.perf_counter()
        cell = self.joint.setdefault((len(active), live), [0, 0.0, 0])
        cell[0] += 1
        cell[1] += getattr(self.engine, "last", {}).get("decode", 0.0)
        cell[2] += sum(len(t) for t in committed)
        self.c["decode_passes"] += 1
        self.c["rows_served"] += live
        self._passes_since_tables += 1
        self._decode_since_prefill += 1
        self._prefill_since_decode = 0
        for req, tokens in zip(active, committed):
            req.row_passes += 1
            req.passes_decode += 1
            if req.t_first is None:
                req.t_first = now
            for tok in tokens:  # in order; a stop token or the limit ends the request INSIDE a block: what the pass
                req.generated += 1  # committed behind it is dropped (its cache rows are stale like a rejected draft's)
                req.next_token = tok
                stop = tok == self.eos_id and not req.ignore_eos
                if not stop:
                    req.emit(tok, None)
                if stop or req.generated >= req.max_new:
                    self._unbind(req.row)
                    self._finish(req, "stop" if stop else "length", cached=req.n)
                    break

    # ---- decode on an engine that walks the blocks on the device ----------------------------------------------------
    WALK_PASS_S = 0.06  # longer than a decode pass: how far ahead of a pass's read the policy's clock is read

    def _walk_still(self) -> bool:
        """Asked by the engine BEHIND a pass's read, right before it queues the next pass ahead: nothing arrived
        while the pass ran that the loop has to see first (a request, a cancel, an order from another thread)."""
        return not (
            self._stop or self._incoming or self._clear_asked or self._policy_next is not None
            or self._block_max_next is not None or self._grid_next is not None or self._park_next is not None
            or any(r is not None and r.cancelled for r in self.rows)
            or (self.pending is not None and self.pending())
        )  # fmt: skip

    def _walk_ahead(self, active, blocks):
        """May the decode pass behind the one that is about to be read be queued AHEAD (behind its read, before its
        tokens are walked)? Only if the loop's next device call would be a decode pass on the same rows whatever
        this pass's ids are. Returns (yes, why not). Decided before the read from what does not depend on the ids:
          - nothing is pending that the loop handles before a pass (see _walk_still; an admission that may succeed);
          - no tier move is waited for (a request in restore, an urgent push or pull: "move"): slices run only
            between host-written passes;
          - the next _decode_pass would bind no request and write no table (the layout stays);
          - the policy chooses DECODE behind this pass, with the counters as this pass leaves them (policy.Capped's
            cap on consecutive prefill passes is the same choose(): a pass queued ahead is a decode pass, it cannot
            lengthen a run of prefill passes), in BOTH views: no request ends in this pass, and every request ends
            that can end in it by its length (the tokens it may still take are not more than the rows it has now).
            So a prefill pass that today starts behind this pass (the last short answer the guard held it for ends
            on its length; nothing is left to decode) still starts there, and a pass that would run for nobody
            is not queued.
            The oldest waiting request's wait is taken as it will be behind this pass (WALK_PASS_S on top).
          - the next _decode_pass would park the requests that are parked now and no others (_park; policy.park_rows
            behind this pass: its requests have had their first token, the clock is WALK_PASS_S on), again in both
            views: the pass behind a request's first token, behind a stretch that has reached its limit, and behind
            the pass in which the last short answer can end on its length is the host's, with the new set.
        What is seen one pass late: an end on a stop token, a cancel or a request that arrives in the last
        microseconds of the pass."""
        if not self._walk_still():
            return False, "policy"
        if self.restoring or self.store.device_jobs(urgent=True):
            return False, "move"  # (tier moves someone waits for run between host-written passes)
        if self._kv_pending() and self.wait_kv:
            return False, "policy"
        if self._tables_written != self.store.table_version:
            return False, "leave"
        if self.ready and (any(r is None for r in self.rows) or self.cfg.first_burst > 0 or self.cfg.row_quantum > 0):
            return False, "join"
        v = self._view()
        v.decode_since_prefill += 1
        v.prefill_since_decode = 0
        v.oldest_wait_s += self.WALK_PASS_S  # (a request that will have waited max_wait_s behind this pass)
        if self.policy.choose(v) != pol.DECODE:
            return False, "policy"
        # (the bound requests: the pass's and the parked ones, which are in no pass and decode again behind it)
        bound = [r for r in self.rows if r is not None]
        behind = time.perf_counter() + self.WALK_PASS_S
        if self._park_differs(bound, behind):
            return False, "park"
        ending = [r for r, b in zip(active, blocks) if r.max_new - r.generated <= len(b.rows)]
        if ending:
            gone = {id(r) for r in ending}
            left = [r for r in bound if id(r) not in gone]
            v.decoding = tuple((r.max_new, r.generated) for r in left)
            v.rows_active = min(self.cfg.rows, len(left) + len(self.ready))
            v.rows_free = self.cfg.rows - v.rows_active
            if self.policy.choose(v) != pol.DECODE:
                return False, "ending"
            if self._park_differs(left, behind):
                return False, "park"
        return True, None

    def _decode_pass_walk(self) -> None:
        """_decode_pass on an engine that walks the blocks on the device (BoardEngine.walk; fused/model/walk.py:
        the device takes each block's accepted drafts, next tokens and positions itself, so a pass on an unchanged
        layout needs no host write and is QUEUED AHEAD: behind the read of the pass before, before that pass's
        tokens are walked and emitted here). _decode_pass itself is untouched; this is its text with three changes:
          1. A pass in flight (engine.in_flight; the loop comes here before anything else) is taken as it is: no
             binding, no table, no layout. Its blocks are those of the requests still bound; a request that ended
             in the pass before (or was cancelled meanwhile) has none: its rows ran once more, stale, above its
             committed position (_finish keeps a request's cache up to its prompt only), and its frames are handed
             to nobody's writes before this pass has been read: every device call is made by this thread, behind it.
          2. Every block carries ``last`` (the request's last position: the device idles a row beyond it, which is
             the cut to max_new - generated below) and the engine is told whether the NEXT decode pass may be
             queued ahead (_walk_ahead; asked again behind the read: _walk_still).
          3. Counters: c["walk_host_<why>"]: decode passes the host wrote, by why the pass before did not queue
             them (join: a request was bound; leave: one ended or was cancelled; park: the set of parked requests
             changed, or could have, and nothing else did (_park); prefill: a prefill pass ran in between; probe;
             ending; move: tier moves someone waits for; policy: anything else the loop had to see first; first),
             c["walk_ahead"]:
             passes that ran queued ahead, c["walk_dropped"]: passes queued ahead that ran for nobody."""
        e = self.engine
        flight = e.in_flight
        joined = wrote = left = parked = False
        if not flight:
            if self._block_max_next is not None:
                self._apply_block_max()
            if self.block_max <= 1:  # (no blocks: plain passes, every one host-written: today's path)
                self._walk_why = "policy"
                return self._decode_pass()
            q = self.cfg.row_quantum
            burst = self.cfg.first_burst
            full = all(r is not None for r in self.rows)
            if burst > 0:
                want, key = pol.rows_wanted([r for r in self.rows if r is not None], self.ready, self.cfg.rows, burst,
                                            short=self.cfg.short_first)  # fmt: skip
                if self.ready and full and self._passes_since_tables >= max(q, 1):
                    keep = {id(r) for r in want}
                    for req in [r for r in self.rows if id(r) not in keep]:
                        self._unbind(req.row)
                        req.state = "ready"
                        req.rebinds += 1
                        self.c["rebinds"] += 1
                        self.ready.append(req)
                for row in range(self.cfg.rows):
                    if self.rows[row] is None and self.ready:
                        req = min(self.ready, key=key)
                        self.ready.remove(req)
                        self._bind(row, req)
                        joined = True
            elif q > 0 and self.ready and self._passes_since_tables >= q and full:
                holders = sorted((r for r in self.rows if r.row_passes >= 1), key=lambda r: -r.row_passes)
                for req in holders[: len(self.ready)]:
                    self._unbind(req.row)
                    req.state = "ready"
                    req.rebinds += 1
                    self.c["rebinds"] += 1
                    self.ready.append(req)
            for row in range(self.cfg.rows):
                if self.rows[row] is None and self.ready:
                    self._bind(row, self.ready.popleft())
                    joined = True
            left = self._tables_written != self.store.table_version  # (a binding changed: a join, a leave)
            parked = self._park()
            if self._tables_written != self.store.table_version:
                tables = self.store.tables()
                self._layout()
                bound = {r.row: r for r in self.rows if r is not None and not r.parked}
                tables["blocks"] = {slot: r.block_rows for slot, r in bound.items()}
                by_row = [[] for _ in range(self.cfg.rows)]
                for slot, r in bound.items():
                    for row in r.block_rows:
                        by_row[row] = tables["frames"][slot]
                tables["frames_by_row"] = by_row
                self.engine.write_tables(tables)
                self._tables_written = self.store.table_version
                self._passes_since_tables = 0
                self.c["table_writes"] += 1
                wrote = True
        # (a request cancelled while the pass in flight was queued gets nothing of it: as today no token follows the
        # cancel the loop has seen; its rows of the pass are stale rows, and the next iteration takes it off its row.
        # A parked request is in no pass: the set changes in host-written passes only, so a pass in flight has no
        # row of a request that is parked now; if the pass ran for the short answers alone and they have ended, it
        # ran for nobody (below), and the next iteration's pass brings the parked requests back)
        active = [r for r in self.rows if r is not None and not r.parked and not (flight and r.cancelled)]
        if not active:  # (in flight, and every request of it has ended: the pass runs for nobody)
            assert flight
            self.c["walk_dropped"] = self.c.get("walk_dropped", 0) + 1
            e.drop_flight()
            self._sources = {}  # (the pass ran: it rewrote every row's draft state, R3)
            self._walk_why = "leave"
            return
        blocks = [self._block(r, last=r.n - 1 + r.max_new - 1) for r in active]
        if flight:
            self.c["walk_ahead"] = self.c.get("walk_ahead", 0) + 1
        else:
            why = ("join" if joined else "leave" if left else "park" if parked else
                   "prefill" if self._prefill_since_decode else self._walk_why or "policy")  # fmt: skip
            self.c["walk_host_" + why] = self.c.get("walk_host_" + why, 0) + 1
        ahead, why = self._walk_ahead(active, blocks)
        results = e.decode_blocks(blocks, ahead=self._walk_still if ahead else False)
        if e.in_flight:
            self._walk_why = None
        else:  # (asked and not queued: a probe's pass, or something arrived while the pass ran)
            self._walk_why = why or getattr(e, "ahead_refused", None) or "policy"
        committed = [res.tokens for res in results]
        self._used(active, blocks, results)
        for r, b, res in zip(active, blocks, results):
            assert 1 <= len(res.tokens) == res.accepted + 1 <= len(b.rows), (res.accepted, len(res.tokens), len(b.rows))
            r.drafts = tuple(res.drafts)
            self.c["draft_rows"] += len(b.rows) - 1
            self.c["drafts_accepted"] += res.accepted
            self.c["stale_rows"] += len(b.rows) - 1 - res.accepted
        live = sum(len(b.rows) for b in blocks)
        now = time.perf_counter()
        cell = self.joint.setdefault((len(active), live), [0, 0.0, 0])
        cell[0] += 1
        cell[1] += getattr(self.engine, "last", {}).get("decode", 0.0)
        cell[2] += sum(len(t) for t in committed)
        self.c["decode_passes"] += 1
        self.c["rows_served"] += live
        self._passes_since_tables += 1
        self._decode_since_prefill += 1
        self._prefill_since_decode = 0
        for req, tokens in zip(active, committed):
            req.row_passes += 1
            req.passes_decode += 1
            if req.t_first is None:
                req.t_first = now
            for tok in tokens:
                req.generated += 1
                req.next_token = tok
                stop = tok == self.eos_id and not req.ignore_eos
                if not stop:
                    req.emit(tok, None)
                if stop or req.generated >= req.max_new:
                    self._unbind(req.row)
                    self._finish(req, "stop" if stop else "length", cached=req.n)
                    break

    def _block(self, r: Request, last: int = -1) -> Block:
        """The request's block of the next decode pass: the rows the layout gave, cut to the drafts there are and to
        the tokens the request may still take (so that no row writes above position n + max_new - 1: the frames
        reserved at admission). With the DFly2 drafter (``drafts_on_device``) the pass makes the drafts: the block
        carries none and its width is the layout's while the conversation's draft state is valid (_sources: it ran
        in the decode pass before, R3), else one row; ``src`` names the state's row."""
        position = r.n - 1 + r.generated
        if self._dfly:
            src = self._sources.get(r.rid, -1)
            w = max(1, min(r.width, r.max_new - r.generated)) if src >= 0 else 1
            return Block(r.block_rows[:w], r.next_token, position, (), r.width - 1, r.n - 1, last, src)
        w = max(1, min(r.width, 1 + len(r.drafts), r.max_new - r.generated))
        return Block(r.block_rows[:w], r.next_token, position, tuple(r.drafts[: w - 1]), r.width - 1, r.n - 1, last)

    def _used(self, active, blocks, results) -> None:
        """The results of a decode pass are used: each request's source row for the next pass (R3; the DFly2 form)."""
        self._sources = {r.rid: int(b.rows[0]) + int(res.accepted) for r, b, res in zip(active, blocks, results)}

    def _layout(self) -> None:
        """Deal the rows of a pass to the bound requests (verify blocks): policy.deal_rows. Every request has one
        row; a further row goes where weight x expected commit is largest (ties from a start that rotates from
        layout to layout) as long as it raises the pass's weighted tokens a second. The expected commit of a block's
        2nd, 3rd, 4th row is the measured P(at least 1, 2, 3 drafts accepted); the pass's cost is the engine's
        (``pass_cost``), the drafter's once. The weights are ``cfg.block_rule`` (policy.block_weights): by the
        request's output limit ("short", the rule for the client's per-user average: a mean over requests), by the
        tokens it has so far ("young"), or none ("equal": the request with the fewest rows is next). Blocks are
        consecutive rows from row 0 in the order of the binding (fused/mtp/plan.py Layout: a block's rows on
        different S-blocks, rows 0 .. 7 filled first). A parked request (_park) is dealt nothing: the rows go to the
        others as if it were not there."""
        users = [r for r in self.rows if r is not None and not getattr(r, "parked", False)]  # (a parked request: no row)
        if not users:
            return
        if self.cfg.block_rule in ("rate", "rate_whole"):  # (a row only while it pays for its own milliseconds)
            width = pol.deal_rows_rate(
                len(users), self.cfg.rows, self.block_max, self._accept_ge, self.engine.pass_cost, self._rotate,
                self.cfg.block_rule == "rate_whole",
            )
            self._rotate += 1
            self.c["layouts"] += 1
            first = 0
            for r, w in zip(users, width):
                r.width, r.block_rows = w, tuple(range(first, first + w))
                first += w
            return
        weights = pol.block_weights(
            self.cfg.block_rule, [r.max_new for r in users], [r.generated for r in users], self.cfg.block_young
        )
        draft_s, step_s = (0.0 if self.cfg.draft_always else self.cfg.draft_pass_s), 0.0
        if self._dfly:  # (the DFly2 drafter: a pass with a block of w > 1 rows runs the section and w - 1 steps)
            draft_s, step_s = self.cfg.dfly_d0_s + self.cfg.dfly_step_s, self.cfg.dfly_step_s
        width = pol.deal_rows(
            len(users), self.cfg.rows, self.block_max, self._accept_ge, self.engine.pass_cost, draft_s, self._rotate,
            weights, self.cfg.block_rule == "short_floor", step_s,
        )
        self._rotate += 1
        self.c["layouts"] += 1
        first = 0
        for r, w in zip(users, width):
            r.width, r.block_rows = w, tuple(range(first, first + w))
            first += w

    # ---- the end of a request ------------------------------------------------------------------------------------
    def _finish(self, req: Request, reason: str, cached: Optional[int], end: bool = True) -> None:
        """``end`` False: the store's books of the request were undone already (a pull aborted in state restore)."""
        req.t_done = time.perf_counter()
        req.state = "done"
        self._sources.pop(req.rid, None)  # (its draft state names nobody now, R3)
        if req.key is not None and end:
            self.store.end(req.key, cached=cached, trim=self.cfg.trim)
            if cached == req.n:  # the prompt's rows are valid: the next turn can continue it
                self.prompts[req.key] = req.ids
                self.salts[req.key] = req.salt
                self.index.register_chain(req.key, req.chain)
                self._ended[req.key] = req.t_done
            elif req.kind in ("new", "fork"):  # a conversation nothing can find: give its frames back
                self.store.evict(req.key)
                self.store.forget(req.key)
                self._ended.pop(req.key, None)
        self._kv_dirty = True
        self.c["cancelled" if reason == "cancelled" else "done"] += 1
        self.c["tokens"] += req.generated
        req.emit(None, reason)
        if self.on_done is not None:
            self.on_done(self.record(req, reason))

    def record(self, req: Request, reason: str) -> dict:
        t0 = req.t_submit

        def rel(t):
            return None if t is None else round(t - t0, 6)

        return {
            "rid": req.rid, "key": req.key, "kind": req.kind, "reason": reason, "prompt": req.n, "shared": req.shared,
            "restart": req.restart, "passes": req.passes, "swaps": req.swaps, "max_new": req.max_new,
            "generated": req.generated, "rebinds": req.rebinds, "t_submit": round(t0 - self.t_start, 6),
            "decode_passes": req.passes_decode, "parks": req.parks, "parked_s": round(req.parked_s, 6),
            "admit": rel(req.t_admit), "pf_start": rel(req.t_pf_start), "ready": rel(req.t_ready),
            "bound": rel(req.t_bound), "first": rel(req.t_first), "done": rel(req.t_done), "host": req.host,
            "restore": None if req.restore_s is None else round(req.restore_s, 6),
            # the request's cache_salt: None without one, else 8 hex digits of its seed (never the salt itself)
            "salt": req.salt[:4].hex() if req.salt else None,
        }  # fmt: skip
