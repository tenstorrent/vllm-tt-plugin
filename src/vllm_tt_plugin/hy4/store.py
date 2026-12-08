# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side manager of the paged KV store (tt-metal: fused/kv_store/KV_STORE.md 0, 4 option 3, 6, 7): plain
Python, the serving loop's books (moved here from tt-metal's fused/kv_store/manager.py, which re-exports it and
adds the byte tables of the pool tensors for the device's own tests).

The store is one pool of FRAMES of 8192 tokens. Frame f is, on every chip, slots ``f * 78 + layer`` of the latent
pool tensor ``[frames * 78, 1, 256, 656]`` and slots ``f * 21 + rank`` of the index-key pool tensor
``[frames * 21, 1, 256, 128]`` (``frames.Geometry.pool``): one frame number names both, on all 32 chips. A
conversation is an ordered list of frames: its positions ``[k * 8192, (k + 1) * 8192)`` live in ``frames[k]``.

What the manager owns:
  * the pool: which frame is free, which conversation holds it (never two);
  * the conversations: frames, how many positions are reserved, how many prompt positions are valid ("cached"),
    whether a request is in flight (pinned), the order of last use;
  * the budget: an allocation that does not fit evicts the least recently used conversations that have no request
    in flight, whole, until it fits; when what could be evicted is not enough nothing is evicted and the caller
    waits (``reserve`` returns False);
  * the binding of the decode rows (8 or 16 per pass) to conversations, and the tables the kernels read: per row
    ``TABLE_FRAMES`` entries, the frame number or, for a tensor geometry, the frame base in bytes
    (``frames.Geometry.frame_base``), ``UNMAPPED`` where the conversation has no frame;
  * the frame pairs a workbench prefill needs copied in and out (``kv_copy``).

It does not own time (the order of use is the order of the calls) and it does not talk to the device: the engine
writes ``table(...)`` to the table tensors when ``table_version`` changed and runs the copies it is handed.

The HOST TIER (``host_frames`` > 0; tt-metal: fused/kv_store/park.py). The pool is the device's DRAM; behind it the
store has ``host_frames`` frames of host memory the chips read and write themselves. An eviction that makes room
then PARKS the conversation instead of dropping it: the frames that hold its valid positions are copied to host
frames and the conversation keeps what it had cached; its next request gets pool frames again and the rows are
pulled back, so nothing is prefilled again. The device work is queued as JOBS (``Job``, kind "push": (pool frame,
host frame) pairs; "pull": (host frame, pool frame) pairs) that the caller runs in slices of whole frames between
its passes (``device_jobs``, ``job_progress``). Two rules make any order of slices right:
  * two-phase eviction: a victim's pool frames stay its own until its push is done, then they are freed (so a
    ``reserve`` that needs a push answers False and is asked again when the push has ended: ``changes``);
  * copy semantics: a push and a pull copy, the source stays valid until the job is done, so an aborted job is
    undone by forgetting its destination.
A conversation that is back in the pool keeps (``retain``) the host frames of the part of it its request cannot
write (its CLEAN PREFIX, ``host_clean`` frames, equal in both copies): its next eviction pushes only what changed, and
one that changed nothing frees its frames at once. Clean prefixes are the first host frames given up for room
("reclaim"). When the host tier is full (and there is no disk tier) its least recently used parked conversation is
dropped (then it is prefilled again, as after an eviction without the tier).

The DISK TIER (``disk_frames`` > 0, behind a host tier; tt-metal: fused/kv_store/disk.py). Host threads copy host
frames to disk frames (SPILL) and back (LOAD); no chip takes part. The store keeps the host frames that it could
free at once at or above a low-water mark by spilling its least recently used parked conversations in the
background (a spill copies: the conversation stays parked, now with a disk copy: "backed"). When the host tier needs
room, backed conversations give their host frames up (RELEASE: they are on disk only, nothing is lost); with a disk
tier no parked conversation is dropped from the host tier: whoever needs room that a spill can make waits for the
spill (rule H1), unless the wait cannot end (H2: the returning conversation's own host copy and its victims cannot
be in the host tier at once; the victims without room are then evicted with loss) or the request has waited
``patience`` (H3: the lossy way). A request for a conversation on disk only starts a load into host frames and waits
without holding the admission line; once loaded the conversation is parked and is pulled back as above. The work is
queued as JOBS (``take_io``, ``io_started``, ``io_done``, ``take_aborted``); the caller hands them to the engine's
``disk_start`` and reports their end. The disk tier full: its least recently used disk-only conversation that no
waiting request wants is dropped. A conversation that came back from disk keeps (``disk_retain``) the clean prefix
of its disk copy, as the host tier keeps its clean prefix: its next spill writes only what changed.

FORKS copy, in every tier: a fork of a conversation in the pool copies pool frames (``engine.copy_pool``); a fork of
a parked one is a pull job from the source's host frames into the new conversation's pool frames. While such a
pull reads them the source cannot move (``host_pins``: not released, dropped, evicted or begun). Nothing is shared
and nothing is counted by reference.

WRITE-BEHIND (``clean_frames`` > 0, ``plan_writeback``): the least recently used idle conversations in the pool are
pushed to the host tier ahead of need, in pushes nobody waits for (``then = "keep"``), so that the next eviction
usually finds a clean victim and frees its frames without device time.
"""

from __future__ import annotations

import hashlib
import heapq
from array import array
from dataclasses import dataclass, field
from typing import Callable, Hashable, Iterator, Optional

# The store's numbers. They are the DEVICE's (tt-metal: fused/kv_store/frames.py, the address arithmetic the kernels
# share) and are stated here because the books are kept in them; the model's side holds them against its own
# (tt-metal: fused/serve/tests/test_plugin_split.py), and docs/HY4_SERVING_INTERFACE.md lists them.
PERIOD = 4096  # positions of one stripe period over the 32 chips: where a prefill may restart by default
FRAME_TOKENS = 8192  # positions of one frame
TABLE_FRAMES = 128  # frames a decode row's table holds: 1,048,576 positions
UNMAPPED = 0xFFFFFFFF  # table entry of a frame the conversation does not have
# Bytes of one frame inside a DRAM bank of the widest pool tensor, the latent rows: a layer slot is one 32-row shard
# of 704 B rows (LAYER_BANK_BYTES) and a frame has the model's 78 layers (FRAME_BANK_BYTES). A model built with
# drafts keeps its draft layer's cache in one more layer slot of every pool frame (tt-metal:
# PrefillDecodeModel(draft_steps=): 79 slots, 1,779,712 B). A table entry on the device is a frame's byte offset
# inside a bank as uint32: what bounds a pool (scheduler.max_pool_frames).
LAYER_BANK_BYTES = 32 * 704
FRAME_BANK_BYTES = 78 * LAYER_BANK_BYTES


class FramePool:
    """Free frames of the pool, lowest number first (so a conversation that grows while nothing else allocates
    gets a run, and the used part of the pool stays at its start)."""

    def __init__(self, num_frames: int):
        assert num_frames > 0
        self.num_frames = num_frames
        self._free = list(range(num_frames))  # a sorted list is a heap
        self._is_free = bytearray([1]) * num_frames

    @property
    def free(self) -> int:
        return len(self._free)

    @property
    def used(self) -> int:
        return self.num_frames - len(self._free)

    def take(self, n: int) -> list[int]:
        assert 0 <= n <= len(self._free), f"{n} frames asked, {len(self._free)} free"
        out = [heapq.heappop(self._free) for _ in range(n)]
        for f in out:
            self._is_free[f] = 0
        return out

    def give(self, frames) -> None:
        for f in frames:
            assert not self._is_free[f], f"frame {f} freed twice"
            self._is_free[f] = 1
            heapq.heappush(self._free, f)

    def is_free(self, frame: int) -> bool:
        return bool(self._is_free[frame])


@dataclass(eq=False)
class Job:
    """Tier work the store queues and the caller runs (module docstring)."""

    id: int  # counts up from 1 in the store
    kind: str  # "spill" | "load" (host threads); "push" | "pull" (the device)
    key: Hashable  # the conversation it belongs to: conversations[key].job is this object
    pairs: list  # (source frame, destination frame), in the conversation's frame order; never empty
    done: int = 0  # pairs finished
    state: str = "queued"  # queued -> running -> done | failed | aborted
    urgent: bool = False  # a push or pull a request waits for
    then: str = ""  # a push: "free" (an eviction: the pool frames are freed when it is done) | "keep" (they stay)
    src: Optional[Hashable] = None  # a fork's pull: the conversation whose host frames are read, when not ``key``
    clean_after: int = 0  # an own pull: the host frames below this stay as the clean prefix when it is done
    error: Optional[str] = None
    orphan: Optional[dict] = None  # an aborted job that was running owns {"host": [...], "disk": [...]}


@dataclass
class Conversation:
    key: Hashable
    frames: list = field(default_factory=list)  # frames[k] holds positions [k * F, (k + 1) * F)
    tokens: int = 0  # positions reserved (prompt + what decode may append)
    cached: int = 0  # prompt positions that are valid in the store: what the next request can reuse
    pins: int = 0  # requests in flight
    row: Optional[int] = None  # the decode row it is bound to
    evicted_cached: int = 0  # valid positions an eviction dropped since the conversation was last served
    last_use: int = 0  # the store's clock when a request of it last began or ended; 0: never served
    seq: int = 0  # order of creation (breaks ties of last_use)
    host: list = field(default_factory=list)  # host[k] holds positions [k * F, (k + 1) * F) (parked, or a prefix)
    host_cached: int = 0  # prompt positions valid in the host frames
    # host frames [0, host_clean) are equal, at every position, to the pool frames of the same index (a conversation
    # in the pool: its clean prefix, KvStore.state); without pool frames host_clean == len(host)
    host_clean: int = 0
    disk: list = field(default_factory=list)  # disk[k] holds positions [k * F, (k + 1) * F); else empty
    disk_cached: int = 0  # prompt positions valid in the disk copy
    # disk frames [0, disk_clean) are equal, at every position, to the copies of the same index in the host tier and
    # the pool (a conversation in the pool: its clean disk prefix); without a spill in flight disk_clean == len(disk)
    disk_clean: int = 0
    job: Optional[Job] = None  # the push, pull, spill or load in flight (at most one)
    host_pins: int = 0  # pull jobs of forks that read this conversation's host frames (it cannot move meanwhile)


@dataclass
class Grant:
    """What ``begin`` gives a request."""

    keep: int  # prompt positions already valid: the prefill restarts at keep // grid * grid (grid: 4096 by default)
    restart: int
    frames: list  # the conversation's frames after the allocation
    new_frames: list  # the ones this request added
    reprefill: int  # prompt positions that were valid before an eviction and have to be prefilled again
    restored: int = 0  # frames this request pulls back from the host tier (the pull ``job``)
    job: Optional[Job] = None  # the pull the request waits for; None or done: its rows are in the pool


@dataclass
class Stats:
    allocations: int = 0  # reserve calls that took at least one frame
    frames_allocated: int = 0
    frames_freed: int = 0  # by eviction and by shrinking
    evictions: int = 0  # conversations evicted
    evicted_frames: int = 0
    evicted_tokens: int = 0  # valid positions dropped
    reprefill_tokens: int = 0  # of those, positions a later request needed again
    waits: int = 0  # reserve calls that could not be served
    peak_frames: int = 0
    peak_conversations: int = 0
    # the host tier
    host_parks: int = 0  # evictions that parked the conversation in host frames
    host_parked_frames: int = 0
    host_parked_tokens: int = 0  # valid positions parked
    host_restores: int = 0  # requests that pulled their conversation back
    host_restored_frames: int = 0
    host_restored_tokens: int = 0  # valid positions a request found again without a prefill
    host_drops: int = 0  # parked conversations dropped because the host tier was full
    host_dropped_tokens: int = 0
    host_peak_frames: int = 0
    host_restores_aborted: int = 0  # pulls of a cancelled request (A1: the host copy stays)
    host_pushes_aborted: int = 0  # pushes of a conversation a request took back (A2), or relaxed without retain
    host_reclaims: int = 0  # clean prefixes given up for host room
    host_reclaimed_frames: int = 0
    host_writebacks: int = 0  # pushes of idle conversations nobody waits for (write-behind, plan_writeback)
    host_writeback_frames: int = 0
    # forks
    forks: int = 0  # forks served (from the pool or from the host tier)
    fork_pulls: int = 0  # forks whose shared start is pulled from the source's host frames
    fork_pulled_frames: int = 0
    # the disk tier
    disk_spills: int = 0  # spills done (the conversation is backed)
    disk_spilled_frames: int = 0
    disk_spills_aborted: int = 0  # spills a request for the conversation aborted
    disk_loads: int = 0  # loads done
    disk_loaded_frames: int = 0
    disk_loaded_tokens: int = 0
    host_releases: int = 0  # backed conversations that gave their host frames up (on disk only now)
    host_overflow: int = 0  # victims evicted with loss by H2 / H3 while the disk tier was on
    host_overflow_tokens: int = 0
    disk_drops: int = 0  # disk-only conversations dropped because the disk tier was full
    disk_dropped_tokens: int = 0
    disk_reclaims: int = 0  # clean disk prefixes of conversations elsewhere given up for disk room (nothing lost)
    disk_reclaimed_frames: int = 0
    disk_full: int = 0  # parked conversations found not spillable (no disk room), counted once while that lasts
    disk_errors: int = 0  # spills that failed
    disk_load_failures: int = 0  # loads that failed (I/O error, checksum): the rows are prefilled again
    disk_peak_frames: int = 0
    io_waits: int = 0  # begin calls that waited for a load of the conversation
    tier_waits: int = 0  # reserve calls that waited for a spill to make host room (H1)
    push_waits: int = 0  # reserve calls that waited for their victims' pushes (two-phase eviction)


class KvStore:
    def __init__(
        self,
        num_frames: int,
        rows: int = 8,
        frame_tokens: int = FRAME_TOKENS,
        table_frames: int = TABLE_FRAMES,
        on_evict: Optional[Callable[[Conversation], None]] = None,
        grid: int = PERIOD,
        host_frames: int = 0,
        disk_frames: int = 0,
        host_low_frames: Optional[int] = None,
        disk_jobs: int = 2,
        retain: bool = True,
        on_clean: Optional[Callable[[list], None]] = None,
        clean_frames: int = 0,
        disk_retain: bool = True,
    ):
        """grid: a prefill restarts at a multiple of this many positions (``Grant.restart``): the stripe period, or
        any divisor of it that is a multiple of 32 when the prefill can start there (the stack's pass starts on a
        32-row tile; PrefillDecodeModel(prefill_grid=)). disk_frames: the disk tier behind the host tier (module
        docstring); host_low_frames: its spill-behind mark (None: max(32, host_frames // 8), at most half the host
        tier); disk_jobs: spills queued or running at a time (loads are not counted). retain: a conversation back in
        the pool keeps its clean prefix in the host tier (False: every host frame is given back when its pull is
        done). on_clean(pairs): called with [(pool frame, host frame)] whenever pool frames are freed whose rows the
        store keeps only in host frames that no push of that eviction wrote (a clean prefix): for tests and content
        models, which assert the two hold the same rows. clean_frames: the write-behind target (``plan_writeback``:
        frames of the least recently used idle conversations kept clean in the host tier; 0: off). disk_retain: a
        conversation back from the disk tier keeps the clean prefix of its disk copy (its next spill writes only
        what changed; False: the disk copy is given back when its pull is done)."""
        assert frame_tokens % FRAME_TOKENS == 0, "a frame is a multiple of 8192 tokens (KV_STORE.md 1.3)"
        assert grid >= 32 and grid % 32 == 0 and PERIOD % grid == 0, f"a restart grid of {grid} positions"
        self.grid = int(grid)
        self.frame_tokens = frame_tokens
        self.table_frames = table_frames
        self.rows = rows
        self.pool = FramePool(num_frames)
        self.owner: list = [None] * num_frames  # frame -> key
        self.conversations: dict = {}  # key -> Conversation
        self._clock = 0
        self._created = 0
        self.binding: list = [None] * rows  # decode row -> key
        self.table_version = 0  # counts changes of what table() returns
        self.on_evict = on_evict
        self.stats = Stats()
        # the host tier (module docstring): its frames, and the pushes and pulls queued or running on the device
        self.host = FramePool(int(host_frames)) if host_frames else None
        self.retain = bool(retain)
        self.on_clean = on_clean
        self.clean_frames = max(0, int(clean_frames))
        self.disk_retain = bool(disk_retain)
        self._dev: list = []
        # the disk tier (module docstring): its frames, the jobs queued or running, the aborted ones whose host
        # threads may still be inside their frames, what waiting requests want and what they wait for
        assert not disk_frames or host_frames, "a disk tier needs a host tier"
        self.disk = FramePool(int(disk_frames)) if disk_frames else None
        self.disk_off: Optional[str] = None  # the error that turned the disk tier off
        if host_low_frames is None:
            host_low_frames = max(32, int(host_frames) // 8)
        self.host_low_frames = min(int(host_low_frames), int(host_frames) // 2)
        self.disk_jobs = max(1, int(disk_jobs))
        self._io: list = []  # spill and load jobs queued or running, in the order they were queued
        self._orphans: dict = {}  # job id -> aborted job that was running
        self._aborted: list = []  # ids of running jobs aborted since take_aborted()
        self._jobs = 0
        self._spill_errors = 0  # spills failed in a row
        self._wanted: dict = {}  # token -> key: the conversations requests in the admission line wait for
        self.changes = 0  # events after which a waiting request may fit (frames given back, a job ended)
        self._host_want = 0  # host frames a waiting request needs: the spill-behind target until they are there
        self._disk_blocked: set = set()  # parked conversations plan_spills found without disk room (stats.disk_full)
        # why the last begin / fork / reserve that could not be served refused (the scheduler's H3 clock): "room" the
        # pool is short (stats.waits), "tier" a wait for a spill (H1), "push" a wait for victims' pushes (they end by
        # themselves), "load" a load of the conversation is queued or in flight, "host" a load waits for host room
        # (_load "wait"), "pull" a fork's source is being pulled back, "fork" the conversation is the source of a
        # fork's pull from its host frames (it cannot move until that is done); None after one that was served
        self.refused: Optional[str] = None

    def set_grid(self, grid: int) -> None:
        """The restart grid from now on. Only on an empty store: a stored conversation's restart was planned on the
        grid it was stored under (the decode-written last row, ``begin``)."""
        assert grid >= 32 and grid % 32 == 0 and PERIOD % grid == 0, f"a restart grid of {grid} positions"
        assert not any(c.frames for c in self.conversations.values()), "the restart grid changes on a cleared store"
        self.grid = int(grid)

    @classmethod
    def for_budget(cls, tokens: float, **kw) -> "KvStore":
        """A pool of at most ``tokens`` tokens."""
        frame_tokens = kw.get("frame_tokens", FRAME_TOKENS)
        return cls(int(tokens) // frame_tokens, **kw)

    # ---- sizes -------------------------------------------------------------------------------------------------
    @property
    def num_frames(self) -> int:
        return self.pool.num_frames

    @property
    def capacity_tokens(self) -> int:
        return self.pool.num_frames * self.frame_tokens

    @property
    def used_tokens(self) -> int:
        """Tokens of the budget in use: whole frames."""
        return self.pool.used * self.frame_tokens

    def frames_for(self, tokens: int) -> int:
        return -(-tokens // self.frame_tokens)

    @property
    def host_capacity_tokens(self) -> int:
        return self.host.num_frames * self.frame_tokens if self.host is not None else 0

    @property
    def host_used_tokens(self) -> int:
        return self.host.used * self.frame_tokens if self.host is not None else 0

    @property
    def host_conversations(self) -> int:
        return sum(1 for c in self.conversations.values() if self._parked(c))

    @property
    def disk_capacity_tokens(self) -> int:
        return self.disk.num_frames * self.frame_tokens if self.disk is not None else 0

    @property
    def disk_used_tokens(self) -> int:
        return self.disk.used * self.frame_tokens if self.disk is not None else 0

    @property
    def disk_conversations(self) -> int:
        """Conversations on disk only (a disk copy, no host copy, no pool frames)."""
        return sum(1 for c in self.conversations.values() if c.disk_cached > 0 and not c.host and not c.frames)

    @property
    def disk_on(self) -> bool:
        return self.disk is not None and self.disk_off is None

    def pool_shape(self, kind) -> tuple:
        """Per-chip shape of the pool tensor of ``kind``; what the prefill stack's allocator makes for
        ``seq_len = 8192 * k, num_users = num_frames, bank_aligned = True`` (KV_STORE.md 4)."""
        rows = self.frame_tokens // 32
        return (self.pool.num_frames * kind.layers, 1, rows, kind.width)

    # ---- conversations -------------------------------------------------------------------------------------------
    def conversation(self, key) -> Optional[Conversation]:
        return self.conversations.get(key)

    def cached(self, key) -> int:
        """Prompt positions the conversation's next request can reuse (in the pool, parked in the host tier, or on
        disk)."""
        conv = self.conversations.get(key)
        return max(conv.cached, conv.host_cached, conv.disk_cached) if conv is not None else 0

    def touch(self, key) -> None:
        self._clock += 1
        self.conversations[key].last_use = self._clock

    def lru(self) -> list:
        """Conversations that hold frames, least recently used first (never served ones first, oldest first)."""
        return sorted((c for c in self.conversations.values() if c.frames), key=lambda c: (c.last_use, c.seq))

    def _evictable(self, conv: Conversation, requester: Conversation) -> bool:
        """May be chosen as a victim: idle, in the pool, and no job but a push that keeps its frames (it becomes
        the eviction's push). A push that frees its frames is in ``coming`` already; a pull's request is in flight."""
        if conv is requester or conv.pins or conv.row is not None or not conv.frames:
            return False
        return conv.job is None or (conv.job.kind == "push" and conv.job.then == "keep")

    def _free_pool(self, conv: Conversation) -> None:
        """Give the conversation's pool frames back; it holds no positions in the pool any more."""
        n = len(conv.frames)
        for f in conv.frames:
            self.owner[f] = None
        self.pool.give(conv.frames)
        self.stats.frames_freed += n
        self.changes += 1
        conv.frames, conv.tokens, conv.cached = [], 0, 0

    def _evict(self, conv: Conversation) -> None:
        """Take the conversation's pool frames and drop their rows (``evict``: the caller knows it ended)."""
        assert conv.pins == 0 and conv.row is None and conv.job is None
        self.stats.evictions += 1
        self.stats.evicted_frames += len(conv.frames)
        self.stats.evicted_tokens += conv.cached
        conv.evicted_cached = max(conv.evicted_cached, conv.cached)
        self._free_pool(conv)
        if self.on_evict is not None:
            self.on_evict(conv)

    def evict(self, key) -> None:
        """Drop a conversation's frames, in the pool, the host tier and the disk tier (the caller knows it ended, or
        wants the room). A spill or load in flight is aborted: frames a host thread may still be in go back when
        its job ends (``io_done``). A push in flight is aborted (A2), a pull too (A1: only one nobody waits for)."""
        conv = self.conversations[key]
        assert conv.host_pins == 0, f"{key!r}: a fork's pull reads its host frames"
        if conv.job is not None:
            if conv.job.kind == "push":
                self._abort_push(conv)
            elif conv.job.kind == "pull":
                assert conv.pins == 0, f"{key!r}: its request waits for its pull (abort, not evict)"
                self.abort(key)
            else:
                self._abort_io(conv)
        if conv.frames:
            self._evict(conv)
        if conv.host:
            self._drop_host(conv, count=False)
        if conv.disk:
            self._drop_disk(conv, count=False)

    def forget(self, key) -> None:
        """Remove a conversation that holds nothing from the books."""
        conv = self.conversations[key]
        assert not conv.frames and not conv.host and not conv.disk and conv.job is None
        assert conv.pins == 0 and conv.row is None and conv.host_pins == 0
        del self.conversations[key]

    def state(self, key) -> str:
        """The conversation's state (module docstring; the spec's table): "pool", "pushing", "host", "pulling",
        "spilling", "loading", "disk"; "none" for one that holds nothing."""
        conv = self.conversations[key]
        if conv.job is not None:
            return {"push": "pushing", "pull": "pulling", "spill": "spilling", "load": "loading"}[conv.job.kind]
        if conv.frames:
            return "pool"
        if conv.host_cached > 0:
            return "host"
        if conv.disk_cached > 0:
            return "disk"
        return "none"

    # ---- the host tier: device jobs ------------------------------------------------------------------------------
    def device_jobs(self, urgent: Optional[bool] = None) -> list:
        """Pushes and pulls queued or running, urgent ones first, then by id (``urgent``: only those, or only the
        others). The caller runs their pairs in order, in slices of whole frames, and reports each slice with
        ``job_progress``: a slice of a push is ``engine.host_push(job.pairs[job.done : job.done + n])``, of a pull
        ``engine.host_pull(...)``. Any order of slices of different jobs is right (each job touches frames only its
        conversation holds); none may run while a pass that reads those frames is in flight."""
        jobs = self._dev if urgent is None else [j for j in self._dev if j.urgent == urgent]
        return sorted(jobs, key=lambda j: (not j.urgent, j.id))

    def job_progress(self, job: Job, n: int) -> None:
        """``n`` more pairs of the job are on the device; at ``len(job.pairs)`` the job is done (push: the host copy
        is valid, an eviction's pool frames are freed; pull: the rows are in the pool, rule C1)."""
        assert job in self._dev and job.state in ("queued", "running"), job
        assert 0 < n <= len(job.pairs) - job.done, (n, job.done, len(job.pairs))
        job.done += n
        job.state = "running"
        if job.done < len(job.pairs):
            return
        self._dev.remove(job)
        job.state = "done"
        conv = self.conversations[job.key]
        assert conv.job is job
        conv.job = None
        if job.kind == "push":
            self._push_done(conv, job)
        elif job.src is not None:  # a fork's pull: the destination has its rows, the source may move again
            self.conversations[job.src].host_pins -= 1
        else:
            self._settle(conv, job.clean_after)
        self.changes += 1

    def _queue_device(self, kind: str, conv: Conversation, pairs: list, **kw) -> Job:
        assert pairs and conv.job is None and self.host is not None
        self._jobs += 1
        job = conv.job = Job(self._jobs, kind, conv.key, pairs, **kw)
        self._dev.append(job)
        return job

    def _push_done(self, conv: Conversation, job: Job) -> None:
        """The host copy is whole: ``host_clean = len(host)``. An eviction's push frees the pool frames now."""
        before = conv.host_clean
        conv.host_clean = len(conv.host)
        conv.host_cached = conv.cached
        if job.then != "free":
            return
        self._clean(conv, before)  # (the frames below the old prefix were not written by this push)
        self.stats.host_parks += 1
        self.stats.host_parked_frames += len(job.pairs)
        self.stats.host_parked_tokens += conv.cached
        self._free_pool(conv)

    def _settle(self, conv: Conversation, clean_after: int) -> None:
        """C1: an own pull is done (or had nothing to pull). With ``retain`` the host frames below ``clean_after``
        stay as the clean prefix, the rest go back; without, all go back. A disk copy stays as the clean disk prefix
        ``begin`` cut it to (``disk_retain``), or goes back."""
        keep = min(clean_after, len(conv.host)) if self.retain else 0
        self._give_host(conv, keep)
        conv.host_clean = keep
        conv.host_cached = min(conv.host_cached, keep * self.frame_tokens)
        if conv.disk and not self.disk_retain:
            self._drop_disk(conv, count=False)
        self.changes += 1

    def _cut_disk(self, conv: Conversation, keep: int) -> None:
        """The disk copy keeps its frames below ``keep`` (a clean prefix: no request writes there), the rest go back."""
        if conv.disk_clean > keep or len(conv.disk) > keep:
            assert conv.job is None or conv.job.kind not in ("spill", "load"), conv.job
            keep = min(keep, conv.disk_clean)
            if len(conv.disk) > keep:
                self.disk.give(conv.disk[keep:])
                del conv.disk[keep:]
                self.changes += 1
            conv.disk_clean = keep
            conv.disk_cached = min(conv.disk_cached, keep * self.frame_tokens) if keep else 0

    def _give_host(self, conv: Conversation, keep: int) -> None:
        """Give the conversation's host frames from index ``keep`` on back."""
        if len(conv.host) > keep:
            self.host.give(conv.host[keep:])
            del conv.host[keep:]
            self.changes += 1

    def _clean(self, conv: Conversation, upto: int) -> None:
        """Pool frames below ``upto`` are about to be freed while their rows stay only in the host frames of the
        clean prefix: ``on_clean`` sees the pairs."""
        upto = min(upto, len(conv.host), len(conv.frames))
        if upto > 0 and self.on_clean is not None:
            self.on_clean([(conv.frames[k], conv.host[k]) for k in range(upto)])

    def _dirty(self, conv: Conversation) -> int:
        """Host frames an eviction of the conversation would push: its valid frames above the clean prefix (0: it
        has nothing valid, is clean, has a push in flight already, or is larger than the host tier: lost as before)."""
        if self.host is None or conv.cached <= 0 or conv.job is not None:
            return 0
        fc = self.frames_for(conv.cached)
        if fc > self.host.num_frames:
            return 0
        return fc - min(conv.host_clean, fc)

    def _lose(self, conv: Conversation, overflow: bool = False) -> None:
        """An eviction with loss: the rows above the clean prefix are gone (prefilled again when the conversation
        returns); a clean prefix stays as a shorter parked copy, with the disk prefix cut to its length (wholly or
        partly backed); without a host prefix a clean disk prefix stays alone (on disk only). ``overflow``: counted
        as H2 / H3's loss."""
        assert conv.pins == 0 and conv.row is None and conv.job is None
        kept = min(conv.cached, conv.host_clean * self.frame_tokens) if self.host is not None else 0
        if kept:
            self._cut_disk(conv, conv.host_clean)
        on_disk = 0 if kept else min(conv.cached, conv.disk_cached)
        if conv.disk and not kept and not on_disk:
            self._drop_disk(conv, count=False)
        conv.disk_cached = min(conv.disk_cached, max(kept, on_disk))
        lost = conv.cached - max(kept, on_disk)
        if overflow:
            self.stats.host_overflow += 1
            self.stats.host_overflow_tokens += lost
        self.stats.evictions += 1
        self.stats.evicted_frames += len(conv.frames)
        self.stats.evicted_tokens += lost
        conv.evicted_cached = max(conv.evicted_cached, conv.cached)
        if kept:
            self._clean(conv, conv.host_clean)
            conv.host_cached = kept
        elif conv.host:
            self._give_host(conv, 0)
            conv.host_clean = conv.host_cached = 0
        self._free_pool(conv)
        if self.on_evict is not None:
            self.on_evict(conv)

    def _leave(self, conv: Conversation, protect: set) -> None:
        """One victim of an eviction (``reserve``): its pool frames are freed now when nothing has to be pushed, or
        when the push of its dirty frames is done (two-phase), or with loss when the host tier has no room."""
        if conv.job is not None:  # a push that keeps the frames: it frees them when it is done
            assert conv.job.kind == "push" and conv.job.then == "keep", conv.job
            conv.job.then, conv.job.urgent = "free", True
            return
        if self.host is None or conv.cached <= 0:
            self._lose(conv)
            return
        fc = self.frames_for(conv.cached)
        if conv.host_clean >= fc:  # nothing changed since its host copy was made: no device time
            self._give_host(conv, fc)
            conv.host_clean = fc
            conv.host_cached = conv.cached
            self._clean(conv, fc)
            self.stats.host_parks += 1
            self.stats.host_parked_tokens += conv.cached
            self._free_pool(conv)
            return
        dirty = fc - conv.host_clean
        if fc <= self.host.num_frames and self._host_room(dirty, protect):
            conv.host.extend(self.host.take(dirty))
            self.stats.host_peak_frames = max(self.stats.host_peak_frames, self.host.used)
            pairs = [(conv.frames[k], conv.host[k]) for k in range(conv.host_clean, fc)]
            self._queue_device("push", conv, pairs, urgent=True, then="free")
            return
        self._lose(conv, overflow=self.disk_on and fc <= self.host.num_frames)

    def _abort_push(self, conv: Conversation) -> None:
        """A2: the frames already pushed are clean (with ``retain``), the rest of the host frames go back. The pool
        copy was authoritative throughout."""
        job = conv.job
        assert job is not None and job.kind == "push", job
        self._dev.remove(job)
        conv.job = None
        job.state = "aborted"
        conv.host_clean = conv.host_clean + job.done if self.retain else 0
        self._give_host(conv, conv.host_clean)
        conv.host_cached = min(conv.cached, conv.host_clean * self.frame_tokens)
        self.stats.host_pushes_aborted += 1
        self.changes += 1

    def abort(self, key) -> None:
        """A1: the pull of a request that will not run (cancelled while its rows are restored), or of a fork that
        will not run. The pool frames go back, the request's pin is dropped (a fork's destination that was never
        begun has none); the host copy was never touched: the conversation is parked as before (a fork's destination
        holds nothing, its source may move again)."""
        conv = self.conversations[key]
        job = conv.job
        assert job is not None and job.kind == "pull" and job.state in ("queued", "running"), job
        self._dev.remove(job)
        conv.job = None
        job.state = "aborted"
        self._free_pool(conv)
        if conv.pins:
            conv.pins -= 1
        if job.src is not None:
            self.conversations[job.src].host_pins -= 1
        self.stats.host_restores_aborted += 1

    def relax(self) -> None:
        """Nobody waits for room any more: the evictions' pushes in flight become write-behind (``then = "keep"``,
        not urgent; without ``retain`` they are aborted), and the spill target for a waiting request is dropped."""
        for job in list(self._dev):
            if job.kind == "push" and job.then == "free":
                if self.retain:
                    job.then, job.urgent = "keep", False
                else:
                    self._abort_push(self.conversations[job.key])
        self._host_want = 0

    def plan_writeback(self) -> Optional[Job]:
        """Write-behind: walking the pool's conversations from the least recently used, until ``clean_frames`` pool
        frames of idle conversations are clean in the host tier or being pushed, queue a push nobody waits for
        (``then = "keep"``, not urgent) of the first idle one that is not. At most one such push is queued at a
        time, and it takes only free host frames and clean prefixes of more recently used conversations (never a
        release or a drop: a parked conversation is worth more than a pool conversation made clean ahead of need).
        Returns the job queued, or None. An eviction then usually finds a clean victim and frees its frames at once."""
        if self.host is None or not self.clean_frames or not self.retain:
            return None
        if any(j.kind == "push" and not j.urgent for j in self._dev):
            return None
        ready = 0
        for conv in self.lru():
            if ready >= self.clean_frames:
                return None
            if conv.pins or conv.row is not None:
                continue
            if conv.job is not None:
                if conv.job.kind == "push":
                    ready += len(conv.frames)
                continue
            fc = self.frames_for(conv.cached)
            if conv.cached <= 0 or conv.host_clean >= fc:
                ready += len(conv.frames)
                continue
            if fc > self.host.num_frames:
                continue  # (larger than the host tier: it is lost when evicted, whatever is done now)
            dirty = fc - conv.host_clean
            if not self._host_room(dirty, {conv.key}, newer=conv):
                return None
            conv.host.extend(self.host.take(dirty))
            self.stats.host_peak_frames = max(self.stats.host_peak_frames, self.host.used)
            self.stats.host_writebacks += 1
            self.stats.host_writeback_frames += dirty
            pairs = [(conv.frames[k], conv.host[k]) for k in range(conv.host_clean, fc)]
            return self._queue_device("push", conv, pairs, urgent=False, then="keep")
        return None

    def _parked(self, conv: Conversation) -> bool:
        """No pool frames, a valid host copy, no load in flight."""
        return not conv.frames and conv.host_cached > 0 and (conv.job is None or conv.job.kind != "load")

    def _backed(self, conv: Conversation) -> bool:
        """Parked, with a whole disk copy and no job: its host frames can be given up without loss."""
        return (
            self._parked(conv)
            and conv.job is None
            and conv.disk_clean == len(conv.host)
            and conv.disk_cached == conv.host_cached
        )

    def host_lru(self) -> list:
        """Parked conversations, least recently used first."""
        return sorted((c for c in self.conversations.values() if self._parked(c)), key=lambda c: (c.last_use, c.seq))

    def want(self, key, token) -> None:
        """A request waiting in the admission line (``token``) continues or forks from the conversation: it is not
        dropped from the host tier, not released to disk only, and its disk copy is not dropped for room."""
        if token not in self._wanted and key in self.conversations:
            self.touch(key)
        self._wanted[token] = key

    def unwant(self, token) -> None:
        self._wanted.pop(token, None)

    def _wanted_keys(self) -> set:
        return set(self._wanted.values())

    def _drop_host(self, conv: Conversation, count: bool = True) -> None:
        """Give a parked conversation's host frames back: its rows are gone (prefilled again when it returns)."""
        assert not count or not self.disk_on, "with a disk tier the host tier waits for a spill instead (H1)"
        self.host.give(conv.host)
        self.changes += 1
        if count:
            # (a clean disk prefix stays: the conversation is on disk only with what it holds, the rest is lost)
            lost = conv.host_cached - min(conv.host_cached, conv.disk_cached)
            self.stats.host_drops += 1
            self.stats.host_dropped_tokens += lost
            self.stats.evicted_tokens += lost
            conv.evicted_cached = max(conv.evicted_cached, conv.host_cached)
        conv.host, conv.host_cached, conv.host_clean = [], 0, 0
        if count and self.on_evict is not None:
            self.on_evict(conv)

    def _release(self, conv: Conversation) -> None:
        """A backed conversation gives its host frames up: it is on disk only, nothing is lost."""
        self.host.give(conv.host)
        conv.host, conv.host_cached, conv.host_clean = [], 0, 0
        self.stats.host_releases += 1
        self.changes += 1

    def _reclaim(self, conv: Conversation) -> None:
        """A conversation in the pool gives its clean prefix up (its next eviction pushes those frames again)."""
        self.stats.host_reclaims += 1
        self.stats.host_reclaimed_frames += len(conv.host)
        self._give_host(conv, 0)
        conv.host_clean = conv.host_cached = 0

    def _host_candidates(self, protect, newer: Optional[Conversation] = None) -> Iterator[tuple]:
        """The conversations that may give host frames up right now, in the order they do, as ("reclaim" |
        "release" | "drop", conversation). Never one whose key is in ``protect``, one with a job, one a fork's pull
        reads (``host_pins``), a wanted one (but a wanted one's clean prefix: it loses no rows). "reclaim": clean
        prefixes of conversations in the pool, most recently used first (``newer``: only of conversations used more
        recently than it, and nothing else: what write-behind may take). "release": backed parked conversations,
        least recently used first. "drop": only without a disk tier that is on: the other parked conversations,
        least recently used first."""
        prefixes = [
            c for c in self.conversations.values() if c.frames and c.host and c.job is None and c.key not in protect
        ]
        if newer is not None:
            prefixes = [c for c in prefixes if (c.last_use, c.seq) > (newer.last_use, newer.seq)]
        for c in sorted(prefixes, key=lambda c: (-c.last_use, -c.seq)):
            yield "reclaim", c
        if newer is not None:
            return
        wanted = self._wanted_keys()
        parked = [
            c
            for c in self.host_lru()
            if c.key not in protect and c.job is None and c.host_pins == 0 and c.key not in wanted
        ]
        for c in parked:
            if self._backed(c):
                yield "release", c
        if not self.disk_on:
            for c in parked:
                if not self._backed(c):
                    yield "drop", c

    def _host_now(self, protect) -> int:
        """Host frames free plus those the candidates (``_host_candidates``) could give up at once."""
        if self.host is None:
            return 0
        return self.host.free + sum(len(c.host) for _, c in self._host_candidates(protect))

    def _host_room(self, need: int, protect, newer: Optional[Conversation] = None) -> bool:
        """At least ``need`` host frames free, by applying the candidates in order (``newer``: see
        ``_host_candidates``). Nothing is applied unless the answer is True."""
        if self.host is None or need > self.host.num_frames:
            return False
        if self.host.free >= need:
            return True
        plan, room = [], self.host.free
        for what, c in self._host_candidates(protect, newer):
            if room >= need:
                break
            plan.append((what, c))
            room += len(c.host)
        if room < need:
            return False
        for what, c in plan:
            if what == "reclaim":
                self._reclaim(c)
            elif what == "release":
                self._release(c)
            else:
                self._drop_host(c)
        return True

    def _host_avail(self, requester: Conversation) -> int:
        """The most host frames a wait for spills could ever give ``requester``: the host tier minus its own host
        frames, minus those of the other wanted conversations, minus those of parked conversations without a disk
        copy that the disk tier cannot take (its free frames plus those of disk-only conversations that may be
        dropped and of disk prefixes that may be reclaimed, used up least recently used first; a conversation with a
        clean disk prefix needs only the frames above it). Jobs in flight and fork pins are not subtracted: they end
        without the requester."""
        wanted = self._wanted_keys()
        avail = self.host.num_frames - len(requester.host)
        for c in self.conversations.values():
            if c is not requester and c.key in wanted:
                avail -= len(c.host)
        cap = self.disk.free + sum(len(c.disk) for c in self._disk_droppable() + self._disk_prefixes())
        for c in self.host_lru():
            if c is requester or c.key in wanted or c.job is not None or c.host_pins or self._backed(c):
                continue
            need = len(c.host) - min(c.disk_clean, len(c.host))
            if need <= cap:
                cap -= need
            else:
                avail -= len(c.host)
        return avail

    # ---- the disk tier -------------------------------------------------------------------------------------------
    def _queue_job(self, kind: str, conv: Conversation, pairs: list) -> Job:
        assert pairs and conv.job is None
        self._jobs += 1
        job = conv.job = Job(self._jobs, kind, conv.key, pairs)
        self._io.append(job)
        return job

    def _disk_droppable(self) -> list:
        """Disk-only conversations that may be dropped for disk room (no job, not wanted), least recently used
        first."""
        wanted = self._wanted_keys()
        return sorted(
            (
                c
                for c in self.conversations.values()
                if c.disk_cached > 0 and not c.host and not c.frames and c.job is None and c.key not in wanted
            ),
            key=lambda c: (c.last_use, c.seq),
        )

    def _disk_prefixes(self) -> list:
        """Conversations in the pool whose clean disk prefix may be given up for disk room (nothing is lost: their
        next spill writes those frames again), most recently used first; not a wanted one."""
        wanted = self._wanted_keys()
        return sorted(
            (
                c
                for c in self.conversations.values()
                if c.frames and c.disk and c.job is None and c.key not in wanted
            ),
            key=lambda c: (-c.last_use, -c.seq),
        )

    def _drop_disk(self, conv: Conversation, count: bool = True) -> None:
        """Give a conversation's disk frames back. ``count``: its rows are gone (prefilled again when it returns)."""
        if conv.disk:
            self.disk.give(conv.disk)
        lost = conv.disk_cached if count else 0
        conv.disk, conv.disk_cached, conv.disk_clean = [], 0, 0
        self.changes += 1
        if lost:
            self.stats.evicted_tokens += lost
            conv.evicted_cached = max(conv.evicted_cached, lost)
            if self.on_evict is not None:
                self.on_evict(conv)

    def _disk_room(self, need: int) -> bool:
        """At least ``need`` disk frames free: by giving up clean disk prefixes of conversations in the pool (nothing
        is lost), then by dropping least recently used disk-only conversations that no waiting request wants.
        Nothing is given up unless the answer is True."""
        if self.disk.free >= need:
            return True
        plan, room = [], self.disk.free
        for c in self._disk_prefixes() + self._disk_droppable():
            if room >= need:
                break
            plan.append(c)
            room += len(c.disk)
        if room < need:
            return False
        for c in plan:
            if c.frames:
                self.stats.disk_reclaims += 1
                self.stats.disk_reclaimed_frames += len(c.disk)
                self._drop_disk(c, count=False)
                continue
            self.stats.disk_drops += 1
            self.stats.disk_dropped_tokens += c.disk_cached
            self._drop_disk(c)
        return True

    def plan_spills(self) -> None:
        """Queue spills, least recently used parked conversation first, until the host frames that could be had at
        once plus those of the spills in flight reach max(host_low_frames, what a waiting request needs). Skips
        conversations with a job, with a whole disk copy (backed), one a fork's pull reads, and wanted ones (about to
        leave the host tier by a pull). A conversation with a clean disk prefix spills only the frames above it. At
        most ``disk_jobs`` spills are queued or running at a time. Makes room on disk by giving up disk prefixes and
        dropping disk-only conversations (``_disk_room``)."""
        if not self.disk_on:
            return
        spills = [j for j in self._io if j.kind == "spill"]
        inflight = sum(len(self.conversations[j.key].host) for j in spills)  # (done: all of it can be released)
        now = self._host_now(())
        if now >= self._host_want:
            self._host_want = 0
        target = max(self.host_low_frames, self._host_want)
        wanted = self._wanted_keys()
        parked = self.host_lru()
        self._disk_blocked &= {c.key for c in parked}
        for conv in parked:
            if now + inflight >= target or len(spills) >= self.disk_jobs:
                break
            if conv.job is not None or conv.host_pins or self._backed(conv) or conv.key in wanted:
                continue
            need = len(conv.host) - conv.disk_clean
            if need <= 0:  # (the disk prefix holds every frame: only its count of valid positions was behind)
                conv.disk_cached = conv.host_cached
                now += len(conv.host)
                continue
            if len(conv.host) > self.disk.num_frames or not self._disk_room(need):
                # (one the disk tier cannot take now is passed over, as _host_avail counts on: a smaller one behind
                # it may fit; counted once until it is spilled or leaves the host tier)
                if conv.key not in self._disk_blocked:
                    self._disk_blocked.add(conv.key)
                    self.stats.disk_full += 1
                continue
            self._disk_blocked.discard(conv.key)
            conv.disk.extend(self.disk.take(need))
            pairs = [(conv.host[k], conv.disk[k]) for k in range(conv.disk_clean, len(conv.host))]
            spills.append(self._queue_job("spill", conv, pairs))
            inflight += len(conv.host)
            self.stats.disk_peak_frames = max(self.stats.disk_peak_frames, self.disk.used)

    def take_io(self) -> list:
        """Spill and load jobs not yet handed to the engine, loads first (their state is left as it is: the caller
        calls ``io_started`` once the engine took each). A spill reads the host frames of a parked conversation only
        (its push is done), and host frames a pull read go back only when it is done, so no device job is in the
        way of a disk job."""
        queued = [j for j in self._io if j.state == "queued"]
        return [j for j in queued if j.kind == "load"] + [j for j in queued if j.kind == "spill"]

    def io_started(self, job: Job) -> None:
        assert job.state == "queued" and job in self._io, job
        job.state = "running"

    def io_done(self, job_id: int, error: Optional[str] = None) -> None:
        """A spill or load handed to the engine has ended (``error``: why it failed). Only now are the frames of an
        aborted job given back: no host thread is in them any more."""
        self.changes += 1
        orphan = self._orphans.pop(job_id, None)
        if orphan is not None:
            if orphan.orphan["host"]:
                self.host.give(orphan.orphan["host"])
            if orphan.orphan["disk"]:
                self.disk.give(orphan.orphan["disk"])
            return
        job = next((j for j in self._io if j.id == job_id), None)
        assert job is not None and job.state == "running", (job_id, job)
        self._io.remove(job)
        conv = self.conversations[job.key]
        assert conv.job is job
        conv.job = None
        job.done = len(job.pairs) if error is None else job.done
        job.state, job.error = ("done", None) if error is None else ("failed", error)
        if job.kind == "spill":
            if error is None:
                conv.disk_cached = conv.host_cached
                conv.disk_clean = len(conv.disk)
                self._spill_errors = 0
                self.stats.disk_spills += 1
                self.stats.disk_spilled_frames += len(job.pairs)
            else:  # (the frames below the clean prefix were not written: they stay)
                self.disk.give(conv.disk[conv.disk_clean :])
                del conv.disk[conv.disk_clean :]
                self.stats.disk_errors += 1
                self._spill_errors += 1
                if self._spill_errors >= 3 and self.disk_off is None:
                    self.disk_off = error
        elif error is None:
            conv.host_cached = conv.disk_cached
            self.touch(job.key)
            self.stats.disk_loads += 1
            self.stats.disk_loaded_frames += len(job.pairs)
            self.stats.disk_loaded_tokens += conv.disk_cached
        else:
            self.host.give(conv.host)
            conv.host, conv.host_clean = [], 0
            self.stats.disk_load_failures += 1
            self._drop_disk(conv)

    def take_aborted(self) -> list:
        """Ids of running jobs aborted since the last call (the caller passes them on: ``engine.disk_abort``)."""
        out, self._aborted = self._aborted, []
        return out

    def _abort_io(self, conv: Conversation) -> None:
        """Abort the conversation's spill or load. Queued: removed, its frames back at once. Running: detached (an
        orphan) and owning the frames its host threads write (a spill's disk frames, a load's host frames) until
        ``io_done``."""
        job = conv.job
        conv.job = None
        self._io.remove(job)
        running = job.state == "running"
        job.state = "aborted"
        if job.kind == "spill":  # (its clean disk prefix was not written by it: it stays)
            mine, conv.disk = conv.disk[conv.disk_clean :], conv.disk[: conv.disk_clean]
        else:
            mine, conv.host, conv.host_clean = conv.host, [], 0
        if running:
            job.orphan = {"host": [], "disk": mine} if job.kind == "spill" else {"host": mine, "disk": []}
            self._orphans[job.id] = job
            self._aborted.append(job.id)
        else:
            (self.disk if job.kind == "spill" else self.host).give(mine)
        self.changes += 1

    def pending(self, key) -> Optional[str]:
        """Why a request for the conversation waits without holding the admission line: "load" (its load is queued
        or in flight), "pull" (a fork from it waits for its own request's pull), "fork" (a fork's pull reads its
        host frames: it cannot move until that is done), or None."""
        conv = self.conversations.get(key)
        if conv is not None and conv.host_pins:
            return "fork"
        if conv is not None and conv.job is not None and conv.job.kind in ("load", "pull"):
            return conv.job.kind
        return None

    def _load(self, conv: Conversation, patient: bool) -> str:
        """A request for a conversation on disk only: "queued" (a load into fresh host frames), "wait" (no host
        room now, a spill can make it), "lost" (larger than the host tier, or no room and no patience: the disk
        copy is dropped and counted)."""
        need = len(conv.disk)
        if self.host is None or need > self.host.num_frames:
            self._drop_disk(conv)
            return "lost"
        if not self._host_room(need, {conv.key}):
            if not patient:
                self._drop_disk(conv)
                return "lost"
            self._host_want = max(self._host_want, need)
            return "wait"
        conv.host = self.host.take(need)
        conv.host_clean = need
        self._queue_job("load", conv, list(zip(conv.disk, conv.host)))
        self.touch(conv.key)
        self.stats.host_peak_frames = max(self.stats.host_peak_frames, self.host.used)
        return "queued"

    def reserve(self, key, tokens: int, evict: bool = True, patient: bool = True) -> bool:
        """Make the conversation hold the frames of ``tokens`` positions. Grows by allocation (evicting least
        recently used idle conversations when the pool is short and ``evict``), shrinks by freeing tail frames.
        False: it does not fit now; call again when the store changed (``changes``). An eviction is two-phase: a
        victim whose rows go to the host tier keeps its pool frames until its push is done, so a reserve that needs
        them queues the pushes and answers False ("push"); the frames then go to whoever asks first. With a disk
        tier that is on and ``patient``, it is also False, with nothing changed, while the victims' rows need host
        room that a spill can make (H1)."""
        self.refused = None
        need = self.frames_for(tokens)
        if need > self.pool.num_frames or need > self.table_frames:
            raise ValueError(
                f"{tokens} tokens: {need} frames, the pool has {self.pool.num_frames}, a table {self.table_frames}"
            )
        conv = self.conversations.get(key)
        if conv is None:
            self._created += 1
            conv = self.conversations[key] = Conversation(key, seq=self._created)
        have = len(conv.frames)
        if need < have:
            assert conv.job is None, f"{key!r}: frames given back while a job names them ({conv.job})"
            tail = conv.frames[need:]
            del conv.frames[need:]
            for f in tail:
                self.owner[f] = None
            self.pool.give(tail)
            self.stats.frames_freed += len(tail)
            self.changes += 1
            conv.cached = min(conv.cached, need * self.frame_tokens)
            if conv.host:  # (the clean prefix is cut with the frames)
                conv.host_clean = min(conv.host_clean, need)
                self._give_host(conv, conv.host_clean)
                conv.host_cached = min(conv.host_cached, conv.host_clean * self.frame_tokens)
            if conv.disk:  # (and the clean disk prefix)
                self._cut_disk(conv, need)
            self._changed(conv)
        elif need > have:
            extra = need - have
            if self.pool.free < extra and not self._make_room(conv, extra, evict, patient):
                return False
            new = self.pool.take(extra)
            for f in new:
                assert self.owner[f] is None
                self.owner[f] = key
            conv.frames.extend(new)
            self.stats.allocations += 1
            self.stats.frames_allocated += extra
            self.stats.peak_frames = max(self.stats.peak_frames, self.pool.used)
            self.stats.peak_conversations = max(
                self.stats.peak_conversations, sum(1 for c in self.conversations.values() if c.frames)
            )
            self._changed(conv)
        conv.tokens = tokens
        return True

    def _make_room(self, conv: Conversation, extra: int, evict: bool, patient: bool) -> bool:
        """``extra`` free pool frames for ``conv`` by evicting least recently used idle conversations. Pool frames
        that pushes of earlier evictions free when done (``coming``) count as room on the way."""
        coming = sum(
            len(c.frames)
            for c in self.conversations.values()
            if c is not conv and c.job is not None and c.job.kind == "push" and c.job.then == "free"
        )
        victims, room = [], self.pool.free + coming
        if evict:
            for other in self.lru():
                if room >= extra:
                    break
                if self._evictable(other, conv):
                    victims.append(other)
                    room += len(other.frames)
        if room < extra:
            self.stats.waits += 1
            self.refused = "room"
            return False
        protect = {conv.key} | {v.key for v in victims}
        if self.host is not None and victims:
            # host room for every victim's dirty frames before anything changes: (1) there now (free frames,
            # reclaimed prefixes, releases; without a disk tier also drops); (2) a spill can make it and the request
            # may wait: nothing changes (H1); (3) it cannot (H2) or the request has waited long enough (H3): the
            # victims without room lose their rows (their clean prefixes stay)
            need_host = sum(self._dirty(v) for v in victims)
            now = self._host_now(protect)
            # (the victims' own clean prefixes stay theirs: no spill can make them room for the victims' pushes)
            wait = need_host > now and self.disk_on and patient
            if wait and need_host <= self._host_avail(conv) - sum(len(v.host) for v in victims):
                # (plan_spills measures its target without protection: the prefixes protected here are added)
                self._host_want = max(self._host_want, need_host + self._host_now(()) - now)
                self.stats.tier_waits += 1
                self.refused = "tier"
                return False
        for other in victims:
            self._leave(other, protect)
        if self.pool.free >= extra:
            return True
        self.stats.push_waits += 1
        self.refused = "push"
        return False

    def pin(self, key) -> None:
        self.conversations[key].pins += 1

    def unpin(self, key) -> None:
        conv = self.conversations[key]
        assert conv.pins > 0
        conv.pins -= 1

    def begin(
        self, key, tokens: int, shared_prefix: Optional[int] = None, evict: bool = True, patient: bool = True
    ) -> Optional[Grant]:
        """A request for the conversation: ``tokens`` = prompt + the most it may generate, ``shared_prefix`` = how
        many prompt positions equal the conversation's previous prompt (None: all that is cached). Reserves, pins,
        and says where the prefill restarts. None: no room yet, nothing of the conversation changed (pushes of
        victims may have been queued: ask again when ``changes`` moved); or (the disk tier) its load is queued or in
        flight (``pending(key)`` says "load"). ``patient`` False: no wait for a tier where a lossy way exists (H3).
        ``refused`` says why a None was given. A parked conversation's rows come back by a pull job (``Grant.job``):
        the request reads them once the job is done."""
        self.refused = None
        conv = self.conversations.get(key)
        if conv is not None and conv.host_pins:  # (a fork's pull reads its host frames: it stays as it is until then)
            self.refused = "fork"
            return None
        if conv is not None and conv.job is not None and conv.job.kind == "pull" and conv.job.src is not None:
            return self._begin_forked(conv, tokens)
        if conv is not None and conv.job is not None and conv.job.kind == "load":
            self.stats.io_waits += 1
            self.refused = "load"
            return None
        if conv is not None and not conv.frames and not conv.host and conv.disk_cached > 0 and conv.job is None:
            got = self._load(conv, patient)  # (on disk only: loaded into host frames first)
            if got != "lost":
                self.refused = "load" if got == "queued" else "host"
                return None
        assert conv is None or conv.job is None or conv.job.kind in ("push", "spill"), conv.job
        pushing = conv is not None and conv.job is not None and conv.job.kind == "push"
        if pushing and self.frames_for(tokens) <= len(conv.frames):
            self._abort_push(conv)  # (A2 first: the reserve below gives frames back and cannot fail)
            pushing = False
        parked = conv is not None and not conv.frames and conv.host_cached > 0
        before = list(conv.frames) if conv is not None else []
        if not self.reserve(key, tokens, evict=evict, patient=patient):
            return None
        conv = self.conversations[key]
        if pushing:  # A2: the request has its room; the frames pushed so far are its clean prefix
            self._abort_push(conv)
        if conv.job is not None:  # (a spill of it: the request goes on from the host copy, which a pull only reads)
            assert conv.job.kind == "spill", conv.job
            self._abort_io(conv)
            self.stats.disk_spills_aborted += 1
        conv.pins += 1
        self.touch(key)
        F = self.frame_tokens
        n = 0
        if parked:  # pull back the frames of what this request keeps (the rest is overwritten anyway)
            ask = conv.host_cached if shared_prefix is None else min(shared_prefix, conv.host_cached)
            n = min(self.frames_for(min(ask, conv.host_cached)), len(conv.host), len(conv.frames))
            conv.cached = min(conv.host_cached, n * F)
            self.stats.host_restores += 1
            self.stats.host_restored_frames += n
            self.stats.host_restored_tokens += conv.cached
        want = conv.cached if shared_prefix is None else shared_prefix
        keep = min(conv.cached, want)
        # On a finer grid the restart never keeps the conversation's LAST cached row: the previous request's first
        # decode pass wrote it over the prefill's (the step of the last prompt token), so a prompt that keeps all of
        # the previous one and ends on the grid would otherwise restart above a decode-written row; with this the
        # rows below a restart are the prefill's, as in a prompt brought in fresh. (On the period the restart is
        # left as it always was.)
        rows = keep if self.grid == PERIOD else min(keep, max(conv.cached - 1, 0))
        restart = rows // self.grid * self.grid
        reprefill = max(min(want, conv.evicted_cached) - keep, 0)
        self.stats.reprefill_tokens += reprefill
        conv.evicted_cached = 0
        conv.cached = keep  # what follows is overwritten by this request's prefill and decode
        # The request writes pool rows from restart on (whole frames copied out from frame restart // F) and its
        # first decode pass row n - 1, which lies below restart only when restart == n: the frames below
        # max(restart - 1, 0) // F are written by nobody, so their host copy stays clean
        first = max(restart - 1, 0) // F
        if conv.disk:  # (the same holds for the disk copy: its frames from ``first`` on are about to change)
            self._cut_disk(conv, first)
        job = None
        if parked:
            clean_after = min(n, first)
            if n:
                pairs = [(conv.host[k], conv.frames[k]) for k in range(n)]
                job = self._queue_device("pull", conv, pairs, urgent=True, clean_after=clean_after)
            else:
                self._settle(conv, 0)
        elif conv.host_clean > first:
            conv.host_clean = first
            self._give_host(conv, first)
            conv.host_cached = min(conv.host_cached, first * F)
        return Grant(
            keep=keep,
            restart=restart,
            frames=list(conv.frames),
            new_frames=conv.frames[len(before) :] if conv.frames[: len(before)] == before else list(conv.frames),
            reprefill=reprefill,
            restored=n,
            job=job,
        )

    def end(self, key, cached: int, trim: bool = False) -> None:
        """The request returned: ``cached`` prompt positions are valid for the next one (the AgentX client's next
        prompt continues the PROMPT, not the generated tokens). ``trim``: give back the frames beyond them."""
        conv = self.conversations[key]
        self.unpin(key)
        assert cached <= len(conv.frames) * self.frame_tokens
        conv.cached = cached
        self.touch(key)
        self.changes += 1
        if trim and conv.pins == 0:
            self.reserve(key, cached)

    def _begin_forked(self, conv: Conversation, tokens: int) -> Grant:
        """``begin`` of a fork's destination whose pull from the source's host frames is in flight: ``fork``
        reserved the whole request, so nothing is allocated; the grant carries the pull (the request reads its rows
        once it is done)."""
        job = conv.job
        assert conv.pins == 0 and conv.row is None and job.state in ("queued", "running"), (conv.key, job)
        if self.frames_for(tokens) > len(conv.frames):  # (a caller that asks for more than fork reserved)
            raise ValueError(f"{conv.key!r}: {tokens} tokens, fork reserved {len(conv.frames)} frames")
        conv.pins += 1
        self.touch(conv.key)
        keep = conv.cached
        rows = keep if self.grid == PERIOD else min(keep, max(conv.cached - 1, 0))
        restart = rows // self.grid * self.grid
        conv.evicted_cached = 0
        return Grant(
            keep=keep,
            restart=restart,
            frames=list(conv.frames),
            new_frames=list(conv.frames),
            reprefill=0,
            restored=len(job.pairs),
            job=job,
        )

    def fork(
        self, src_key, dst_key, tokens: int, total: Optional[int] = None, patient: bool = True
    ) -> Optional[list]:
        """A new conversation whose first ``tokens`` positions (down to the stripe period) equal ``src``'s. Returns
        the (source pool frame, destination pool frame) pairs to copy inside the pool (``engine.copy_pool``) for a
        source in the pool; [] when the copy is a pull job from the source's host frames (a source in the host tier:
        the destination's ``job``, found on the grant of the ``begin`` that follows). Frames are never shared.
        ``total``: the positions of the whole request (prompt + what it may generate): the destination is reserved
        for max(tokens, total) at once, so that the ``begin`` that follows takes no frame and cannot fail. None: wait
        (``refused`` says why: "room", "tier", "push"; "pull" the source's own pull is in flight, "load" / "host" the
        source is on disk only and is loaded first: ``pending(src_key)`` is not None then); the destination then
        holds nothing. The source is protected by the fork itself (its pins while the destination is reserved; its
        host_pins while the pull reads its host frames)."""
        self.refused = None
        src = self.conversations[src_key]
        assert dst_key not in self.conversations or self.state(dst_key) == "none", dst_key
        created = dst_key not in self.conversations
        if src.job is not None and src.job.kind == "pull":  # (its rows are not in the pool yet: after its pull)
            self.refused = "pull"
            return None
        if src.job is not None and src.job.kind == "load":  # (into host frames first)
            self.stats.io_waits += 1
            self.refused = "load"
            return None
        if not src.frames and not src.host and src.disk_cached > 0 and src.job is None:
            got = self._load(src, patient)  # (on disk only: loaded into host frames first)
            if got != "lost":
                self.refused = "load" if got == "queued" else "host"
                return None
        reserved = lambda n: self._fork_reserve(dst_key, max(n, total or 0), created, patient)  # noqa: E731
        if src.frames:  # the source is in the pool (or being pushed): a copy inside the pool
            tokens = min(tokens, src.cached) // PERIOD * PERIOD
            src.pins += 1
            try:
                ok = reserved(tokens)
            finally:
                src.pins -= 1
            if not ok:
                return None
            if src.job is not None:  # (a push of it: A2, it stays in the pool; its copy is read now)
                assert src.job.kind == "push", src.job
                self._abort_push(src)
            dst = self.conversations[dst_key]
            dst.cached = tokens
            self.stats.forks += 1
            return list(zip(src.frames[: self.frames_for(tokens)], dst.frames))
        # the source is parked (in the host tier, perhaps being spilled), or holds nothing any more
        tokens = min(tokens, src.host_cached) // PERIOD * PERIOD
        src.host_pins += 1  # (first: the reserve below may look for host room, and the source must not give its up)
        try:
            ok = reserved(tokens)
        finally:
            src.host_pins -= 1
        if not ok:
            return None
        dst = self.conversations[dst_key]
        dst.cached = tokens
        self.stats.forks += 1
        n = self.frames_for(tokens)
        if n:
            src.host_pins += 1  # (dropped when the pull is done or aborted)
            pairs = [(src.host[k], dst.frames[k]) for k in range(n)]
            self._queue_device("pull", dst, pairs, urgent=True, src=src_key)
            self.stats.fork_pulls += 1
            self.stats.fork_pulled_frames += n
        return []

    def _fork_reserve(self, dst_key, tokens: int, created: bool, patient: bool) -> bool:
        """``reserve`` for a fork's destination; a destination this fork created is forgotten again when it fails."""
        if self.reserve(dst_key, tokens, patient=patient):
            return True
        if created and dst_key in self.conversations and self.state(dst_key) == "none":
            del self.conversations[dst_key]
        return False

    # ---- decode rows -----------------------------------------------------------------------------------------------
    def _changed(self, conv: Conversation) -> None:
        if conv.row is not None:
            self.table_version += 1

    def bind(self, row: int, key) -> None:
        """Decode row ``row`` serves the conversation from the next pass on."""
        conv = self.conversations[key]
        assert self.binding[row] is None, f"row {row} is bound to {self.binding[row]!r}"
        assert conv.row is None, f"{key!r} is already on row {conv.row}"
        assert conv.job is None, f"{key!r} is bound while a job names its frames ({conv.job})"  # (J2)
        self.binding[row], conv.row = key, row
        self.table_version += 1

    def unbind(self, row: int) -> None:
        key = self.binding[row]
        if key is not None:
            self.conversations[key].row = None
            self.binding[row] = None
            self.table_version += 1

    def free_row(self) -> Optional[int]:
        for row, key in enumerate(self.binding):
            if key is None:
                return row
        return None

    def frame_ids(self, row: int) -> list:
        """The frames of the conversation on ``row`` (``table_frames`` entries, UNMAPPED where it has none)."""
        key = self.binding[row]
        frames = self.conversations[key].frames if key is not None else []
        return list(frames) + [UNMAPPED] * (self.table_frames - len(frames))

    def table(self, geometry, rows: Optional[range] = None) -> array:
        """The table of a kind's pool tensor as a flat uint32 array, ``[rows, table_frames]`` row-major: entry
        (row, k) = byte offset, inside a DRAM bank, of the layer-0 shard of the frame that holds the row's stripe
        rows [256 k, 256 k + 256) (kernels/kv_frames.hpp). One array serves every chip, bank and layer."""
        out = array("I")
        for row in range(self.rows) if rows is None else rows:
            out.extend(UNMAPPED if f == UNMAPPED else geometry.frame_base(f) for f in self.frame_ids(row))
        return out

    def tables(self) -> dict:
        """{"frames": per decode row its conversation's pool frames in order (an unbound row: none)}: what the
        engine's ``write_tables`` is handed. The device's own byte tables are made from "frames" by the model (its
        pool tensors' geometry is the model's: tt-metal's fused/kv_store/manager.py adds them for its tests)."""
        return {"frames": [[f for f in self.frame_ids(row) if f != UNMAPPED] for row in range(self.rows)]}

    def mapped_tokens(self, row: int) -> int:
        """Positions the row's conversation has frames for: an append beyond them needs ``reserve`` first."""
        key = self.binding[row]
        return len(self.conversations[key].frames) * self.frame_tokens if key is not None else 0

    # ---- workbench prefill (KV_STORE.md 4, 3b) ---------------------------------------------------------------------
    def copy_in(self, key, restart: int) -> list:
        """(pool frame, workbench frame) pairs that put the prefix [0, restart) of the conversation into the
        workbench slot before a prefill that restarts at ``restart``."""
        conv = self.conversations[key]
        n = self.frames_for(restart)
        assert n <= len(conv.frames)
        return [(conv.frames[k], k) for k in range(n)]

    def copy_out(self, key, start: int, end: int) -> list:
        """(workbench frame, pool frame) pairs that bring the rows [start, end) a prefill wrote back to the pool.
        A frame the prefill only part-wrote is whole in the workbench (its start was copied in), so whole frames
        are copied."""
        conv = self.conversations[key]
        first, last = start // self.frame_tokens, self.frames_for(end)
        assert last <= len(conv.frames), f"{end} tokens are beyond the {len(conv.frames)} frames reserved"
        return [(k, conv.frames[k]) for k in range(first, last)]

    # ---- invariants ----------------------------------------------------------------------------------------------
    def check(self) -> None:
        """Every frame is free or owned by exactly one conversation; the books agree; tables show bound rows."""
        seen = {}
        for key, conv in self.conversations.items():
            assert len(conv.frames) == self.frames_for(conv.tokens), (key, len(conv.frames), conv.tokens)
            assert conv.cached <= len(conv.frames) * self.frame_tokens
            for f in conv.frames:
                assert f not in seen, f"frame {f} is held by {seen[f]!r} and {key!r}"
                seen[f] = key
                assert self.owner[f] == key and not self.pool.is_free(f)
            assert (conv.row is None) or self.binding[conv.row] == key
        assert len(seen) == self.pool.used <= self.pool.num_frames
        assert sum(1 for o in self.owner if o is not None) == len(seen)
        held, dheld = {}, {}
        F = self.frame_tokens
        for key, conv in self.conversations.items():
            job = conv.job
            device = job is not None and job.kind in ("push", "pull")
            assert conv.host_cached == 0 or conv.host, (key, conv.host, conv.host_cached)
            assert conv.host_cached <= len(conv.host) * F
            assert 0 <= conv.host_clean <= len(conv.host), (key, conv.host_clean, len(conv.host))
            if conv.frames and job is None:  # C2: a clean prefix, or no host frame
                assert len(conv.host) == conv.host_clean <= len(conv.frames), (key, conv.host_clean, conv.frames)
                assert conv.host_cached <= conv.host_clean * F, (key, conv.host_cached, conv.host_clean)
            if not conv.frames:  # (no pool frames: no device job; the host copy is whole or none)
                assert not device, (key, job)
                assert conv.host_clean == len(conv.host), (key, conv.host_clean, conv.host)
                assert not conv.host or (conv.pins == 0 and conv.row is None), f"{key!r} is parked and in use"
            # D3: a conversation in the pool holds at most a clean disk prefix
            assert 0 <= conv.disk_clean <= len(conv.disk), (key, conv.disk_clean, conv.disk)
            if not (job is not None and job.kind == "spill"):
                assert conv.disk_clean == len(conv.disk), (key, conv.disk_clean, conv.disk, job)
            if conv.frames:
                assert conv.disk_cached <= conv.disk_clean * F, (key, conv.disk_cached, conv.disk_clean)
            assert conv.disk_cached == 0 or conv.disk, (key, conv.disk, conv.disk_cached)
            assert conv.disk_cached <= len(conv.disk) * F
            # a fork's pull reads the host frames of a source that stays as it is (state host or spilling)
            pulls = sum(1 for j in self._dev if j.kind == "pull" and j.src == key)
            assert conv.host_pins == pulls, (key, conv.host_pins, pulls)
            if conv.host_pins:
                assert not conv.frames and conv.host_cached > 0 and conv.pins == 0, key
                assert job is None or job.kind == "spill", (key, job)
            if conv.host and conv.host_cached == 0:  # D4: host frames without a valid copy only under a load or push
                assert job is not None and job.kind in ("load", "push"), (key, job)
            if conv.disk and conv.disk_cached == 0:
                assert job is not None and job.kind == "spill" and conv.disk_clean == 0, (key, job)
            if job is not None:
                assert job.key == key and job.state in ("queued", "running"), (key, job)
                assert job.id not in self._orphans  # D7
                assert conv.row is None, (key, job)  # J2
                if job.kind == "push":
                    assert job in self._dev and conv.pins == 0 and job.then in ("free", "keep"), (key, job)
                    fc = self.frames_for(conv.cached)
                    assert len(conv.host) == fc > conv.host_clean, (key, conv.host, conv.host_clean, conv.cached)
                    assert job.pairs == [(conv.frames[k], conv.host[k]) for k in range(conv.host_clean, fc)], key
                    assert 0 <= job.done < len(job.pairs), job
                elif job.kind == "pull" and job.src is not None:  # a fork's: the source's host frames
                    src = self.conversations[job.src]
                    assert job in self._dev and conv.pins <= 1 and not conv.host and not conv.disk, (key, job)
                    n = len(job.pairs)
                    assert n <= len(src.host) and n <= len(conv.frames), (key, job)
                    assert job.pairs == [(src.host[k], conv.frames[k]) for k in range(n)], key
                    assert 0 <= job.done < n and conv.cached <= n * F, job
                elif job.kind == "pull":
                    assert job in self._dev and conv.pins >= 1 and conv.host_cached > 0, (key, job)
                    assert conv.host_clean == len(conv.host), (key, job)  # (own pull: the parked copy, untouched)
                    n = len(job.pairs)
                    assert job.pairs == [(conv.host[k], conv.frames[k]) for k in range(n)], key
                    assert 0 <= job.done < n and job.clean_after <= n, job
                else:
                    assert job in self._io, (key, job)
                    assert conv.pins == 0 and not conv.frames, (key, job)  # D5
                    if job.kind == "load":
                        assert conv.host and conv.host_cached == 0 and conv.disk_cached > 0, (key, job)
                        assert job.pairs == list(zip(conv.disk, conv.host)), (key, job)
                    else:  # D4: a spill writes the frames above the clean disk prefix
                        assert conv.host_cached > 0 and len(conv.disk) == len(conv.host) > conv.disk_clean, key
                        assert conv.disk_cached <= conv.disk_clean * F, (key, conv.disk_cached, conv.disk_clean)
                        pairs = [(conv.host[k], conv.disk[k]) for k in range(conv.disk_clean, len(conv.host))]
                        assert job.pairs == pairs, (key, job)
            for h in conv.host:
                assert h not in held, f"host frame {h} is held by {held[h]!r} and {key!r}"
                held[h] = key
                assert not self.host.is_free(h)
            for d in conv.disk:
                assert d not in dheld, f"disk frame {d} is held by {dheld[d]!r} and {key!r}"
                dheld[d] = key
                assert not self.disk.is_free(d)
        for job in self._dev:
            assert self.conversations[job.key].job is job, job
        for job in self._io:
            assert self.conversations[job.key].job is job, job
        for job_id, job in self._orphans.items():  # D2, D7: an orphan holds its frames until io_done
            assert job.state == "aborted" and job.orphan is not None, job
            for h in job.orphan["host"]:
                assert h not in held, f"host frame {h} is held by {held[h]!r} and orphan {job_id}"
                held[h] = ("orphan", job_id)
            for d in job.orphan["disk"]:
                assert d not in dheld, f"disk frame {d} is held by {dheld[d]!r} and orphan {job_id}"
                dheld[d] = ("orphan", job_id)
        assert self.host is None or len(held) == self.host.used, (len(held), self.host.used)
        assert self.disk is None or len(dheld) == self.disk.used, (len(dheld), self.disk.used)
        in_tables = set()
        for row, key in enumerate(self.binding):
            ids = self.frame_ids(row)
            if key is None:
                assert all(f == UNMAPPED for f in ids)
                continue
            conv = self.conversations[key]
            assert conv.row == row and ids[: len(conv.frames)] == conv.frames
            assert all(f == UNMAPPED for f in ids[len(conv.frames) :])
            assert not in_tables & set(conv.frames), f"row {row}: a frame is in two rows' tables"
            in_tables |= set(conv.frames)


class PrefixIndex:
    """Which conversation holds the longest prefix of a prompt, at the grain a prefill can restart on (4096
    tokens): a chain of block digests, ``digest[k] = H(digest[k - 1], tokens[4096 k : 4096 (k + 1)])``. The engine
    registers a conversation's prompt when a request ends and asks with the next prompt. Forks (two conversations
    that share a start) are told apart by how much of the stored conversation the match covers: the engine
    continues a conversation only when the match reaches its last whole block, otherwise it starts a new one
    (``KvStore.fork`` copies the shared frames)."""

    def __init__(self, block: int = PERIOD):
        self.block = block
        self._owner = {}  # chain digest -> (key, blocks)
        self._chains = {}  # key -> list of digests

    def chain(self, tokens) -> list:
        out, h = [], b""
        for k in range(len(tokens) // self.block):
            m = hashlib.blake2b(h, digest_size=16)
            m.update(array("I", tokens[k * self.block : (k + 1) * self.block]).tobytes())
            h = m.digest()
            out.append(h)
        return out

    def register(self, key, tokens) -> None:
        self.remove(key)
        chain = self.chain(tokens)
        self._chains[key] = chain
        for blocks, h in enumerate(chain, start=1):
            self._owner[h] = (key, blocks)  # the latest conversation to store a prefix answers for it

    def remove(self, key) -> None:
        for h in self._chains.pop(key, ()):
            if self._owner.get(h, (None,))[0] == key:
                del self._owner[h]

    def match(self, tokens) -> tuple:
        """(key, shared tokens, whole blocks the conversation has stored) of the longest stored prefix, or
        (None, 0, 0)."""
        best = (None, 0, 0)
        for h in self.chain(tokens):
            hit = self._owner.get(h)
            if hit is None:
                break
            best = (hit[0], hit[1] * self.block, len(self._chains[hit[0]]))
        return best
