# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (comments and tables written at 120 columns, as the engine tree)

"""The host tier of the Hy4-preview KV store's books (``vllm_tt_plugin.hy4.store``): an eviction that makes room
parks the conversation in host frames, its next request pulls the rows back; pushes and pulls are jobs run in
slices between passes, a victim's pool frames are freed only when its push is done, and a conversation back in the
pool keeps the clean prefix of its host copy. The books are held against a model of the two memories: every frame
of the pool and of the host tier carries the (conversation, frame index, write) it was last written with, the
device jobs are run on it in slices of a size the test chooses (in an order it chooses), frames the store frees
while it keeps their rows in a clean prefix must equal their host frames (``on_clean``), no slice writes a frame a
bound row's table names, and a request must find exactly its own rows."""

import random

import pytest

from vllm_tt_plugin.hy4.store import FRAME_TOKENS as F
from vllm_tt_plugin.hy4.store import UNMAPPED, KvStore


class Memory:
    """What the device would hold: pool frame -> content, host frame -> content. ``slice``: frames a slice of a
    device job (None: a job runs whole); ``rng``: the next slice is of a job chosen at random (else urgent first)."""

    def __init__(self, store, slice=None, rng=None):
        self.store, self.pool, self.host = store, {}, {}
        self.truth = {}  # (key, frame index) -> the write that frame last had
        self.alias = {}  # (key, frame index) -> the content a fork copied there (until its own write)
        self.writes = 0
        self.slice, self.rng = slice, rng
        self.cleaned = 0
        self.slices = 0
        store.on_clean = self.clean

    def clean(self, pairs):
        for p, h in pairs:
            assert self.pool.get(p) == self.host.get(h), (
                p,
                h,
                self.pool.get(p),
                self.host.get(h),
            )
        self.cleaned += len(pairs)

    def expect(self, key, k):
        """What frame ``k`` of the conversation must hold: its own last write, or what a fork copied there."""
        return self.alias.get((key, k)) or (key, k, self.truth[(key, k)])

    def fork(self, src, dst, tokens, total, **kw):
        """``store.fork`` as the loop drives it (asked again while victims' pushes run); a pool copy is done at once,
        a pull is left to the jobs. None: no room even then."""
        store = self.store
        for _ in range(50):
            pairs = store.fork(src, dst, tokens, total=total, **kw)
            store.check()
            if pairs is not None:
                break
            if not [j for j in store.device_jobs() if j.key != dst]:
                return None
            self.run()
        else:
            raise AssertionError("fork never succeeds")
        bound = self.bound_frames()
        for a, b in pairs:
            assert b not in bound
            self.pool[b] = self.pool.get(a)
        for k in range(store.frames_for(store.conversations[dst].cached)):
            self.alias[(dst, k)] = self.expect(src, k)
        return pairs

    def forget(self, key):
        self.store.evict(key)
        self.store.forget(key)
        self.store.check()
        for k in [k for k in self.alias if k[0] == key]:
            del self.alias[k]

    def bound_frames(self) -> set:
        store = self.store
        return {
            f
            for row in range(store.rows)
            for f in store.frame_ids(row)
            if f != UNMAPPED
        }

    def step(self, job, n=None):
        """One slice of ``job``: its next ``n`` pairs (default: the slice size, or the rest)."""
        store = self.store
        n = min(n or self.slice or len(job.pairs), len(job.pairs) - job.done)
        bound = self.bound_frames()
        for a, b in job.pairs[job.done : job.done + n]:
            if job.kind == "push":
                assert a not in bound, f"a push reads pool frame {a} of a bound row"
                self.host[b] = self.pool.get(a)
            else:
                assert job.kind == "pull" and b not in bound, (
                    f"a pull writes pool frame {b} of a bound row"
                )
                self.pool[b] = self.host.get(a)
        store.job_progress(job, n)
        self.slices += 1
        store.check()

    def run(self, urgent=None):
        """Every device job (``urgent``: only those, or only the others) to its end, slice by slice."""
        while True:
            jobs = self.store.device_jobs(urgent)
            if not jobs:
                return
            self.step(self.rng.choice(jobs) if self.rng is not None else jobs[0])

    def begin(self, key, tokens, shared=None, **kw):
        """``store.begin`` as the loop drives it: refused while victims' pushes run, asked again when they ended.
        None: no room even then."""
        store = self.store
        for _ in range(50):
            grant = store.begin(key, tokens, shared_prefix=shared, **kw)
            store.check()
            if grant is not None:
                return grant
            if not store.device_jobs():
                return None
            self.run()
        raise AssertionError("begin never succeeds")

    def open(self, key, prompt, max_new, shared=None, row=None):
        """A request up to its decode: begin, its pull (and whatever else runs meanwhile), the check that what it
        keeps is its own, and its row (``row``: bound to it while other requests come and go)."""
        store = self.store
        grant = self.begin(key, prompt + max_new, shared)
        if grant is None:
            return None
        if grant.job is not None:
            self.run()
            assert grant.job.state == "done"
        conv = store.conversations[key]
        for k in range(
            store.frames_for(grant.keep)
        ):  # the rows this request keeps are its own, as last written
            assert self.pool.get(conv.frames[k]) == self.expect(key, k), (key, k, grant)
        if row is not None:
            store.bind(row, key)
        return grant

    def finish(self, key, grant, prompt, max_new):
        """The request's writes (the prefill's whole frames from restart // F, the decode's rows from prompt - 1
        on), then its end."""
        store = self.store
        conv = store.conversations[key]
        if conv.row is not None:
            store.unbind(conv.row)
        lo = min(grant.restart // F, max(prompt - 1, 0) // F)
        for k in range(lo, store.frames_for(prompt + max_new)):
            self.writes += 1
            self.truth[(key, k)] = self.writes
            self.alias.pop((key, k), None)
            self.pool[conv.frames[k]] = (key, k, self.writes)
        store.end(key, cached=prompt)
        store.check()

    def request(self, key, prompt, max_new, shared=None):
        """One request to its end."""
        grant = self.open(key, prompt, max_new, shared)
        if grant is not None:
            self.finish(key, grant, prompt, max_new)
        return grant


def make(pool, host, slice=None, rng=None, **kw):
    store = KvStore(pool, rows=4, host_frames=host, **kw)
    return store, Memory(store, slice, rng)


# ---- the prototype's cases, with jobs: run whole (test 1) and in slices (test 2) --------------------------------
def case_an_eviction_parks_and_the_next_request_restores(mode):
    store, mem = make(6, 4, **mode)
    assert mem.request("a", 2 * F + 5, 100).reprefill == 0
    assert mem.request("b", F, F).reprefill == 0
    grant = mem.request(
        "c", 3 * F, 0
    )  # a is the least recently used: parked, not dropped
    assert (
        grant is not None and store.stats.host_parks == 1 and store.stats.evictions == 0
    )
    a = store.conversations["a"]
    assert (
        a.frames == []
        and len(a.host) == 3
        and a.host_cached == 2 * F + 5
        and store.cached("a") == 2 * F + 5
    )
    grant = mem.request(
        "a", 3 * F - 1, 1
    )  # back: its rows are pulled, nothing is prefilled again
    assert (grant.keep, grant.restart, grant.reprefill, grant.restored) == (
        2 * F + 5,
        2 * F,
        0,
        3,
    )
    assert (
        store.stats.host_restores == 1 and store.stats.host_restored_tokens == 2 * F + 5
    )
    assert (
        len(a.host) == a.host_clean == 1 and store.state("a") == "pool"
    )  # (the frame below its restart - 1)


def case_a_restore_takes_frames_only_after_their_push(mode):
    store, mem = make(4, 4, **mode)
    for key in "abc":
        assert mem.request(key, 2 * F, 0) is not None  # c parks a
    b_frames = list(store.conversations["b"].frames)
    assert (
        store.begin("a", 2 * F, None) is None and store.refused == "push"
    )  # b's push first, its frames stay b's
    (push,) = store.device_jobs()
    assert (
        push.kind == "push"
        and push.key == "b"
        and store.conversations["b"].frames == b_frames
    )
    mem.run()
    grant = store.begin("a", 2 * F, None)
    assert grant is not None and grant.job.kind == "pull" and grant.restored == 2
    assert (
        {p for p, _ in push.pairs} == {p for _, p in grant.job.pairs} == set(b_frames)
    )  # the very frames
    mem.run()
    mem.finish("a", grant, 2 * F, 0)


def case_a_full_host_tier_drops_its_least_recently_used(mode):
    dropped = []
    store, mem = make(2, 3, on_evict=lambda conv: dropped.append(conv.key), **mode)
    for key in "abc":
        mem.request(key, 2 * F, 0)
    assert (
        store.host_conversations == 1
        and store.stats.host_drops == 1
        and dropped == ["a"]
    )
    grant = mem.request(
        "a", 2 * F, 0, shared=2 * F
    )  # dropped: prefilled again, and counted
    assert grant.keep == 0 and grant.reprefill == 2 * F and grant.restored == 0
    assert (
        dropped == ["a", "b"] and store.conversations["c"].host
    )  # (c parked in the room b's drop made)
    # c comes back while it is the only parked conversation: the room for a's park would be c's own host frames,
    # which are given back only after the pull, so a is dropped (a tier this small swaps nothing)
    grant = mem.request("c", 2 * F, 0, shared=2 * F)
    assert (
        grant.keep == 2 * F
        and grant.reprefill == 0
        and grant.restored == 2
        and dropped == ["a", "b", "a"]
    )


def case_without_a_host_tier_nothing_changes(mode):
    store, mem = make(2, 0, **mode)
    assert store.begin("a", 2 * F, 0) is not None
    store.end("a", cached=2 * F)
    assert store.begin("b", 2 * F, 0) is not None
    assert (
        store.device_jobs() == []
        and store.stats.evictions == 1
        and store.stats.host_parks == 0
    )
    assert store.conversations["a"].evicted_cached == 2 * F


def case_an_explicit_evict_gives_the_host_frames_back(mode):
    store, mem = make(2, 2, **mode)
    for key in "ab":
        assert mem.request(key, 2 * F, 0) is not None
    assert store.host.used == 2
    store.evict("a")
    store.forget("a")
    store.check()
    assert store.host.used == 0 and "a" not in store.conversations


def case_a_shorter_shared_prefix_pulls_only_what_is_kept(mode):
    store, mem = make(4, 8, **mode)
    mem.request("a", 4 * F, 0)
    mem.request("b", 4 * F, 0)
    grant = mem.request(
        "a", 2 * F, 0, shared=F + 10
    )  # (a compaction turn: most of the old prompt is gone)
    assert (
        (grant.keep, grant.restored) == (F + 10, 2)
        and store.host.used == 4
        and store.conversations["b"].host
    )


def random_run(
    seed,
    pool,
    host,
    slice=None,
    interleave=False,
    retain=True,
    rounds=600,
    keys=9,
    bind=True,
):
    """Random requests through the store; up to two are open (bound to a row) while others come and go. Returns
    (store, memory, positions prefilled again)."""
    rng = random.Random(seed)
    store, mem = make(pool, host, slice, rng if interleave else None, retain=retain)
    prompts, opened = {}, {}
    again = 0
    for _ in range(rounds):
        if opened and (rng.random() < 0.5 or len(opened) >= 2):
            key = rng.choice(sorted(opened))
            mem.finish(key, *opened.pop(key))
            continue
        key = rng.randrange(keys)
        if key in opened:
            continue
        old = prompts.get(key, 0)
        if rng.random() < 0.1:  # a compaction: a shorter prompt that shares a start
            shared = rng.randrange(0, old + 1)
            prompt = shared + rng.randrange(1, 2 * F)
        else:
            shared = old
            prompt = old + rng.randrange(1, 2 * F)
        prompt = min(prompt, (pool - 1) * F)
        shared = min(shared, prompt)
        max_new = rng.randrange(0, F)
        row = (
            next((r for r in range(store.rows) if store.binding[r] is None), None)
            if bind
            else None
        )
        # (None: "all that is cached is shared", which only a prompt that continues the old one may say)
        grant = mem.open(
            key,
            prompt,
            max_new,
            shared=shared if rng.random() < 0.7 or shared < old else None,
            row=row,
        )
        if grant is None:
            store.relax()  # (nobody waits for the room any more: as the loop does when its line is empty)
        else:
            prompts[key] = prompt
            again += grant.reprefill
            if bind and rng.random() < 0.5:
                opened[key] = (grant, prompt, max_new)
            else:
                mem.finish(key, grant, prompt, max_new)
        if rng.random() < 0.03 and key in store.conversations and key not in opened:
            store.evict(key)
            store.forget(key)
            prompts.pop(key, None)
    for key, args in sorted(opened.items()):
        mem.finish(key, *args)
    mem.run()
    store.check()
    return store, mem, again


RANDOM = [(8, 6), (12, 120), (6, 3), (10, 0), (12, 120), (5, 40)]


def check_random(store, mem, again, host, pool, keys=9):
    s = store.stats
    if host == 0:
        assert s.host_parks == 0 and s.evictions > 0
    else:
        assert s.host_parks > 0 and s.host_restores > 0, vars(s)
    if (
        host >= keys * pool
    ):  # a host tier that holds everything: nothing is ever prefilled again
        assert again == 0 and s.host_drops == 0, vars(s)


CASES = [
    case_an_eviction_parks_and_the_next_request_restores,
    case_a_restore_takes_frames_only_after_their_push,
    case_a_full_host_tier_drops_its_least_recently_used,
    case_without_a_host_tier_nothing_changes,
    case_an_explicit_evict_gives_the_host_frames_back,
    case_a_shorter_shared_prefix_pulls_only_what_is_kept,
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__[5:])
def test_the_prototype_cases_with_jobs_run_whole(case):
    case({})


@pytest.mark.parametrize("seed", range(6))
def test_random_requests_always_find_their_own_rows(seed):
    pool, host = RANDOM[seed]
    store, mem, again = random_run(seed, pool, host)
    check_random(store, mem, again, host, pool)


@pytest.mark.parametrize("slice", [1, 2, 5])
def test_slices_of_one_frame_give_the_same_rows(slice):
    for i, case in enumerate(CASES):
        case(dict(slice=slice, rng=random.Random(i)))
    for seed, (pool, host) in enumerate(RANDOM):
        store, mem, again = random_run(
            seed, pool, host, slice=slice, interleave=True, rounds=300
        )
        check_random(store, mem, again, host, pool)


# ---- two-phase eviction, copies, aborts --------------------------------------------------------------------------
def test_pool_frames_are_freed_only_when_the_push_is_done():
    store, mem = make(4, 8)
    mem.request("a", 2 * F, 0)
    mem.request("b", 2 * F, 0)
    a = store.conversations["a"]
    frames = list(a.frames)
    assert store.begin("c", 2 * F, 0) is None and store.state("a") == "pushing"
    (job,) = store.device_jobs()
    changes = store.changes
    mem.step(job, 1)
    assert a.frames == frames and store.pool.free == 0 and store.changes == changes
    assert all(store.owner[f] == "a" for f in frames)
    mem.step(job, 1)
    assert (
        a.frames == []
        and store.pool.free == 2
        and store.changes > changes
        and store.state("a") == "host"
    )
    assert a.host_cached == 2 * F and a.host_clean == 2
    assert mem.begin("c", 2 * F) is not None


def test_abort_of_a_pull_leaves_the_host_copy():
    store, mem = make(6, 12)
    mem.request("a", 5 * F, 0)
    mem.request("b", 5 * F, 0)  # a parked: 5 frames
    a = store.conversations["a"]
    host, host_cached = list(a.host), a.host_cached
    grant = mem.begin("a", 5 * F, 5 * F)  # (b's push ran inside)
    assert (
        grant.job is not None and grant.restored == 5 and store.state("a") == "pulling"
    )
    mem.step(grant.job, 1)
    mem.step(grant.job, 1)
    store.abort("a")
    store.check()
    assert (
        store.state("a") == "host"
        and a.host == host
        and a.host_cached == host_cached
        and a.pins == 0
    )
    assert (
        grant.job.state == "aborted"
        and store.stats.host_restores_aborted == 1
        and store.pool.free == 6
    )
    grant = mem.request("a", 5 * F, 0, shared=5 * F)
    assert grant.reprefill == 0 and grant.keep == 5 * F and grant.restored == 5


def _pushing_victim():
    """Pool 6: x, y, z of two frames each, idle (x the least recently used); r asks for two frames: x's push is
    queued and has run one of its two frames."""
    store, mem = make(6, 8)
    for key in "xyz":
        mem.request(key, 2 * F, 0)
    assert store.begin("r", 2 * F, 0) is None
    (job,) = store.device_jobs()
    assert job.key == "x" and job.then == "free" and job.urgent
    mem.step(job, 1)
    return store, mem, job


def test_a_request_takes_a_conversation_back_from_its_push():
    store, mem, job = _pushing_victim()
    x = store.conversations["x"]
    grant = mem.open(
        "x", 2 * F, 0, shared=2 * F
    )  # x holds its frames: A2, it stays in the pool
    assert (
        grant is not None
        and grant.reprefill == 0
        and job.state == "aborted"
        and x.job is None
    )
    assert (
        x.host_clean == len(x.host) == 1 and store.state("x") == "pool"
    )  # (the frame pushed: its clean prefix)
    assert store.stats.host_pushes_aborted == 1
    grant_r = mem.begin(
        "r", 2 * F
    )  # the waiting request: served from another victim (y)
    assert (
        grant_r is not None
        and store.state("y") == "host"
        and store.stats.host_parks == 1
    )
    mem.finish("r", grant_r, 2 * F, 0)
    mem.finish("x", grant, 2 * F, 0)
    store.check()


def test_a_request_without_room_leaves_the_push_alone():
    store, mem = make(6, 8)
    for key in "xyz":
        mem.request(key, 2 * F, 0)
    gy = mem.open("y", 2 * F, 0, shared=2 * F)  # y and z are in flight: not victims
    gz = mem.open("z", 2 * F, 0, shared=2 * F)
    assert store.begin("r", 2 * F, 0) is None
    (job,) = store.device_jobs()
    mem.step(job, 1)
    x = store.conversations["x"]
    fields = (
        list(x.frames),
        list(x.host),
        x.host_clean,
        x.host_cached,
        x.cached,
        x.job,
    )
    assert (
        store.begin("x", 4 * F, 2 * F) is None and store.refused == "room"
    )  # x needs two frames more: none
    assert (
        list(x.frames),
        list(x.host),
        x.host_clean,
        x.host_cached,
        x.cached,
        x.job,
    ) == fields
    mem.run()  # the push ends: x is parked
    assert store.state("x") == "host"
    grant_r = mem.begin("r", 2 * F)
    mem.finish("r", grant_r, 2 * F, 0)
    mem.finish("y", gy, 2 * F, 0)
    mem.finish("z", gz, 2 * F, 0)
    grant = mem.request("x", 3 * F, F, shared=2 * F)  # the request then pulls
    assert grant.restored == 2 and grant.keep == 2 * F and grant.reprefill == 0


def test_a_returning_turn_pushes_only_what_it_wrote():
    store, mem = make(8, 16)
    mem.request("a", 3 * F + 100, 0)
    mem.request("b", 4 * F + 100, 0)
    mem.request("c", 3 * F, 0)  # a parked (4 frames)
    assert store.state("a") == "host" and store.stats.host_parked_frames == 4
    grant = mem.request(
        "a", 3 * F + 600, 0, shared=3 * F + 100
    )  # b parked for the room; a pulled back
    assert (
        grant.restart == 3 * F and grant.restored == 4
    )  # (the restart is in the last frame)
    a = store.conversations["a"]
    assert a.host_clean == 2 and len(a.host) == 2  # (frames below (restart - 1) // F)
    assert (
        store.begin("d", 5 * F, 0) is None
    )  # c and a go: a's push has only the frames above its clean prefix
    (push,) = [j for j in store.device_jobs() if j.key == "a"]
    assert len(push.pairs) == store.frames_for(3 * F + 600) - a.host_clean == 2
    cleaned = mem.cleaned
    grant = mem.begin("d", 5 * F)
    mem.finish("d", grant, 5 * F, 0)
    assert store.state("a") == "host" and mem.cleaned - cleaned >= 2
    grant = mem.request("a", 3 * F + 700, 0, shared=3 * F + 600)
    assert grant.keep == 3 * F + 600 and grant.reprefill == 0


def test_clean_prefixes_are_reclaimed_before_anything_is_dropped():
    dropped = []
    store, mem = make(6, 6, on_evict=lambda conv: dropped.append(conv.key))
    mem.request("a", 2 * F + 100, 0)
    mem.request("b", 3 * F, 0)
    mem.request("c", 3 * F, 0)  # a parked (3 host frames)
    mem.request(
        "a", 2 * F + 200, 0, shared=2 * F + 100
    )  # b parked (3); a back with a clean prefix of one frame
    a = store.conversations["a"]
    assert (
        len(a.host) == a.host_clean == 1
        and store.host.used == 4
        and store.state("b") == "host"
    )
    assert (
        mem.request("d", 3 * F, 0) is not None
    )  # c's push needs 3 host frames: 2 free + a's prefix
    s = store.stats
    assert (
        s.host_reclaims == 1
        and s.host_reclaimed_frames == 1
        and s.host_drops == 0
        and dropped == []
    )
    assert (
        not a.host
        and a.host_clean == 0
        and store.state("b") == "host"
        and store.state("c") == "host"
    )


def test_reclaim_leaves_conversations_with_a_job():
    dropped = []
    store, mem = make(8, 6, on_evict=lambda conv: dropped.append(conv.key))
    for key in "abcd":
        mem.request(key, 2 * F, 0)  # the pool is full
    mem.request("e", 2 * F, 0)  # a parked
    pull = mem.begin("a", 2 * F, 2 * F)  # b parked; a's pull is left in flight
    assert (
        pull.job is not None
        and store.state("b") == "host"
        and store.state("a") == "pulling"
    )
    assert store.begin("f", 2 * F, 0) is None  # c's push queued ...
    store.relax()  # ... and its waiter left: write-behind
    (keep,) = store.device_jobs(urgent=False)
    assert keep.key == "c" and keep.then == "keep" and not keep.urgent
    store.touch("c")  # (d and e are now the least recently used idle conversations)
    a, c = store.conversations["a"], store.conversations["c"]
    held = (list(a.host), list(c.host))
    assert store.host.free == 0
    grant = store.begin(
        "g", 2 * F, 0
    )  # d's push needs host room: not from a or c; b is dropped
    store.check()
    assert (
        (list(a.host), list(c.host)) == held
        and dropped == ["b"]
        and store.stats.host_reclaims == 0
    )
    assert grant is None and store.state("d") == "pushing"
    mem.run()
    assert store.state("a") == "pulling" or pull.job.state == "done"
    for k in range(2):
        assert mem.pool[a.frames[k]] == ("a", k, mem.truth[("a", k)])
    mem.finish("a", pull, 2 * F, 0)
    assert (
        store.state("c") == "pool" and c.host_clean == len(c.host) == 2
    )  # (its write-behind is done)
    cleaned = mem.cleaned
    grant = mem.begin("g", 2 * F)
    mem.finish("g", grant, 2 * F, 0)
    store.evict("e")
    store.forget("e")
    store.check()
    assert mem.cleaned >= cleaned


def test_a_victim_being_pushed_is_not_taken_twice():
    store, mem = make(4, 8)
    mem.request("a", 2 * F, 0)
    mem.request("b", 2 * F, 0)
    assert store.begin("r1", 2 * F, 0) is None and store.refused == "push"
    (job,) = store.device_jobs()
    assert job.key == "a"
    assert (
        store.begin("r2", 2 * F, 0) is None and store.refused == "push"
    )  # a's frames are coming: no victim
    assert store.device_jobs() == [job] and store.conversations["b"].job is None
    store.check()
    mem.run()
    g1 = mem.begin("r1", 2 * F)
    assert g1 is not None and store.conversations["b"].job is None
    g2 = mem.begin("r2", 2 * F)  # now b is the victim
    assert g2 is None or store.state("b") == "host"


def test_a_lossy_eviction_keeps_the_clean_prefix():
    dropped = []
    store, mem = make(4, 3, on_evict=lambda conv: dropped.append(conv.key))
    mem.request("a", 2 * F + 100, 0)
    mem.request("b", 2 * F, 0)  # a parked (3)
    mem.request(
        "a", 2 * F + 600, 0, shared=2 * F + 100
    )  # b lost (no host room); a back, prefix of one frame
    a = store.conversations["a"]
    assert a.host_clean == 1
    mem.request(
        "a", 3 * F + 500, 0, shared=2 * F + 600
    )  # a grows to 4 frames: more than the host tier
    assert a.host_clean == 1 and store.frames_for(a.cached) == 4
    evicted = store.stats.evicted_tokens
    mem.request("c", 4 * F, 0)  # a's dirty tail has no room: lost; its prefix stays
    assert store.state("a") == "host" and a.host_cached == F and dropped[-1] == "a"
    assert store.stats.evicted_tokens - evicted == 2 * F + 500
    grant = mem.request("a", 3 * F + 900, 0, shared=3 * F + 500)
    assert grant.keep == F and grant.reprefill == 2 * F + 500 and grant.restored == 1


def test_begin_on_a_parked_conversation_that_keeps_nothing():
    store, mem = make(4, 8)
    mem.request("a", 3 * F, 0)
    mem.request("b", 3 * F, 0)  # a parked
    a = store.conversations["a"]
    assert len(a.host) == 3
    grant = mem.begin("a", 2 * F, 0)
    assert grant.job is None and grant.restored == 0 and grant.keep == 0
    assert not a.host and a.host_clean == a.host_cached == 0 and store.host.used == 3
    store.check()
    mem.finish("a", grant, 2 * F, 0)


@pytest.mark.parametrize("retain", [True, False])
def test_relax(retain):
    store, mem = make(4, 8, retain=retain)
    mem.request("a", 2 * F, 0)
    mem.request("b", 2 * F, 0)
    assert store.begin("r", 2 * F, 0) is None
    (job,) = store.device_jobs()
    mem.step(job, 1)
    store.relax()  # the waiter leaves
    a = store.conversations["a"]
    if retain:
        assert (
            job.then == "keep"
            and not job.urgent
            and store.device_jobs(urgent=True) == []
        )
        mem.run()
        assert (
            store.state("a") == "pool"
            and a.host_clean == len(a.host) == 2
            and a.host_cached == 2 * F
        )
    else:
        assert (
            job.state == "aborted"
            and not a.host
            and store.host.used == 0
            and store.device_jobs() == []
        )
    store.check()


def test_retain_off_is_the_prototype():
    rng = random.Random(4)
    store, mem = make(8, 40, retain=False)
    for _ in range(300):
        key = rng.randrange(7)
        prompt = rng.randrange(1, 4 * F)
        grant = mem.begin(key, prompt + 10, shared=None)
        for job in store.device_jobs():  # (every push moves the whole valid part)
            conv = store.conversations[job.key]
            if job.kind == "push":
                assert (
                    len(job.pairs) == store.frames_for(conv.cached)
                    and conv.host_clean == 0
                )
        assert grant is not None
        mem.run()
        mem.finish(key, grant, prompt, 10)
        for conv in store.conversations.values():
            assert not (conv.frames and conv.host), (
                conv.key
            )  # no host frame beside pool frames
    assert (
        store.stats.host_parks > 0
        and store.stats.host_restores > 0
        and mem.cleaned == 0
    )


def test_trim_cuts_the_clean_prefix():
    store, mem = make(8, 16)
    mem.request("a", 4 * F + 100, 0)
    mem.request("b", 4 * F, 0)  # a parked (5)
    grant = mem.open("a", 4 * F + 500, 0, shared=4 * F + 100)
    a = store.conversations["a"]
    assert a.host_clean == 3
    mem.finish("a", grant, 4 * F + 500, 0)
    store.reserve("a", F + 10)  # (a shrink: two frames)
    store.check()
    assert (
        a.host_clean == len(a.host) == 2
        and a.host_cached <= 2 * F
        and len(a.frames) == 2
    )
    grant = mem.open(
        "a", F + 300, 0, shared=F + 10
    )  # a compaction turn: its restart cuts the prefix again
    assert a.host_clean == 0 and not a.host  # (restart F: (F - 1) // F = 0)
    mem.finish("a", grant, F + 300, 0)
    store.check()


@pytest.mark.parametrize("seed", range(3))
def test_random_with_tiers_that_hold_everything(seed):
    pool, keys = 10, 6
    store, mem, again = random_run(
        seed + 10,
        pool,
        keys * pool,
        slice=[None, 1, 3][seed],
        interleave=bool(seed),
        keys=keys,
    )
    s = store.stats
    assert again == 0 and s.reprefill_tokens == 0 and s.host_drops == 0, vars(s)
    assert s.host_parks > 0 and s.host_restores > 0 and mem.cleaned > 0, vars(s)


# ---- forks from a parked conversation (KvStore.fork(total=), host_pins) ------------------------------------------
def _parked_source(pool=6, host=12, b=4, **kw):
    """a (4 frames: 3 F + 100 positions) parked by b (``b`` frames)."""
    store, mem = make(pool, host, **kw)
    mem.request("a", 3 * F + 100, 0)
    mem.request("b", b * F, 0)
    assert store.state("a") == "host"
    return store, mem


def test_fork_from_a_parked_source():
    store, mem = _parked_source()
    a = store.conversations["a"]
    host, host_cached = list(a.host), a.host_cached
    copies = mem.slices
    assert (
        mem.fork("a", "f", 2 * F + 5000, total=3 * F) == []
    )  # (no pool copy: a pull from a's host frames)
    f = store.conversations["f"]
    assert (
        f.job.kind == "pull"
        and f.job.src == "a"
        and len(f.job.pairs) == 3
        and a.host_pins == 1
    )
    assert [h for h, _ in f.job.pairs] == host[:3] and store.state("a") == "host"
    grant = mem.open(
        "f", 2 * F + 6000, 3 * F - (2 * F + 6000)
    )  # (its rows: a's first 2 F + 4096, checked)
    assert (grant.keep, grant.restart, grant.reprefill, grant.restored) == (
        2 * F + 4096,
        2 * F + 4096,
        0,
        3,
    )
    assert (
        store.state("a") == "host"
        and a.host == host
        and a.host_cached == host_cached
        and a.host_pins == 0
    )
    assert (
        store.stats.fork_pulls == 1
        and store.stats.fork_pulled_frames == 3
        and mem.slices > copies
    )
    mem.finish("f", grant, 2 * F + 6000, 3 * F - (2 * F + 6000))
    grant = mem.request(
        "a", 3 * F + 300, 0, shared=3 * F + 100
    )  # a's own next turn: its rows, nothing again
    assert grant.reprefill == 0 and grant.keep == 3 * F + 100


def test_the_source_waits_for_its_fork():
    store, mem = _parked_source(slice=1)
    assert mem.fork("a", "f", 3 * F, total=3 * F) == []
    job = store.conversations["f"].job
    grant_f = store.begin("f", 3 * F)
    assert grant_f.job is job
    while job.state != "done":
        assert store.begin("a", 4 * F, 3 * F + 100) is None
        assert (
            store.refused == "fork"
            and store.pending("a") == "fork"
            and store.state("a") == "host"
        )
        store.check()
        mem.step(job, 1)
    assert store.pending("a") is None and store.conversations["a"].host_pins == 0
    for k in range(3):
        assert mem.pool[store.conversations["f"].frames[k]] == mem.expect("f", k)
    mem.finish("f", grant_f, 3 * F, 0)
    grant = mem.request("a", 4 * F, 0, shared=3 * F + 100)
    assert grant.reprefill == 0 and grant.keep == 3 * F + 100 and grant.restored == 4


def test_fork_from_a_source_being_restored_waits_then_copies_in_the_pool():
    store, mem = _parked_source(pool=8, b=5)
    grant_a = mem.begin("a", 4 * F, 3 * F + 100)
    assert grant_a.job is not None and store.state("a") == "pulling"
    assert store.fork("a", "f", 2 * F, total=2 * F + 10) is None
    assert (
        store.refused == "pull"
        and store.pending("a") == "pull"
        and "f" not in store.conversations
    )
    mem.run()
    pairs = mem.fork("a", "f", 2 * F, total=2 * F + 10)
    a = store.conversations["a"]
    assert pairs == list(
        zip(a.frames[:2], store.conversations["f"].frames)
    )  # (a copy inside the pool)
    assert store.conversations["f"].job is None
    grant = mem.open("f", 2 * F + 5, 5)
    assert grant.keep == 2 * F and grant.job is None
    mem.finish("f", grant, 2 * F + 5, 5)
    mem.finish("a", grant_a, 3 * F + 100, 0)


def test_fork_reserves_the_whole_request():
    store, mem = _parked_source(pool=9, host=12, b=6)
    assert mem.fork("a", "f", 3 * F, total=5 * F) == []
    f = store.conversations["f"]
    assert len(f.frames) == 5 and f.cached == 3 * F and len(f.job.pairs) == 3
    used = store.pool.used
    grant = store.begin("f", 5 * F)
    assert (
        grant is not None
        and store.pool.used == used
        and len(f.frames) == 5
        and grant.job is f.job
    )
    store.check()
    mem.run()
    mem.finish("f", grant, 4 * F, F)
    # no room: everything else in the pool is in flight
    store, mem = _parked_source(pool=6, host=12)
    g = mem.open("b", 4 * F, 0, shared=4 * F)
    assert g is not None
    assert store.fork("a", "f", 3 * F, total=3 * F) is None and store.refused == "room"
    a = store.conversations["a"]
    assert (
        a.host_pins == 0
        and a.job is None
        and "f" not in store.conversations
        and store.device_jobs() == []
    )
    store.check()


def test_abort_of_a_fork():
    for begun in (True, False):
        store, mem = _parked_source(slice=1)
        a = store.conversations["a"]
        fields = (list(a.host), a.host_cached, a.host_clean, a.cached)
        assert mem.fork("a", "f", 3 * F, total=3 * F) == []
        job = store.conversations["f"].job
        frames = list(store.conversations["f"].frames)
        if begun:
            assert store.begin("f", 3 * F).job is job
        mem.step(job, 1)
        if begun:
            store.abort("f")  # (its request is cancelled in state restore)
            store.forget("f")
        else:
            store.evict("f")  # (a destination never begun: no pin, no assertion)
            store.forget("f")
        store.check()
        assert (
            job.state == "aborted"
            and a.host_pins == 0
            and "f" not in store.conversations
        )
        assert (
            list(a.host),
            a.host_cached,
            a.host_clean,
            a.cached,
        ) == fields and store.state("a") == "host"
        assert all(store.pool.is_free(x) for x in frames)
        assert store.host.used == sum(len(c.host) for c in store.conversations.values())
        grant = mem.request("a", 3 * F + 200, 0, shared=3 * F + 100)
        assert grant.reprefill == 0 and grant.keep == 3 * F + 100


@pytest.mark.parametrize("seed", range(6))
def test_random_with_forks(seed):
    """The random test with forks: from a conversation in the pool, from a parked one, while the source's own pull
    runs; and turns of a source while its fork's pull is sliced (they wait). Every fork finds the source's rows."""
    rng = random.Random(100 + seed)
    pool, host = [(8, 24), (10, 60), (6, 12), (12, 40), (8, 80), (10, 16)][seed]
    store, mem = make(pool, host, slice=rng.choice([1, 2, None]), rng=rng)
    prompts, opened, forks, turns_waited = {}, {}, 0, 0
    keys = list(range(8))
    for step in range(500):
        r = rng.random()
        if opened and (r < 0.3 or len(opened) >= 2):
            key = rng.choice(sorted(opened))
            mem.finish(key, *opened.pop(key))
            continue
        if r < 0.45 and prompts:  # a fork of a stored conversation into a fresh key
            src = rng.choice(sorted(prompts))
            if src in opened or store.cached(src) < 4096:
                continue
            dst = max(keys) + 1
            keys.append(dst)
            shared = rng.randrange(4096, store.cached(src) + 1)
            prompt = min(shared + rng.randrange(1, F), (pool - 1) * F)
            max_new = rng.randrange(0, F // 2)
            if store.frames_for(prompt + max_new) > pool - 1:
                continue
            pairs = mem.fork(src, dst, shared, total=prompt + max_new)
            if pairs is None:
                store.relax()
                continue
            forks += 1
            f = store.conversations[dst]
            if (
                f.job is not None and rng.random() < 0.5
            ):  # a turn of the source while the fork's pull is sliced
                mem.step(f.job, 1)
                if f.job is not None:
                    assert (
                        store.begin(src, prompts[src] + 10, prompts[src]) is None
                        and store.refused == "fork"
                    )
                    turns_waited += 1
            grant = mem.open(
                dst, prompt, max_new
            )  # (its rows: the source's first f.cached positions, checked)
            assert grant is not None and grant.reprefill == 0 and grant.keep == f.cached
            prompts[dst] = prompt
            mem.finish(dst, grant, prompt, max_new)
            continue
        key = rng.choice(keys)
        if key in opened:
            continue
        old = prompts.get(key, 0)
        prompt = min(old + rng.randrange(1, 2 * F), (pool - 1) * F)
        max_new = rng.randrange(0, F)
        if store.frames_for(prompt + max_new) > pool:
            continue
        grant = mem.open(key, prompt, max_new, shared=min(old, prompt))
        if grant is None:
            store.relax()
            continue
        prompts[key] = prompt
        if rng.random() < 0.4:
            opened[key] = (grant, prompt, max_new)
        else:
            mem.finish(key, grant, prompt, max_new)
        if (
            rng.random() < 0.03
            and key not in opened
            and store.conversations[key].host_pins == 0
        ):
            mem.forget(key)
            prompts.pop(key)
    for key, args in sorted(opened.items()):
        mem.finish(key, *args)
    mem.run()
    store.check()
    s = store.stats
    assert forks > 5 and s.forks == forks and s.fork_pulls > 0, (forks, vars(s))
    print(
        f"seed {seed}: forks {forks}, from the host tier {s.fork_pulls}, source turns that waited {turns_waited}"
    )
    if (
        s.host_drops == 0 and s.evictions == 0
    ):  # (nothing dropped: nothing is prefilled again)
        assert s.reprefill_tokens == 0, vars(s)


# ---- write-behind (KvStore(clean_frames=), plan_writeback) --------------------------------------------------------
def test_write_behind_makes_the_tail_clean():
    store, mem = make(8, 24, clean_frames=4)
    for key in "abcd":
        mem.request(
            key, 2 * F - 100, 0
        )  # the pool is full of idle conversations with valid rows
    assert store.pool.free == 0
    queued = []
    while True:
        job = store.plan_writeback()
        if job is None:
            break
        assert job.kind == "push" and job.then == "keep" and not job.urgent
        assert store.plan_writeback() is None  # (one at a time)
        queued.append(job.key)
        mem.run()
    assert queued == ["a", "b"]  # (4 frames of the least recently used: a and b)
    a = store.conversations["a"]
    assert (
        store.state("a") == "pool"
        and a.host_clean == len(a.host) == 2
        and a.host_cached == a.cached
    )
    cleaned = mem.cleaned
    grant = store.begin("e", 2 * F, 0)  # a is the victim: clean, freed at once, no push
    assert (
        grant is not None and store.device_jobs() == [] and store.state("a") == "host"
    )
    assert (
        mem.cleaned - cleaned == 2
        and store.stats.host_parks == 1
        and store.stats.host_writebacks == 2
    )
    store.check()
    mem.finish("e", grant, 2 * F, 0)
    grant = mem.request(
        "a", 2 * F, 0, shared=2 * F - 100
    )  # back: pulled, nothing prefilled again
    assert grant.reprefill == 0 and grant.keep == 2 * F - 100


def test_write_behind_takes_no_parked_conversation_out():
    dropped = []
    store, mem = make(
        4, 4, clean_frames=8, on_evict=lambda conv: dropped.append(conv.key)
    )
    for key in "abcd":
        mem.request(key, 2 * F, 0)  # a and b parked: the host tier is full
    assert store.host.free == 0 and store.host_conversations == 2
    held = {k: list(store.conversations[k].host) for k in "ab"}
    s = vars(store.stats).copy()
    assert store.plan_writeback() is None and store.device_jobs() == []
    assert (
        vars(store.stats) == s
        and dropped == []
        and {k: list(store.conversations[k].host) for k in "ab"} == held
    )
    store.check()


def test_write_behind_takes_only_newer_clean_prefixes():
    store, mem = make(8, 4, clean_frames=8)
    mem.request("a", 2 * F + 100, 0)
    mem.request("b", 3 * F, 0)
    mem.request("c", 4 * F, 0)  # a parked (3 host frames)
    mem.request(
        "a", 2 * F + 200, 0, shared=2 * F + 100
    )  # b lost (no host room); a back, prefix of one frame
    assert (
        store.state("b") == "none"
        and store.host.free == 3
        and len(store.conversations["a"].host) == 1
    )
    job = (
        store.plan_writeback()
    )  # c (4 dirty frames) is the least recently used: 3 free + a's newer prefix
    assert job is not None and job.key == "c" and store.stats.host_reclaims == 1
    mem.run()
    assert store.state("c") == "pool" and store.conversations["c"].host_clean == 4
    store.check()
