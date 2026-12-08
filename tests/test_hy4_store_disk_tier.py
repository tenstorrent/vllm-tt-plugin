# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (comments and tables written at 120 columns, as the engine tree)

"""The disk tier of the Hy4-preview KV store's books (``vllm_tt_plugin.hy4.store``): spills behind the host tier,
releases instead of drops, waits for a spill instead of a drop (H1) unless the wait cannot end (H2) or patience
has run out (H3), loads on request. The books are held against a model of three memories: every frame of the pool,
the host tier and the disk tier carries the (conversation, frame index, version) it was last written with; device
jobs (pushes and pulls) are run whole or in slices of one frame, the next slice of a job chosen at random (every
test runs both ways: ``SLICE``), frames freed while their rows stay in a clean prefix must equal their host frames,
spill and load jobs are delivered by the test in an order it chooses (their bytes land when they are delivered),
and a request must find exactly its own rows."""

import random

import pytest

from vllm_tt_plugin.hy4.store import FRAME_TOKENS as F
from vllm_tt_plugin.hy4.store import KvStore

SLICE = [
    None
]  # frames a slice of a device job (None: whole); set per test by the fixture below


@pytest.fixture(autouse=True, params=[None, 1], ids=["whole", "slices"])
def _slices(request):
    SLICE[0] = request.param
    yield
    SLICE[0] = None


class Tiers:
    """What the device and the disk would hold: pool / host / disk frame -> content. ``store.begin`` runs the
    device jobs it queued (as the loop does between its passes) and asks again while ``auto``."""

    def __init__(self, store, rng=None, fail=0.0):
        self.store, self.pool, self.host, self.disk = store, {}, {}, {}
        self.truth = {}  # (key, frame index) -> the write that frame last had
        self.alias = {}  # (key, frame index) -> the content a fork copied there (until its own write)
        self.writes = 0
        self.running = {}  # job id -> job handed to the "engine"
        self.rng = rng or random.Random(0)
        self.slice_rng = random.Random(1)
        self.fail = fail
        self.delivered = 0
        self.auto = True
        store.on_clean = self.clean
        begin = store.begin

        def begin_and_run(*a, **kw):
            for _ in range(50):
                grant = begin(*a, **kw)
                if not self.auto or not store.device_jobs():
                    return grant
                self.run_moves()
                if grant is not None:
                    return grant
            raise AssertionError("begin never succeeds")

        store.begin = begin_and_run

    def expect(self, key, k):
        return self.alias.get((key, k)) or (key, k, self.truth[(key, k)])

    def fork(self, src, dst, tokens, total, rounds=20, **kw):
        """``store.fork`` as the loop drives it: device jobs run, disk jobs delivered, asked again. A pool copy is done
        at once; a pull is a job (run here unless ``auto`` is off). None: it never fit."""
        store = self.store
        for _ in range(rounds):
            store.unwant(("fork", dst))
            pairs = store.fork(src, dst, tokens, total=total, **kw)
            store.check()
            if pairs is not None:
                break
            store.want(
                src, ("fork", dst)
            )  # (as the scheduler does for a request that waits)
            ran = (
                self.run_moves()
            )  # (no pull of this fork is queued yet: what runs is its victims' pushes)
            if not ran and not self.pump():
                return None
        else:
            return None
        for a, b in pairs:
            self.pool[b] = self.pool.get(a)
        for k in range(store.frames_for(store.conversations[dst].cached)):
            self.alias[(dst, k)] = self.expect(src, k)
        if self.auto:
            self.run_moves()
        return pairs

    def clean(self, pairs):
        for p, h in pairs:
            assert self.pool.get(p) == self.host.get(h), (
                p,
                h,
                self.pool.get(p),
                self.host.get(h),
            )

    def run_moves(self, skip=()):
        """Every device job to its end (but those in ``skip``), in slices of SLICE frames (a random job's next slice
        each time)."""
        store = self.store
        ran = []
        while [j for j in store.device_jobs() if j not in skip]:
            jobs = [j for j in store.device_jobs() if j not in skip]
            job = self.slice_rng.choice(jobs) if SLICE[0] else jobs[0]
            n = min(SLICE[0] or len(job.pairs), len(job.pairs) - job.done)
            for a, b in job.pairs[job.done : job.done + n]:
                if job.kind == "push":
                    self.host[b] = self.pool.get(a)
                else:
                    self.pool[b] = self.host.get(a)
            store.job_progress(job, n)
            store.check()
            ran.append(job)
        return ran

    def start(self, plan=True):
        """The scheduler's _tier_io without the poll: spills planned, queued jobs handed out."""
        if plan:
            self.store.plan_spills()
        jobs = self.store.take_io()
        for job in jobs:
            self.store.io_started(job)
            self.running[job.id] = job
        self.store.take_aborted()
        return jobs

    def deliver(self, job, error=None):
        """The job ends: its bytes land (an error: the destination holds junk), then the books hear of it."""
        del self.running[job.id]
        src, dst = (
            (self.host, self.disk) if job.kind == "spill" else (self.disk, self.host)
        )
        for a, b in job.pairs:
            dst[b] = src.get(a) if error is None else ("junk",)
        self.store.io_done(job.id, error)
        self.delivered += 1
        self.store.check()

    def pump(self) -> int:
        """Start what is queued and deliver everything that runs. Returns the jobs delivered."""
        self.start()
        n = 0
        for job in list(self.running.values()):
            err = "injected" if self.rng.random() < self.fail else None
            self.deliver(job, err)
            n += 1
        return n

    def request(self, key, prompt, max_new, shared=None, patient=True, rounds=20):
        """One request to its end: begin (delivering jobs while it waits for a tier), the moves, the check of what is
        kept, the prefill's writes, end. None: it did not fit."""
        store = self.store
        for _ in range(rounds):
            grant = store.begin(
                key, prompt + max_new, shared_prefix=shared, patient=patient
            )
            self.run_moves()
            store.check()
            if grant is not None:
                break
            if not self.pump():
                return None
        else:
            return None
        self.admitted(key, grant, prompt)
        return grant

    def admitted(self, key, grant, prompt):
        store = self.store
        conv = store.conversations[key]
        for k in range(
            store.frames_for(grant.keep)
        ):  # the rows this request keeps are its own, as last written
            assert self.pool.get(conv.frames[k]) == self.expect(key, k), (key, k)
        # the prefill's whole frames from restart // F and the decode's first row (prompt - 1); nothing below
        for k in range(
            min(grant.restart // F, max(prompt - 1, 0) // F), store.frames_for(prompt)
        ):
            self.writes += 1
            self.truth[(key, k)] = self.writes
            self.alias.pop((key, k), None)
            self.pool[conv.frames[k]] = (key, k, self.writes)
        store.end(key, cached=prompt)
        store.check()


def make(pool, host, disk, low=0, jobs=2, **kw):
    dropped = []
    store = KvStore(
        pool, rows=4, host_frames=host, disk_frames=disk, host_low_frames=low, disk_jobs=jobs,
        on_evict=lambda conv: dropped.append(conv.key), **kw,
    )  # fmt: skip
    store.host_low_frames = (
        low  # (the tests' marks may pass the store's cap of half the host tier)
    )
    return store, Tiers(store), dropped


def test_spill_behind_keeps_the_low_water_mark():
    store, mem, _ = make(4, 12, 64, low=6, jobs=8)
    for key in (
        "abcdef"
    ):  # 2 frames each, the pool holds two: a, b, c, d are parked (8 of 12 host frames)
        assert mem.request(key, 2 * F, 0) is not None
    assert [c.key for c in store.host_lru()] == list("abcd") and store.host.free == 4
    store.plan_spills()
    jobs = store.take_io()
    assert [j.key for j in jobs] == ["a"] and all(
        j.kind == "spill" for j in jobs
    )  # 4 free + 2 spilling >= 6
    mem.start(plan=False)
    for job in list(mem.running.values()):
        mem.deliver(job)
    assert store._host_now(()) >= 6 and store.conversations["a"].disk_cached == 2 * F
    store.plan_spills()
    assert store.take_io() == []  # (the mark holds)
    # a park whose push is not done: no spill is planned for it
    store.host_low_frames = 12
    mem.auto = False
    assert store.begin("g", 2 * F, 0) is None and store.state("e") == "pushing"
    store.plan_spills()
    assert [j.key for j in store.take_io()] == list("bcd")
    mem.run_moves()
    mem.auto = True
    assert store.begin("g", 2 * F, 0) is not None  # parks e
    store.plan_spills()
    assert [j.key for j in store.take_io()] == list(
        "bcde"
    )  # least recently used first; a has its copy
    store.check()


def _two_parked(low=0, disk=16, host=4, **kw):
    """Pool 2, host ``host``: a and b parked (2 frames each), c in the pool."""
    store, mem, dropped = make(2, host, disk, low=low, **kw)
    for key in "abc":
        assert mem.request(key, 2 * F, 0) is not None
    return store, mem, dropped


def test_a_backed_conversation_is_released_not_dropped():
    store, mem, dropped = make(2, 4, 16, low=2)
    for key in "ab":
        mem.request(key, 2 * F, 0)
    mem.pump()  # b's park left 2 free: under the mark, nothing to spill yet
    mem.request("c", 2 * F, 0)  # b parked: the host tier is full
    assert (
        mem.pump() == 1 and store.conversations["a"].disk_cached == 2 * F
    )  # a spilled behind
    mem.request("d", 2 * F, 0)  # c needs room: a gives its host frames up
    s = store.stats
    assert s.host_releases == 1 and s.host_drops == 0 and dropped == []
    a = store.conversations["a"]
    assert (
        not a.host
        and a.disk_cached == 2 * F
        and store.disk_conversations == 1
        and store.cached("a") == 2 * F
    )
    grant = mem.request(
        "a", 2 * F, 0, shared=2 * F
    )  # back from disk: loaded, pulled, nothing prefilled again
    assert grant.keep == 2 * F and grant.reprefill == 0 and s.disk_loads == 1


def test_the_host_tier_waits_for_a_spill_instead_of_dropping():
    store, mem, dropped = _two_parked()
    assert store.host.free == 0 and not mem.running
    assert (
        store.begin("d", 2 * F, 0) is None
    )  # c would need host room that only a spill can make (H1)
    assert (
        store.stats.tier_waits == 1
        and store._host_want == 2
        and store.conversations["c"].frames
    )
    jobs = mem.start()
    assert [(j.kind, j.key) for j in jobs] == [("spill", "a")] and len(
        jobs[0].pairs
    ) >= 2
    before = store.changes
    mem.deliver(jobs[0])
    assert store.changes > before
    grant = store.begin("d", 2 * F, 0)
    mem.run_moves()
    assert (
        grant is not None
        and store.stats.host_releases == 1
        and store.stats.host_drops == 0
        and dropped == []
    )
    mem.admitted("d", grant, 2 * F)


@pytest.mark.parametrize("where", ["parked", "disk"])
@pytest.mark.parametrize("host", [6, 12])
def test_a_returning_conversation_larger_than_half_the_host_tier_is_admitted(
    where, host
):
    """H2: x (4 frames) does not fit in a host tier of 6 beside its victims' rows: they lose theirs at once instead of
    waiting for ever; with 12 (twice x plus the victims) nothing is lost."""
    store, mem, dropped = make(4, host, 64, low=3)
    mem.request("x", 4 * F, 0)
    mem.request("y1", 2 * F, 0)
    mem.request("y2", 2 * F, 0)  # x parked; the pool holds y1, y2 (idle, valid rows)
    if where == "disk":
        x = store.conversations["x"]
        store.host_low_frames = (
            host  # (x spilled behind, then released for z's victims)
        )
        mem.pump()
        assert x.disk_cached == 4 * F
        store.host_low_frames = 0
        mem.request(
            "z", 4 * F, 0
        )  # y1, y2 parked; with 6 host frames x gave its own up
        if host == 6:
            assert not x.host and store.stats.host_releases >= 1
    delivered = mem.delivered
    grant = mem.request(
        "x", 4 * F, 0, shared=4 * F, rounds=4
    )  # nobody else asks for anything meanwhile
    assert grant is not None and grant.keep == 4 * F and grant.reprefill == 0
    assert (
        mem.delivered - delivered <= 4
    )  # (at most: spills for the load's room, then the load)
    s = store.stats
    if host == 6:
        assert s.host_overflow > 0 and s.host_overflow_tokens > 0 and dropped
    else:
        assert s.host_overflow == 0 and s.evicted_tokens == 0 and dropped == []
    assert s.host_drops == 0
    store.check()


@pytest.mark.parametrize("tier", ["no disk", "disk", "full disk"])
def test_a_waiting_requests_conversation_stays(tier):
    disk = {"no disk": 0, "disk": 16, "full disk": 4}[tier]
    store, mem, dropped = _two_parked(disk=disk)
    if disk:
        store.host_low_frames = 4
        mem.pump()  # a and b spilled: backed
        assert all(store._backed(store.conversations[k]) for k in "ab")
    if tier == "full disk":
        # a and b on disk only (their host frames released for d's and e's victims), the disk tier is full
        mem.request("d", 2 * F, 0)
        mem.request("e", 2 * F, 0)
        assert store.disk.free == 0 and store.stats.host_releases == 2
    store.want("a", 1)
    store.want("b", 2)
    grant = mem.request(
        "f", 2 * F, 0
    )  # the room for f's victim may come from neither a nor b
    assert grant is not None
    for key in "ab":
        conv = store.conversations[key]
        assert store.cached(key) == 2 * F and key not in dropped, (key, tier)
        if tier != "full disk":
            assert conv.host_cached == 2 * F, (key, tier)
    s = store.stats
    assert (
        s.host_drops == 0
        and s.host_releases == (2 if tier == "full disk" else 0)
        and s.disk_drops == 0
    )
    if (
        tier == "full disk"
    ):  # c's rows would need a spill, the disk tier holds only wanted conversations
        store.host_low_frames = 4
        full = s.disk_full
        mem.pump()
        assert s.disk_full > full and not mem.running
    store.unwant(1)
    store.unwant(2)
    mem.request("g", 2 * F, 0)
    mem.request("h", 2 * F, 0)
    mem.pump()
    gone = s.host_drops + s.host_releases + s.disk_drops
    assert gone > (2 if tier == "full disk" else 0), (
        tier,
        vars(s),
    )  # now a or b may give its room up


def test_patience_ends_a_wait():
    store, mem, dropped = _two_parked()
    assert (
        store.begin("d", 2 * F, 0) is None
    )  # H1: a spill would make the room; the test never delivers it
    mem.start()
    assert mem.running
    grant = store.begin("d", 2 * F, 0, patient=False)  # H3: the lossy way
    mem.run_moves()
    assert grant is not None and dropped == ["c"] and store.stats.host_overflow == 1
    assert store.stats.evicted_tokens == 2 * F and store.stats.host_drops == 0
    mem.admitted("d", grant, 2 * F)
    # a load that waits for host room: lost without patience
    store2, mem2, dropped2 = _two_parked(low=4)
    mem2.pump()  # a and b backed
    mem2.request("d", 2 * F, 0)  # c parked in a's room: a on disk only
    store2.host_low_frames = 0
    a = store2.conversations["a"]
    assert not a.host and a.disk_cached == 2 * F
    mem2.request(
        "e", 2 * F, 0
    )  # d parked in b's room: the host tier holds c and d, neither backed
    assert store2._load(a, patient=True) == "wait"
    assert (
        store2._load(a, patient=False) == "lost"
        and "a" in dropped2
        and store2.cached("a") == 0
    )
    store2.check()


def test_a_request_loads_from_disk_then_pulls():
    store, mem, dropped = _two_parked(low=4)
    mem.pump()
    mem.request("d", 2 * F, 0)  # a released
    a = store.conversations["a"]
    assert not a.host and a.disk_cached == 2 * F
    assert store.begin("a", 2 * F, shared_prefix=2 * F) is None
    assert store.pending("a") == "load" and a.job.kind == "load"
    jobs = mem.start(plan=False)
    assert [(j.kind, j.key) for j in jobs] == [("load", "a")]
    assert (
        store.begin("a", 2 * F, shared_prefix=2 * F) is None
        and store.stats.io_waits == 1
    )
    mem.deliver(jobs[0])
    assert store.pending("a") is None and a.host_cached == 2 * F
    for _ in range(3):  # (its victim d's rows wait for c's spill: H1)
        grant = store.begin("a", 2 * F, shared_prefix=2 * F)
        mem.run_moves()
        if grant is not None:
            break
        mem.pump()
    assert (grant.keep, grant.reprefill, grant.restored) == (2 * F, 0, 2)
    # (host and disk: their clean prefixes, below the restart's frame)
    assert (
        len(a.host) == a.host_clean == 1
        and len(a.disk) == a.disk_clean == 1
        and store.stats.disk_loads == 1
    )
    mem.admitted("a", grant, 2 * F)
    assert dropped == []


@pytest.mark.parametrize("running", [False, True])
def test_a_request_aborts_the_spill_of_its_conversation(running):
    store, mem, dropped = _two_parked(
        low=4, host=6
    )  # (2 host frames free: room for the request's victim)
    store.plan_spills()
    a = store.conversations["a"]
    assert a.job is not None and a.job.kind == "spill"
    disk_frames = list(a.disk)
    if running:
        mem.start(plan=False)
    job = a.job
    grant = store.begin("a", 2 * F, shared_prefix=2 * F)
    mem.run_moves()
    assert grant is not None and grant.keep == 2 * F and grant.reprefill == 0
    assert store.stats.disk_spills_aborted == 1 and a.job is None and not a.disk
    if running:
        assert store.take_aborted() == [job.id]
        assert all(
            not store.disk.is_free(d) for d in disk_frames
        )  # a host thread may still write them
        store.check()
        mem.deliver(job)
    assert all(store.disk.is_free(d) for d in disk_frames)
    mem.admitted("a", grant, 2 * F)


def test_a_failed_load_is_prefilled_again():
    store, mem, dropped = _two_parked(low=4)
    mem.pump()
    mem.request("d", 2 * F, 0)
    assert store.begin("a", 2 * F, shared_prefix=2 * F) is None
    (job,) = mem.start(plan=False)
    host, disk = list(job.pairs[0][1:]), [p[0] for p in job.pairs]
    mem.deliver(job, "crc mismatch: disk frame 0, chip 0")
    assert dropped == ["a"] and store.stats.disk_load_failures == 1
    assert all(store.disk.is_free(d) for d in disk) and all(
        store.host.is_free(h) for h in host
    )
    grant = mem.request("a", 2 * F, 0, shared=2 * F)
    assert grant.keep == 0 and grant.reprefill == 2 * F and dropped.count("a") == 1


def test_three_failed_spills_turn_the_disk_off():
    store, mem, dropped = make(2, 6, 16, low=6, jobs=3)
    for key in "abcd":
        mem.request(key, 2 * F, 0)  # a, b, c parked: the host tier is full
    jobs = mem.start()
    assert len(jobs) == 3
    for job in jobs:
        mem.deliver(job, "No space left on device")
    assert store.disk_off == "No space left on device" and store.stats.disk_errors == 3
    assert store.host_conversations == 3 and store.disk.used == 0 and dropped == []
    mem.request("e", 2 * F, 0)  # the host tier drops as without a disk tier
    assert store.stats.host_drops == 1 and dropped == ["a"] and mem.start() == []


def test_a_full_disk_drops_its_least_recently_used():
    store, mem, dropped = _two_parked(disk=4, low=4)
    mem.pump()  # a, b backed: the disk tier is full
    mem.request("d", 2 * F, 0)  # c in a's room
    mem.request("e", 2 * F, 0)  # d in b's room: a and b are on disk only
    assert store.disk.free == 0 and store.disk_conversations == 2
    store.want("b", 7)
    mem.pump()  # c's spill takes a's disk frames, never b's
    assert (
        dropped == ["a"]
        and store.stats.disk_drops == 1
        and store.conversations["b"].disk_cached == 2 * F
    )
    assert store.conversations["c"].disk_cached == 2 * F
    store.want("c", 8)
    full = store.stats.disk_full
    mem.pump()  # d would need c's or b's: both wanted
    assert (
        "d" in store._disk_blocked and not mem.running and store.stats.disk_drops == 1
    )
    assert store.stats.disk_full == max(
        full, 1
    )  # (d, counted once: it may have been found so before)


@pytest.mark.parametrize("kind", ["spill", "load"])
def test_evict_with_a_job_in_flight(kind):
    store, mem, dropped = _two_parked(low=4)
    if kind == "spill":
        store.plan_spills()
        mem.start(plan=False)
        key = "a"
    else:
        mem.pump()
        mem.request("d", 2 * F, 0)
        assert store.begin("a", 2 * F, shared_prefix=2 * F) is None
        mem.start(plan=False)
        key = "a"
    job = store.conversations[key].job
    held = [b for _, b in job.pairs]
    store.evict(key)
    store.forget(key)
    store.check()
    pool = store.disk if kind == "spill" else store.host
    assert all(not pool.is_free(f) for f in held) and store.take_aborted() == [job.id]
    mem.deliver(job)
    assert all(pool.is_free(f) for f in held)
    store.check()


def test_spills_do_not_use_up_the_load_slots():
    store, mem, dropped = make(2, 10, 32, low=2, jobs=2)
    for key in "abcde":
        mem.request(key, 2 * F, 0)  # a .. d parked
    store.host_low_frames = 10
    mem.pump()
    mem.request("f", 2 * F, 0)
    mem.request(
        "g", 2 * F, 0
    )  # e parked in the 2 free frames, f in a's (backed, least recently used)
    assert not store.conversations["a"].host
    store.plan_spills()
    spills = mem.start(plan=False)
    assert len(spills) == 2 and all(j.kind == "spill" for j in spills)
    assert store.begin("a", 2 * F, shared_prefix=2 * F) is None
    jobs = mem.start()
    assert [(j.kind, j.key) for j in jobs] == [("load", "a")]


def _random_run(seed, host_x, fail, rounds=500):
    rng = random.Random(seed)
    pool = rng.choice([6, 8, 10]) if fail else 6
    largest = 3  # frames of the largest conversation (prompt + max_new)
    host = max(largest + 1, int(host_x * largest))
    store = KvStore(pool, rows=4, host_frames=host, disk_frames=rng.choice([12, 40, 200]) if fail else 200,
                    host_low_frames=rng.choice([None, 2, host // 2]), disk_jobs=rng.choice([1, 2, 3]))  # fmt: skip
    mem = Tiers(store, rng, fail)
    prompts, waiting, ages = {}, [], {}
    token = 0
    again = 0
    for step in range(rounds):
        r = rng.random()
        if r < 0.35 and len(waiting) < 3:
            key = rng.randrange(12)
            if any(w[1] == key for w in waiting):
                continue
            old = prompts.get(key, 0)
            if rng.random() < 0.1:  # a compaction: a shorter prompt that shares a start
                shared = rng.randrange(0, old + 1)
                prompt = shared + rng.randrange(1, F)
            else:
                shared = old
                prompt = old + rng.randrange(1, F)
            prompt = min(prompt, (largest - 1) * F)
            shared = min(shared, prompt)
            token += 1
            waiting.append(
                (
                    token,
                    key,
                    prompt,
                    rng.randrange(0, F),
                    shared if rng.random() < 0.7 else None,
                )
            )
            ages[token] = 0
        elif (
            r < 0.6 and mem.running
        ):  # some jobs end, in any order; a job that has run 3 rounds ends now
            mem.start()
            for job in list(mem.running.values()):
                job.age = getattr(job, "age", 0) + 1
                if job.age >= 3 or rng.random() < 0.5:
                    mem.deliver(job, "injected" if rng.random() < fail else None)
        elif r < 0.63 and waiting:  # a waiting request is cancelled
            w = waiting.pop(rng.randrange(len(waiting)))
            store.unwant(w[0])
        elif r < 0.65:  # a conversation that ended
            key = rng.randrange(12)
            if key in store.conversations and all(w[1] != key for w in waiting):
                store.evict(key)
                store.forget(key)
                prompts.pop(key, None)
        mem.start()
        for w in list(waiting):  # the admission line, in order
            tok, key, prompt, max_new, shared = w
            store.unwant(tok)
            grant = store.begin(
                key, prompt + max_new, shared_prefix=shared, patient=True
            )
            mem.run_moves()
            store.check()
            if grant is None:
                if key in store.conversations:
                    store.want(key, tok)
                ages[tok] += 1
                assert ages[tok] < 40, (
                    seed,
                    step,
                    w,
                    vars(store.stats),
                )  # no request waits for ever
                continue
            waiting.remove(w)
            mem.admitted(key, grant, prompt)
            prompts[key] = prompt
            again += grant.reprefill
        if not waiting and not mem.running and rng.random() < 0.1:
            continue
        if waiting and not mem.running and not store.take_io():
            mem.pump()  # (nothing in flight: what a waiter needs is planned and run)
    while waiting or mem.running:  # the line drains
        mem.pump()
        for w in list(waiting):
            tok, key, prompt, max_new, shared = w
            store.unwant(tok)
            grant = store.begin(
                key, prompt + max_new, shared_prefix=shared, patient=True
            )
            mem.run_moves()
            if grant is None:
                if key in store.conversations:
                    store.want(key, tok)
                ages[tok] += 1
                assert ages[tok] < 80, (seed, w, vars(store.stats))
                continue
            waiting.remove(w)
            mem.admitted(key, grant, prompt)
            again += grant.reprefill
    store.check()
    return store, again


@pytest.mark.parametrize("seed", range(8))
def test_random_requests_three_tiers(seed):
    host_x = [1.2, 1.5, 2.0, 3.0, 4.0, 4.0, 4.0, 2.5][seed]
    fail = 0.0 if seed in (4, 5, 6) else 0.02
    store, again = _random_run(seed, host_x, fail)
    s = store.stats
    print(
        f"seed {seed}: pool {store.num_frames}, host {store.host.num_frames}, disk {store.disk.num_frames}: {vars(s)}"
    )
    assert s.host_parks > 0, vars(s)
    if host_x < 4.0:
        assert s.disk_spills > 0 and s.disk_loads > 0, vars(s)
    if (
        fail == 0.0 and store.disk.num_frames >= 40 and host_x >= 4.0
    ):  # tiers that hold everything
        assert (
            again == 0
            and s.host_drops == 0
            and s.disk_drops == 0
            and s.host_overflow == 0
        ), vars(s)


def _large_parked_first():
    """Pool 4, host 6, disk 3. a (4 frames) parked first, b (2 frames) parked after it: the host tier is full; c and e
    idle in the pool with 2 valid frames each. The disk tier cannot take a, it can take b."""
    store, mem, dropped = make(4, 6, 3, low=0)
    for key, frames in (("a", 4), ("b", 2), ("c", 2), ("e", 2)):
        assert mem.request(key, frames * F, 0) is not None
    assert [(c.key, len(c.host)) for c in store.host_lru()] == [
        ("a", 4),
        ("b", 2),
    ] and store.host.free == 0
    return store, mem, dropped


def test_a_spill_passes_over_a_conversation_the_disk_cannot_take():
    """_host_avail counts b as spillable behind a that does not fit the disk; plan_spills must then spill b (not stop
    at a), or the wait of H1 never ends but by H3, with loss."""
    store, mem, dropped = _large_parked_first()
    assert store._host_avail(store.conversations["c"]) >= 2
    grant = None
    for _ in range(4):
        grant = store.begin("d", 2 * F, 0)
        mem.run_moves()
        if grant is not None:
            break
        assert store.refused == "tier"
        mem.pump()
    assert grant is not None, vars(store.stats)
    mem.admitted("d", grant, 2 * F)
    s = store.stats
    assert s.disk_spills == 1 and store.conversations["b"].disk_cached == 2 * F
    assert s.host_overflow == 0 and s.evicted_tokens == 0 and dropped == []
    assert s.disk_full == 1  # (a, once)
    store.check()


def test_disk_full_counts_conversations_not_turns():
    store, mem, dropped = _large_parked_first()
    store.host_low_frames = (
        6  # (a mark the spills cannot reach: every call looks at a again)
    )
    for _ in range(50):
        store.plan_spills()
        mem.start(plan=False)
    assert store.stats.disk_full == 1  # a, found too large again and again
    assert len(mem.running) <= 1 and store.stats.disk_spills == 0
    for job in list(mem.running.values()):  # (b's spill, if the mark asked for one)
        mem.deliver(job)
    store.check()


def test_refused_says_why():
    # room: the pool is short and nothing may be evicted
    store, mem, _ = make(2, 4, 16)
    mem.request("x", 2 * F, 0)
    assert (
        store.begin("x", 2 * F, shared_prefix=2 * F) is not None
    )  # (pinned: in flight)
    assert store.begin("y", 2 * F, 0) is None and store.refused == "room"
    assert store.fork("x", "z", 2 * F) is None and store.refused == "room"
    # tier: the victim's rows need a spill (H1); served: None
    store, mem, _ = _two_parked()
    assert store.begin("d", 2 * F, 0) is None and store.refused == "tier"
    mem.pump()
    assert store.begin("d", 2 * F, 0) is not None and store.refused is None
    mem.run_moves()
    # load: a conversation on disk only is loaded first, and its request waits while the load runs
    store, mem, _ = _two_parked(low=4)
    mem.pump()
    mem.request("d", 2 * F, 0)  # a released: on disk only
    assert (
        store.begin("a", 2 * F, shared_prefix=2 * F) is None and store.refused == "load"
    )
    assert (
        store.begin("a", 2 * F, shared_prefix=2 * F) is None and store.refused == "load"
    )
    # host: the load waits for host room
    store2, mem2, _ = _two_parked(low=4)
    mem2.pump()
    mem2.request("d", 2 * F, 0)
    store2.host_low_frames = 0
    mem2.request("e", 2 * F, 0)  # the host tier holds c and d, neither backed
    assert (
        store2.begin("a", 2 * F, shared_prefix=2 * F) is None
        and store2.refused == "host"
    )


# ---- forks from a parked conversation, with and without a disk tier ----------------------------------------------
def _fork_scene(disk):
    """Pool 4, host 4: a and b parked (2 frames each: the host tier is full), c and d idle in the pool. With a disk
    tier a (the least recently used) is spilled behind: backed."""
    store, mem, dropped = make(4, 4, disk, low=0)
    for key in "abcd":
        assert mem.request(key, 2 * F, 0) is not None
    assert [c.key for c in store.host_lru()] == ["a", "b"] and store.host.free == 0
    if disk:
        store.host_low_frames = 2
        mem.pump()
        store.host_low_frames = 0
        assert store._backed(store.conversations["a"])
    return store, mem, dropped


@pytest.mark.parametrize("disk", [0, 16], ids=["no disk", "disk"])
@pytest.mark.parametrize(
    "case", ["full before the reserve", "fills during the pull", "spilling"]
)
def test_the_source_cannot_leave_the_host_tier_during_a_fork(case, disk):
    if case == "spilling" and not disk:
        pytest.skip("a spill needs a disk tier")
    store, mem, dropped = _fork_scene(0 if case == "spilling" else disk)
    if (
        case == "spilling"
    ):  # (a's spill is running when the fork starts; the store is rebuilt with a disk tier)
        store, mem, dropped = make(4, 6, 16, low=0)
        for key in "abcd":
            assert mem.request(key, 2 * F, 0) is not None
        store.host_low_frames = 6
        store.plan_spills()
        mem.start(plan=False)
        store.host_low_frames = 0
        assert store.state("a") == "spilling"
    a = store.conversations["a"]
    fields = (list(a.host), a.host_cached, a.host_clean)
    mem.auto = case != "fills during the pull"
    pairs = mem.fork("a", "f", 2 * F, total=2 * F)
    assert (
        pairs == []
        and fields == (list(a.host), a.host_cached, a.host_clean)
        and "a" not in dropped
    )
    s = store.stats
    if (
        case == "full before the reserve"
    ):  # (c's push needed room: b gave its own, never a, the least recently used)
        assert store.state("c") == "host" and store.cached("b") in (0, 2 * F)
        if disk:
            assert (
                s.host_releases == 1
                and s.host_drops == 0
                and not store.conversations["b"].host
            )
        else:
            assert s.host_drops == 1 and dropped == ["b"]
    elif (
        case == "fills during the pull"
    ):  # (g's victims need room while f's pull is in flight)
        job = store.conversations["f"].job
        assert job is not None and a.host_pins == 1
        grant = None
        for _ in range(10):
            grant = store.begin("g", 2 * F, 0)
            mem.run_moves(skip=(job,))
            store.check()
            if grant is not None:
                break
            mem.pump()
        assert (
            grant is not None
            and a.host_pins == 1
            and job.state in ("queued", "running")
        )
        assert (
            fields == (list(a.host), a.host_cached, a.host_clean) and "a" not in dropped
        )
        mem.admitted("g", grant, 2 * F)
        mem.run_moves()
        assert job.state == "done" and a.host_pins == 0
    else:  # (the spill goes on beside the fork's pull; a is backed when it ends)
        for job in list(mem.running.values()):
            mem.deliver(job)
        assert store._backed(a)
    mem.auto = True
    grant = mem.request("f", 2 * F, 0, shared=2 * F)  # (the fork's rows: a's)
    assert grant.keep == 2 * F and grant.reprefill == 0
    grant = mem.request(
        "a", 2 * F + 100, 0, shared=2 * F
    )  # (and a's own: nothing prefilled again)
    assert grant.keep == 2 * F and grant.reprefill == 0
    store.check()


def test_fork_from_disk_loads_first():
    store, mem, dropped = _two_parked(low=4)
    mem.pump()
    mem.request("d", 2 * F, 0)  # a released: on disk only
    a = store.conversations["a"]
    assert store.state("a") == "disk"
    assert store.fork("a", "f", 2 * F, total=2 * F) is None
    assert (
        store.refused == "load"
        and store.pending("a") == "load"
        and "f" not in store.conversations
    )
    mem.pump()  # (the load)
    assert store.state("a") == "host" and store.stats.disk_loads == 1
    assert mem.fork("a", "f", 2 * F, total=2 * F) == []
    assert (
        store.stats.fork_pulls == 1 and store.state("a") == "host" and a.host_pins == 0
    )
    grant = mem.request("f", 2 * F, 0, shared=None)
    assert grant.keep == 2 * F and grant.reprefill == 0
    assert store._backed(a) and dropped == []  # (a keeps its host and its disk copy)


# ---- the disk copy kept (KvStore(disk_retain=)) ------------------------------------------------------------------
def test_a_second_spill_writes_only_what_changed():
    store, mem, dropped = make(4, 8, 32, low=0)
    mem.request("a", 3 * F + 100, 0)
    mem.request("b", 4 * F, 0)  # a parked (4 host frames)
    store.host_low_frames = 8
    mem.pump()
    a = store.conversations["a"]
    assert store._backed(a) and store.stats.disk_spilled_frames == 4
    store.host_low_frames = 0
    grant = mem.request(
        "a", 3 * F + 900, 0, shared=3 * F + 100
    )  # back: restart 3 F, frames below 2 stay clean
    assert (
        grant.restart == 3 * F
        and a.disk_clean == len(a.disk) == 2
        and a.disk_cached == 2 * F
    )
    mem.request(
        "c", 4 * F, 0
    )  # a parked again: only its frames above the clean host prefix are pushed
    assert store.state("a") == "host" and not store._backed(a)
    store.host_low_frames = 8
    spills = mem.start()
    (job,) = [j for j in spills if j.key == "a"]
    assert (
        job.kind == "spill" and [h for h, _ in job.pairs] == a.host[2:4]
    )  # (the frames that changed)
    mem.deliver(job)
    assert (
        store._backed(a)
        and store.stats.disk_spilled_frames == 4 + 2
        and a.disk_cached == a.host_cached
    )
    for j in list(mem.running.values()):
        mem.deliver(j)
    store.host_low_frames = 0
    store._release(a)  # (on disk only: its next request loads it, then pulls)
    store.check()
    grant = mem.request("a", 3 * F + 1000, 0, shared=3 * F + 900)
    assert (
        grant.keep == 3 * F + 900
        and grant.reprefill == 0
        and store.stats.disk_loads == 1
    )


@pytest.mark.parametrize("host_prefix", [True, False])
def test_a_lossy_eviction_keeps_the_disk_prefix(host_prefix):
    store, mem, dropped = make(6, 4, 32, low=0)
    mem.request("a", 3 * F + 100, 0)
    mem.request("b", 3 * F, 0)  # a parked (4 host frames: the host tier is full)
    store.host_low_frames = 4
    mem.pump()
    store.host_low_frames = 0
    a = store.conversations["a"]
    assert store._backed(a)
    grant = mem.request(
        "a", 4 * F + 500, 0, shared=3 * F + 100
    )  # 5 frames; b lost (H2: no room beside a's copy)
    assert (
        grant.keep == 3 * F + 100
        and a.host_clean == 2
        and a.disk_clean == 2
        and dropped == ["b"]
    )
    if not host_prefix:
        store._reclaim(a)
    evicted = store.stats.evicted_tokens
    mem.request(
        "c", 3 * F, 0
    )  # a (5 frames: more than the host tier) is lost but for its clean prefixes
    assert (
        dropped[-1] == "a"
        and store.stats.evicted_tokens - evicted == 4 * F + 500 - 2 * F
    )
    if host_prefix:  # (parked, backed: the disk prefix cut to the host prefix)
        assert (
            store.state("a") == "host"
            and store._backed(a)
            and a.host_cached == a.disk_cached == 2 * F
        )
    else:  # (on disk only)
        assert (
            store.state("a") == "disk"
            and not a.host
            and a.disk_cached == 2 * F
            and len(a.disk) == 2
        )
    grant = mem.request("a", 4 * F + 600, 0, shared=4 * F + 500)
    assert grant.keep == 2 * F and grant.reprefill == 4 * F + 500 - 2 * F
    assert store.stats.disk_loads == (0 if host_prefix else 1)
    store.check()
