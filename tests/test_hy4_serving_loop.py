# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Hy4-preview: the plugin's serving loop over a device engine.

The model class is an engine (``model_capabilities["device_step_engine"]``,
docs/HY4_SERVING_INTERFACE.md); the plugin's own ``hy4`` package schedules its
steps. Held here without a device and without tt-metal: the declaration, the
runner's wrap, and one request script whose device operations are the same
through the standalone loop's thread, through ``ServingLoop.serve_step``, and
through the plugin's scheduler and runner as vLLM's engine steps them.
"""

import ast
import hashlib
import json
import threading
import time as real_time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import vllm_tt_plugin.hy4 as hy4
from tests.test_model_scheduled import _config, _request, _runner, _scheduler, _step
from vllm_tt_plugin import model_scheduled
from vllm_tt_plugin.config import (
    TT_DEVICE_STEP_ENGINE_METHODS,
    TT_MODEL_SCHEDULED_SCHEDULER_CLS,
    TT_MODEL_SCHEDULED_WORKER_CLS,
    get_tt_schedules_device_steps,
)
from vllm_tt_plugin.hy4 import engine as iface
from vllm_tt_plugin.hy4 import scheduler as sched_mod
from vllm_tt_plugin.hy4 import store as store_mod
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import Block, BlockResult
from vllm_tt_plugin.hy4.scheduler import Request, Scheduler
from vllm_tt_plugin.hy4.vllm_loop import SERVE_DEFAULTS, ServingLoop, StepResult

FRAME = 8192
# The serving form: policy guard 256 / 7 s, queue sjf, the cap, blocks up to 4
# by rule short, the park rule K 5 / 256 / 2 s.
FORM = dict(
    time_scale=0.0,
    pass_rows=True,
    rows=8,
    policy="guard",
    policy_k=256,
    max_wait_s=7.0,
    queue="sjf",
    prefill_cap=8,
    block_max=4,
    block_rule="short",
    park_rows=5,
    park_short=256,
    park_max_s=2.0,
)


class Clock:
    """The scheduler's ``time``: only the engine's operations advance it."""

    def __init__(self):
        self.t = 0.0

    def perf_counter(self):
        return self.t

    def __getattr__(self, name):
        return getattr(real_time, name)


def token(position: int, start: int) -> int:
    """The engine's text: a function of where the row is in its conversation."""
    return 1000 + (7 * start + 13 * position) % 50000


class RecordingEngine:
    """An engine of the interface that holds no device.

    It records every operation with its arguments, advances the clock by about
    what the operation costs, and answers a row with ``token(position, start)``;
    a draft is right unless its position is a multiple of five.
    """

    model_capabilities = {"device_step_engine": True}
    COST = dict(
        copy_in=0.002,
        copy_out=0.003,
        copy_pool=0.002,
        prefill=0.9,
        tables=0.004,
        blocks=0.026,
        decode=0.02,
    )
    rows, chunk, grid, max_block = 8, 4096, 512, 4
    pool_frames, bench_frames, max_context = 96, 4, 4 * FRAME

    def __init__(self, clock=None):
        self.clock_, self.ops, self.closed = clock or Clock(), [], 0
        self.busy_s = {"prefill": 0.0, "decode": 0.0, "copy": 0.0, "tables": 0.0}
        self.count = {"prefill": 0, "decode": 0, "tables": 0}
        self.frames_copied = 0
        self.switches = {}

    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, *args, **kwargs):
        return cls()

    def _op(self, kind, name, *what):
        self.ops.append((name,) + what)
        self.clock_.t += self.COST[name]
        self.busy_s[kind] += self.COST[name]

    def copy_in(self, pairs):
        self._op("copy", "copy_in", tuple(map(tuple, pairs)))

    def copy_out(self, pairs):
        self._op("copy", "copy_out", tuple(map(tuple, pairs)))

    def copy_pool(self, pairs):
        self._op("copy", "copy_pool", tuple(map(tuple, pairs)))

    def prefill_pass(self, start, end, ids):
        assert start % self.grid == 0 and 0 < end - start <= self.chunk
        self.count["prefill"] += 1
        self._op("prefill", "prefill", int(start), int(end), len(ids))

    def write_tables(self, tables):
        self.count["tables"] += 1
        rows = tuple(tuple(f) for f in tables.get("frames_by_row", tables["frames"]))
        self._op("tables", "tables", rows)

    def decode_pass(self, steps):
        self.count["decode"] += 1
        self._op("decode", "decode", tuple(tuple(map(int, s)) for s in steps))
        return [token(position + 1, position) for _, _, position in steps]

    def pass_cost(self, live_rows):
        return 0.02 + 0.001 * live_rows

    def decode_blocks(self, blocks, ahead=False):
        self.count["decode"] += 1
        self._op(
            "decode",
            "blocks",
            tuple(
                (b.start, tuple(b.rows), b.position, b.token, tuple(b.drafts), b.want)
                for b in blocks
            ),
        )
        out = []
        for b in blocks:
            assert isinstance(b, Block) and len(b.rows) == 1 + len(b.drafts)
            right = [token(b.position + 1 + j, b.start) for j in range(len(b.rows))]
            accepted = 0
            for draft, want in zip(b.drafts, right):
                if draft != want:
                    break
                accepted += 1
            last = b.position + accepted + 1
            drafts = tuple(
                token(last + 1 + j, b.start) + (1 if (last + 1 + j) % 5 == 0 else 0)
                for j in range(min(b.want, 2))
            )
            out.append(BlockResult(accepted, tuple(right[: accepted + 1]), drafts))
        return out

    def model_switch(self, query):
        self.switches.update(query)
        return dict(self.switches)

    def close(self):
        self.closed += 1


def expected(prompt, count):
    start = len(prompt) - 1
    return [token(start + k, start) for k in range(1, count + 1)]


def script(seed=41):
    """[(when, prompt, limit)]; when: None, or (request, tokens it has).

    Long answers behind prompts of one to three passes, two waves of short
    answers on top, and a second turn that continues a stored conversation.
    """
    rng = np.random.default_rng(seed)
    text = lambda n: rng.integers(1000, 120000, n).astype(np.int32)
    out = [
        (None, text(n), m)
        for n, m in [(600, 300), (4500, 340), (9000, 380), (700, 280), (5200, 320)]
    ]
    out += [((0, 40), text(650 + m), m) for m in (60, 120)]
    out += [((1, 150), text(5000 + m), m) for m in (40, 90, 20)]
    _, prompt, limit = out[4]
    again = np.concatenate(
        [prompt, np.asarray(expected(prompt, limit), dtype=np.int32), text(700)]
    )
    out.append(((4, limit), again, 50))
    return out


def due(items, sent, generated, ended):
    return [
        i
        for i, (when, _, _) in enumerate(items)
        if i not in sent
        and (
            when is None
            or (when[0] in sent and (generated(when[0]) >= when[1] or ended(when[0])))
        )
    ]


def run_loop(items, cfg, clock):
    """The standalone path: the loop in its own thread (``Scheduler.start``)."""
    engine = RecordingEngine(clock)
    sched = Scheduler(cfg, engine)
    reqs, texts, reasons = {}, {}, {}
    cv = threading.Condition()

    def send(i):
        _, prompt, limit = items[i]

        def emit(tok, fin):
            if tok is not None:
                texts[i].append(int(tok))
            else:
                with cv:
                    reasons[i] = fin
                    cv.notify_all()
            more()

        texts[i] = []
        reqs[i] = Request(np.asarray(prompt, dtype=np.int32), limit, emit, True)
        sched.submit(reqs[i])

    def more():
        for i in due(items, reqs, lambda j: reqs[j].generated, lambda j: j in reasons):
            send(i)

    more()
    sched.start()
    try:
        with cv:
            assert cv.wait_for(lambda: len(reasons) == len(items), 120), sorted(reasons)
    finally:
        sched.stop()
    assert sched.fatal is None, sched.fatal
    return engine.ops, texts, sched.stats()


def run_plugin(items, cfg, clock):
    """vLLM's engine step: the plugin's scheduler and runner around the loop."""
    scheduler = _scheduler(_config(RecordingEngine, max_num_seqs=64))
    engine = RecordingEngine(clock)
    runner = _runner(ServingLoop(engine, cfg))
    sent, texts, reasons, cached = {}, {}, {}, {}

    def more():
        for i in due(items, sent, lambda j: len(texts[j]), lambda j: j in reasons):
            sent[i], texts[i] = True, []
            prompt = [int(t) for t in items[i][1]]
            scheduler.add_request(
                _request(f"r-{i}", prompt, int(items[i][2]), ignore_eos=True)
            )

    more()
    steps = 0
    while scheduler.has_requests():
        steps += 1
        assert steps < 100000, "the engine does not end"
        _, outputs = _step(scheduler, runner)
        for o in outputs:
            i = int(o.request_id.split("-")[1])
            texts[i] += list(o.new_token_ids)
            if o.prefill_stats is not None:
                cached[i] = o.prefill_stats.num_cached_tokens
            if o.finish_reason is not None:
                reasons[i] = str(o.finish_reason)
        more()
    assert len(reasons) == len(items) and runner.model.sched.fatal is None
    return engine.ops, texts, runner.model.stats(), cached


@pytest.fixture
def clock():
    clock, saved = Clock(), sched_mod.time
    sched_mod.time = clock
    try:
        yield clock
    finally:
        sched_mod.time = saved


@pytest.fixture(autouse=True)
def long_enough_for_the_script(monkeypatch):
    monkeypatch.setattr("tests.test_model_scheduled.MAX_MODEL_LEN", 4 * FRAME)


class TestDeclaration:
    def test_an_engine_class_gets_the_step_serving_pair(self):
        config = _config(RecordingEngine)

        assert get_tt_schedules_device_steps(config) is True
        assert config.parallel_config.worker_cls == TT_MODEL_SCHEDULED_WORKER_CLS
        assert config.scheduler_config.scheduler_cls == TT_MODEL_SCHEDULED_SCHEDULER_CLS

    def test_an_engine_class_must_have_every_step(self):
        class Half(RecordingEngine):
            decode_pass = None
            copy_pool = None

        with pytest.raises(ValueError, match="missing: copy_pool, decode_pass"):
            _config(Half)

    def test_the_declaration_is_a_boolean_and_exclusive(self):
        class Word(RecordingEngine):
            model_capabilities = {"device_step_engine": "yes"}

        class Both(RecordingEngine):
            model_capabilities = {
                "device_step_engine": True,
                "schedules_device_steps": True,
            }

            def serve_step(self, arrivals, departures):
                raise AssertionError

        with pytest.raises(ValueError, match=r"device_step_engine'\] as a bool"):
            _config(Word)
        with pytest.raises(ValueError, match="declares both"):
            _config(Both)

    def test_the_interface_names_the_steps_the_declaration_requires(self):
        protocol = {
            name
            for name, value in vars(iface.Engine).items()
            if callable(value) and not name.startswith("_")
        }

        assert set(TT_DEVICE_STEP_ENGINE_METHODS) - {"close"} == protocol
        for name in TT_DEVICE_STEP_ENGINE_METHODS:
            assert callable(getattr(RecordingEngine, name, None)), name
        # The emulation is an engine of the same contract, without a close.
        for name in protocol | {"decode_blocks", "pass_cost", "set_grid"}:
            assert callable(getattr(iface.EmulatedEngine, name, None)), name


class TestRunnerWrap:
    def test_load_wraps_an_engine_in_the_serving_loop(self, monkeypatch):
        monkeypatch.setenv("HY4_VLLM_SERVE", '{"park_rows": 5, "block_max": 4}')
        monkeypatch.delenv("HY4_VLLM_ADMIN_PORT", raising=False)
        monkeypatch.delenv("HY4_VLLM_OUT", raising=False)
        monkeypatch.setenv("HY4_VLLM_MODEL", "a.stand:In")  # (not a board)
        engine = RecordingEngine()
        config = _config(RecordingEngine)
        runner = _runner(None)
        runner.model_config = config.model_config
        runner.scheduler_config = config.scheduler_config
        with patch.object(
            model_scheduled.TTModelRunner,
            "load_model",
            lambda self: setattr(self, "model", engine),
        ):
            runner.load_model()

        loop = runner.model
        assert isinstance(loop, ServingLoop) and loop.engine is engine
        assert loop.model_capabilities == {"device_step_engine": True}
        assert loop.sched.pending is model_scheduled.pending_input
        assert loop._wake.on_set is model_scheduled.request_step
        # The launch's form over the loop's defaults (guard 256 / 7 s, sjf, cap 8).
        assert loop.cfg.park_rows == 5 and loop.sched.block_max == 4
        for field, value in SERVE_DEFAULTS.items():
            assert getattr(loop.cfg, field) == value
        assert loop.sched.grid == 512 and loop.sched.max_context == 4 * FRAME
        loop.release_persistent_capture()
        loop.release_persistent_capture()
        assert engine.closed == 1

    def test_prefill_first_is_refused_on_a_board(self, monkeypatch):
        monkeypatch.setenv("HY4_VLLM_SERVE", '{"policy": "prefill_first"}')
        monkeypatch.delenv("HY4_VLLM_MODEL", raising=False)
        monkeypatch.delenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", raising=False)

        with pytest.raises(AssertionError, match="never runs on the board"):
            ServingLoop.for_engine(RecordingEngine())

    def test_a_policy_without_the_cap_is_refused(self, monkeypatch):
        monkeypatch.setenv("HY4_VLLM_SERVE", '{"prefill_cap": 0}')

        with pytest.raises(AssertionError, match="cap on consecutive prefill"):
            ServingLoop.for_engine(RecordingEngine())


class TestSameDeviceSteps:
    def test_the_plugins_engine_step_runs_the_standalone_loops_operations(self, clock):
        items = script()
        cfg = ServeConfig.load(**FORM)

        ops_a, texts_a, stats_a = run_loop(items, cfg, clock)
        clock.t = 0.0
        ops_c, texts_c, stats_c, cached = run_plugin(items, cfg, clock)

        right = {i: expected(p, m) for i, (_, p, m) in enumerate(items)}
        assert texts_a == right and texts_c == right
        assert len(ops_a) == len(ops_c)
        for n, (x, y) in enumerate(zip(ops_a, ops_c)):
            assert x == y, f"device operation {n}: {x[:3]} .. {y[:3]}"
        kinds = [op[0] for op in ops_a]
        assert kinds.count("prefill") >= 10 and kinds.count("tables") >= 8
        assert kinds.count("copy_in") >= 1 and kinds.count("blocks") > 300
        for key in ("parks", "park_changes", "prefill_passes", "decode_passes"):
            assert stats_a[key] == stats_c[key], key
        assert stats_a["parks"] > 0 and stats_a["continued"] == 1
        assert stats_a["prefill_run_max"] <= cfg.prefill_cap
        # A second turn restarts on the 512 grid; vLLM reports what was reused.
        assert cached[10] == len(items[4][1]) // 512 * 512 and cached[0] == 0
        vllm = stats_c["vllm"]
        assert vllm["arrivals"] == len(items) and vllm["cancels"] == 0
        assert vllm["steps"]["decode"] == stats_c["decode_passes"]

    def test_a_step_is_at_most_one_device_pass(self, clock):
        engine = RecordingEngine(clock)
        loop = ServingLoop(engine, ServeConfig.load(**FORM))
        rng = np.random.default_rng(3)
        prompt = rng.integers(1000, 120000, 5000).astype(np.int32)
        arrival = model_scheduled.StepArrival(
            request_id="a",
            prompt_token_ids=[int(t) for t in prompt],
            max_tokens=30,
            eos_token_id=None,
            sampling_params=None,
            arrival_time=0.0,
        )

        got, result = [], loop.serve_step([arrival], ())
        assert isinstance(result, StepResult)
        passes = []
        while len(got) < 30:
            passes.append(
                sum(op[0] in ("prefill", "blocks", "decode") for op in engine.ops)
            )
            got += result.tokens.get("a", [])
            result = loop.serve_step([], ("a",) if len(got) >= 30 else ())
        assert got == expected(prompt, 30)
        assert all(b - a <= 1 for a, b in zip(passes, passes[1:]))
        assert loop.stats()["vllm"]["steps"]["prefill"] == 2


class TextOnlyRecordingEngine(RecordingEngine):
    """A recording engine with the device engine's text-only admission check."""

    VISION = range(120118, 120125)

    def text_only(self, ids, where: str = "", start: int = 0) -> None:
        arr = np.asarray(ids)
        hits = np.nonzero((arr >= self.VISION.start) & (arr < self.VISION.stop))[0]
        if len(hits):
            at = int(hits[0])
            raise ValueError(
                f"vision token {int(arr[at])} at position {start + at} ({where})"
            )


class TestVisionRefusal:
    """Through vLLM's scheduler and runner: vision tokens fail only that request."""

    @pytest.mark.parametrize("vision_id", list(TextOnlyRecordingEngine.VISION))
    def test_a_vision_prompt_is_refused_at_admission_and_the_next_completes(
        self, clock, vision_id
    ):
        scheduler = _scheduler(_config(TextOnlyRecordingEngine, max_num_seqs=8))
        engine = TextOnlyRecordingEngine(clock)
        loop = ServingLoop(engine, ServeConfig.load(**FORM))
        runner = _runner(loop)

        scheduler.add_request(
            _request("bad", [1000, 1001, vision_id, 1002], 4, ignore_eos=True)
        )
        output, outputs = _step(scheduler, runner)

        assert len(outputs) == 1
        assert outputs[0].request_id == "bad"
        assert str(outputs[0].finish_reason) == "error"
        assert outputs[0].new_token_ids == []
        assert getattr(output, model_scheduled._STEP_ERRORS_ATTR) == {
            "bad": f"error: vision token {vision_id} at position 2 (admission)"
        }
        assert "bad" not in scheduler.requests and not scheduler.running
        assert engine.count["prefill"] == 0 and loop.sched.c["submitted"] == 0
        assert loop.sched.fatal is None

        normal_prompt = [2000, 2001, 2002, 2003]
        scheduler.add_request(_request("ok", normal_prompt, 4, ignore_eos=True))
        got, finish = [], None
        for _ in range(50):
            if not scheduler.has_requests():
                break
            _, step_outputs = _step(scheduler, runner)
            for o in step_outputs:
                assert o.request_id == "ok"
                got.extend(o.new_token_ids)
                if o.finish_reason is not None:
                    finish = str(o.finish_reason)

        assert finish == "length" and got == expected(normal_prompt, 4)
        assert loop.sched.fatal is None
        assert engine.count["prefill"] == 1 and loop.sched.c["submitted"] == 1
        assert loop.c["errors"] == 1 and loop.c["cancels"] == 0


class TestThePoolATableAddresses:
    """A table entry is a frame's byte offset inside a DRAM bank as uint32."""

    @pytest.mark.parametrize(
        ("draft_layer", "layer_slots", "frames"),
        [(False, 78, 2445), (True, 79, 2414)],
        ids=["78-layers", "with-the-draft-layers-slot"],
    )
    def test_the_bound_is_the_last_frame_whose_offset_fits(
        self, draft_layer, layer_slots, frames
    ):
        frame_bytes = layer_slots * store_mod.LAYER_BANK_BYTES

        assert sched_mod.max_pool_frames(draft_layer) == frames
        assert (frames - 1) * frame_bytes < store_mod.UNMAPPED <= frames * frame_bytes
        # tt-metal's pool log of a 78-layer model with drafts: 314 frames,
        # "latent 4263 MB" a chip over the 8 banks.
        assert (314 * 79 * store_mod.LAYER_BANK_BYTES * 8) >> 20 == 4263

    @pytest.mark.parametrize(
        ("block_max", "frames"), [(1, 2445), (4, 2414)], ids=["plain", "blocks"]
    )
    def test_an_emulated_pool_follows_its_engine(self, block_max, frames):
        cfg = ServeConfig.load(
            time_scale=0.0, pass_rows=True, kv_tokens=1e9, block_max=block_max
        )

        sched = Scheduler(cfg, iface.EmulatedEngine(cfg))

        assert sched.store.num_frames == frames

    def test_an_engine_on_the_device_reports_its_pool(self):
        sched = Scheduler(ServeConfig.load(**FORM, kv_tokens=1e9), RecordingEngine())

        assert sched.store.num_frames == RecordingEngine.pool_frames


class TestThePackageStandsAlone:
    """tt-metal's own environment imports the package from a path."""

    SOURCES = sorted(Path(hy4.__file__).parent.glob("*.py"))

    @pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
    def test_python_3_10_syntax_and_no_vllm_at_import(self, path):
        tree = ast.parse(path.read_text(), feature_version=(3, 10))
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert name.split(".")[0] != "vllm", (path.name, name)
                assert not name.startswith("models."), (path.name, name)
                if name.startswith("vllm_tt_plugin"):
                    allowed = name.startswith("vllm_tt_plugin.hy4") or name in (
                        "vllm_tt_plugin.logger",
                    )
                    assert allowed, (path.name, name)


def _old_chain(ids, block=4096):
    """The store's chain as it was before ``cache_salt`` (1667b45): seeded with b""."""
    out, h = [], b""
    raw = np.ascontiguousarray(ids, dtype=np.uint32)
    for k in range(len(raw) // block):
        m = hashlib.blake2b(h, digest_size=16)
        m.update(raw[k * block : (k + 1) * block].tobytes())
        h = m.digest()
        out.append(h)
    return out


class TestCacheSalt:
    """vLLM's ``cache_salt`` is part of a request's prefix identity in the store.

    ``vllm bench serve`` sends its first prompt once untimed and measures it as
    request 0; with a salt of its own on every request the test request must
    not warm the store for the measured one, as in stock vLLM.
    """

    N = 9000  # three prefill passes, two whole 4096-token blocks of chain

    @pytest.fixture
    def loop(self, clock, tmp_path):
        loop = ServingLoop(
            RecordingEngine(clock), ServeConfig.load(**FORM), out=str(tmp_path)
        )
        yield loop
        loop._log.close()

    @staticmethod
    def prompt(seed, n=N):
        return np.random.default_rng(seed).integers(1000, 120000, n).astype(np.int32)

    @staticmethod
    def serve(loop, rid, prompt, salt=None, limit=8):
        """One request through ``serve_step`` to its end; (tokens the store
        held as vLLM is told, prefill passes it took, its record)."""
        arrival = model_scheduled.StepArrival(
            request_id=rid,
            prompt_token_ids=[int(t) for t in prompt],
            max_tokens=limit,
            eos_token_id=None,
            sampling_params=None,
            arrival_time=0.0,
            cache_salt=salt,
        )
        ops = loop.engine.ops
        before = sum(op[0] == "prefill" for op in ops)
        got, cached = [], None
        result = loop.serve_step([arrival], ())
        while True:
            cached = result.cached_tokens.get(rid, cached)
            got += result.tokens.get(rid, [])
            if len(got) >= limit:
                break
            result = loop.serve_step([], ())
        loop.serve_step([], (rid,))
        assert got == expected(prompt, limit)
        records = [
            json.loads(line)
            for line in Path(loop.out, "requests.jsonl").read_text().splitlines()
        ]
        return cached, sum(op[0] == "prefill" for op in ops) - before, records[-1]

    def test_without_a_salt_the_chain_is_the_old_chain_byte_for_byte(self):
        ids = self.prompt(1, 3 * 4096 + 5)
        old = _old_chain(ids)

        assert sched_mod.salt_seed(None) == sched_mod.salt_seed("") == b""
        assert sched_mod.block_chain(ids) == old
        assert sched_mod.block_chain(ids, seed=sched_mod.salt_seed(None)) == old
        assert store_mod.PrefixIndex().chain([int(t) for t in ids]) == old
        assert Request(ids, 1, None).salt == b""

    def test_a_salt_seeds_every_digest_of_the_chain(self):
        ids = self.prompt(1, 3 * 4096)
        a = sched_mod.block_chain(ids, seed=sched_mod.salt_seed("a"))
        b = sched_mod.block_chain(ids, seed=sched_mod.salt_seed("b"))
        none = sched_mod.block_chain(ids)

        assert a == sched_mod.block_chain(ids, seed=sched_mod.salt_seed("a"))
        assert not set(a) & set(b) and not set(a) & set(none)
        # The incremental chain of a continued prompt keeps its seed.
        longer = np.concatenate([ids, self.prompt(2, 4096)])
        assert sched_mod.block_chain(
            longer, reuse=a, reuse_tokens=len(ids), seed=sched_mod.salt_seed("a")
        ) == sched_mod.block_chain(longer, seed=sched_mod.salt_seed("a"))

    def test_same_tokens_and_same_salt_reuse_the_store(self, loop):
        p = self.prompt(3)
        c0, pf0, r0 = self.serve(loop, "a", p, salt="s")
        c1, pf1, r1 = self.serve(loop, "b", p, salt="s")

        assert (c0, pf0, r0["kind"]) == (0, 3, "new")
        assert r1["kind"] == "continue" and r1["shared"] == self.N
        assert c1 == (self.N - 1) // 512 * 512 and pf1 == 0

    @pytest.mark.parametrize(
        ("first", "second"),
        [("A", "B"), ("A", None), (None, "A")],
        ids=["different-salts", "salted-then-unsalted", "unsalted-then-salted"],
    )
    def test_same_tokens_under_another_salt_are_a_full_prefill(
        self, loop, first, second
    ):
        p = self.prompt(4)
        self.serve(loop, "a", p, salt=first)
        cached, passes, record = self.serve(loop, "b", p, salt=second)

        assert (cached, passes, record["kind"], record["shared"]) == (0, 3, "new", 0)

    def test_without_salts_requests_reuse_as_before(self, loop):
        p = self.prompt(5)
        self.serve(loop, "a", p)
        cached, passes, record = self.serve(loop, "b", p)

        assert record["kind"] == "continue" and record["shared"] == self.N
        assert cached == (self.N - 1) // 512 * 512 and passes == 0
        key = record["key"]
        assert loop.sched.index._chains[key] == _old_chain(p)
        assert loop.sched.salts[key] == b""

    def test_a_conversation_continued_turn_by_turn_under_one_salt_keeps_reusing(
        self, loop
    ):
        p = self.prompt(6, 5000)
        kinds = []
        for turn in range(4):
            if turn:
                # an unrelated request with the same tokens under another salt
                # in between: it neither takes nor disturbs the conversation
                _, _, other = self.serve(loop, f"x{turn}", p, salt="other")
                assert other["kind"] in ("new", "continue") and other["key"] != key
                p = np.concatenate(
                    [
                        p,
                        np.asarray(expected(p, 8), np.int32),
                        self.prompt(10 + turn, 3000),
                    ]
                )
            cached, passes, record = self.serve(loop, f"t{turn}", p, salt="conv")
            kinds.append(record["kind"])
            if turn:
                assert record["key"] == key and record["shared"] == shared_before
                assert cached > 0 and passes <= 1
            key, shared_before = record["key"], len(p)
        assert kinds == ["new", "continue", "continue", "continue"]

    def test_a_shared_start_is_forked_only_under_the_same_salt(self, loop):
        stored = self.prompt(7, 3 * 4096 + 100)
        branch = np.concatenate([stored[: 2 * 4096], self.prompt(8, 3000)])
        self.serve(loop, "a", stored, salt="s")
        _, _, other = self.serve(loop, "b", branch, salt="t")
        _, _, same = self.serve(loop, "c", branch, salt="s")

        assert (other["kind"], other["shared"]) == ("new", 0)
        assert (same["kind"], same["shared"]) == ("fork", 2 * 4096)

    def test_the_benchmarks_test_request_does_not_warm_the_measured_one(
        self, clock, tmp_path
    ):
        """vllm bench serve through the plugin's scheduler and runner: the
        untimed request and request 0 carry the same tokens, salts A and B."""
        scheduler = _scheduler(_config(RecordingEngine, max_num_seqs=64))
        engine = RecordingEngine(clock)
        runner = _runner(
            ServingLoop(engine, ServeConfig.load(**FORM), out=str(tmp_path))
        )
        p = [int(t) for t in self.prompt(9)]

        def run(rid, salt):
            request = _request(rid, p, 8, ignore_eos=True)
            request.cache_salt = salt
            scheduler.add_request(request)
            before = engine.count["prefill"]
            first = None
            while scheduler.has_requests():
                output, outputs = _step(scheduler, runner)
                for new in output.scheduled_new_reqs:
                    assert new.cache_salt == salt
                for o in outputs:
                    if o.prefill_stats is not None:
                        first = o.prefill_stats.num_cached_tokens
            return first, engine.count["prefill"] - before

        assert run("test", "A") == (0, 3)
        assert run("measured", "B") == (0, 3)
        # (without salts, what the harness saw: the measured request is served
        # from the store)
        assert run("again", None) == (0, 3) and run("again-2", None)[1] == 0
        runner.model._log.close()
        records = [
            json.loads(line)
            for line in (tmp_path / "requests.jsonl").read_text().splitlines()
        ]
        assert [r["kind"] for r in records] == ["new", "new", "new", "continue"]

    def test_the_record_says_whether_a_salt_was_given_and_never_the_salt(self, loop):
        p = self.prompt(11, 600)
        secret = "benchmark-salt-7f3a"
        *_, salted = self.serve(loop, "a", p, salt=secret)
        *_, other = self.serve(loop, "b", p, salt="another")
        *_, plain = self.serve(loop, "c", p)

        assert plain["salt"] is None
        for record in (salted, other):
            assert isinstance(record["salt"], str) and len(record["salt"]) == 8
            int(record["salt"], 16)
        assert salted["salt"] != other["salt"]
        assert secret not in Path(loop.out, "requests.jsonl").read_text()

    def test_the_salt_is_confirmed_beside_the_chain(self, clock):
        """A stored conversation is not continued by a request of another salt
        even if the index answers for it (a digest collision)."""
        sched = Scheduler(ServeConfig.load(**FORM), RecordingEngine(clock))
        p = self.prompt(12)
        a = Request(p, 4, lambda tok, fin: None, True, cache_salt="A")
        sched.submit(a)
        while a.state != "done":
            sched.turn()
        b = Request(p, 4, lambda tok, fin: None, True, cache_salt="B")
        b.chain = list(a.chain)  # as if B's digests were A's
        sched.submit(b)
        sched.turn()

        assert (b.kind, b.shared, b.key != a.key) == ("new", 0, True)

    def test_a_salted_request_does_not_take_a_chain_from_outside(self):
        with pytest.raises(AssertionError, match="salted"):
            Request(self.prompt(1, 10), 1, None, chain=[], cache_salt="s")
