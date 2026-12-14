# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""tencent/Hy4-preview behind ``vllm serve``: the plugin's serving loop over the model's device engine.

The model class vLLM loads (tt-metal: ``fused/serve/generator_vllm_board.py`` ``HYV4BoardEngine``) is an ENGINE: the
device steps of docs/HY4_SERVING_INTERFACE.md and nothing that chooses between them. The plugin's runner
(``model_scheduled.TTModelScheduledRunner``) wraps it in ``ServingLoop``, which holds the ``scheduler.Scheduler``
(the object ``server.py`` runs standalone: the store with its prefix index on the prefill grid, the prefill queue,
the rows, ``policy.py``'s choice between a prefill pass and a decode pass, the layout of verify blocks, the park
rule, the walk queued ahead) and turns it ONE iteration per engine step (``Scheduler.turn``: at most one device
pass).

Who owns what.
    vLLM            the HTTP side, the chat template and the tokenizer, the parsers, streaming, a request's stop
                    conditions (its limit, its stop tokens and strings, an abort) and its life cycle.
    this module     every decision about the device: one ``Scheduler`` per engine, stepped by the runner.
    the engine      the device: what a step does, never which step is next.

What differs from ``server.py`` and why.
    - A request's END is vLLM's. The loop still ends a request at its limit and at the model's end token (it then
      hands vLLM that token, which vLLM stops on); a stop vLLM alone knows (another stop token, a stop string, an
      abort) reaches the loop as a cancel at the next step: one pass late, as a client's cancel is in server.py.
    - A turn that raises ends the ENGINE, where server.py answers errors and /health 503 until it is stopped: vLLM's
      /health knows only whether its engine process lives. ``serve_step`` raises, and the plugin's worker closes the
      device before vLLM hears of it (model_scheduled.TTModelScheduledWorker.execute_model says why in that order).
    - A request that names no output limit reaches the loop with what the context leaves (vLLM's default). The loop
      serves it with ``ServeConfig.default_max_new`` at most and says so in the step's ``limits``; the plugin's
      scheduler lowers vLLM's limit of the request to it, so vLLM ends it there with finish reason "length".
    - What arrives while a pass runs waits in vLLM's input queue until the step returns; the runner hands the loop
      a probe of that queue (``set_pending_input_probe``) and the loop does not queue a pass ahead past it
      (``Scheduler.pending``, asked where ``_incoming`` is).
    - vLLM's engine steps only while a request is live: an order from the admin port asks it for a step
      (``set_step_request``), in which the loop's turn carries the order out.
    - vLLM tokenises every prompt whole unless it is launched with ``--tokenizer-mode hy4_incremental``
      (vllm_renderer.py). The store's chain is computed here, at admission, on the device's thread.

Environment (the launch's):
    HY4_VLLM_SERVE        JSON: ServeConfig fields (policy, policy_k, max_wait_s, prefill_cap, queue, block_max,
                          block_rule, park_rows, park_short, park_max_s, default_max_new, ...). Defaults here: policy
                          guard 256 / 7 s, queue sjf, at most 8 prefill passes in a row while any row can decode
                          (server.py's own default policy, prefill_first, is refused off the mock).
    HY4_VLLM_ADMIN_PORT   a second HTTP port in the engine's process with server.py's own handlers: GET /stats
                          (?work_area=1), /health, /metrics; POST /admin/policy, /admin/block_max, /admin/clear_store,
                          /admin/model (park_rows, prefill_grid, and the engine's own switches). The drivers of the
                          server's checks read and set the same things there.
    HY4_VLLM_OUT          a directory: config.json, requests.jsonl (the loop's record of every request),
                          prefill_passes.log, stats.jsonl (every 10 s), stats_final.json.
(the engine's own: HY4_VLLM_MODEL_ARGS, HY4_VLLM_MODEL; read in tt-metal.)
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import NamedTuple

import numpy as np

from vllm_tt_plugin.hy4 import policy as pol
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.scheduler import Request, Scheduler
from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

SERVE_ENV, ADMIN_ENV, OUT_ENV = "HY4_VLLM_SERVE", "HY4_VLLM_ADMIN_PORT", "HY4_VLLM_OUT"
MODEL_ENV = "HY4_VLLM_MODEL"  # (the engine's: a stand-in for the model on the device; see ``for_engine``)
# the serving form's choice between a prefill pass and a decode pass, unless HY4_VLLM_SERVE says another
SERVE_DEFAULTS = dict(policy="guard", policy_k=256, max_wait_s=7.0, queue="sjf", prefill_cap=8)
# An engine that makes its drafts in the pass (``drafts_on_device``: tencent/Hy4 with the DFly2 drafter, tt-metal
# HY4_VLLM_MODEL_ARGS {"dfly2": "bf16" | "bfp8", ...}): the loop's DFly2 terms as tt-metal's standalone launch of the
# same form gives them (fused/serve/agentx/serve_hy4.sh FORM=dfly2: blocks up to the engine's widest, the row rule
# "short", the board's acceptance histogram hy4_s4, the measured draft-section cost), unless HY4_VLLM_SERVE names
# them. block_max: the engine's max_block (7) when not named.
DFLY2_DEFAULTS = dict(dfly2=True, block_rule="short", accept="hy4_s4", dfly_d0_s=0.0031, dfly_step_s=0.0)


def serve_fields(engine, asked: dict) -> dict:
    """The ServeConfig fields of the loop over ``engine``: SERVE_DEFAULTS, for an engine with drafts_on_device
    DFLY2_DEFAULTS and its widest block, then what the launch asked (HY4_VLLM_SERVE). The loop's DFly2 terms and the
    engine's form must agree: ``dfly2`` true over an engine that drafts nothing (the loop would price and lay out
    drafts no pass makes), or false over one that drafts (the pass's section unpriced, blocks of one row), is refused
    before the first request."""
    dfly = getattr(engine, "drafts_on_device", False) is True
    fields = dict(SERVE_DEFAULTS)
    if dfly:
        fields.update(DFLY2_DEFAULTS, block_max=int(getattr(engine, "max_block", 7)))
    fields.update(asked)
    if bool(fields.get("dfly2", False)) != dfly:
        raise ValueError(
            f"HY4_VLLM_SERVE dfly2={fields.get('dfly2')!r} but the engine "
            f"{'makes its drafts in the pass' if dfly else 'makes no drafts'} (drafts_on_device={dfly}): the loop's "
            "DFly2 terms follow the engine's form (tt-metal HY4_VLLM_MODEL_ARGS dfly2)"
        )
    return fields


class _Wake(threading.Event):
    """The loop's wake event; ``on_set``: called when a thread OTHER than the one that made it sets it."""

    def __init__(self):
        super().__init__()
        self.owner, self.on_set = threading.get_ident(), None

    def set(self):
        super().set()
        on_set = self.on_set
        if on_set is not None and threading.get_ident() != self.owner:
            on_set()


class StepResult(NamedTuple):
    """What ``serve_step`` answers (docs/MODEL_EXECUTION.md). tokens: request id -> the tokens the step
    committed for it, in order (several with verify blocks; no entry: none). cached_tokens: request id -> prompt
    tokens the store already held, once a request, when it is admitted. errors: request id -> why the loop ended it.
    idle: no device pass ran. limits: request id -> the output limit the loop serves the request with where that is
    below its max_tokens (``ServeConfig.default_max_new``), in the step the request arrived. started: ids of the
    requests whose FIRST device pass ran in this step (a prefill pass, or the decode pass that bound a request whose
    whole prompt the store held): until then a request waits in the loop, and vLLM's statistics count it so."""

    tokens: dict
    cached_tokens: dict
    errors: dict
    idle: bool
    limits: dict = {}
    started: tuple = ()


def on_mock() -> bool:
    return bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def eos_of(hf_config):
    """The model's end token as server.py's PromptEncoder reads it (generation_config.json); else the config's."""
    path = os.path.join(os.environ.get("HY4_HF_MODEL", ""), "generation_config.json")
    if os.path.isfile(path):
        eos = json.loads(open(path).read()).get("eos_token_id")
    else:
        eos = getattr(hf_config, "eos_token_id", None)
    return int(eos) if isinstance(eos, int) else None


class ServingLoop:
    def __init__(self, engine, cfg, eos_id=None, max_seq_len=None, out=None, admin_port=None):
        """engine: an engine of docs/HY4_SERVING_INTERFACE.md that is built; cfg: the ServeConfig. The thread that
        calls this is the device's: every ``serve_step`` must come from it."""
        self.engine, self.cfg, self.eos_id = engine, cfg, eos_id
        self.out = out
        self._log = None
        if out is not None:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "config.json"), "w") as f:
                f.write(cfg.to_json())
            self._log = open(os.path.join(out, "requests.jsonl"), "a", buffering=1)
        self.sched = Scheduler(cfg, engine, eos_id=eos_id, on_done=self._done)
        self._wake = self.sched._wake = _Wake()  # (before any other thread has the scheduler: see set_step_request)
        if out is not None:  # (one line before every device call of a prefill pass: a hung pass is the last line)
            self.sched.pass_log = open(os.path.join(out, "prefill_passes.log"), "a", buffering=1)
        assert max_seq_len is None or int(max_seq_len) <= self.sched.max_context, (
            f"--max-model-len {max_seq_len}: a conversation holds {self.sched.max_context} positions"
        )
        # vLLM's --max-model-len (None: not under vLLM): what vLLM measures a request without a limit against
        self.max_seq_len = None if max_seq_len is None else int(max_seq_len)
        # (what the plugin reads of a model object: the engine's declaration)
        self.model_capabilities = dict(getattr(engine, "model_capabilities", None) or {})
        self._live = {}  # vLLM's request id -> the loop's Request, until it ends on either side
        self._tokens, self._errors, self._cached, self._limits = {}, {}, {}, {}
        self._new = []  # requests whose admission has not been reported (cached_tokens)
        self._waiting = {}  # vLLM's request id -> the loop's Request, until its first device pass (StepResult.started)
        # the steps: how many of each kind, the seconds inside serve_step beside the engine's calls, and the seconds
        # OUTSIDE it behind a step of each kind (vLLM and the plugin between two steps: what a pass waits for when
        # it is not queued ahead)
        self.steps = {"prefill": 0, "decode": 0, "idle": 0}
        self.outside_s = {"prefill": 0.0, "decode": 0.0, "idle": 0.0}
        self.inside_s = 0.0
        self.c = {"arrivals": 0, "departures": 0, "cancels": 0, "ended_by_loop": 0, "errors": 0, "prompt_tokens": 0,
                  "default_limits": 0}  # fmt: skip
        self._last = None  # (kind of the last step, when it returned)
        self._t0 = time.time()
        self._closed = False
        self.admin = None
        if admin_port:
            self.admin = Admin(self, int(admin_port))
            self.admin.start()

    # ---- construction ------------------------------------------------------------------------------------------
    @classmethod
    def for_engine(cls, engine, hf_config=None, max_seq_len=None, max_batch_size=None):
        """The loop for an engine the plugin's loader built (``initialize_vllm_model`` of a class that declares
        ``model_capabilities["device_step_engine"]``), configured by the launch's environment."""
        sys.setswitchinterval(0.001)  # (server.py: the device thread must not wait long for the interpreter)
        serve = serve_fields(engine, json.loads(os.environ.get(SERVE_ENV, "{}")))
        cfg = ServeConfig.load(None, **serve)
        assert cfg.policy != "prefill_first" or on_mock() or MODEL_ENV in os.environ, (
            "policy prefill_first never runs on the board (a prefill-only phase without end)"
        )
        assert cfg.prefill_cap > 0, "every policy runs with the cap on consecutive prefill passes"
        self = cls(
            engine, cfg, eos_id=eos_of(hf_config), max_seq_len=max_seq_len, out=os.environ.get(OUT_ENV),
            admin_port=os.environ.get(ADMIN_ENV),
        )  # fmt: skip
        logger.info(
            f"HY4_VLLM loop: {self.sched.policy.describe()}; queue {self.sched.queue}; blocks up to "
            f"{self.sched.block_max}, rule {cfg.block_rule}; drafts "
            f"{'on the device (DFly2: accept ' + cfg.accept + ')' if cfg.dfly2 else 'none' if self.sched.block_max <= 1 else 'host-side (verify blocks)'}; park {self.sched.park}; prefill grid {self.sched.grid}; the "
            f"longest context {self.sched.max_context}; requests at once {max_batch_size}; end token {self.eos_id}; "
            f"a request without an output limit gets {cfg.default_max_new or 'what the context leaves'}"
        )
        return self

    def set_pending_input_probe(self, probe) -> None:
        """The runner's probe of vLLM's input queue: the loop queues no pass ahead past what waits there."""
        self.sched.pending = probe

    def set_step_request(self, request_step) -> None:
        """The runner's ``request_step``: vLLM's engine steps only while a request is live, and an order another
        thread gives the loop (the admin port: clear the store, a policy, the park rule, the work area's books) is
        carried out by the loop's turn, on the device's thread. Whoever wakes the loop from another thread
        (Scheduler._wake.set(): every such order does) therefore also asks the engine for a step."""
        self._wake.on_set = request_step

    # ---- the step ----------------------------------------------------------------------------------------------
    def serve_step(self, arrivals, departures) -> StepResult:
        """One engine step. arrivals: requests the loop has not seen (request_id, prompt_token_ids, max_tokens,
        eos_token_id: the token vLLM ends the request on, None: none; cache_salt, if the arrival has it: vLLM's
        salt of the request's prefix identity, None: none). departures: ids of requests vLLM ended since
        the last step (some of them the loop ended itself). The loop's turn: at most ONE device pass."""
        t_in = time.perf_counter()
        if self._last is not None:
            self.outside_s[self._last[0]] += t_in - self._last[1]
        sched = self.sched
        for rid in departures:
            self.c["departures"] += 1
            req = self._live.pop(rid, None)
            if req is not None:  # (vLLM ended it and the loop has not: a stop of vLLM's own, an abort)
                self.c["cancels"] += 1
                sched.cancel(req)
        t_wall = round(time.time(), 6) if arrivals else 0.0
        text_only = getattr(self.engine, "text_only", None) if arrivals else None
        for a in arrivals:
            # the loop ends a request on the model's end token only where vLLM ends it on the same token
            own_eos = self.eos_id is not None and a.eos_token_id == self.eos_id
            # (the record's host part: vLLM's id of the request and three wall-clock times: when it reached the loop,
            # when the loop was ready to submit it (its ids as an array), and, set by the emitter, when its first
            # token left the loop: what the path through vLLM costs on either side of the loop)
            host = {"vllm_id": a.request_id, "arrived": t_wall}
            ids = np.asarray(a.prompt_token_ids, dtype=np.int32)
            if text_only is not None:  # (a text-only engine refuses vision tokens here: before the request is queued)
                try:
                    text_only(ids, "admission")
                except ValueError as error:
                    self.c["arrivals"] += 1
                    self.c["ended_by_loop"] += 1
                    self.c["errors"] += 1
                    self._errors[a.request_id] = f"error: {error}"
                    continue
            host["submitted"] = round(time.time(), 6)
            limit = self._limit(a.request_id, int(a.max_tokens), len(ids))
            # (vLLM's cache_salt: the store reuses a stored prompt only for a request with the same salt, or both none)
            req = Request(
                ids, limit, self._emitter(a.request_id, host), ignore_eos=not own_eos, host=host,
                cache_salt=getattr(a, "cache_salt", None),
            )  # fmt: skip
            self._live[a.request_id] = req
            self._new.append((a.request_id, req))
            self._waiting[a.request_id] = req
            self.c["arrivals"] += 1
            self.c["prompt_tokens"] += len(ids)
            sched.submit(req)
        busy0 = sum(self.engine.busy_s.values())
        try:
            what = sched.turn()
        except Exception:
            # The loop said why (Scheduler.fatal, printed) and ended its requests with an error: server.py's "fatal".
            # Nothing is served from this state, so the step fails: the plugin's worker releases the model and closes
            # the mesh on this thread and only then lets vLLM see its engine end
            # (model_scheduled.TTModelScheduledWorker.execute_model). A step after it (the release failed and the
            # engine stays up) answers every request with an error: Scheduler.submit and turn do, with ``fatal`` set.
            logger.error(
                "HY4_VLLM loop: the device loop ended by itself; the engine ends once the model is released and the "
                "mesh is closed"
            )
            raise
        if self._new:  # (admitted: what the store held of the prompt)
            still = []
            for rid, req in self._new:
                if req.t_admit is not None:
                    self._cached[rid] = int(req.restart)
                elif req.state != "done":
                    still.append((rid, req))
            self._new = still
        tokens, self._tokens = self._tokens, {}
        cached, self._cached = self._cached, {}
        errors, self._errors = self._errors, {}
        limits, self._limits = self._limits, {}
        # (the turn ran at most one pass: whoever has a first prefill pass or a row now got it in this step)
        started = tuple(rid for rid, req in self._waiting.items() if req.t_pf_start is not None or req.t_bound is not None)
        self._waiting = {rid: req for rid, req in self._waiting.items() if rid not in started and req.state != "done"}
        kind = what if what in self.steps else "idle"
        self.steps[kind] += 1
        t_out = time.perf_counter()
        self.inside_s += (t_out - t_in) - (sum(self.engine.busy_s.values()) - busy0)
        self._last = (kind, t_out)
        return StepResult(tokens, cached, errors, what == pol.IDLE, limits, started)

    def _limit(self, rid, asked: int, prompt: int) -> int:
        """The output limit a request of ``prompt`` tokens is served with; ``asked``: vLLM's max_tokens for it.
        vLLM gives a request that names no limit what the context leaves (max_model_len - prompt) and cuts a larger
        limit to the same number, so the two cannot be told apart here: a request whose limit is all the context
        leaves is served with ``ServeConfig.default_max_new`` at most (0: off), and the step reports that limit
        (``StepResult.limits``) so that vLLM ends the request there."""
        default = self.cfg.default_max_new
        if default <= 0 or self.max_seq_len is None or asked <= default or asked < self.max_seq_len - prompt:
            return asked
        self._limits[rid] = default
        self.c["default_limits"] += 1
        return default

    def _emitter(self, rid, host):
        def emit(tok, finish):
            if tok is not None:
                if "first" not in host:
                    host["first"] = round(time.time(), 6)
                self._tokens.setdefault(rid, []).append(int(tok))
                return
            # the loop ended the request: at its limit (vLLM counts the same tokens and ends it there), on the end
            # token (handed on: vLLM stops on it), by vLLM's own cancel, or with an error
            if self._live.pop(rid, None) is not None:
                self.c["ended_by_loop"] += 1
            if finish == "stop":
                self._tokens.setdefault(rid, []).append(int(self.eos_id))
            elif finish.startswith("error"):
                self.c["errors"] += 1
                self._errors[rid] = finish

        return emit

    def _done(self, record: dict) -> None:
        if self._log is not None:
            self._log.write(json.dumps(record) + "\n")

    # ---- what the server's drivers read ------------------------------------------------------------------------
    def stats(self) -> dict:
        s = self.sched.stats()
        n = {k: max(1, v) for k, v in self.steps.items()}
        s["vllm"] = dict(
            self.c, steps=dict(self.steps), live=len(self._live), waiting_first_pass=len(self._waiting),
            outside_s={k: round(v, 6) for k, v in self.outside_s.items()},
            # ms a step that vLLM and the plugin's runner take between two steps, behind a step of each kind
            outside_ms_a_step={k: round(1e3 * self.outside_s[k] / n[k], 4) for k in self.steps},
            # ms a step this class and the loop take beside the engine's calls
            inside_ms_a_step=round(1e3 * self.inside_s / max(1, sum(self.steps.values())), 4),
            pending_probe=self.sched.pending is not None,
        )  # fmt: skip
        s["time"] = time.time()
        return s

    # ---- shutdown ----------------------------------------------------------------------------------------------
    def release_persistent_capture(self):
        """TTModelRunner.shutdown, while the mesh is open, on the device's thread: no pass stays queued ahead, the
        work area's books and the last stats written, the engine closed (its traces and its registry released; the
        mesh itself is the plugin's to close: the engine did not open it)."""
        if self._closed:
            return
        self._closed = True
        self.sched.rest()
        try:
            if getattr(self.engine, "work_area", None) is not None and self.sched.work_area is not None:
                wa = self.sched.work_area = self.engine.work_area("shutdown")
                logger.info(
                    f"HY4_VLLM loop: work area at shutdown: {wa['stack']['buffers']} DRAM buffers allocated "
                    f"since the stack's capture lie where its replay writes; decode captures: "
                    f"{'not recorded' if wa['decode_captures'] is None else wa['decode_captures']['buffers']}"
                )
        except Exception as error:  # (a report: never the reason the device is not released)
            logger.info(f"HY4_VLLM loop: work area at shutdown: not read ({error!r})")
        final = self.stats()
        if self.out is not None:
            with open(os.path.join(self.out, "stats_final.json"), "w") as f:
                f.write(json.dumps(final, indent=1))
        shown = ("vllm", "engine_count", "decode_passes", "prefill_passes", "tokens", "parks")
        logger.info(f"HY4_VLLM loop at shutdown: {json.dumps({k: final[k] for k in shown if k in final})}")
        if self.admin is not None:
            self.admin.stop()
        logger.info("HY4_VLLM loop: releasing the model")
        self.engine.close()
        logger.info("HY4_VLLM loop: the model is released")


class Admin:
    """server.py's own handlers for what is not a completion (GET /stats, /health, /metrics; POST /admin/policy,
    /admin/block_max, /admin/clear_store, /admin/model) on a port of the engine's process: the loop's scheduler and
    engine behind ``server.Server``'s methods, nothing rewritten."""

    def __init__(self, owner: ServingLoop, port: int, host: str = "127.0.0.1"):
        from aiohttp import web

        from vllm_tt_plugin.hy4.http_thread import HttpThread
        from vllm_tt_plugin.hy4.server import Server

        class Front(Server):
            def __init__(front):  # (no encoder, no engine of its own: the owner's)
                front.cfg, front.scheduler, front.engine = owner.cfg, owner.sched, owner.engine
                front.out = owner.out
                front.reasoning_split = False  # (vLLM's parsers decide it: --reasoning-parser)

            def stats(front) -> dict:
                return owner.stats()

        self.front = front = Front()
        self.owner = owner
        app = web.Application()
        app.router.add_get("/health", front.health)
        app.router.add_get("/stats", front.stats_json)
        app.router.add_get("/metrics", self._metrics)
        app.router.add_post("/admin/block_max", front.block_max)
        app.router.add_post("/admin/clear_store", front.clear_store)
        app.router.add_post("/admin/policy", front.policy)
        app.router.add_post("/admin/model", front.model_switch)
        app.on_startup.append(self._on_start)
        app.on_cleanup.append(self._on_stop)
        self.http = HttpThread(app, host, port)
        self.port = port

    async def _metrics(self, request):
        # (server.Server.metrics: the loop's counters and the KV tiers' lines, tier_stats.metric_lines)
        return await self.front.metrics(request)

    async def _on_start(self, app):
        import asyncio

        app["periodic"] = asyncio.create_task(self._periodic())

    async def _on_stop(self, app):
        app["periodic"].cancel()

    async def _periodic(self):
        import asyncio

        while True:
            await asyncio.sleep(10)
            if self.owner.out:
                with open(os.path.join(self.owner.out, "stats.jsonl"), "a") as f:
                    f.write(json.dumps(self.owner.stats()) + "\n")

    def start(self) -> None:
        self.http.start()
        logger.info(f"HY4_VLLM loop: /stats and /admin on 127.0.0.1:{self.port}")

    def stop(self) -> None:
        self.http.stop()
