# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Serving for a model that schedules its own device steps.

A model class that declares ``model_capabilities["schedules_device_steps"]``
keeps its own request queues, KV store, prefix reuse and row layout, and
decides by itself what the device runs next: a prefill pass for one request, or
a decode pass for the rows it chooses. vLLM keeps the HTTP side, the chat
template and tokenizer, the parsers, streaming, the stop conditions and the
request life cycle.

For tencent/Hy4-preview the scheduling is the plugin's own: its model class
declares ``model_capabilities["device_step_engine"]`` and is a device engine
(docs/HY4_SERVING_INTERFACE.md); the runner wraps it in
``vllm_tt_plugin.hy4.vllm_loop.ServingLoop``, which holds the serving loop's
``Scheduler`` and answers ``serve_step``. Everything below is the same for both.

One engine step is one call of the model's ``serve_step``:

- ``TTModelScheduledScheduler.schedule`` admits every waiting request at once
  and schedules every running request; it allocates no KV block.
- ``TTModelScheduledRunner.execute_model`` hands the model the requests that
  arrived (``StepArrival``) and the ids of the requests vLLM ended since the
  previous step, and returns the tokens the model committed, per request.
- ``TTModelScheduledScheduler.update_from_output`` appends those tokens through
  vLLM's own stop checks, records the prompt tokens the model reused, lowers a
  request's output limit to the one the model serves it with, records when the
  model started a request, and ends the requests the model failed.
  ``make_stats`` gives vLLM's metrics the model's waiting count and the reuse
  of its store.

``TTModelScheduledWorker`` pairs the three; ``TTPlatform`` selects it for a
declaring model. The contract is in docs/MODEL_EXECUTION.md.
"""

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_tt_plugin.config import TT_MODEL_SCHEDULED_SCHEDULER_CLS
from vllm_tt_plugin.logger import init_tt_logger
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.scheduler import TTScheduler
from vllm_tt_plugin.worker import TTWorker

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_tt_logger(__name__)

# What a step returns beside its tokens. The runner sets them on the step's
# ``SchedulerOutput`` after the model ran, and the scheduler reads them when it
# commits that step: the pair shares one process (the uniproc executor) and the
# engine hands the same object to both. They are results, not scheduling
# fields, and nothing rebuilds an output after its step ran, so they are not
# in ``TT_SCHEDULER_OUTPUT_FIELDS``.
_STEP_CACHED_TOKENS_ATTR = "_tt_model_step_cached_tokens"
_STEP_ERRORS_ATTR = "_tt_model_step_errors"
_STEP_LIMITS_ATTR = "_tt_model_step_limits"
_STEP_STARTED_ATTR = "_tt_model_step_started"

# How long a step that ran nothing on the device waits before the engine asks
# again. The engine reads its input queue only between steps.
_IDLE_STEP_WAIT_S = 0.0005


@dataclass(frozen=True)
class StepArrival:
    """A request the model has not seen before, handed over once.

    ``eos_token_id`` is the token that ends the request for vLLM, or ``None``
    when none does (``ignore_eos``). ``max_tokens`` is the output limit vLLM
    enforces. ``prompt_token_ids`` is the scheduler's own list: read it, do not
    change it. ``cache_salt`` is vLLM's salt of the request's prefix identity
    (``Request.cache_salt``; ``None``: none): a model that keeps its own prefix
    store reuses a stored prompt only for a request with the same salt, as
    vLLM's block hashes do.
    """

    request_id: str
    prompt_token_ids: Sequence[int]
    max_tokens: int
    eos_token_id: int | None
    sampling_params: "SamplingParams"
    arrival_time: float
    cache_salt: str | None = None


@dataclass
class ArrivedRequestData(NewRequestData):
    """vLLM's ``NewRequestData`` of an arriving request and its ``cache_salt``.

    vLLM's own does not carry the salt to the runner (its block hashes are made
    in the scheduler); a model that schedules itself keeps its own prefix store
    in the runner's process and needs it there.
    """

    cache_salt: str | None = None

    @classmethod
    def of(cls, request: Request) -> "ArrivedRequestData":
        new = cls.from_request(request, ())
        new.cache_salt = request.cache_salt
        return new


# The two things a model that schedules itself needs from the engine around it.
# ``EngineCoreProc``'s busy loop publishes them for the runner of its process
# (``publish_engine_hooks``) and withdraws them when the loop ends.
#
# The pending-input probe: a zero-argument callable that says whether input
# the engine has not handed to the scheduler yet (a new request, an abort) is
# waiting. The runner hands ``pending_input`` to a model that defines
# ``set_pending_input_probe``.
#
# The wake: a zero-argument callable that makes an engine waiting for input
# look at its scheduler again. The runner hands ``request_step`` to a model
# that defines ``set_step_request``.
PendingInputProbe = Callable[[], bool]
EngineWake = Callable[[], None]
_published_pending_input_probe: PendingInputProbe | None = None
_published_engine_wake: EngineWake | None = None

# Set by ``request_step`` from any thread, cleared by the runner when it calls
# ``serve_step``. While set, the scheduler reports work, so the engine steps
# although no request is live.
_step_requested = threading.Event()


def publish_engine_hooks(
    pending_input: PendingInputProbe | None, wake: EngineWake | None
) -> None:
    """Publish, or with ``None`` withdraw, the engine's hooks for this process."""
    global _published_pending_input_probe, _published_engine_wake
    _published_pending_input_probe = pending_input
    _published_engine_wake = wake


def pending_input() -> bool:
    """Whether the engine of this process holds input it has not processed."""
    probe = _published_pending_input_probe
    return bool(probe is not None and probe())


def request_step() -> None:
    """Ask the engine for a ``serve_step`` although no request may be live.

    For a model with work of its own that only its stepping thread may do: an
    order given to it from another thread, such as clearing its store. Callable
    from any thread. One request is answered by at least one ``serve_step``
    that starts after it; requests made before that step starts share it.
    """
    _step_requested.set()
    wake = _published_engine_wake
    if wake is not None:
        wake()


class TTModelScheduledScheduler(TTScheduler):
    """vLLM's request life cycle around a model that schedules the device.

    Owns no KV block and no prefix cache. A request moves from ``waiting`` to
    ``running`` at the first ``schedule`` after it arrived and stays there
    until vLLM's stop checks, an abort or the model's error end it.

    vLLM's statistics follow the model, not that list. A model that reports
    ``started`` in its step outcomes (docs/MODEL_EXECUTION.md) holds a request
    without running it until the request's first device pass: until then the
    request counts as waiting in ``make_stats`` and has no ``SCHEDULED``
    event, so the queue time vLLM derives is the wait inside the model. A
    model that reports nothing of the kind keeps the request's arrival as its
    start. The prompt tokens a model reports as served from its own store are
    the hits of vLLM's prefix-cache statistics.

    Attributes
    ----------
    _awaiting_first_pass : dict[str, float]
        Request id to arrival time (``time.monotonic``) for the requests the
        model holds that have not started. Filled by ``schedule``, emptied by
        ``update_from_output`` and pruned of ended requests by ``make_stats``.
    _store_prefix_stats : PrefixCacheStats
        Prompt tokens and the model's reused tokens of the requests admitted
        since the last ``make_stats``, which hands them to vLLM and resets them.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._awaiting_first_pass: dict[str, float] = {}
        self._store_prefix_stats = PrefixCacheStats()

    @classmethod
    def validate_tt_config(cls, vllm_config) -> None:
        if vllm_config.scheduler_config.async_scheduling:
            raise ValueError(
                "A model that schedules its own device steps is served with "
                "synchronous scheduling; pass --no-async-scheduling"
            )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.current_step += 1
        arrived: list[Request] = []
        if self._pause_state == PauseState.UNPAUSED:
            now = time.monotonic()
            while self.waiting and len(self.running) < self.max_num_running_reqs:
                request = self.waiting.pop_request()
                request.status = RequestStatus.RUNNING
                self.running.append(request)
                # SCHEDULED is recorded when the model starts the request
                # (``update_from_output``): at once unless it says otherwise.
                self._awaiting_first_pass[request.request_id] = now
                arrived.append(request)
        if self._pause_state == PauseState.PAUSED_ALL:
            scheduled: dict[str, int] = {}
        else:
            # One nominal token a request: vLLM's accounting needs a positive
            # count for every request whose output the step may carry.
            scheduled = {request.request_id: 1 for request in self.running}
            for request in self.running:
                request.num_in_flight_tokens += 1
        output = SchedulerOutput(
            scheduled_new_reqs=[ArrivedRequestData.of(request) for request in arrived],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=scheduled,
            total_num_scheduled_tokens=len(scheduled),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
        )
        # As the base ``_update_after_schedule``: a new set, so that the ids
        # the output carries are not cleared with it.
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()
        return output

    def has_requests(self) -> bool:
        """Also true while the model asked for a step (``request_step``)."""
        return super().has_requests() or _step_requested.is_set()

    def make_stats(self, *args, **kwargs) -> SchedulerStats | None:
        """vLLM's scheduler statistics with the model's own queue and store.

        A request the model has not started counts as waiting, not running,
        and the prefix-cache statistics are the model's reports since the last
        call (prompt tokens as queries, reused tokens as hits). vLLM's KV usage
        stays 0: the model's store is not vLLM's block pool.
        """
        stats = super().make_stats(*args, **kwargs)
        if stats is None:
            return None
        self._awaiting_first_pass = {
            req_id: arrived
            for req_id, arrived in self._awaiting_first_pass.items()
            if req_id in self.requests
        }
        waiting = len(self._awaiting_first_pass)
        stats.num_running_reqs -= waiting
        stats.num_waiting_reqs += waiting
        stats.prefix_cache_stats = self._store_prefix_stats
        self._store_prefix_stats = PrefixCacheStats()
        return stats

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        self._record_started(scheduler_output, model_runner_output)
        cached = getattr(scheduler_output, _STEP_CACHED_TOKENS_ATTR, None) or {}
        for req_id, num_cached in cached.items():
            request = self.requests.get(req_id)
            if request is None or request.prefill_stats is None:
                continue
            num_prompt = request.num_prompt_tokens
            num_cached = max(0, min(int(num_cached), num_prompt))
            request.prefill_stats.set(num_prompt, num_cached, 0)
            if self.log_stats:
                self._store_prefix_stats.record(
                    num_tokens=num_prompt, num_hits=num_cached, preempted=False
                )
        limits = getattr(scheduler_output, _STEP_LIMITS_ATTR, None) or {}
        for req_id, limit in limits.items():
            request = self.requests.get(req_id)
            if request is not None:
                # Before this step's tokens are appended: vLLM's own stop
                # check then ends the request at the model's limit.
                request.max_tokens = max(1, min(request.max_tokens, int(limit)))
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        errors = getattr(scheduler_output, _STEP_ERRORS_ATTR, None) or {}
        if errors:
            # A request the model fails before it started still gets its
            # SCHEDULED event, now: vLLM derives a queue time for every
            # finished request.
            now = time.monotonic()
            for req_id in errors:
                self._start(req_id, now)
            failed = self.finish_requests(errors, RequestStatus.FINISHED_ERROR)
            for request in failed:
                logger.error(
                    "The model ended request %s: %s",
                    request.request_id,
                    errors[request.request_id],
                )
                client = outputs.setdefault(request.client_index, EngineCoreOutputs())
                client.outputs.append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    )
                )
        return outputs

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """The model owns the prefix store; vLLM holds nothing to reset."""
        return False

    def _record_started(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> None:
        """Record ``SCHEDULED`` for the requests the model started in this step.

        A model that reports ``started`` names them, and the event carries the
        time the step began. A request with tokens has started whatever was
        reported. A model that reports nothing starts a request when it
        arrives, and the event carries the arrival time ``schedule`` noted.
        """
        report = getattr(scheduler_output, _STEP_STARTED_ATTR, None)
        if report is None:
            for new in scheduler_output.scheduled_new_reqs:
                self._start(new.req_id, None)
            return
        step_began, started = report
        for req_id in started:
            self._start(req_id, step_began)
        for req_id, tokens in zip(
            model_runner_output.req_ids, model_runner_output.sampled_token_ids
        ):
            if tokens:
                self._start(req_id, step_began)

    def _start(self, req_id: str, timestamp: float | None) -> None:
        """End a request's wait for its first pass; ``None``: at its arrival."""
        arrived = self._awaiting_first_pass.pop(req_id, None)
        request = self.requests.get(req_id)
        if arrived is None or request is None or not self.log_stats:
            return
        request.record_event(
            EngineCoreEventType.SCHEDULED, arrived if timestamp is None else timestamp
        )


class TTModelScheduledRunner(TTModelRunner):
    """One ``serve_step`` of the model per engine step.

    Builds no input batch, page table or sampler state: the model reads its
    requests from the arrivals and keeps them until they depart.
    """

    def load_model(self) -> None:
        super().load_model()
        capabilities = getattr(self.model, "model_capabilities", None) or {}
        if capabilities.get("device_step_engine", False):
            # The model is a device engine (docs/HY4_SERVING_INTERFACE.md):
            # the plugin's serving loop schedules its steps. The loop is what
            # the rest of this runner steps and, at shutdown, releases.
            from vllm_tt_plugin.hy4.vllm_loop import ServingLoop

            self.model = ServingLoop.for_engine(
                self.model,
                hf_config=self.model_config.hf_config,
                max_seq_len=self.model_config.max_model_len,
                max_batch_size=self.scheduler_config.max_num_seqs,
            )
        serve_step = getattr(self.model, "serve_step", None)
        if not callable(serve_step):
            raise TypeError(
                f"{type(self.model).__name__} declares "
                "model_capabilities['schedules_device_steps'] and must define "
                "serve_step(arrivals, departures)"
            )
        set_probe = getattr(self.model, "set_pending_input_probe", None)
        if callable(set_probe):
            set_probe(pending_input)
        set_step_request = getattr(self.model, "set_step_request", None)
        if callable(set_step_request):
            set_step_request(request_step)

    def initialize_kv_cache(self, kv_cache_config: "KVCacheConfig") -> None:
        if kv_cache_config.kv_cache_groups:
            raise ValueError(
                "A model that schedules its own device steps owns its KV store; "
                f"vLLM planned {len(kv_cache_config.kv_cache_groups)} KV cache "
                "groups for it"
            )
        self.kv_cache_config = kv_cache_config
        self.kv_caches = []

    def warmup_model(self) -> None:
        """The model prepares and captures its own programs when it is built."""
        warmup = getattr(self.model, "warmup_serve_steps", None)
        if callable(warmup):
            warmup()

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        arrivals = [
            StepArrival(
                request_id=new.req_id,
                prompt_token_ids=new.prompt_token_ids or (),
                max_tokens=_max_tokens(new.sampling_params),
                eos_token_id=getattr(new.sampling_params, "eos_token_id", None),
                sampling_params=new.sampling_params,
                arrival_time=time.monotonic(),
                cache_salt=getattr(new, "cache_salt", None),
            )
            for new in scheduler_output.scheduled_new_reqs
        ]
        departures = tuple(scheduler_output.finished_req_ids)
        # Before the call: a request made while it runs asks for another step.
        _step_requested.clear()
        step_began = time.monotonic()
        outcome = self.model.serve_step(arrivals, departures)
        tokens: Mapping[str, Sequence[int]] = getattr(outcome, "tokens", None) or {}
        cached = getattr(outcome, "cached_tokens", None)
        if cached:
            setattr(scheduler_output, _STEP_CACHED_TOKENS_ATTR, dict(cached))
        errors = getattr(outcome, "errors", None)
        if errors:
            setattr(scheduler_output, _STEP_ERRORS_ATTR, dict(errors))
        limits = getattr(outcome, "limits", None)
        if limits:
            setattr(scheduler_output, _STEP_LIMITS_ATTR, dict(limits))
        started = getattr(outcome, "started", None)
        if started is not None:
            setattr(scheduler_output, _STEP_STARTED_ATTR, (step_began, tuple(started)))
        if getattr(outcome, "idle", False) and scheduler_output.num_scheduled_tokens:
            # Nothing ran on the device although requests are live (they wait
            # for room in the model's store): do not spin on the engine loop.
            time.sleep(_IDLE_STEP_WAIT_S)
        req_ids = list(scheduler_output.num_scheduled_tokens)
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=[list(tokens.get(req_id, ())) for req_id in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    def sample_tokens(self, grammar_output: Any) -> ModelRunnerOutput:
        raise RuntimeError(
            "A model that schedules its own device steps returns its tokens "
            "from execute_model; no sampling step follows"
        )

    def take_draft_token_ids(self) -> None:
        return None


class TTModelScheduledWorker(TTWorker):
    """The TT worker of a model that schedules its own device steps.

    Attributes
    ----------
    _unreleased_failure : str | None
        Why a step failed, kept only when the release that followed failed
        too. While set, the device may be open and the engine stays up: every
        step answers its requests with this error.
    """

    model_runner_cls = TTModelScheduledRunner
    tt_scheduler_cls = TT_MODEL_SCHEDULED_SCHEDULER_CLS
    # The model owns its KV store: vLLM plans no KV block for it.
    uses_token_kv_cache = False
    _unreleased_failure: str | None = None

    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | None:
        """Run one ``serve_step``; a step that raises ends the engine, device first.

        A model whose step raises serves nothing any more, and vLLM's
        ``/health`` only knows whether the engine process lives. So the failure
        ends the engine: the API server then reports unhealthy and exits, and
        whoever supervises the launch restarts it.

        The order is what matters. vLLM answers an exception out of a step by
        telling the API server that the engine is dead and only then tearing
        the worker down, with the default SIGTERM action already restored. The
        API server, told so, stops within seconds and sends the engine process
        a SIGTERM. A mesh still open at that moment is killed open, which
        wedges the board until it is reset. So the model is released and the
        mesh closed here first, on the stepping thread, through ``shutdown``
        (the hook an orderly stop takes; it is idempotent, so vLLM's later
        teardown finds nothing to close), and the exception goes to vLLM
        afterwards.

        Raises
        ------
        Exception
            The step's own exception, once the model is released and the mesh
            is closed.

        Notes
        -----
        If the release fails, the mesh may still be open, and a process with
        an open mesh must not be ended from here. The engine then stays up:
        this and every later step answer all their requests with an error, and
        one SIGTERM stops the launch the ordinary way.
        """
        if self._unreleased_failure is not None:
            return self._fail_step(scheduler_output)
        try:
            return super().execute_model(scheduler_output)
        except Exception as error:
            logger.exception(
                "A step of the model failed. Releasing the model and closing "
                "the mesh before the engine ends."
            )
            try:
                self.shutdown()
            except Exception:
                logger.exception(
                    "The release after a failed step failed too: the mesh may "
                    "still be open, so the engine is NOT ended. Every request "
                    "is answered with an error; stop the launch with one "
                    "SIGTERM."
                )
                self._unreleased_failure = (
                    f"error: a step of the model failed ({error!r}) and the "
                    "device could not be released"
                )
                return self._fail_step(scheduler_output)
            logger.error(
                "The model is released and the mesh is closed; the engine ends "
                "with the step's error."
            )
            raise

    def _fail_step(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        """Answer every request of a step with ``_unreleased_failure``."""
        req_ids = list(scheduler_output.num_scheduled_tokens)
        if req_ids:
            setattr(
                scheduler_output,
                _STEP_ERRORS_ATTR,
                dict.fromkeys(req_ids, self._unreleased_failure),
            )
        time.sleep(_IDLE_STEP_WAIT_S)
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=[[] for _ in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )


def _max_tokens(sampling_params: "SamplingParams | None") -> int:
    max_tokens = getattr(sampling_params, "max_tokens", None)
    if max_tokens is None:
        raise ValueError(
            "A request reached a model that schedules its own device steps "
            "without max_tokens; vLLM's input processing sets it"
        )
    return int(max_tokens)
