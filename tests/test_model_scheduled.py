# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""A model that schedules its own device steps: capability resolution, the
scheduler and runner pair, and the engine step they make together."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.speculative import SpeculativeConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_tt_plugin import model_scheduled
from vllm_tt_plugin.config import (
    TT_MODEL_SCHEDULED_SCHEDULER_CLS,
    TT_MODEL_SCHEDULED_WORKER_CLS,
    TT_SCHEDULER_CLS,
    TT_WORKER_CLS,
    get_tt_schedules_device_steps,
)
from vllm_tt_plugin.model_scheduled import (
    StepArrival,
    TTModelScheduledRunner,
    TTModelScheduledScheduler,
    TTModelScheduledWorker,
)
from vllm_tt_plugin.platform import TTPlatform

MAX_MODEL_LEN = 256
EOS = 2
LOCAL_MODEL_CONFIG = Path(__file__).parent / "model_configs" / "qwen2"


class _Outcome(SimpleNamespace):
    """What a model returns from ``serve_step``; the plugin reads attributes."""


class _ScriptedModel:
    """Schedules by a fixed rule: a request waits ``prefill_steps`` steps, then
    gets ``width`` tokens a step, counting up from its prompt's last token.
    One request in ``starved`` gets nothing, as a request without a row."""

    model_capabilities = {"schedules_device_steps": True}

    def __init__(self, prefill_steps=2, width=1, cached=0, fail=()):
        self.prefill_steps, self.width, self.cached = prefill_steps, width, cached
        self.fail = set(fail)
        self.live: dict[str, dict] = {}
        self.calls: list[tuple[list[str], tuple[str, ...]]] = []
        self.starved: set[str] = set()
        self.probe = None

    def set_pending_input_probe(self, probe):
        self.probe = probe

    def set_step_request(self, request_step):
        self.step_request = request_step

    def serve_step(self, arrivals, departures):
        self.calls.append(([a.request_id for a in arrivals], tuple(sorted(departures))))
        for request_id in departures:
            self.live.pop(request_id, None)
        tokens, cached, errors = {}, {}, {}
        for arrival in arrivals:
            if arrival.request_id in self.fail:
                errors[arrival.request_id] = "error: the model refuses this request"
                continue
            self.live[arrival.request_id] = {
                "wait": self.prefill_steps,
                "next": arrival.prompt_token_ids[-1] + 1,
                "arrival": arrival,
            }
            cached[arrival.request_id] = self.cached
        for request_id, state in self.live.items():
            if request_id in self.starved:
                continue
            if state["wait"] > 0:
                state["wait"] -= 1
                continue
            tokens[request_id] = list(range(state["next"], state["next"] + self.width))
            state["next"] += self.width
        return _Outcome(
            tokens=tokens, cached_tokens=cached, errors=errors, idle=not self.live
        )


class _PlainModel:
    """Declares nothing."""


@contextmanager
def _model_resolution(model_class):
    with (
        patch("vllm_tt_plugin.platform.TTPlatform._tt_vllm_config", None),
        patch("vllm_tt_plugin.platform.register_tt_models"),
        patch(
            "vllm_tt_plugin.platform._resolve_standard_dp_visible_device_groups",
            return_value=None,
        ),
        patch(
            "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs",
            return_value=["TTQwen2ForCausalLM"],
        ),
        patch(
            "vllm.model_executor.model_loader.utils.get_model_architecture",
            return_value=(model_class, None),
        ),
    ):
        yield


def _config(model_class=_ScriptedModel, *, max_num_seqs=8, **overrides) -> VllmConfig:
    model_config = ModelConfig(
        model=str(LOCAL_MODEL_CONFIG),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    model_config.max_model_len = MAX_MODEL_LEN
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_model_len=MAX_MODEL_LEN,
        enable_chunked_prefill=False,
        async_scheduling=False,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )
    with _model_resolution(model_class):
        config = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=CacheConfig(
                block_size=16,
                gpu_memory_utilization=0.9,
                cache_dtype="auto",
                enable_prefix_caching=False,
            ),
            parallel_config=overrides.pop("parallel_config", ParallelConfig()),
            device_config=DeviceConfig(device="cpu"),
            **overrides,
        )
    config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
    return config


def _scheduler(config: VllmConfig) -> TTModelScheduledScheduler:
    # As EngineCore builds it for a worker without a token KV cache.
    config.cache_config.num_gpu_blocks = 1
    return TTModelScheduledScheduler(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(
            num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[]
        ),
        block_size=16,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(config),
    )


def _runner(model) -> TTModelScheduledRunner:
    runner = TTModelScheduledRunner.__new__(TTModelScheduledRunner)
    runner.model = model
    return runner


def _request(request_id, prompt, max_tokens, *, ignore_eos=False, **params) -> Request:
    init_none_hash(sha256)
    sampling_params = SamplingParams(
        max_tokens=max_tokens, ignore_eos=ignore_eos, **params
    )
    sampling_params.update_from_generation_config({}, eos_token_id=EOS)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=None,
    )


def _step(scheduler, runner):
    """EngineCore.step for a model-scheduled launch."""
    output = scheduler.schedule()
    result = runner.execute_model(output)
    outputs = scheduler.update_from_output(output, result)
    return output, [o for client in outputs.values() for o in client.outputs]


class TestCapability:
    def test_declaring_model_gets_the_model_scheduled_worker_and_scheduler(self):
        config = _config()

        assert get_tt_schedules_device_steps(config) is True
        assert config.parallel_config.worker_cls == TT_MODEL_SCHEDULED_WORKER_CLS
        assert config.scheduler_config.scheduler_cls == TT_MODEL_SCHEDULED_SCHEDULER_CLS
        assert TTModelScheduledWorker.uses_token_kv_cache is False
        assert TTModelScheduledWorker.model_runner_cls is TTModelScheduledRunner

    def test_resolution_is_stable_when_the_worker_process_repeats_it(self):
        config = _config()
        with _model_resolution(_ScriptedModel):
            TTPlatform.check_and_update_config(config)

        assert config.parallel_config.worker_cls == TT_MODEL_SCHEDULED_WORKER_CLS
        assert config.scheduler_config.scheduler_cls == TT_MODEL_SCHEDULED_SCHEDULER_CLS

    def test_other_models_keep_the_default_pair(self):
        config = _config(_PlainModel)

        assert get_tt_schedules_device_steps(config) is False
        assert config.parallel_config.worker_cls == TT_WORKER_CLS
        assert config.scheduler_config.scheduler_cls == TT_SCHEDULER_CLS

    def test_a_non_boolean_declaration_is_refused(self):
        class Model(_ScriptedModel):
            model_capabilities = {"schedules_device_steps": "yes"}

        with pytest.raises(ValueError, match=r"schedules_device_steps'\] as a bool"):
            _config(Model)

    def test_a_declaration_without_serve_step_is_refused(self):
        class Model:
            model_capabilities = {"schedules_device_steps": True}

        with pytest.raises(ValueError, match="must define serve_step"):
            _config(Model)

    def test_speculative_config_is_refused(self):
        speculative = SpeculativeConfig.__new__(SpeculativeConfig)
        speculative.method = "ngram"
        speculative.num_speculative_tokens = 2
        config = _config()
        config.speculative_config = speculative

        with (
            _model_resolution(_ScriptedModel),
            pytest.raises(ValueError, match="the model owns its drafts"),
        ):
            TTPlatform.check_and_update_config(config)

    def test_another_worker_is_refused(self):
        parallel_config = ParallelConfig()
        parallel_config.worker_cls = "vllm.v1.worker.worker_base.WorkerBase"

        with pytest.raises(ValueError, match="needs a worker derived from"):
            _config(parallel_config=parallel_config)


class TestRequestValidation:
    @pytest.mark.parametrize(
        ("params", "named"),
        [
            ({"logprobs": 3}, "logprobs=3"),
            ({"logit_bias": {5: 1.0}}, "logit_bias"),
            ({"allowed_token_ids": [5, 6]}, "allowed_token_ids"),
            ({"n": 2}, "n=2"),
        ],
    )
    def test_what_only_host_logits_could_serve_is_refused(self, params, named):
        config = _config()
        with (
            patch.object(TTPlatform, "_tt_vllm_config", None),
            patch.object(
                TTPlatform, "_resolve_tt_admission_handle", return_value=config
            ),
            pytest.raises(VLLMValidationError, match=named),
        ):
            TTPlatform.validate_request(
                {"prompt_token_ids": [1, 2]},
                SamplingParams(max_tokens=4, **params),
            )

    def test_a_plain_request_and_other_models_are_not_touched(self):
        scheduled, plain = _config(), _config(_PlainModel)
        for config, params in (
            (scheduled, SamplingParams(max_tokens=4, temperature=0.7)),
            (plain, SamplingParams(max_tokens=4, logprobs=3)),
        ):
            with patch.object(
                TTPlatform, "_resolve_tt_admission_handle", return_value=config
            ):
                TTPlatform._reject_unsupported_model_scheduled_request(params)


class TestEngineStep:
    def test_a_request_is_handed_over_once_and_served_by_the_models_tokens(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(prefill_steps=2)
        runner = _runner(model)
        scheduler.add_request(_request("a", [10, 11, 12], 3, ignore_eos=True))

        first, outputs = _step(scheduler, runner)
        assert [new.req_id for new in first.scheduled_new_reqs] == ["a"]
        assert first.num_scheduled_tokens == {"a": 1} and outputs == []
        assert scheduler.running[0].status == RequestStatus.RUNNING

        tokens = []
        for _ in range(8):
            output, outputs = _step(scheduler, runner)
            assert output.scheduled_new_reqs == []
            tokens += [t for o in outputs for t in o.new_token_ids]
            if outputs and outputs[-1].finish_reason is not None:
                break
        assert tokens == [13, 14, 15]
        assert str(outputs[-1].finish_reason) == "length"
        assert not scheduler.running and "a" not in scheduler.requests

        # The step after the end carries the id to the model and nothing else.
        last, outputs = _step(scheduler, runner)
        assert last.finished_req_ids == {"a"} and not last.num_scheduled_tokens
        assert model.calls[0] == (["a"], ()) and model.calls[-1] == ([], ("a",))
        assert "a" not in model.live and not scheduler.has_requests()

    def test_a_step_commits_several_tokens_and_stops_inside_them(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(0, width=4)
        runner = _runner(model)
        scheduler.add_request(_request("a", [20], 6, ignore_eos=True))

        _, first = _step(scheduler, runner)
        _, second = _step(scheduler, runner)

        assert first[0].new_token_ids == [21, 22, 23, 24]
        # The limit falls inside the second step's four tokens.
        assert second[0].new_token_ids == [25, 26]
        assert str(second[0].finish_reason) == "length"

    def test_vllm_ends_a_request_on_its_end_token(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(0, width=2)
        runner = _runner(model)
        # The model counts up from the prompt's last token: 1, then EOS (2).
        scheduler.add_request(_request("a", [0], 50))

        _, outputs = _step(scheduler, runner)

        assert outputs[0].new_token_ids == [1, EOS]
        assert str(outputs[0].finish_reason) == "stop"
        _, _ = _step(scheduler, runner)
        assert model.calls[-1] == ([], ("a",))

    def test_every_arrival_runs_at_once_and_an_abort_reaches_the_model(self):
        scheduler, model = _scheduler(_config(max_num_seqs=4)), _ScriptedModel(1)
        runner = _runner(model)
        for i in range(6):
            scheduler.add_request(_request(f"r{i}", [100 * i], 40, ignore_eos=True))

        output, _ = _step(scheduler, runner)
        # max_num_seqs bounds what the model holds at once.
        assert [new.req_id for new in output.scheduled_new_reqs] == [
            "r0",
            "r1",
            "r2",
            "r3",
        ]
        assert len(scheduler.running) == 4 and len(scheduler.waiting) == 2

        scheduler.finish_requests(["r1"], RequestStatus.FINISHED_ABORTED)
        output, outputs = _step(scheduler, runner)
        assert output.finished_req_ids == {"r1"}
        assert [new.req_id for new in output.scheduled_new_reqs] == ["r4"]
        assert "r1" not in model.live and "r1" not in output.num_scheduled_tokens
        assert {o.request_id for o in outputs} == {"r0", "r2", "r3"}

    def test_a_request_the_model_gives_no_row_stays_running(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(0)
        runner = _runner(model)
        scheduler.add_request(_request("a", [10], 30, ignore_eos=True))
        scheduler.add_request(_request("b", [50], 30, ignore_eos=True))
        model.starved = {"b"}

        for _ in range(3):
            output, outputs = _step(scheduler, runner)
            assert set(output.num_scheduled_tokens) == {"a", "b"}
            assert [o.request_id for o in outputs] == ["a"]
        model.starved = set()
        _, outputs = _step(scheduler, runner)

        assert {o.request_id: o.new_token_ids for o in outputs} == {
            "a": [14],
            "b": [51],
        }

    def test_the_models_reused_prompt_tokens_reach_the_first_output(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(1, cached=5)
        runner = _runner(model)
        scheduler.add_request(_request("a", range(10, 18), 4, ignore_eos=True))

        _step(scheduler, runner)
        _, outputs = _step(scheduler, runner)

        stats = outputs[0].prefill_stats
        assert (stats.num_prompt_tokens, stats.num_cached_tokens) == (8, 5)
        assert stats.num_computed_tokens == 3

    def test_a_request_the_model_fails_ends_with_an_error(self):
        scheduler = _scheduler(_config())
        model = _ScriptedModel(0, fail={"bad"})
        runner = _runner(model)
        scheduler.add_request(_request("bad", [10], 4, ignore_eos=True))
        scheduler.add_request(_request("good", [30], 2, ignore_eos=True))

        _, outputs = _step(scheduler, runner)

        by_id = {o.request_id: o for o in outputs}
        assert str(by_id["bad"].finish_reason) == "error"
        assert by_id["bad"].new_token_ids == []
        assert by_id["good"].new_token_ids == [31]
        assert "bad" not in scheduler.requests and len(scheduler.running) == 1

    def test_a_paused_scheduler_hands_nothing_over(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(0)
        runner = _runner(model)
        scheduler.add_request(_request("a", [10], 4, ignore_eos=True))
        scheduler.set_pause_state(PauseState.PAUSED_ALL)

        output, outputs = _step(scheduler, runner)

        assert not output.scheduled_new_reqs and not output.num_scheduled_tokens
        assert outputs == [] and len(scheduler.waiting) == 1

    def test_the_scheduler_holds_no_prefix_cache(self):
        assert _scheduler(_config()).reset_prefix_cache() is False


class TestRunner:
    def test_an_arrival_carries_what_the_model_schedules_by(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(0)
        runner = _runner(model)
        scheduler.add_request(_request("a", [10, 11], 7))
        scheduler.add_request(_request("b", [12], 9, ignore_eos=True))

        _step(scheduler, runner)

        a, b = (model.live[name]["arrival"] for name in ("a", "b"))
        assert isinstance(a, StepArrival)
        assert (a.max_tokens, a.eos_token_id, list(a.prompt_token_ids)) == (
            7,
            EOS,
            [10, 11],
        )
        # ignore_eos: no token ends the request for vLLM.
        assert (b.max_tokens, b.eos_token_id) == (9, None)

    def test_load_requires_serve_step_and_hands_over_the_input_probe(self):
        runner, model = _runner(None), _ScriptedModel()
        with patch.object(
            model_scheduled.TTModelRunner,
            "load_model",
            lambda self: setattr(self, "model", model),
        ):
            runner.load_model()
        assert model.probe is model_scheduled.pending_input
        assert model.step_request is model_scheduled.request_step

        with (
            patch.object(
                model_scheduled.TTModelRunner,
                "load_model",
                lambda self: setattr(self, "model", _PlainModel()),
            ),
            pytest.raises(TypeError, match="must define serve_step"),
        ):
            runner.load_model()

    def test_the_runner_owns_no_kv_cache_and_no_sampling_step(self):
        runner = _runner(_ScriptedModel())
        runner.initialize_kv_cache(
            KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])
        )
        assert runner.kv_caches == [] and runner.take_draft_token_ids() is None

        with pytest.raises(ValueError, match="owns its KV store"):
            runner.initialize_kv_cache(
                SimpleNamespace(kv_cache_groups=[object()], num_blocks=4)
            )
        with pytest.raises(RuntimeError, match="no sampling step follows"):
            runner.sample_tokens(None)


class TestEngineHooks:
    def test_the_busy_loop_publishes_the_probe_and_the_wake(self):
        import queue

        from vllm.v1.engine import EngineCoreRequestType
        from vllm.v1.engine.core import EngineCoreProc

        from vllm_tt_plugin.platform import _install_tt_model_scheduled_engine_patch

        seen = []

        def busy_loop(self):
            seen.append(model_scheduled.pending_input())
            self.input_queue.put("a request")
            seen.append(model_scheduled.pending_input())
            self.input_queue.get()
            self.aborts_queue.put(["an abort"])
            seen.append(model_scheduled.pending_input())
            self.aborts_queue.get()
            model_scheduled.request_step()
            seen.append(self.input_queue.get_nowait())

        with patch.object(EngineCoreProc, "run_busy_loop", busy_loop):
            _install_tt_model_scheduled_engine_patch()
            patched = EngineCoreProc.run_busy_loop
            _install_tt_model_scheduled_engine_patch()
            assert EngineCoreProc.run_busy_loop is patched
            engine = SimpleNamespace(
                input_queue=queue.Queue(), aborts_queue=queue.Queue()
            )
            EngineCoreProc.run_busy_loop(engine)

        assert seen == [False, True, True, (EngineCoreRequestType.WAKEUP, None)]
        # Withdrawn when the loop ends: nothing to probe, nobody to wake.
        assert model_scheduled.pending_input() is False
        model_scheduled._step_requested.clear()
        model_scheduled.request_step()
        assert engine.input_queue.empty()
        model_scheduled._step_requested.clear()

    def test_a_requested_step_runs_without_a_live_request(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(0)
        runner = _runner(model)
        assert not scheduler.has_requests()

        # As a model's other thread does, when an order for its stepping
        # thread arrives while the engine is idle.
        model_scheduled.request_step()
        assert scheduler.has_requests()
        output, outputs = _step(scheduler, runner)

        assert model.calls == [([], ())] and outputs == []
        assert not output.num_scheduled_tokens
        assert not scheduler.has_requests()

    def test_a_step_requested_during_a_step_is_answered_by_another(self):
        scheduler, model = _scheduler(_config()), _ScriptedModel(0)
        runner = _runner(model)
        original = model.serve_step

        def serve_step(arrivals, departures):
            if len(model.calls) == 0:
                model_scheduled.request_step()
            return original(arrivals, departures)

        model.serve_step = serve_step
        model_scheduled.request_step()
        _step(scheduler, runner)
        assert scheduler.has_requests()
        _step(scheduler, runner)

        assert len(model.calls) == 2 and not scheduler.has_requests()
