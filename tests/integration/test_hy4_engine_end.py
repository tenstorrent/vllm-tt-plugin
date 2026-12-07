# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Model-scheduled serving: a step that raises ends the engine, device first.

vLLM's ``/health`` knows only whether the engine process lives, so a model
whose step failed must end the engine. vLLM tells the API server of the death
before it tears the worker down, and the API server then signals the engine
process: the worker therefore releases the model and closes the mesh itself
before the exception reaches vLLM. Held here with Hy4-preview's serving loop on
an engine that fails in a decode pass.
"""

import numpy as np
import pytest

from tests import test_model_scheduled as vllm_side
from vllm_tt_plugin import model_scheduled
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.vllm_loop import ServingLoop
from vllm_tt_plugin.model_scheduled import StepArrival, TTModelScheduledWorker


class DeviceFault(RuntimeError):
    """What the engine raises: a device call that did not come back."""


class FailingEngine(EmulatedEngine):
    """An emulated engine whose decode passes fail from the third on."""

    model_capabilities = {"device_step_engine": True}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.closed, self.passes = 0, 0

    def decode_pass(self, steps) -> list:
        self.passes += 1
        if self.passes >= 3:
            raise DeviceFault(f"decode pass {self.passes} did not come back")
        return super().decode_pass(steps)

    def close(self) -> None:
        self.closed += 1


def serving_loop() -> ServingLoop:
    cfg = ServeConfig.load(time_scale=0.0, policy="guard", policy_k=256, queue="sjf")
    return ServingLoop(FailingEngine(cfg, filler_ids=(11, 12, 13)), cfg)


def arrival(request_id: str) -> StepArrival:
    return StepArrival(
        request_id=request_id,
        prompt_token_ids=list(range(1000, 1050)),
        max_tokens=20,
        eos_token_id=None,
        sampling_params=None,
        arrival_time=0.0,
    )


def worker_around(runner) -> TTModelScheduledWorker:
    """The worker as vLLM holds it, without a device behind it."""
    worker = TTModelScheduledWorker.__new__(TTModelScheduledWorker)
    worker.is_driver_worker = True
    worker.model_runner = runner
    worker.mesh_device = None
    worker.vllm_config = None
    return worker


class TestTheLoopsStep:
    def test_a_turn_that_raises_fails_the_step(self):
        loop = serving_loop()
        loop.serve_step([arrival("a")], ())  # its prefill pass

        with pytest.raises(DeviceFault, match="decode pass 3"):
            for _ in range(5):
                loop.serve_step([], ())

        assert "DeviceFault" in loop.sched.fatal
        # The loop ended its request itself, with the reason.
        assert loop._errors == {"a": "error: the device thread stopped"}

    def test_a_step_after_the_failure_answers_errors_and_runs_nothing(self):
        loop = serving_loop()
        loop.serve_step([arrival("a")], ())
        with pytest.raises(DeviceFault):
            for _ in range(5):
                loop.serve_step([], ())
        passes = loop.engine.passes

        result = loop.serve_step([arrival("late")], ())

        assert result.idle and loop.engine.passes == passes
        assert result.errors["late"] == "error: the device loop has ended"


class TestTheWorker:
    def serve_until_it_fails(self, worker, scheduler) -> None:
        for _ in range(10):
            output = scheduler.schedule()
            scheduler.update_from_output(output, worker.execute_model(output))

    def test_the_device_is_released_before_the_engine_hears_of_it(self):
        scheduler = vllm_side._scheduler(vllm_side._config(FailingEngine))
        loop = serving_loop()
        worker = worker_around(vllm_side._runner(loop))
        scheduler.add_request(
            vllm_side._request("r", np.arange(1000, 1050), 20, ignore_eos=True)
        )

        with pytest.raises(DeviceFault, match="decode pass 3") as raised:
            self.serve_until_it_fails(worker, scheduler)

        # When the exception is out of the worker, the loop is at rest, the
        # engine closed and the runner gone: nothing is left to close.
        assert raised.value.__class__ is DeviceFault
        assert loop.engine.closed == 1 and loop._closed
        assert not hasattr(worker, "model_runner") and worker.mesh_device is None
        # vLLM's own teardown follows and finds nothing to do.
        worker.shutdown()
        assert loop.engine.closed == 1

    def test_shutdown_runs_before_the_exception_leaves(self, monkeypatch):
        order = []

        class Runner:
            def execute_model(self, scheduler_output):
                order.append("step")
                raise DeviceFault("the step failed")

        worker = worker_around(Runner())
        monkeypatch.setattr(
            TTModelScheduledWorker, "shutdown", lambda self: order.append("shutdown")
        )

        with pytest.raises(DeviceFault, match="the step failed"):
            worker.execute_model(object())

        assert order == ["step", "shutdown"]

    def test_a_release_that_fails_keeps_the_engine_up_and_answers_errors(
        self, monkeypatch
    ):
        scheduler = vllm_side._scheduler(vllm_side._config(FailingEngine))
        worker = worker_around(vllm_side._runner(serving_loop()))
        closes = []

        def failing_shutdown(self):
            closes.append("tried")
            raise OSError("the mesh did not close")

        monkeypatch.setattr(TTModelScheduledWorker, "shutdown", failing_shutdown)
        scheduler.add_request(
            vllm_side._request("r", np.arange(1000, 1050), 20, ignore_eos=True)
        )
        finished = {}

        # No exception reaches vLLM: a process with an open mesh is not ended.
        for _ in range(10):
            if not scheduler.has_requests():
                break
            output = scheduler.schedule()
            outputs = scheduler.update_from_output(output, worker.execute_model(output))
            for client in outputs.values():
                for out in client.outputs:
                    if out.finish_reason is not None:
                        finished[out.request_id] = str(out.finish_reason)

        assert closes == ["tried"]  # (once: later steps do not try again)
        assert finished == {"r": "error"}
        assert "could not be released" in worker._unreleased_failure
        # A request that arrives afterwards is answered the same way.
        scheduler.add_request(
            vllm_side._request("late", np.arange(1000, 1050), 20, ignore_eos=True)
        )
        output = scheduler.schedule()
        result = worker.execute_model(output)
        errors = getattr(output, model_scheduled._STEP_ERRORS_ATTR)
        assert list(errors) == ["late"] and result.sampled_token_ids == [[]]
        assert closes == ["tried"]
