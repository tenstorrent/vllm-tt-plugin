# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Model-scheduled serving: what vLLM's statistics say about the model's queue.

A model that reports ``started`` (Hy4-preview's serving loop does) holds a
request until its first device pass: until then the request counts as waiting,
has no ``SCHEDULED`` event, and the prompt tokens its store reused are the hits
of vLLM's prefix-cache statistics. A model that reports nothing of the kind
starts a request when it arrives.
"""

import pytest
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.metrics.stats import SchedulerStats

from tests import test_model_scheduled as vllm_side
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.vllm_loop import ServingLoop

FRAME = 8192
MAX_MODEL_LEN = 4 * FRAME
GRID = 512
QUEUED, SCHEDULED = EngineCoreEventType.QUEUED, EngineCoreEventType.SCHEDULED


class Engine(EmulatedEngine):
    """The emulated engine as a model class vLLM could load."""

    model_capabilities = {"device_step_engine": True}

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def room_for_long_prompts(monkeypatch):
    monkeypatch.setattr(vllm_side, "MAX_MODEL_LEN", MAX_MODEL_LEN)


class Served:
    """vLLM's scheduler and the plugin's runner around a serving loop."""

    def __init__(self, model=None, **fields):
        model_class = Engine if model is None else type(model)
        self.scheduler = vllm_side._scheduler(
            vllm_side._config(model_class, max_num_seqs=64)
        )
        if model is None:
            form = dict(policy="guard", policy_k=256, queue="fifo", grid=GRID)
            cfg = ServeConfig.load(time_scale=0.0, **{**form, **fields})
            model = ServingLoop(Engine(cfg, filler_ids=(11, 12, 13)), cfg)
        self.runner = vllm_side._runner(model)
        self.events: dict[str, list] = {}
        self.finished: dict[str, str] = {}

    def add(self, request_id: str, prompt: list[int], max_tokens: int) -> None:
        self.scheduler.add_request(
            vllm_side._request(request_id, prompt, max_tokens, ignore_eos=True)
        )

    def step(self) -> SchedulerStats:
        """One engine step; returns the statistics vLLM gets with it."""
        output = self.scheduler.schedule()
        result = self.runner.execute_model(output)
        by_client = self.scheduler.update_from_output(output, result)
        for client in by_client.values():
            for out in client.outputs:
                self.events.setdefault(out.request_id, []).extend(out.events or [])
                if out.finish_reason is not None:
                    self.finished[out.request_id] = str(out.finish_reason)
        made = [c.scheduler_stats for c in by_client.values() if c.scheduler_stats]
        assert len(made) == 1
        return made[0]

    def run(self) -> list[SchedulerStats]:
        stats = []
        while self.scheduler.has_requests():
            assert len(stats) < 20000, "the requests do not end"
            stats.append(self.step())
        return stats

    def kinds(self, request_id: str) -> list:
        return [event.type for event in self.events[request_id]]


def prompt(tokens: int, first: int = 1000) -> list[int]:
    return list(range(first, first + tokens))


class TestWaitingUntilTheFirstDevicePass:
    def serve_two(self) -> tuple[Served, list[SchedulerStats]]:
        """Two requests at once; returns the steps until the second starts.

        The queue is fifo: the second request's first pass comes after the
        first request's three passes and its four tokens (the guard holds
        prefill back while that short answer decodes).
        """
        served = Served()
        served.add("first", prompt(3 * 4096), 4)
        served.add("second", prompt(4096, first=50000), 4)
        stats = [served.step()]
        while stats[-1].num_waiting_reqs:
            assert len(stats) < 50
            stats.append(served.step())
        return served, stats

    def test_a_request_the_loop_has_not_started_counts_as_waiting(self):
        served, stats = self.serve_two()

        counts = [(step.num_running_reqs, step.num_waiting_reqs) for step in stats]
        # Three passes and three tokens of the first; its last token ends it;
        # then the second request's first pass.
        assert counts == [(1, 1)] * 6 + [(0, 1), (1, 0)]
        # (vLLM's own lists never showed it: the loop holds every request.)
        assert len(served.scheduler.waiting) == 0
        assert served.runner.model.stats()["vllm"]["waiting_first_pass"] == 0

    def test_scheduled_is_recorded_at_the_first_pass_not_at_arrival(self):
        served = Served()
        served.add("first", prompt(3 * 4096), 4)
        served.add("second", prompt(4096, first=50000), 4)
        second = served.scheduler.requests["second"]

        served.step()
        first_scheduled = served.scheduler.requests["first"].events[-1]
        assert first_scheduled.type == SCHEDULED
        steps = 1
        while [event.type for event in second.events] == [QUEUED]:
            served.step()
            steps += 1
        assert steps == 3 + 4 + 1
        assert [event.type for event in second.events] == [QUEUED, SCHEDULED]
        assert second.events[-1].timestamp > first_scheduled.timestamp

        served.run()
        # vLLM's front gets the events with the request's outputs.
        assert served.kinds("first") == [QUEUED, SCHEDULED]
        assert served.kinds("second") == [QUEUED, SCHEDULED]

    def test_a_request_refused_before_any_pass_still_gets_its_event(self):
        served = Served(max_context=FRAME)

        served.add("refused", prompt(FRAME), 4)  # (no room for its answer)
        stats = served.run()

        assert served.finished == {"refused": "error"}
        assert served.kinds("refused") == [QUEUED, SCHEDULED]
        assert stats[-1].num_waiting_reqs == 0 and stats[-1].num_running_reqs == 0

    def test_a_model_that_does_not_report_starts_a_request_when_it_arrives(self):
        served = Served(vllm_side._ScriptedModel(prefill_steps=3))
        served.add("r", [5, 6, 7], 2)

        stats = served.step()

        assert (stats.num_running_reqs, stats.num_waiting_reqs) == (1, 0)
        kinds = [e.type for e in served.scheduler.requests["r"].events]
        assert kinds == [QUEUED, SCHEDULED]


class TestPrefixCacheStatistics:
    def test_the_stores_reuse_is_vllms_prefix_cache_hits(self):
        served = Served()
        turn_one = prompt(6000)
        served.add("one", turn_one, 4)
        first = served.run()
        # The next turn of the conversation: the prompt and 3,000 new tokens.
        turn_two = turn_one + prompt(3000, first=70000)
        served.add("two", turn_two, 4)
        second = served.run()

        def total(stats):
            return (
                sum(s.prefix_cache_stats.requests for s in stats),
                sum(s.prefix_cache_stats.queries for s in stats),
                sum(s.prefix_cache_stats.hits for s in stats),
            )

        reused = (6000 - 1) // GRID * GRID  # the restart on the prefill grid
        assert total(first) == (1, 6000, 0)
        assert total(second) == (1, 9000, reused)
        assert reused == 5632
        # ... the same number the response reports as cached_tokens.
        loop_stats = served.runner.model.stats()
        assert loop_stats["prompt_tokens"] - loop_stats["prefill_tokens"] == reused
