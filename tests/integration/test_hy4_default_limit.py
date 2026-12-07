# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hy4-preview under vLLM: a request that names no output limit.

vLLM hands such a request to the serving loop with what the context leaves.
The loop serves it with ``ServeConfig.default_max_new`` and the plugin's
scheduler ends it there with finish reason ``length``; a request with a limit
of its own keeps it.
"""

import pytest

from tests import test_model_scheduled as vllm_side
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.vllm_loop import ServingLoop
from vllm_tt_plugin.model_scheduled import StepArrival

MAX_MODEL_LEN = vllm_side.MAX_MODEL_LEN
PROMPT = list(range(1000, 1020))
ROOM = MAX_MODEL_LEN - len(PROMPT)  # vLLM's max_tokens of a request without one
FRAME = 8192


class Engine(EmulatedEngine):
    """The emulated engine as a model class vLLM could load."""

    model_capabilities = {"device_step_engine": True}

    def close(self) -> None:
        pass


def serving_loop(default_max_new: int) -> ServingLoop:
    cfg = ServeConfig.load(
        time_scale=0.0,
        policy="guard",
        policy_k=256,
        max_wait_s=7.0,
        queue="sjf",
        default_max_new=default_max_new,
    )
    engine = Engine(cfg, filler_ids=(11, 12, 13))
    return ServingLoop(engine, cfg, max_seq_len=MAX_MODEL_LEN)


def arrival(request_id: str, max_tokens: int) -> StepArrival:
    return StepArrival(
        request_id=request_id,
        prompt_token_ids=PROMPT,
        max_tokens=max_tokens,
        eos_token_id=None,
        sampling_params=None,
        arrival_time=0.0,
    )


def serve(default_max_new: int, max_tokens: int) -> tuple[list[int], str]:
    """One request through the plugin's scheduler and runner around the loop.

    Returns its tokens and its finish reason.
    """
    scheduler = vllm_side._scheduler(vllm_side._config(Engine, max_num_seqs=64))
    runner = vllm_side._runner(serving_loop(default_max_new))
    scheduler.add_request(vllm_side._request("r", PROMPT, max_tokens, ignore_eos=True))
    tokens, reason = [], None
    for _ in range(4 * MAX_MODEL_LEN):
        if not scheduler.has_requests():
            break
        _, outputs = vllm_side._step(scheduler, runner)
        for output in outputs:
            tokens += list(output.new_token_ids)
            if output.finish_reason is not None:
                reason = str(output.finish_reason)
    assert not scheduler.has_requests(), "the request did not end"
    return tokens, reason


class TestTheLoopsLimit:
    def test_a_limit_that_is_all_the_context_leaves_becomes_the_default(self):
        loop = serving_loop(default_max_new=40)

        result = loop.serve_step([arrival("open", ROOM), arrival("own", 60)], ())

        assert result.limits == {"open": 40}
        assert loop._live["open"].max_new == 40 and loop._live["own"].max_new == 60
        # Admission reserves the prompt and the limit served, not the context.
        frames = [len(c.frames) for c in loop.sched.store.conversations.values()]
        assert frames == [1, 1]
        assert loop.stats()["vllm"]["default_limits"] == 1
        assert loop.serve_step([], ()).limits == {}

    def test_a_default_above_what_the_context_leaves_changes_nothing(self):
        loop = serving_loop(default_max_new=ROOM + 1)

        result = loop.serve_step([arrival("open", ROOM)], ())

        assert result.limits == {} and loop._live["open"].max_new == ROOM

    def test_zero_keeps_what_vllm_gives(self):
        loop = serving_loop(default_max_new=0)

        result = loop.serve_step([arrival("open", ROOM)], ())

        assert result.limits == {} and loop._live["open"].max_new == ROOM

    def test_the_shipped_default_reserves_eight_frames(self):
        assert ServeConfig().default_max_new == 65536 == 8 * FRAME


class TestWhatTheClientSees:
    def test_a_request_without_a_limit_ends_with_length_at_the_default(self):
        tokens, reason = serve(default_max_new=40, max_tokens=ROOM)

        assert len(tokens) == 40 and reason == "length"

    def test_a_request_with_its_own_limit_keeps_it(self):
        tokens, reason = serve(default_max_new=40, max_tokens=60)

        assert len(tokens) == 60 and reason == "length"

    @pytest.mark.parametrize("max_tokens", [ROOM, 60])
    def test_with_the_default_off_vllms_limit_ends_the_request(self, max_tokens):
        tokens, reason = serve(default_max_new=0, max_tokens=max_tokens)

        assert len(tokens) == max_tokens and reason == "length"
