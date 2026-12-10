# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hy4: a prompt with vision tokens is refused by itself, and the server goes on.

The official checkpoint is a vision-language class served text-only: its chat
template can emit vision-token ids, which the engine on the device refuses
(``text_only`` raises ValueError). Both serving paths — the standalone server
and the vLLM adapter (``ServingLoop``) — ask the engine at admission; a
ValueError the engine raises from a prefill pass ends that request only, never
the loop. Held on the emulated engine with a stand-in prompt encoder (no
tokenizer files).
"""

import asyncio
import time as real_time
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from vllm_tt_plugin.hy4 import scheduler as sched_mod
from vllm_tt_plugin.hy4 import server as server_mod
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.prompt import Encoded
from vllm_tt_plugin.hy4.scheduler import Request, Scheduler
from vllm_tt_plugin.hy4.vllm_loop import ServingLoop

FRAME = 8192
VISION = range(120118, 120125)  # the checkpoint's vision-token ids
IMAGE_IDS = (120118, 120120, 120119)  # what the template makes of an image part
IMAGE_LITERAL = "<image>"  # a vision token written as text
EOS = 2


def config(**fields) -> ServeConfig:
    form = dict(
        policy="guard", policy_k=256, max_wait_s=7.0, queue="sjf", reasoning_split=False
    )
    return ServeConfig.load(
        time_scale=0.0, kv_tokens=8 * FRAME, max_context=4 * FRAME, **{**form, **fields}
    )


def refuse_vision(ids, where: str = "", start: int = 0) -> None:
    """The engine's check: what BoardEngine.text_only raises for a vision token."""
    ids = np.asarray(ids)
    hits = np.nonzero((ids >= VISION.start) & (ids < VISION.stop))[0]
    if len(hits):
        at = int(hits[0])
        raise ValueError(
            f"vision token {int(ids[at])} at position {start + at} ({where})"
        )


class TextOnlyEngine(EmulatedEngine):
    """An emulated engine with the device engine's admission check."""

    def text_only(self, ids, where: str = "", start: int = 0) -> None:
        refuse_vision(ids, where, start)


class PrefillRefusingEngine(EmulatedEngine):
    """An emulated engine without an admission check: its prefill pass refuses vision
    tokens before any device work, as the device engine's prefill_pass does."""

    def prefill_pass(self, start: int, end: int, ids) -> None:
        refuse_vision(ids[start:end], "prefill_pass", start)
        super().prefill_pass(start, end, ids)


class Detokenizer:
    def step(self, token_id: int) -> str:
        return f"<{token_id}>"


class StubEncoder:
    """PromptEncoder's surface: a character a token; an image part and the vision
    literal give vision ids."""

    def __init__(self, model_dir, incremental=True, cache_entries=256, chunk=4096):
        self.eos_id = EOS
        self.stats = {}

    @staticmethod
    def _text(text: str) -> list:
        out = []
        for k, piece in enumerate(text.split(IMAGE_LITERAL)):
            if k:
                out.append(IMAGE_IDS[1])
            out.extend(1000 + ord(c) % 5000 for c in piece)
        return out

    def prepare(self, body: dict) -> Encoded:
        ids = [1]
        for message in body["messages"]:
            content = message.get("content")
            if isinstance(content, str):
                ids += self._text(content)
                continue
            for part in content:
                if part.get("type") == "text":
                    ids += self._text(part["text"])
                else:  # image_url, image
                    ids += IMAGE_IDS
        return Encoded(ids=np.asarray(ids, dtype=np.int32), kchain=None)

    def encode_whole(self, text: str) -> np.ndarray:
        return np.asarray(self._text(text), dtype=np.int32)

    def detokenizer(self) -> Detokenizer:
        return Detokenizer()


def chat(content, max_tokens: int = 4) -> dict:
    return {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "ignore_eos": True,
    }


IMAGE_PART = [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
]


async def exchange(engine_cls, bodies: list) -> tuple:
    """The answers (status, json) to ``bodies`` posted in turn, and the scheduler."""
    cfg = config()
    engine = engine_cls(cfg, filler_ids=(11, 12, 13), eos_id=EOS)
    server = server_mod.Server(cfg, "unused", "test", out=None, engine=engine)
    client = TestClient(TestServer(server.app()))
    await client.start_server()
    try:
        answers = []
        for body in bodies:
            resp = await client.post("/v1/chat/completions", json=body)
            answers.append((resp.status, await resp.json()))
        health = await client.get("/health")
        answers.append((health.status, None))
    finally:
        await client.close()
    return answers, server.scheduler


@pytest.fixture
def stub_encoder(monkeypatch):
    monkeypatch.setattr(server_mod, "PromptEncoder", StubEncoder)


@pytest.mark.parametrize(
    "refused",
    [chat(IMAGE_PART), chat(f"Describe {IMAGE_LITERAL} please.")],
    ids=["image-part", "vision-literal"],
)
def test_a_vision_prompt_is_refused_at_admission_and_the_next_is_served(
    stub_encoder, refused
):
    answers, sched = asyncio.run(
        exchange(TextOnlyEngine, [refused, chat("Hello there.")])
    )

    (status, body), (next_status, next_body), (health, _) = answers
    assert status == 400
    assert body["error"]["type"] == "invalid_request_error"
    assert (
        "vision token" in body["error"]["message"]
        and "(admission)" in body["error"]["message"]
    )
    assert next_status == 200 and next_body["choices"][0]["finish_reason"] == "length"
    assert next_body["usage"]["completion_tokens"] == 4
    assert health == 200 and sched.fatal is None
    # never reached the loop
    assert sched.c["submitted"] == 1 and sched.engine.count["prefill"] == 1


def test_a_vision_prompt_refused_by_the_prefill_pass_is_a_400_and_the_next_is_served(
    stub_encoder,
):
    answers, sched = asyncio.run(
        exchange(PrefillRefusingEngine, [chat(IMAGE_PART), chat("Hello there.")])
    )

    (status, body), (next_status, next_body), (health, _) = answers
    assert status == 400 and body["error"]["type"] == "invalid_request_error"
    assert (
        "vision token" in body["error"]["message"]
        and "(prefill_pass)" in body["error"]["message"]
    )
    assert next_status == 200 and next_body["choices"][0]["finish_reason"] == "length"
    assert health == 200 and sched.fatal is None
    assert sched.c["prefill_refused"] == 1


class Clock:
    """The scheduler's ``time``: it moves only when the test moves it."""

    def __init__(self):
        self.t = 100.0

    def perf_counter(self) -> float:
        return self.t

    def __getattr__(self, name):
        return getattr(real_time, name)


class TestARefusedPrefillPass:
    """Turned by hand: the books after a long prompt's second chunk is refused."""

    @pytest.fixture
    def loop(self, monkeypatch):
        monkeypatch.setattr(sched_mod, "time", Clock())
        cfg = config()
        sched = Scheduler(cfg, PrefillRefusingEngine(cfg, filler_ids=(11, 12, 13)))
        return sched

    @staticmethod
    def request(ids, ends: dict) -> Request:
        def emit(token, finish):
            if token is None:
                ends[id(req)] = finish

        req = Request(np.asarray(ids, dtype=np.int32), 4, emit, ignore_eos=True)
        return req

    def test_only_that_request_ends_and_nothing_of_it_stays(self, loop):
        sched, ends = loop, {}
        free = sched.store.pool.free
        chunk = sched.cfg.chunk
        ids = 1000 + np.arange(2 * chunk + 100) % 5000
        ids[chunk + 7] = IMAGE_IDS[
            1
        ]  # in the second chunk: the first pass goes through
        refused = self.request(ids, ends)
        sched.submit(refused)
        for _ in range(50):
            if id(refused) in ends:
                break
            sched.turn()

        assert ends[id(refused)].startswith("error: vision token")
        assert f"at position {chunk + 7}" in ends[id(refused)]
        assert refused.passes == 1 and refused.state == "done"
        assert sched.fatal is None and not sched.pfq and sched.bench is None
        assert (
            refused.key not in sched.store.conversations
        )  # a new conversation nothing can find: given back
        assert sched.store.pool.free == free
        assert sched.c["prefill_refused"] == 1 and sched.c["done"] == 1

        served = self.request(2000 + np.arange(chunk + 50) % 5000, ends)
        sched.submit(served)
        for _ in range(50):
            if id(served) in ends:
                break
            sched.turn()

        assert ends[id(served)] == "length" and served.generated == 4
        assert sched.fatal is None and sched.c["done"] == 2


class TestServingLoopVisionRefusal:
    """The vLLM adapter's ``ServingLoop`` asks ``engine.text_only`` at admission."""

    @staticmethod
    def arrival(request_id: str, ids, max_tokens: int = 4) -> SimpleNamespace:
        return SimpleNamespace(
            request_id=request_id,
            prompt_token_ids=list(ids),
            max_tokens=max_tokens,
            eos_token_id=None,
            sampling_params=None,
            arrival_time=0.0,
        )

    @staticmethod
    def drain(loop: ServingLoop, request_id: str, first, want: int = 4) -> list:
        tokens = list(first.tokens.get(request_id, ()))
        assert request_id not in first.errors, first.errors
        for _ in range(50):
            if len(tokens) >= want:
                break
            step = loop.serve_step([], ())
            assert request_id not in step.errors, step.errors
            tokens.extend(step.tokens.get(request_id, ()))
        return tokens

    @pytest.mark.parametrize("vision_id", list(VISION))
    def test_every_vision_token_is_refused_at_admission_and_the_next_completes(
        self, vision_id
    ):
        cfg = config()
        engine = TextOnlyEngine(cfg, filler_ids=(11, 12, 13), eos_id=EOS)
        loop = ServingLoop(engine, cfg)

        refused = loop.serve_step(
            [self.arrival("bad", [1001, 1002, vision_id, 1003])], ()
        )

        assert refused.errors == {
            "bad": f"error: vision token {vision_id} at position 2 (admission)"
        }
        assert refused.tokens == {} and refused.cached_tokens == {}
        assert refused.limits == {} and refused.started == () and refused.idle
        assert loop.sched.fatal is None
        assert loop.sched.c["submitted"] == 0 and engine.count["prefill"] == 0
        assert loop.c["errors"] == 1 and loop.c["arrivals"] == 1
        assert not loop._live and not loop._waiting and not loop._new

        first = loop.serve_step([self.arrival("ok", [1010, 1011, 1012])], ("bad",))
        tokens = self.drain(loop, "ok", first, want=4)

        assert len(tokens) == 4
        assert loop.sched.fatal is None
        assert loop.sched.c["submitted"] == 1 and engine.count["prefill"] == 1
        assert loop.c["cancels"] == 0

    def test_a_vision_request_fails_alone_when_arriving_with_a_normal_request(self):
        cfg = config()
        engine = TextOnlyEngine(cfg, filler_ids=(11, 12, 13), eos_id=EOS)
        loop = ServingLoop(engine, cfg)

        first = loop.serve_step(
            [
                self.arrival("bad", [1001, IMAGE_IDS[0], 1002]),
                self.arrival("ok", [1010, 1011, 1012]),
            ],
            (),
        )

        assert first.errors == {
            "bad": f"error: vision token {IMAGE_IDS[0]} at position 1 (admission)"
        }
        assert first.started == ("ok",) and first.cached_tokens == {"ok": 0}
        tokens = self.drain(loop, "ok", first, want=4)

        assert len(tokens) == 4
        assert loop.sched.fatal is None
        assert loop.sched.c["submitted"] == 1 and engine.count["prefill"] == 1

    def test_prefill_refusal_without_text_only_fails_only_that_request(self):
        cfg = config()
        engine = PrefillRefusingEngine(cfg, filler_ids=(11, 12, 13), eos_id=EOS)
        loop = ServingLoop(engine, cfg)

        refused = loop.serve_step([self.arrival("bad", [1001, IMAGE_IDS[0], 1002])], ())

        assert "bad" in refused.errors
        assert "vision token" in refused.errors["bad"]
        assert "(prefill_pass)" in refused.errors["bad"]
        assert loop.sched.fatal is None and loop.sched.c["prefill_refused"] == 1

        first = loop.serve_step([self.arrival("ok", [1010, 1011, 1012])], ("bad",))
        tokens = self.drain(loop, "ok", first, want=4)

        assert len(tokens) == 4 and loop.sched.fatal is None
