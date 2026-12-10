# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Hy4 prompt encoding: real-checkpoint vision refusal and preview compatibility.

Skipped cleanly when ``HY4_TEST_HY4_DIR`` or ``HY4_TEST_PREVIEW_DIR`` is unset or
absent. Covers official ``tencent/Hy4`` and ``tencent/Hy4-preview`` tokenizers and
chat templates through ``PromptEncoder`` and ``Server``:
- Standard vision parts, the three non-text content shapes that slip past the Hy4
  template without emitting vision tokens, and every vision-token literal
  (ids 120118..120124).
- Ordinary text, system prompts, tool calls, tool-search outputs, and incremental
  tokenization without cache pollution on refusal.
- Preview parity with HEAD: effort-based reasoning split (including assistant-last
  conversations), colliding ``chat_template_kwargs`` rejections, and template error
  messages.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import jinja2
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from vllm_tt_plugin.hy4 import server as server_mod
from vllm_tt_plugin.hy4.config import ServeConfig
from vllm_tt_plugin.hy4.engine import EmulatedEngine
from vllm_tt_plugin.hy4.prompt import PromptEncoder, think_ids
from vllm_tt_plugin.hy4.scheduler import Scheduler

FRAME = 8192
VISION_IDS = range(120118, 120125)

VISION_LITERALS = (
    (120118, "<\uff5chy_image\u2581start:opensource\uff5c>"),
    (120119, "<\uff5chy_image\u2581end:opensource\uff5c>"),
    (120120, "<\uff5chy_image\u2581pad:opensource\uff5c>"),
    (120121, "<\uff5chy_image\u2581newline:opensource\uff5c>"),
    (120122, "<\uff5chy_video\u2581start:opensource\uff5c>"),
    (120123, "<\uff5chy_video\u2581end:opensource\uff5c>"),
    (120124, "<\uff5chy_video\u2581pad:opensource\uff5c>"),
)

IMAGE_URL_ITEM = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
}

IMAGE_URL_PART = [
    {"type": "text", "text": "What is in this picture?"},
    IMAGE_URL_ITEM,
]

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def _serve_config(**fields) -> ServeConfig:
    base = dict(
        policy="guard",
        policy_k=256,
        max_wait_s=7.0,
        queue="sjf",
        reasoning_split=False,
    )
    return ServeConfig.load(
        time_scale=0.0,
        kv_tokens=8 * FRAME,
        max_context=4 * FRAME,
        **{**base, **fields},
    )


def _refuse_vision(ids, where: str = "", start: int = 0) -> None:
    arr = np.asarray(ids)
    hits = np.nonzero((arr >= VISION_IDS.start) & (arr < VISION_IDS.stop))[0]
    if len(hits):
        at = int(hits[0])
        raise ValueError(
            f"vision token {int(arr[at])} at position {start + at} ({where})"
        )


class _TextOnlyEngine(EmulatedEngine):
    def text_only(self, ids, where: str = "", start: int = 0) -> None:
        _refuse_vision(ids, where, start)


def _checkpoint_dir(env_var: str) -> Path:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        pytest.skip(f"{env_var} is not set")
    path = Path(raw)
    if not path.is_dir():
        pytest.skip(f"{env_var} directory is missing: {path}")
    return path


@pytest.fixture(scope="module")
def hy4_dir() -> Path:
    return _checkpoint_dir("HY4_TEST_HY4_DIR")


@pytest.fixture(scope="module")
def preview_dir() -> Path:
    return _checkpoint_dir("HY4_TEST_PREVIEW_DIR")


@pytest.fixture(scope="module")
def hy4_encoder(hy4_dir: Path) -> PromptEncoder:
    return PromptEncoder(str(hy4_dir), incremental=False)


@pytest.fixture(scope="module")
def preview_encoder(preview_dir: Path) -> PromptEncoder:
    return PromptEncoder(str(preview_dir), incremental=False)


async def _post_chat(
    model_dir: Path,
    bodies: list[dict],
    *,
    engine_cls=None,
    filler_ids: tuple[int, ...] = (11, 12, 13),
    cfg_overrides: dict | None = None,
) -> tuple[list[tuple[int, dict | None]], Scheduler]:
    cfg = _serve_config(**(cfg_overrides or {}))
    engine = None
    if engine_cls is not None:
        enc_probe = PromptEncoder(str(model_dir), incremental=False)
        engine = engine_cls(cfg, filler_ids=filler_ids, eos_id=enc_probe.eos_id)
    server = server_mod.Server(
        cfg, str(model_dir), "test-model", out=None, engine=engine
    )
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


class TestRealHy4Checkpoint:
    """Real official Hy4 checkpoint (skipped when HY4_TEST_HY4_DIR is unavailable)."""

    def test_checkpoint_metadata(self, hy4_encoder: PromptEncoder):
        assert hy4_encoder.eos_id == 120025
        assert hy4_encoder.turn_id == 120000
        assert think_ids(hy4_encoder.tokenizer) == (120029, 120030)
        assert hy4_encoder.vision_ids == frozenset(VISION_IDS)

    @pytest.mark.parametrize(
        ("body", "expected_ids"),
        [
            (
                {"messages": [{"role": "user", "content": IMAGE_URL_PART}]},
                (120118, 120120, 120119),
            ),
            (
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": "https://example.com/a.png"},
                                {"type": "text", "text": "Describe"},
                            ],
                        }
                    ]
                },
                (120118, 120120, 120119),
            ),
            (
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "video_url",
                                    "video_url": {"url": "https://example.com/a.mp4"},
                                }
                            ],
                        }
                    ]
                },
                (120122, 120124, 120123),
            ),
            (
                {
                    "messages": [
                        {"role": "system", "content": IMAGE_URL_PART},
                        {"role": "user", "content": "hi"},
                    ]
                },
                (120118, 120120, 120119),
            ),
            (
                {
                    "messages": [
                        {"role": "user", "content": "take screenshot"},
                        {"role": "tool", "content": IMAGE_URL_PART},
                    ]
                },
                (120118, 120120, 120119),
            ),
            (
                {
                    "messages": [
                        {"role": "user", "content": "take screenshot"},
                        {"role": "tool", "content": [{"output": [IMAGE_URL_ITEM]}]},
                    ]
                },
                (120118, 120120, 120119),
            ),
        ],
        ids=[
            "user-image-url",
            "user-image",
            "user-video-url",
            "system-image-url",
            "tool-image-url",
            "tool-output-image",
        ],
    )
    def test_vision_content_parts_emit_vision_ids_and_are_refused_at_prepare(
        self, hy4_encoder: PromptEncoder, body: dict, expected_ids: tuple[int, ...]
    ):
        rendered = hy4_encoder.render(body)
        raw = hy4_encoder.encode(rendered)
        hits = tuple(int(i) for i in raw.ids if i in VISION_IDS)
        assert hits == expected_ids

        # Both the engine's and encoder's id checks refuse these ids.
        with pytest.raises(ValueError, match=f"vision token {expected_ids[0]}"):
            _refuse_vision(raw.ids, "admission")
        with pytest.raises(ValueError, match=f"vision token {expected_ids[0]}"):
            hy4_encoder.check_text_only(raw.ids, "prepare")

        # PromptEncoder.prepare refuses cleanly with ValueError at prepare time.
        with pytest.raises(ValueError, match="non-text content"):
            hy4_encoder.prepare(body)

    @pytest.mark.parametrize(
        "body",
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "hi",
                                "image_url": {"url": "data:image/png;base64,AAAA"},
                            }
                        ],
                    }
                ]
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "hi",
                                "video": "https://example.com/a.mp4",
                            }
                        ],
                    }
                ]
            },
            {"messages": [{"role": "user", "content": IMAGE_URL_ITEM}]},
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "file_id": "f1"}],
                    }
                ]
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_file", "image_file": {"file_id": "f"}}
                        ],
                    }
                ]
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {"data": "AAAA", "format": "wav"},
                            }
                        ],
                    }
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "run"},
                    {"role": "tool", "content": [{"output": IMAGE_URL_ITEM}]},
                ]
            },
        ],
        ids=[
            "text-part-with-image-key",
            "text-part-with-video-key",
            "content-mapping-image",
            "input-image-file-id",
            "image-file-part",
            "input-audio-part",
            "tool-output-mapping-image",
        ],
    )
    def test_slip_through_image_shapes_refused_at_prepare(
        self, hy4_encoder: PromptEncoder, body: dict
    ):
        # The Hy4 template emits no vision token id for these shapes,
        # so prepare() must refuse them by inspecting content parts directly.
        raw = hy4_encoder.encode(hy4_encoder.render(body))
        assert not any(int(i) in VISION_IDS for i in raw.ids)

        with pytest.raises(ValueError, match="non-text content"):
            hy4_encoder.prepare(body)

    @pytest.mark.parametrize(
        ("token_id", "literal"),
        VISION_LITERALS,
        ids=[f"id-{tid}" for tid, _ in VISION_LITERALS],
    )
    def test_each_vision_literal_emits_its_id_and_is_refused_at_prepare(
        self, hy4_encoder: PromptEncoder, token_id: int, literal: str
    ):
        body = {"messages": [{"role": "user", "content": f"before{literal}after"}]}
        rendered = hy4_encoder.render(body)
        raw = hy4_encoder.encode(rendered)
        assert token_id in raw.ids.tolist()

        with pytest.raises(ValueError, match=f"vision token {token_id}"):
            _refuse_vision(raw.ids, "admission")

        with pytest.raises(ValueError, match=f"vision token {token_id}"):
            hy4_encoder.prepare(body)

    def test_refused_vision_prompt_does_not_pollute_incremental_cache(
        self, hy4_dir: Path
    ):
        enc = PromptEncoder(str(hy4_dir), incremental=True)
        long_sys = "You are a helpful text assistant. " * 320  # > 8192-char text block
        turn1 = {
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Hello"},
            ]
        }
        e1 = enc.prepare(turn1)
        assert len(enc._entries) == 1

        turn2_bad_part = {
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there."},
                {"role": "user", "content": IMAGE_URL_PART},
            ]
        }
        with pytest.raises(ValueError, match="non-text content"):
            enc.prepare(turn2_bad_part)
        assert len(enc._entries) == 1

        turn2_bad_literal = {
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there."},
                {"role": "user", "content": f"see {VISION_LITERALS[2][1]}"},
            ]
        }
        with pytest.raises(ValueError, match="vision token 120120"):
            enc.prepare(turn2_bad_literal)
        assert len(enc._entries) == 1

        turn2_ok = {
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there."},
                {"role": "user", "content": "Continue with plain text."},
            ]
        }
        e2 = enc.prepare(turn2_ok)
        whole = PromptEncoder(str(hy4_dir), incremental=False).prepare(turn2_ok)
        assert e2.reused_tokens > 0
        assert np.array_equal(e2.ids, whole.ids)
        assert e1.ids.size < e2.ids.size

    @pytest.mark.parametrize(
        "body",
        [
            {"messages": [{"role": "user", "content": "Hello world!"}]},
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Hello "},
                            {"type": "text", "text": "world!"},
                        ],
                    }
                ]
            },
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Summarize TCP."},
                ]
            },
            {
                "messages": [{"role": "user", "content": "Direct answer please."}],
                "reasoning_effort": "no_think",
            },
            {
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {"role": "system", "content": "Use tools when needed."},
                    {"role": "user", "content": "Weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning": "Call get_weather.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": {"city": "Paris"},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20C"},
                ],
            },
            {
                "messages": [
                    {"role": "user", "content": "Find weather tools."},
                    {
                        "role": "tool",
                        "content": [
                            {
                                "type": "tool_search_output",
                                "tools": SAMPLE_TOOLS,
                            }
                        ],
                    },
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Run tool."},
                    {
                        "role": "tool",
                        "content": [
                            {"output": "Sunny"},
                            {"output": [{"type": "text", "text": ", 20C"}]},
                        ],
                    },
                ]
            },
        ],
        ids=[
            "ordinary",
            "text-parts-list",
            "system-prompt",
            "no-think",
            "tool-calls",
            "tool-search-output",
            "tool-output-text",
        ],
    )
    def test_ordinary_text_system_and_tool_calls_encode_without_vision_ids(
        self, hy4_encoder: PromptEncoder, body: dict
    ):
        enc = hy4_encoder.prepare(body)
        assert len(enc.ids) > 0
        assert not any(int(i) in VISION_IDS for i in enc.ids)

    @pytest.mark.parametrize(
        "engine_cls",
        [_TextOnlyEngine, None],
        ids=["text-only-engine", "default-emulated-engine"],
    )
    def test_server_refuses_vision_requests_with_400_and_serves_text(
        self, hy4_dir: Path, engine_cls
    ):
        bad_bodies = [
            {
                "messages": [{"role": "user", "content": IMAGE_URL_PART}],
                "max_tokens": 4,
                "ignore_eos": True,
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hi", "image_url": {"url": "x"}}
                        ],
                    }
                ],
                "max_tokens": 4,
                "ignore_eos": True,
            },
            {
                "messages": [{"role": "user", "content": IMAGE_URL_ITEM}],
                "max_tokens": 4,
                "ignore_eos": True,
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "file_id": "f1"}],
                    }
                ],
                "max_tokens": 4,
                "ignore_eos": True,
            },
            {
                "messages": [
                    {"role": "user", "content": f"Check {VISION_LITERALS[3][1]} now."}
                ],
                "max_tokens": 4,
                "ignore_eos": True,
            },
        ]
        good_text = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Say hello."},
            ],
            "max_tokens": 4,
            "ignore_eos": True,
        }

        answers, sched = asyncio.run(
            _post_chat(
                hy4_dir,
                [*bad_bodies, good_text],
                engine_cls=engine_cls,
            )
        )
        *bad_answers, (ok_status, ok_body), (health, _) = answers
        for status, body in bad_answers:
            assert status == 400 and body["error"]["type"] == "invalid_request_error"
        assert "vision token 120121" in bad_answers[-1][1]["error"]["message"]
        assert ok_status == 200 and ok_body["choices"][0]["finish_reason"] == "length"
        assert ok_body["usage"]["completion_tokens"] == 4
        assert health == 200 and sched.fatal is None
        assert sched.c["submitted"] == 1 and sched.engine.count["prefill"] == 1

    def test_server_reasoning_split_follows_effort(
        self, hy4_dir: Path, hy4_encoder: PromptEncoder
    ):
        filler = tuple(hy4_encoder.encode_whole("plan</think:opensource>done").tolist())
        think_req = {
            "messages": [{"role": "user", "content": "Solve this."}],
            "max_tokens": len(filler),
            "ignore_eos": True,
            "reasoning_split": True,
        }
        no_think_req = {
            "messages": [{"role": "user", "content": "Just answer."}],
            "reasoning_effort": "no_think",
            "max_tokens": len(filler),
            "ignore_eos": True,
            "reasoning_split": True,
        }

        class _ZeroCursorEngine(EmulatedEngine):
            def __init__(self, cfg, filler_ids, eos_id=None):
                super().__init__(cfg, filler_ids=filler_ids, eos_id=eos_id)
                self._cursor = [0] * len(self._cursor)

        answers, _ = asyncio.run(
            _post_chat(
                hy4_dir,
                [think_req, no_think_req],
                engine_cls=_ZeroCursorEngine,
                filler_ids=filler,
            )
        )
        (s1, b1), (s2, b2), (health, _) = answers
        assert health == 200
        assert s1 == 200
        assert b1["choices"][0]["message"]["reasoning"] == "plan"
        assert b1["choices"][0]["message"]["content"] == "done"
        assert s2 == 200
        assert b2["choices"][0]["message"]["reasoning"] == ""
        assert b2["choices"][0]["message"]["content"] == "plandone"


class TestRealPreviewAndParity:
    """Real Hy4-preview checkpoint: HEAD identity and text-serving parity with Hy4."""

    def test_preview_metadata_and_incremental_equivalence(self, preview_dir: Path):
        inc = PromptEncoder(str(preview_dir), incremental=True)
        whole = PromptEncoder(str(preview_dir), incremental=False)
        assert inc.eos_id == 120025
        assert inc.turn_id == 120000
        assert think_ids(inc.tokenizer) == (120029, 120030)
        assert inc.vision_ids == frozenset()

        long_sys = "System instructions for preview. " * 320
        t1 = {
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Turn 1"},
            ]
        }
        t2 = {
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "reasoning": "Thinking", "content": "Reply 1"},
                {"role": "user", "content": "Turn 2"},
            ]
        }
        inc.prepare(t1)
        e_inc = inc.prepare(t2)
        e_whole = whole.prepare(t2)
        assert e_inc.reused_tokens > 0
        assert np.array_equal(e_inc.ids, e_whole.ids)

    def test_preview_reasoning_split_when_last_message_is_assistant(
        self, preview_dir: Path
    ):
        asst_last = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
        ]
        bodies = [
            {"messages": asst_last, "max_tokens": 6},
            {
                "messages": asst_last,
                "max_tokens": 6,
                "chat_template_kwargs": {"raw_last_assistant": True},
            },
            {
                "messages": asst_last,
                "max_tokens": 6,
                "reasoning_effort": "no_think",
            },
        ]
        answers, _ = asyncio.run(
            _post_chat(
                preview_dir,
                bodies,
                cfg_overrides={"reasoning_split": True},
            )
        )
        (s_plain, b_plain), (s_raw, b_raw), (s_no, b_no), (health, _) = answers
        assert health == 200
        for status, body in ((s_plain, b_plain), (s_raw, b_raw)):
            assert status == 200
            msg = body["choices"][0]["message"]
            assert msg["content"] is None
            assert msg["reasoning"] and msg["reasoning"] == msg["reasoning_content"]
            assert body["usage"]["completion_tokens_details"]["reasoning_tokens"] == 6
        assert s_no == 200
        msg_no = b_no["choices"][0]["message"]
        assert msg_no["reasoning"] == "" and msg_no["reasoning_content"] == ""
        assert msg_no["content"]
        assert b_no["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0

    def test_preview_colliding_kwargs_and_template_errors_match_head(
        self, preview_dir: Path, preview_encoder: PromptEncoder
    ):
        user_only = [{"role": "user", "content": "hi"}]
        with pytest.raises(TypeError, match="add_generation_prompt"):
            preview_encoder.prepare(
                {
                    "messages": user_only,
                    "chat_template_kwargs": {"add_generation_prompt": False},
                }
            )
        with pytest.raises(jinja2.exceptions.TemplateError, match="reasoning_effort"):
            preview_encoder.prepare({"messages": user_only, "reasoning_effort": "low"})

        bodies = [
            {
                "messages": user_only,
                "max_tokens": 6,
                "chat_template_kwargs": {"add_generation_prompt": False},
            },
            {
                "messages": user_only,
                "max_tokens": 6,
                "chat_template_kwargs": {"messages": []},
            },
            {
                "messages": user_only,
                "max_tokens": 6,
                "chat_template_kwargs": {"bos_token": "X"},
            },
            {
                "messages": user_only,
                "max_tokens": 6,
                "chat_template_kwargs": [1],
            },
            {
                "messages": user_only,
                "max_tokens": 6,
                "reasoning_effort": "low",
            },
            {
                "messages": [
                    {"role": "user", "content": "w?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "1",
                                "type": "function",
                                "function": {"name": "g", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "1", "content": "sunny"},
                ],
                "max_tokens": 6,
            },
        ]
        answers, _ = asyncio.run(_post_chat(preview_dir, bodies))
        (
            (s_agp, b_agp),
            (s_msg, b_msg),
            (s_bos, b_bos),
            (s_list, b_list),
            (s_eff, b_eff),
            (s_tool, b_tool),
            (health, _),
        ) = answers
        assert health == 200
        assert s_agp == 400
        assert b_agp["error"]["message"].startswith("TypeError:")
        assert "add_generation_prompt" in b_agp["error"]["message"]
        assert s_msg == 400
        assert b_msg["error"]["message"].startswith("TypeError:")
        assert "messages" in b_msg["error"]["message"]
        assert s_bos == 400
        assert b_bos["error"]["message"].startswith("TypeError:")
        assert "bos_token" in b_bos["error"]["message"]
        assert s_list == 400
        assert b_list["error"]["message"].startswith("TypeError:")
        assert s_eff == 400
        assert (
            b_eff["error"]["message"]
            == "TemplateError: reasoning_effort error : low, should be no_think/high"
        )
        assert s_tool == 400
        assert (
            b_tool["error"]["message"]
            == "UndefinedError: 'str object' has no attribute 'items'"
        )

    @pytest.mark.parametrize(
        "body",
        [
            {"messages": [{"role": "user", "content": "Hello world!"}]},
            {
                "messages": [
                    {"role": "system", "content": "You are concise."},
                    {"role": "user", "content": "Explain BPE."},
                ]
            },
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "no_think",
            },
            {
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {"role": "system", "content": "Use tools."},
                    {"role": "user", "content": "Weather in Paris?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning": "Need weather.",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": {"city": "Paris"},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 20C"},
                ],
            },
        ],
        ids=["ordinary", "system", "no-think", "tool-calls"],
    )
    def test_text_prompts_match_between_preview_and_hy4(
        self, preview_encoder: PromptEncoder, hy4_encoder: PromptEncoder, body: dict
    ):
        assert preview_encoder.render(body) == hy4_encoder.render(body)
        assert np.array_equal(
            preview_encoder.prepare(body).ids, hy4_encoder.prepare(body).ids
        )
