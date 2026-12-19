# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""DSV41_SRV292_TOKCACHE: the literal-text chat tokenization with a span cache gives the reference ids.

Growing multi-turn conversations (system, tools, tool calls and results, reasoning, control-token spellings in text), thinking on and
off, a budget small enough to evict: every request's ids equal ``deepseek_v41_encoding_1214.tokenize_prompt``'s, and the history's spans
are served from the cache. With the 1214 checkpoint tokenizer when DSV41_CKPT points at it, else a character-level stand-in."""

import os
import random

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

from vllm_tt_plugin import deepseek_v41_encoding_1214 as enc
from vllm_tt_plugin import deepseek_v41_literal_text as lt
from vllm_tt_plugin import srv292

from tests.test_deepseek_v41_literal_text import hf_tokenizer  # noqa: F401  (fixture)

WORDS = "alpha beta gamma delta 123 4567 89 </think> <｜User｜> x_y(z) {\"k\": [1, 2]} \n\n  tab\tend émoji 中文 ｜DSML｜".split(" ")


def _text(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def _conversation(rng, turns):
    msgs = [{"role": "system", "content": _text(rng, 300)}]
    for t in range(turns):
        msgs.append({"role": "user", "content": _text(rng, rng.randint(20, 400))})
        if t % 3 == 1:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning": _text(rng, 40),
                    "tool_calls": [{"id": f"c{t}", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"c{t}", "content": _text(rng, rng.randint(100, 600))})
        else:
            msgs.append({"role": "assistant", "content": _text(rng, rng.randint(20, 300)), "reasoning": _text(rng, 30)})
    msgs.append({"role": "user", "content": _text(rng, 50)})
    return msgs


TOOLS = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]


def _tokenizer(hf_tokenizer):  # noqa: F811
    ck = os.environ.get("DSV41_CKPT")
    if ck and os.path.exists(os.path.join(ck, "tokenizer.json")):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(ck)
    return hf_tokenizer


@pytest.mark.parametrize("thinking", [False, True])
def test_cached_ids_equal_reference(hf_tokenizer, monkeypatch, thinking):  # noqa: F811
    tok = _tokenizer(hf_tokenizer)
    monkeypatch.setenv("DSV41_SRV292_TOKCACHE_MB", "1")  # (small: evictions happen)
    srv292._CACHES.clear()
    rng = random.Random(7 + int(thinking))
    for session in range(3):
        full = _conversation(rng, 12)
        for k in range(3, len(full) + 1, 2):  # the session grows turn by turn, as a multi-turn client resends it
            msgs = full[:k] if full[k - 1]["role"] != "assistant" else full[: k - 1]
            prompt = lt.encode_prompt(msgs, TOOLS, thinking=thinking, reasoning_effort="high", drop_thinking=True)
            ref = enc.tokenize_prompt(prompt, tok)
            got = srv292.tokenize_prompt_cached(prompt, tok)
            again = srv292.tokenize_prompt_cached(prompt, tok)
            assert got == ref and again == ref
    st = next(iter(srv292._CACHES.values()))[1].stats
    assert st["hit"] > st["miss"] > 0
    assert next(iter(srv292._CACHES.values()))[1].used <= 1 << 20


def test_flag_routes_apply_chat_template(hf_tokenizer, monkeypatch):  # noqa: F811
    from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer

    monkeypatch.setenv(lt.FLAG, "1")
    literal = lt.wrap_get_tokenizer(get_deepseek_v41_tokenizer)(hf_tokenizer)
    msgs = _conversation(random.Random(3), 6)
    monkeypatch.setenv(srv292.TOKCACHE_FLAG, "0")
    off = literal.apply_chat_template(msgs, tools=TOOLS, thinking=False)
    srv292._CACHES.clear()
    monkeypatch.setenv(srv292.TOKCACHE_FLAG, "1")
    on1 = literal.apply_chat_template(msgs, tools=TOOLS, thinking=False)
    on2 = literal.apply_chat_template(msgs, tools=TOOLS, thinking=False)
    assert off == on1 == on2
    assert sum(c.stats["hit"] for _, c in srv292._CACHES.values()) > 0
