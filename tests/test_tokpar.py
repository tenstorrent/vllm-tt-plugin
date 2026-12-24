# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""DSV41_PH_TOKPAR: the safe-cut split gives the stock ids, call for call, or takes the stock path.

Needs the 1214 checkpoint tokenizer (DSV41_CKPT); DSV41_TOKPAR_CORPUS (a natural-text file) adds the customer-size prompts. The
split is forced onto short texts (DSV41_PH_TOKPAR_MIN 1) with a small step (cuts every few characters), so every safe cut of every
text is exercised. Zero mismatches at any scale is the pass condition."""

import json
import os
import random

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package

from vllm_tt_plugin import tokpar

CK = os.environ.get("DSV41_CKPT")
pytestmark = pytest.mark.skipif(not (CK and os.path.exists(os.path.join(CK, "tokenizer.json"))), reason="needs DSV41_CKPT")

UNI = (
    "  　​  \x1c\x1d\x1e\x1f\x85\x0b\x0c\t\r ́̈‍﻿"
    "é中文日本語カタカナ한국어Ελληνικάрусский😀🚀①½٣१"
)
WORDS = (
    "alpha beta 123 4567 89 3.14 x_y(z) {\"k\": [1, 2]} def f(): return None; // # -- ** "
    "</think> <think> <｜User｜> <｜Assistant｜> <｜end▁of▁sentence｜> <｜begin▁of▁sentence｜> ｜DSML｜ <｜tool▁calls▁begin｜>"
).split(" ")
SEPS = ["\n", "\n\n", "\r\n", "\r\n\r\n", " \n", "\n ", "\n\t", ".\n", ":\n\n", "\n\n\n", " ", "", "\n" + " ", "\n　", "\n "]


def _rand_text(rng, n):
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.55:
            out.append(rng.choice(WORDS))
        elif r < 0.8:
            out.append("".join(rng.choice(UNI) for _ in range(rng.randint(1, 4))))
        else:
            out.append(rng.choice([json.dumps({"a": rng.randint(0, 99999), "b": [rng.random()], "c": "x\ny"}, indent=rng.choice([None, 2])),
                                   "def g(x):\r\n    return x * 2\r\n", "| a | b |\n|---|---|\n| 1 | 2 |", "```python\nprint(1)\n```"]))
        out.append(rng.choice(SEPS))
    return "".join(out)


@pytest.fixture(scope="module")
def tok():
    # the served object (DeepseekV41Tokenizer.from_pretrained with the plugin's literal-text wrapper, DSV41_PARSER_LITERAL_TEXT=1 in the
    # catalog), built without patching the factory for the other test files
    from transformers import TokenizersBackend
    from vllm.tokenizers.hf import get_cached_tokenizer

    from vllm_tt_plugin import deepseek_v41_literal_text as lt

    base = TokenizersBackend.from_pretrained(CK)
    t = get_cached_tokenizer(lt.wrap_tokenizer(lt._upstream_factory()(base), base))
    assert "LiteralTextTokenizer" in "".join(c.__qualname__ for c in type(t).__mro__)
    return t


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(tokpar.FLAG, "1")
    monkeypatch.setenv("DSV41_PH_TOKPAR_MIN", "1")
    monkeypatch.delenv(tokpar.SWITCH, raising=False)
    monkeypatch.delenv(tokpar.VERIFY_SWITCH, raising=False)
    tokpar._CACHE = None


SCALE = int(os.environ.get("DSV41_TOKPAR_SCALE", "1"))  # (x texts per test; the gate run uses 20)


def _texts(seed, count, lo, hi):
    rng = random.Random(seed)
    return [_rand_text(rng, rng.randint(lo, hi)) for _ in range(count * SCALE)]


def test_structure_accepted(tok):
    plan = tokpar._plan(tok.backend_tokenizer)
    assert plan.reason is None and plan.enc is not None


def test_safe_cut_matches_regex_whitespace():
    # every character the pre-tokenizer's \s can match (Unicode White_Space) or Python calls a space is never a safe cut start
    ws = [chr(c) for c in range(0x110000) if chr(c).isspace()] + ["​", "﻿", "⁠"]
    for ch in ws:
        assert not tokpar.safe_cut("a\n" + ch, 2), repr(ch)
    assert tokpar.safe_cut("a\nb", 2) and tokpar.safe_cut("a\ń", 2) and tokpar.safe_cut("a\n1", 2) and tokpar.safe_cut("a\n<", 2)


@pytest.mark.parametrize("step", [1, 7, 64, 8192])
def test_split_equals_stock_random(tok, on, monkeypatch, step):
    monkeypatch.setenv("DSV41_PH_TOKPAR_STEP", str(step))
    stock_backend = tokpar._plan(tok.backend_tokenizer).enc
    bad = split = 0
    texts = _texts(100 + step, 400, 1, 400) if step < 64 else _texts(100 + step, 40, 2000, 8000) if step == 8192 else _texts(100 + step, 200, 1, 400)
    for t in texts:
        got = tokpar.encode_ids(tok.backend_tokenizer, t)
        ref = stock_backend.encode(t, add_special_tokens=False).ids
        split += got is not None
        bad += got is not None and got != ref
    print(f"step {step}: {len(texts)} texts, {split} split, {bad} mismatches")
    assert bad == 0 and split > len(texts) // 2


@pytest.mark.parametrize("kw", [dict(truncation=True, max_length=1048577, add_special_tokens=True), dict(add_special_tokens=False), {},
                                dict(truncation=False, add_special_tokens=True)])
def test_call_equals_stock_call(tok, on, monkeypatch, kw):
    monkeypatch.setenv("DSV41_PH_TOKPAR_STEP", "32")
    s0 = tokpar.STATS["split"]
    texts = _texts(7, 150, 1, 600) + ["", "a", "\n", "\n\n", "x\ny"]
    for t in texts:
        monkeypatch.setenv(tokpar.FLAG, "1")
        got = tok(t, **kw)
        monkeypatch.setenv(tokpar.FLAG, "0")
        ref = tok(t, **kw)
        assert dict(got) == dict(ref)
    assert tokpar.STATS["split"] - s0 > len(texts) // 2


def test_fallbacks(tok, on, monkeypatch):
    monkeypatch.setenv("DSV41_PH_TOKPAR_STEP", "8")
    t = _texts(9, 1, 300, 300)[0]
    before = dict(tokpar._STOCK_WHY)
    ref = tok.backend_tokenizer.encode(t, add_special_tokens=False).ids
    assert len(ref) > 40
    out = tok(t, truncation=True, max_length=40, add_special_tokens=True)  # truncation that cuts: stock
    assert out["input_ids"] == ref[:40]
    out = tok(t, return_offsets_mapping=True)  # offsets: stock
    assert "offset_mapping" in out
    assert tokpar.call_ids(tok.backend_tokenizer, t + "<｜deepseek_image｜>", (), {}) is None
    monkeypatch.setenv("DSV41_PH_TOKPAR_MIN", "100000")
    assert tokpar.call_ids(tok.backend_tokenizer, t, (), {}) is None
    monkeypatch.setenv("DSV41_PH_TOKPAR_MIN", "1")
    assert tokpar.call_ids(tok.backend_tokenizer, "no line break at all " * 50, (), {}) is None
    for why in ("truncation would cut", "arguments", "image placeholder", "short", "no safe cut"):
        assert tokpar._STOCK_WHY.get(why, 0) > before.get(why, 0), why


def test_cache_reuse_and_budget(tok, on, monkeypatch):
    monkeypatch.setenv("DSV41_PH_TOKPAR_STEP", "256")
    monkeypatch.setenv("DSV41_PH_TOKPAR_MB", "1")
    base = _texts(11, 1, 3000, 3000)[0]
    enc = tokpar._plan(tok.backend_tokenizer).enc
    for k in range(30):
        t = base + "\n\n" + _texts(200 + k, 1, 50, 300)[0]
        h0 = tokpar.STATS["piece_hits"]
        assert tokpar.encode_ids(tok.backend_tokenizer, t) == enc.encode(t, add_special_tokens=False).ids
        if k:
            assert tokpar.STATS["piece_hits"] > h0
    assert tokpar._CACHE.used <= 1 << 20


def test_chat_spans_equal_reference(tok, on, monkeypatch):
    from vllm_tt_plugin import deepseek_v41_encoding_1214 as enc
    from vllm_tt_plugin import deepseek_v41_literal_text as lt
    from vllm_tt_plugin import srv292

    monkeypatch.setenv("DSV41_PH_TOKPAR_STEP", "64")
    srv292._CACHES.clear()
    rng = random.Random(5)
    for session in range(4):
        msgs = [{"role": "system", "content": _rand_text(rng, 300)}]
        for turn in range(6):
            msgs.append({"role": "user", "content": _rand_text(rng, rng.randint(10, 800))})
            prompt = lt.encode_prompt(msgs, None, thinking=bool(turn % 2), reasoning_effort="high", drop_thinking=True)
            assert srv292.tokenize_prompt_cached(prompt, tok) == enc.tokenize_prompt(prompt, tok)
            msgs.append({"role": "assistant", "content": _rand_text(rng, 100), "reasoning": _rand_text(rng, 20)})


def test_customer_prompts(tok, on, monkeypatch):
    path = os.environ.get("DSV41_TOKPAR_CORPUS")
    if not path:
        pytest.skip("DSV41_TOKPAR_CORPUS")
    monkeypatch.setenv("DSV41_PH_TOKPAR_MIN", "16384")
    monkeypatch.delenv("DSV41_PH_TOKPAR_STEP", raising=False)
    plain = tok.backend_tokenizer
    ids = plain.encode(open(path, encoding="utf-8", errors="replace").read(), add_special_tokens=False).ids
    rng = random.Random(3)
    for rep in range(12):
        start = rng.randrange(0, len(ids) - 140000)
        prefix = tok.decode(ids[start:start + 126976])
        for k in range(3):
            s = rng.randrange(0, len(ids) - 5000)
            t = prefix + rng.choice(["\n\n", "\n", "", " ", ".\n\n"]) + tok.decode(ids[s:s + 4096])
            monkeypatch.setenv(tokpar.FLAG, "1")
            got = tok(t, truncation=True, max_length=1048577, add_special_tokens=True)
            monkeypatch.setenv(tokpar.FLAG, "0")
            ref = tok(t, truncation=True, max_length=1048577, add_special_tokens=True)
            assert dict(got) == dict(ref)


def test_switch_files_and_verify(tok, on, monkeypatch, tmp_path):
    sw, vs = tmp_path / "tp", tmp_path / "tv"
    monkeypatch.setenv(tokpar.SWITCH, str(sw))
    monkeypatch.setenv(tokpar.VERIFY_SWITCH, str(vs))
    monkeypatch.setenv("DSV41_PH_TOKPAR_STEP", "16")
    tokpar._SW.clear()
    sw.write_bytes(b"0")
    assert not tokpar.enabled()
    tokpar._SW.clear()
    sw.write_bytes(b"1")
    vs.write_bytes(b"1")
    assert tokpar.enabled() and tokpar.verify_on()
    t = _texts(13, 1, 200, 200)[0]
    ref = tok.backend_tokenizer.encode(t, add_special_tokens=False).ids
    assert tokpar.encode_ids(tok.backend_tokenizer, t) == ref
    # a corrupted cache entry: VERIFY returns the stock ids and counts the mismatch
    piece = next(iter(tokpar._CACHE.d))
    tokpar._CACHE.d[piece] = (1,) + tuple(tokpar._CACHE.d[piece])
    m0 = tokpar.STATS["verify_mismatch"]
    assert tokpar.encode_ids(tok.backend_tokenizer, t) == ref
    assert tokpar.STATS["verify_mismatch"] == m0 + 1
