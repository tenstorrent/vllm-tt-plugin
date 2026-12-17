# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""VLLM_DETOK_PRIME_TAIL and VLLM_HARM_CACHE stay off by default; the detokenizer
patch trims only the priming ids, inside vllm.v1.engine.detokenizer only."""

import sys
import types

import pytest

from vllm_tt_plugin import detok_tail, harm_cache


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_DETOK_PRIME_TAIL", raising=False)
    monkeypatch.delenv("VLLM_HARM_CACHE", raising=False)
    assert detok_tail.apply() is False
    assert harm_cache.apply() is False
    monkeypatch.setenv("VLLM_DETOK_PRIME_TAIL", "0")
    monkeypatch.setenv("VLLM_HARM_CACHE", "0")
    assert detok_tail.apply() is False
    assert harm_cache.apply() is False


def _fake_detokenizer_module(monkeypatch, decode_stream):
    """A stand-in vllm.v1.engine.detokenizer: its tokenizers name, and a
    FastIncrementalDetokenizer that primes a stream the way vLLM's does."""
    real = types.SimpleNamespace(
        decoders=types.SimpleNamespace(DecodeStream=decode_stream),
        other="kept",
    )
    det = types.ModuleType("vllm.v1.engine.detokenizer")
    det.tokenizers = real

    class FastIncrementalDetokenizer:
        def __init__(self, tokenizer, prompt_ids, skip_special_tokens=False):
            self.tokenizer = tokenizer._tokenizer
            self.stream = det.tokenizers.decoders.DecodeStream(
                ids=prompt_ids, skip_special_tokens=skip_special_tokens
            )

        def decode_next(self, tid):
            return self.stream.step(self.tokenizer, tid) or ""

    det.FastIncrementalDetokenizer = FastIncrementalDetokenizer
    for name in ("vllm", "vllm.v1", "vllm.v1.engine"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.detokenizer", det)
    monkeypatch.setattr(
        sys.modules["vllm.v1.engine"], "detokenizer", det, raising=False
    )
    return real, det


def _byte_level_decoder():
    return pytest.importorskip("tokenizers").decoders.ByteLevel()


class _CleanTok:
    """Every id decodes to one clean character (a ByteLevel decoder)."""

    def __init__(self):
        self.decoder = _byte_level_decoder()

    def decode(self, ids, skip_special_tokens=False):
        return "x" * len(ids)


def test_detok_tail_trims_priming_ids(monkeypatch):
    seen = []

    def decode_stream(*args, **kwargs):
        seen.append(kwargs.get("ids"))
        return "stream"

    real, det = _fake_detokenizer_module(monkeypatch, decode_stream)
    monkeypatch.setenv("VLLM_DETOK_PRIME_TAIL", "4")

    assert detok_tail.apply() is True
    assert det.tokenizers is not real and det.tokenizers.other == "kept"
    wrapper = types.SimpleNamespace(_tokenizer=_CleanTok())
    det.FastIncrementalDetokenizer(wrapper, list(range(10)))
    det.FastIncrementalDetokenizer(wrapper, [1, 2])
    # no tokenizer at hand (a stream built outside the detokenizer): full priming
    det.tokenizers.decoders.DecodeStream(ids=list(range(10)))
    det.tokenizers.decoders.DecodeStream(skip_special_tokens=False)
    assert seen == [[6, 7, 8, 9], [1, 2], list(range(10)), None]
    assert real.decoders.DecodeStream is decode_stream  # the real module is untouched
    assert detok_tail.apply() is True  # idempotent


def _byte_level_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.BPE())
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    # bytes only (no merges): every non-ASCII character spans several ids
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=258,
        special_tokens=["<|start|>", "<|end|>"],
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(["ab"], trainer)
    return tok


def _stream_text(det, tok, prompt, output, skip):
    d = det.FastIncrementalDetokenizer(
        types.SimpleNamespace(_tokenizer=tok), prompt, skip_special_tokens=skip
    )
    return "".join(d.decode_next(t) for t in output)


@pytest.mark.parametrize("skip", [False, True])
def test_detok_tail_output_matches_full_priming(monkeypatch, skip):
    tokenizers = pytest.importorskip("tokenizers")
    tok = _byte_level_tokenizer()
    real_stream = tokenizers.decoders.DecodeStream
    _, det = _fake_detokenizer_module(monkeypatch, real_stream)
    monkeypatch.setenv("VLLM_DETOK_PRIME_TAIL", "1")
    assert detok_tail.apply() is True
    special = [tok.token_to_id("<|start|>"), tok.token_to_id("<|end|>")]

    def full(prompt, output):
        stream = real_stream(ids=prompt, skip_special_tokens=skip)
        return "".join(stream.step(tok, t) or "" for t in output)

    # the reported case: a prompt ending in a two-byte character, then "!"
    e = tok.encode("caf\u00e9").ids
    bang = tok.encode("!").ids
    cases = [(e, bang), (e + special, bang), (special * 3, bang)]
    # every prompt split point of a mixed string, emoji and CJK included
    text = tok.encode("r\u00e9sum\u00e9 \u4f60\u597d \U0001f600 na\u00efve!").ids
    cases += [(text[:k] + special[: k % 3], text[k:]) for k in range(1, len(text))]
    for prompt, output in cases:
        assert _stream_text(det, tok, prompt, output, skip) == full(prompt, output), (
            prompt,
            output,
        )


def test_detok_tail_full_priming_for_a_composed_decoder(monkeypatch):
    """A decoder that rewrites across ids (here Fuse + Replace "xab" -> "xaY")
    is not tail-safe: the stream keeps every prompt id, so "b" after "x a"
    emits "Y" as with full priming (a tail "a" would emit "b")."""
    tokenizers = pytest.importorskip("tokenizers")
    tok = _byte_level_tokenizer()
    tok.decoder = tokenizers.decoders.Sequence(
        [tokenizers.decoders.Fuse(), tokenizers.decoders.Replace("xab", "xaY")]
    )
    tok.add_tokens(["x", "a", "b"])
    real_stream = tokenizers.decoders.DecodeStream
    _, det = _fake_detokenizer_module(monkeypatch, real_stream)
    monkeypatch.setenv("VLLM_DETOK_PRIME_TAIL", "1")
    assert detok_tail.apply() is True
    x, a, b = (tok.token_to_id(c) for c in "xab")
    assert not detok_tail.tail_safe(tok)
    assert detok_tail.prime_ids(tok, [x, a], 1) == [x, a]
    full = real_stream(ids=[x, a], skip_special_tokens=False).step(tok, b)
    assert _stream_text(det, tok, [x, a], [b], False) == full == "Y"


def test_prime_ids_grows_to_a_clean_start():
    tok = types.SimpleNamespace(
        decoder=_byte_level_decoder(),
        decode=lambda ids, skip_special_tokens=False: "".join(
            "\ufffd" if i < 0 else "" if i == 0 else "a" for i in ids
        ),
    )
    # a partial character (-1) at the tail start, then an all-special (0) tail
    assert detok_tail.prime_ids(tok, [5, -1, 5], 2) == [5, -1, 5]
    assert detok_tail.prime_ids(tok, [5, 5, 0, 0], 2) == [5, 0, 0]
    assert detok_tail.prime_ids(tok, [-1] * 100, 2) == [-1] * 100  # falls back to full
    assert detok_tail.prime_ids(None, [1, 2, 3], 1) == [1, 2, 3]


def test_harm_cache_stock_render_for_a_later_system_message(monkeypatch):
    calls = []
    Role = types.SimpleNamespace(
        SYSTEM="system", DEVELOPER="developer", USER="user", ASSISTANT="assistant"
    )

    def msg(role, text):
        return types.SimpleNamespace(
            author=types.SimpleNamespace(role=role), to_json=lambda: role + text
        )

    class Encoding:
        def render_conversation(self, conv, config=None):
            return [1]

        def render(self, m):
            return [2] * (1000 if m.to_json().startswith("userbig") else 1)

        def render_conversation_for_completion(self, conv, role, config=None):
            return [3]

    def stock(messages):
        calls.append(len(messages))
        return [9]

    hu = types.ModuleType("vllm.entrypoints.openai.parser.harmony_utils")
    hu.render_for_completion = stock
    hu.get_encoding = Encoding
    hu.RenderConversationConfig = lambda **kw: None
    hu._use_legacy_tool_call_headers = lambda ids: ids
    hu.Role = Role
    hu.Conversation = types.SimpleNamespace(from_messages=lambda ms: ms)
    hu.auto_drop_analysis_messages = lambda ms: ms
    monkeypatch.setitem(sys.modules, harm_cache._HU, hu)
    for name in harm_cache._BY_NAME:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setenv("VLLM_HARM_CACHE", "1")
    assert harm_cache.apply() is True

    leading = [msg("system", "s"), msg("developer", "d"), msg("user", "u")]
    assert hu.render_for_completion(leading) == [1, 2, 3]
    assert calls == []
    later = leading + [msg("system", "late")]
    assert hu.render_for_completion(later) == [9]
    assert calls == [4]
    assert hu.render_for_completion.stats["stock"] == 1

    # the LRU budget counts the token arrays (4 bytes a token), not only the keys
    monkeypatch.setattr(harm_cache, "_MAX_BYTES", 10000)
    for i in range(20):
        ids = hu.render_for_completion([msg("user", f"big{i}")])
        assert ids == [2] * 1000 + [3]
        assert hu.render_for_completion.cache_bytes() <= 10000
