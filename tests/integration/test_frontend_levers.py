# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""TT_DETOK_PRIME_TAIL and TT_HARM_CACHE installed into vLLM modules.

These tests replace or patch process-global vLLM modules, so they live in the
integration suite. The Harmony test renders real messages with vLLM's stock
``render_for_completion`` and with the cache, cold and warm.
"""

import sys
import types
from typing import Any

import pytest

from vllm_tt_plugin import detok_tail, harm_cache


def _fake_detokenizer_module(
    monkeypatch: pytest.MonkeyPatch, decode_stream: Any
) -> tuple[Any, types.ModuleType]:
    """A stand-in vllm.v1.engine.detokenizer: its tokenizers name, and a
    FastIncrementalDetokenizer that primes a stream the way vLLM's does."""
    real = types.SimpleNamespace(
        decoders=types.SimpleNamespace(DecodeStream=decode_stream),
        other="kept",
    )
    det = types.ModuleType("vllm.v1.engine.detokenizer")
    det.tokenizers = real

    class FastIncrementalDetokenizer:
        def __init__(
            self,
            tokenizer: Any,
            prompt_ids: list[int],
            skip_special_tokens: bool = False,
        ) -> None:
            self.tokenizer = tokenizer._tokenizer
            self.stream = det.tokenizers.decoders.DecodeStream(
                ids=prompt_ids, skip_special_tokens=skip_special_tokens
            )

        def decode_next(self, tid: int) -> str:
            return self.stream.step(self.tokenizer, tid) or ""

    det.FastIncrementalDetokenizer = FastIncrementalDetokenizer
    for name in ("vllm", "vllm.v1", "vllm.v1.engine"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.detokenizer", det)
    monkeypatch.setattr(
        sys.modules["vllm.v1.engine"], "detokenizer", det, raising=False
    )
    return real, det


def _byte_level_decoder() -> Any:
    """A real ByteLevel decoder (skips without ``tokenizers``)."""
    return pytest.importorskip("tokenizers").decoders.ByteLevel()


class _CleanTok:
    """Every id decodes to one clean character (a ByteLevel decoder)."""

    def __init__(self) -> None:
        self.decoder = _byte_level_decoder()

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "x" * len(ids)


@pytest.mark.parametrize(
    ("module", "name", "value"),
    [
        (detok_tail, "TT_DETOK_PRIME_TAIL", "64"),
        (harm_cache, "TT_HARM_CACHE", "1"),
    ],
    ids=["detok_tail", "harm_cache"],
)
def test_setting_passes_strict_vllm_environ_validation(
    monkeypatch: pytest.MonkeyPatch, module: types.ModuleType, name: str, value: str
) -> None:
    """Each setting alone passes ``--fail-on-environ-validation``.

    vLLM rejects unknown names with its reserved ``VLLM_`` prefix when
    ``EngineArgs.create_engine_config`` calls ``validate_environ`` with
    ``hard_fail=True``.
    """
    from vllm_tt_plugin.platform import TTPlatform

    assert name == module._ENV
    monkeypatch.setenv(module._ENV, value)
    TTPlatform.validate_environ(hard_fail=True)


def test_detok_tail_trims_priming_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """The patch trims priming ids inside vLLM's detokenizer module only."""
    seen = []

    def decode_stream(*args: Any, **kwargs: Any) -> str:
        seen.append(kwargs.get("ids"))
        return "stream"

    real, det = _fake_detokenizer_module(monkeypatch, decode_stream)
    monkeypatch.setenv("TT_DETOK_PRIME_TAIL", "4")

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


def _byte_level_tokenizer() -> Any:
    """A bytes-only ByteLevel BPE tokenizer with two special tokens."""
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


def _stream_text(
    det: types.ModuleType, tok: Any, prompt: list[int], output: list[int], skip: bool
) -> str:
    """Text the patched detokenizer streams for ``output`` after ``prompt``."""
    d = det.FastIncrementalDetokenizer(
        types.SimpleNamespace(_tokenizer=tok), prompt, skip_special_tokens=skip
    )
    return "".join(d.decode_next(t) for t in output)


@pytest.mark.parametrize("skip", [False, True])
def test_detok_tail_output_matches_full_priming(
    monkeypatch: pytest.MonkeyPatch, skip: bool
) -> None:
    """Streamed text equals full priming at every prompt split point."""
    tokenizers = pytest.importorskip("tokenizers")
    tok = _byte_level_tokenizer()
    real_stream = tokenizers.decoders.DecodeStream
    _, det = _fake_detokenizer_module(monkeypatch, real_stream)
    monkeypatch.setenv("TT_DETOK_PRIME_TAIL", "1")
    assert detok_tail.apply() is True
    special = [tok.token_to_id("<|start|>"), tok.token_to_id("<|end|>")]

    def full(prompt: list[int], output: list[int]) -> str:
        """Text a fully primed stream emits."""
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


def test_detok_tail_full_priming_for_a_composed_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    monkeypatch.setenv("TT_DETOK_PRIME_TAIL", "1")
    assert detok_tail.apply() is True
    x, a, b = (tok.token_to_id(c) for c in "xab")
    assert not detok_tail.tail_safe(tok)
    assert detok_tail.prime_ids(tok, [x, a], 1) == [x, a]
    full = real_stream(ids=[x, a], skip_special_tokens=False).step(tok, b)
    assert _stream_text(det, tok, [x, a], [b], False) == full == "Y"


def test_harm_cache_stock_render_for_a_later_system_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later system message falls back to stock; the LRU counts token bytes.

    The cache also stays off when vLLM lacks the renderer methods that see a
    request's ``cache_salt``.
    """
    calls = []
    Role = types.SimpleNamespace(
        SYSTEM="system", DEVELOPER="developer", USER="user", ASSISTANT="assistant"
    )

    def msg(role: str, text: str) -> Any:
        return types.SimpleNamespace(
            author=types.SimpleNamespace(role=role), to_json=lambda: role + text
        )

    class Encoding:
        def render_conversation(self, conv: Any, config: Any = None) -> list[int]:
            return [1]

        def render(self, m: Any) -> list[int]:
            return [2] * (1000 if m.to_json().startswith("userbig") else 1)

        def render_conversation_for_completion(
            self, conv: Any, role: Any, config: Any = None
        ) -> list[int]:
            return [3]

    def stock(messages: list[Any]) -> list[int]:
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
    renderer = types.ModuleType(harm_cache._RENDERER[0])
    monkeypatch.setitem(sys.modules, harm_cache._RENDERER[0], renderer)
    monkeypatch.setenv("TT_HARM_CACHE", "1")
    # without the salt-aware renderer methods the cache stays off
    assert harm_cache.apply() is False
    renderer.OnlineRenderer = type(
        "OnlineRenderer",
        (),
        {m: lambda self, *a, **k: None for m in harm_cache._SALT_METHODS},
    )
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


def _harmony_turns() -> list[list[Any]]:
    """Three growing turns of one real Harmony conversation: function tools, a
    tool call and its result, and analysis messages that vLLM drops once a
    later final answer exists."""
    oh = pytest.importorskip("openai_harmony")
    Message, Role = oh.Message, oh.Role

    def assistant(text: str, channel: str) -> Any:
        """An assistant message on ``channel``."""
        return Message.from_role_and_content(Role.ASSISTANT, text).with_channel(channel)

    tool = oh.ToolDescription.new(
        "get_weather",
        "Current weather for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    turn1 = [
        Message.from_role_and_content(
            Role.SYSTEM,
            oh.SystemContent.new().with_reasoning_effort(oh.ReasoningEffort.LOW),
        ),
        Message.from_role_and_content(
            Role.DEVELOPER,
            oh.DeveloperContent.new()
            .with_instructions("Answer briefly.")
            .with_function_tools([tool]),
        ),
        Message.from_role_and_content(Role.USER, "Weather in Paris?"),
        assistant("I should call the weather tool.", "analysis"),
        assistant('{"city": "Paris"}', "commentary")
        .with_recipient("functions.get_weather")
        .with_content_type("<|constrain|>json"),
        Message.from_author_and_content(
            oh.Author.new(Role.TOOL, "functions.get_weather"), '{"temp_c": 20}'
        )
        .with_channel("commentary")
        .with_recipient("assistant"),
    ]
    turn2 = turn1 + [
        assistant("The tool says 20 C.", "analysis"),
        assistant("It is 20 °C in Paris.", "final"),
        Message.from_role_and_content(Role.USER, "And in Tokyo? 東京"),
    ]
    turn3 = turn2 + [
        assistant("Call the tool again.", "analysis"),
        assistant("Tokyo is 25 °C.", "final"),
        Message.from_role_and_content(Role.USER, "Thanks!"),
    ]
    return [turn1, turn2, turn3]


def _real_harmony(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """vLLM's real ``harmony_utils``, with every patch target restored at exit.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the module functions and renderer methods that
        ``harm_cache.apply`` replaces.

    Returns
    -------
    types.ModuleType
        ``vllm.entrypoints.openai.parser.harmony_utils``. The test skips when
        the module or the Harmony vocabulary is unavailable.
    """
    import importlib

    hu = pytest.importorskip(harm_cache._HU)
    try:
        hu.get_encoding()
    except Exception as exc:  # the Harmony vocabulary needs a download
        pytest.skip(f"Harmony encoding unavailable: {exc}")
    for name in (harm_cache._HU, *harm_cache._BY_NAME):
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "render_for_completion"):
            monkeypatch.setattr(mod, "render_for_completion", mod.render_for_completion)
    module_name, class_name = harm_cache._RENDERER
    renderer = getattr(importlib.import_module(module_name), class_name)
    for method in harm_cache._SALT_METHODS:
        monkeypatch.setattr(renderer, method, getattr(renderer, method))
    return hu


def test_harm_cache_matches_stock_render_with_real_harmony(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached prompt tokens equal vLLM's stock render, cold and warm."""
    hu = _real_harmony(monkeypatch)
    stock = hu.render_for_completion
    turns = _harmony_turns()
    expected = [stock(list(t)) for t in turns]
    # the turns exercise analysis dropping and the legacy tool-call header
    assert len(hu.auto_drop_analysis_messages(turns[2])) < len(turns[2])

    monkeypatch.setenv("TT_HARM_CACHE", "1")
    assert harm_cache.apply() is True
    cached = hu.render_for_completion
    assert cached is not stock
    for _ in range(2):  # cold, then warm
        assert [cached(list(t)) for t in turns] == expected
    assert cached.stats["hit"] > 0 and cached.stats["stock"] == 0

    # a system message after the first user message uses the stock render
    oh = pytest.importorskip("openai_harmony")
    late = turns[1] + [
        oh.Message.from_role_and_content(oh.Role.SYSTEM, oh.SystemContent.new())
    ]
    assert cached(list(late)) == stock(list(late))
    assert cached.stats["stock"] == 1


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_harm_cache_bypassed_for_salted_requests(
    monkeypatch: pytest.MonkeyPatch, api: str
) -> None:
    """A request with ``cache_salt`` neither reads nor fills the shared cache.

    Two distinct salts and a repeat of the first render through vLLM's
    ``OnlineRenderer`` (chat and Responses). Each keeps its salt and the stock
    tokens, and the cache stays empty. Unsalted requests still use the cache.
    """
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.renderers.online_renderer import OnlineRenderer

    hu = _real_harmony(monkeypatch)
    oh = pytest.importorskip("openai_harmony")
    stub = types.SimpleNamespace(
        renderer=None,
        supports_browsing=False,
        supports_code_interpreter=False,
        reasoning_effort_map=None,
    )

    def render(salt: str | None) -> tuple[list[int], str | None]:
        """Prompt tokens and engine-input salt of one fixed conversation.

        Parameters
        ----------
        salt : str or None
            The request's ``cache_salt``.

        Returns
        -------
        tuple of (list of int, str or None)
            The rendered prompt token ids and the salt the engine input keeps.
        """
        if api == "chat":
            request = ChatCompletionRequest(
                model="m",
                messages=[
                    {"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": "Weather in Paris?"},
                ],
                cache_salt=salt,
            )
            _, (engine_input,) = OnlineRenderer._make_request_with_harmony(
                stub, request
            )
        else:
            messages = [
                oh.Message.from_role_and_content(
                    oh.Role.SYSTEM, oh.SystemContent.new()
                ),
                oh.Message.from_role_and_content(
                    oh.Role.DEVELOPER,
                    oh.DeveloperContent.new().with_instructions("Answer briefly."),
                ),
                oh.Message.from_role_and_content(oh.Role.USER, "Weather in Paris?"),
            ]
            engine_input = OnlineRenderer.render_responses_harmony_messages(
                stub, messages, cache_salt=salt
            )
        return list(engine_input["prompt_token_ids"]), engine_input.get("cache_salt")

    expected, _ = render(None)
    monkeypatch.setenv("TT_HARM_CACHE", "1")
    assert harm_cache.apply() is True
    cached = hu.render_for_completion

    for salt in ("one", "two", "one"):
        assert render(salt) == (expected, salt)
    assert cached.stats["hit"] == 0 and cached.stats["miss"] == 0
    assert cached.cache_bytes() == 0
    assert cached.stats["salted"] == 3

    for _ in range(2):  # unsalted: cold, then warm
        assert render(None) == (expected, None)
    assert cached.stats["miss"] > 0 and cached.stats["hit"] > 0
    assert cached.stats["salted"] == 3
