# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

"""Cache the Harmony render of a chat conversation piece by piece.

vLLM's ``harmony_utils.render_for_completion`` renders the whole conversation on
every request, on the API server thread. On multi-turn traffic each request
repeats the earlier turns, so the render grows with the history (several ms per
request at long histories, in TTFT). With ``VLLM_HARM_CACHE=1`` the
conversation renders as its leading system / developer messages together, then
each later message on its own, then the completion header; each piece (with
vLLM's legacy tool-call header rewrite, which never crosses a message) is cached
by the message JSON (LRU, at most 256 MiB of keys and token arrays), so a
request re-renders only its new messages. A system
or developer message after the leading ones renders with conversation-wide
context (for example whether the conversation has function tools), so a request
with one falls back to the stock render. The result is token-identical to the
one-shot render; ``VLLM_HARM_CACHE=2`` checks that on
every request (renders both, serves the stock one, logs mismatches). Unset or 0
keeps vLLM's behaviour; ``file:PATH`` reads the mode from a file per request.

The patch replaces ``render_for_completion`` in ``harmony_utils`` and in the
modules that import it by name (``vllm.renderers.online_renderer`` and
``vllm.entrypoints.openai.responses.context``).
"""

import array
import collections
import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

_ENV = "VLLM_HARM_CACHE"
_HU = "vllm.entrypoints.openai.parser.harmony_utils"
_BY_NAME = (
    "vllm.renderers.online_renderer",
    "vllm.entrypoints.openai.responses.context",
)
_MAX_BYTES = 256 << 20  # key + token bytes kept (LRU)
_MAX_ENTRIES = 4096


def _cost(key: str, tokens: array.array) -> int:
    """Bytes an entry keeps: its key's characters plus its token array."""
    return len(key) + tokens.itemsize * len(tokens)


def _mode(raw: str) -> int:
    if raw.startswith("file:"):
        try:
            with open(raw[5:]) as f:
                return int(f.read().strip() or 0)
        except (OSError, ValueError):
            return 0
    try:
        return int(raw)
    except ValueError:
        return 0


def apply(logger: logging.Logger | None = None) -> bool:
    raw = os.environ.get(_ENV, "0") or "0"
    if not raw.startswith("file:") and _mode(raw) <= 0:
        return False
    import importlib

    hu = importlib.import_module(_HU)
    if getattr(hu.render_for_completion, "_tt_harm_cache", False):
        return True
    stock = hu.render_for_completion
    cache: collections.OrderedDict[str, array.array] = collections.OrderedDict()
    chars = [0]
    stats = {"hit": 0, "miss": 0, "stock": 0, "verify_ok": 0, "verify_bad": 0}
    preamble = (hu.Role.SYSTEM, hu.Role.DEVELOPER)

    def cacheable(messages: Sequence[Any]) -> bool:
        """Only leading system / developer messages: a later one renders with
        conversation-wide context (module doc)."""
        n = 0
        while n < len(messages) and messages[n].author.role in preamble:
            n += 1
        return all(m.author.role not in preamble for m in messages[n:])

    def get(key: str, make: Callable[[], Sequence[int]]) -> array.array:
        v = cache.get(key)
        if v is not None:
            cache.move_to_end(key)
            stats["hit"] += 1
            return v
        stats["miss"] += 1
        v = array.array("I", make())  # (4 bytes a token, counted in the budget)
        cache[key] = v
        chars[0] += _cost(key, v)
        while cache and (chars[0] > _MAX_BYTES or len(cache) > _MAX_ENTRIES):
            k, old = cache.popitem(last=False)
            chars[0] -= _cost(k, old)
        return v

    def render_cached(messages: Sequence[Any]) -> list[int]:
        encoding = hu.get_encoding()
        cfg = hu.RenderConversationConfig(auto_drop_analysis=False)
        legacy = hu._use_legacy_tool_call_headers
        n = 0
        while n < len(messages) and messages[n].author.role in (
            hu.Role.SYSTEM,
            hu.Role.DEVELOPER,
        ):
            n += 1
        out: list[int] = []
        if n:
            head = messages[:n]
            key = "H\x00" + "\x00".join(m.to_json() for m in head)
            out += get(
                key,
                lambda: legacy(
                    encoding.render_conversation(
                        hu.Conversation.from_messages(head), config=cfg
                    )
                ),
            )
        for m in messages[n:]:
            out += get("M\x00" + m.to_json(), lambda m=m: legacy(encoding.render(m)))
        out += get(
            "T\x00",
            lambda: legacy(
                encoding.render_conversation_for_completion(
                    hu.Conversation.from_messages([]), hu.Role.ASSISTANT, config=cfg
                )
            ),
        )
        return out

    def render_for_completion(messages: Sequence[Any]) -> list[int]:
        mode = _mode(raw)
        if not mode:
            return stock(messages)
        dropped = hu.auto_drop_analysis_messages(messages)
        if not cacheable(dropped):
            stats["stock"] += 1
            return stock(messages)
        ids = render_cached(dropped)
        if mode != 2:
            return ids
        ref = stock(messages)
        ok = ref == ids
        stats["verify_ok" if ok else "verify_bad"] += 1
        if logger and not ok:
            logger.warning(
                "%s verify mismatch (%d vs %d tokens); stats %s",
                _ENV,
                len(ids),
                len(ref),
                stats,
            )
        elif logger and sum(stats.values()) % 200 == 0:
            logger.info("%s stats %s", _ENV, stats)
        return ref

    render_for_completion._tt_harm_cache = True
    render_for_completion.stats = stats
    render_for_completion.cache_bytes = lambda: chars[0]
    hu.render_for_completion = render_for_completion
    patched = [_HU]
    for name in _BY_NAME:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:  # pragma: no cover - module absent in this vLLM
            if logger:
                logger.warning("%s: %s not patched: %s", _ENV, name, exc)
            continue
        if getattr(mod, "render_for_completion", None) is stock:
            mod.render_for_completion = render_for_completion
            patched.append(name)
    if logger:
        logger.info(
            "%s=%s: Harmony renders cached per message (%s)",
            _ENV,
            raw,
            ", ".join(patched),
        )
    return True
