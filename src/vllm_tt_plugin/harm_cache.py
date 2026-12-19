# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

"""Cache the Harmony render of a chat conversation piece by piece.

vLLM's ``harmony_utils.render_for_completion`` renders the whole conversation on
every request, on the API server thread. On multi-turn traffic each request
repeats the earlier turns, so the render grows with the history (several ms per
request at long histories, in TTFT). With ``TT_HARM_CACHE=1`` the
conversation renders as its leading system / developer messages together, then
each later message on its own, then the completion header; each piece (with
vLLM's legacy tool-call header rewrite, which never crosses a message) is cached
by the message JSON (LRU, at most 256 MiB of keys and token arrays), so a
request re-renders only its new messages. The cache is shared by every request
of the API server process and keeps each cached message's text (in its key)
until LRU eviction or process exit. A request with a ``cache_salt`` uses the
stock render and neither reads nor fills the cache, so it shares no rendered
prefix with requests under another salt or none. A system
or developer message after the leading ones renders with conversation-wide
context (for example whether the conversation has function tools), so a request
with one falls back to the stock render. The result is token-identical to the
one-shot render; ``TT_HARM_CACHE=2`` checks that on
every request (renders both, serves the stock one, logs mismatches). Unset or 0
keeps vLLM's behaviour; ``file:PATH`` reads the mode from a file per request.

The patch replaces ``render_for_completion`` in ``harmony_utils`` and in
``vllm.renderers.online_renderer``, which imports it by name. It wraps the two
``OnlineRenderer`` methods that render Harmony prompts for chat and Responses
requests and see the request's salt; if either is missing, the cache stays off.
Other importers by name (``vllm.entrypoints.openai.responses.context``) keep
the stock render, since the patch cannot see their salt.
"""

import array
import collections
import contextvars
import functools
import importlib
import logging
import os
from collections.abc import Callable, Sequence
from typing import Any

_ENV = "TT_HARM_CACHE"
_HU = "vllm.entrypoints.openai.parser.harmony_utils"
_BY_NAME = ("vllm.renderers.online_renderer",)
# the renderer methods that see a request's cache_salt
_RENDERER = ("vllm.renderers.online_renderer", "OnlineRenderer")
_SALT_METHODS = ("render_responses_harmony_messages", "_make_request_with_harmony")
_MAX_BYTES = 256 << 20  # key + token bytes kept (LRU)
_MAX_ENTRIES = 4096
# True while a renderer method renders a request that has a cache_salt
_salted: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "tt_harm_cache_salted", default=False
)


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


def _request_salt(method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """The ``cache_salt`` of the request a renderer method renders.

    Parameters
    ----------
    method : str
        One of ``_SALT_METHODS``.
    args : tuple
        Positional arguments after ``self``.
    kwargs : dict
        Keyword arguments.

    Returns
    -------
    Any
        The salt, or None for an unsalted request.
    """
    if method == "render_responses_harmony_messages":
        return kwargs.get("cache_salt")
    request = args[0] if args else kwargs.get("request")
    return getattr(request, "cache_salt", None)


def _salt_scope(method: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a renderer method so renders inside it know whether it is salted.

    Parameters
    ----------
    method : str
        The method's name, one of ``_SALT_METHODS``.
    fn : callable
        The stock method.

    Returns
    -------
    callable
        The method, setting ``_salted`` for the duration of the call.
    """

    @functools.wraps(fn)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        token = _salted.set(_request_salt(method, args, kwargs) is not None)
        try:
            return fn(self, *args, **kwargs)
        finally:
            _salted.reset(token)

    wrapped._tt_harm_cache = True
    return wrapped


def _wrap_renderer() -> str | None:
    """Wrap the salt-aware ``OnlineRenderer`` methods.

    Returns
    -------
    str or None
        None once both methods are wrapped, else why they cannot be.
    """
    module_name, class_name = _RENDERER
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except Exception as exc:
        return f"{module_name}.{class_name} unavailable: {exc}"
    missing = [m for m in _SALT_METHODS if not callable(getattr(cls, m, None))]
    if missing:
        return f"{class_name} has no {', '.join(missing)}"
    for m in _SALT_METHODS:
        fn = getattr(cls, m)
        if not getattr(fn, "_tt_harm_cache", False):
            setattr(cls, m, _salt_scope(m, fn))
    return None


def apply(logger: logging.Logger | None = None) -> bool:
    """Install the per-message Harmony render cache when ``TT_HARM_CACHE`` asks.

    Parameters
    ----------
    logger : logging.Logger or None, optional
        Receives the install message, a warning when the cache cannot be
        installed, and mode-2 verification results.

    Returns
    -------
    bool
        True when the cache is installed (now or earlier), False when the
        setting is off or the salt-aware renderer methods are missing.
    """
    raw = os.environ.get(_ENV, "0") or "0"
    if not raw.startswith("file:") and _mode(raw) <= 0:
        return False
    hu = importlib.import_module(_HU)
    if getattr(hu.render_for_completion, "_tt_harm_cache", False):
        return True
    why = _wrap_renderer()
    if why is not None:
        if logger:
            logger.warning("%s not applied: %s", _ENV, why)
        return False
    stock = hu.render_for_completion
    cache: collections.OrderedDict[str, array.array] = collections.OrderedDict()
    chars = [0]
    stats = {
        "hit": 0,
        "miss": 0,
        "stock": 0,
        "salted": 0,
        "verify_ok": 0,
        "verify_bad": 0,
    }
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
        if _salted.get():
            stats["salted"] += 1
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
