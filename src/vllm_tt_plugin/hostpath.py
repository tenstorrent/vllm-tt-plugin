# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Host-path trims on the time to first token of a long prompt (rf-dram, rel11). Each one is off by default and has its own flag.

DSV41_HP_DETOK_TAIL=1: the streaming detokenizer starts from the prompt's last tokens instead of the whole prompt.
    vLLM's FastIncrementalDetokenizer builds ``DecodeStream(ids=<prompt>)``. Its first ``step`` decodes that whole prefix twice:
    ~38 ms for a 131k-token prompt, on the path to the first streamed token. The text that a step returns is
    ``decode(prefix + [t])[len(decode(prefix)):]``. Starting the stream at token ``s`` instead of 0 returns the same text when
    ``decode(P) == decode(P[:s]) + decode(P[s:])`` (and the same with the new tokens appended). For a ByteLevel decoder, each token maps
    to a fixed byte string, and the decoded text is the lossy UTF-8 decoding of the concatenated bytes. The split is then exact when the
    first byte that ``P[s:]`` contributes is not a UTF-8 continuation byte (0x80-0xBF): no character, and no replacement character, can
    span the cut. So ``s`` is the first position at or after ``len(P) - K`` whose token is a regular vocabulary token with such a first
    byte (an added or special token never starts the window). The stock stream is kept when the tokenizer's decoder is not ByteLevel,
    the prompt is short, there is no such position in the window, the prompt's text ends inside a character (the window decodes to a
    trailing U+FFFD: tokenizers 0.22's prefilled DecodeStream then returns the whole prompt text with the completing token, and the
    tail stream would return only the window's text), or any check fails.
    DSV41_HP_DETOK_TAIL_K: window size (default 32 tokens).
    DSV41_HP_DETOK_VERIFY=1 (diagnostics; read at boot: it installs the per-token wrappers, which are absent otherwise): each request also runs a stock detokenizer beside the tail one and compares the text after
    every update; a mismatch is counted and logged, and from then on that request returns the stock text. A line
    'DSV41_HP_DETOK_TAIL stats' every DSV41_HP_STATS_EVERY (100) requests gives requests / tail / fallbacks / verified / mismatches.

DSV41_HP_OWN_IDS=1: the API server's vocabulary range check (max / min over the prompt ids, ~6 ms for 131k) is skipped for the exact
    list its own tokenizer returned (identity match, prompts of DSV41_HP_OWN_IDS_MIN = 4096+ tokens); see _install_own_ids.

Live switch (served A/B in one boot): DSV41_HP_LIVE=<dir> installs every trim and reads each flag from the file <dir>/<FLAG> ('1' on,
anything else off; no file: the environment value) at each use.
"""

from __future__ import annotations

import os
import threading

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

_PATCHED_ATTR = "_dsv41_hostpath_patched"


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


_LIVE_DIR = os.environ.get("DSV41_HP_LIVE", "")
_LIVE_CACHE: dict[str, tuple[float, bool]] = {}


def _on(name: str) -> bool:
    """a flag's value now: the live file when DSV41_HP_LIVE is set and the file exists (re-read when its mtime changes), else the env"""
    if _LIVE_DIR:
        path = os.path.join(_LIVE_DIR, name)
        try:
            mt = os.stat(path).st_mtime
        except OSError:
            return _flag(name)
        c = _LIVE_CACHE.get(name)
        if c is None or c[0] != mt:
            try:
                with open(path) as f:
                    v = f.read().strip() == "1"
            except OSError:
                return _flag(name)
            _LIVE_CACHE[name] = c = (mt, v)
        return c[1]
    return _flag(name)


def _installed(name: str) -> bool:
    return bool(_LIVE_DIR) or _flag(name)


# ---------------------------------------------------------------------------------------------------------------------------------
# DSV41_HP_DETOK_TAIL
# ---------------------------------------------------------------------------------------------------------------------------------


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte <-> printable character table (the one tokenizers' ByteLevel uses)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_CHAR_BYTE = {c: b for b, c in _bytes_to_unicode().items()}


class _TailInfo:
    """Per backend tokenizer: whether the tail start is exact for it (ByteLevel decoder) and its added-token ids."""

    __slots__ = ("ok", "added")

    def __init__(self, backend):
        self.ok = False
        self.added = frozenset()
        try:
            dec = backend.decoder
            if dec is None or type(dec).__name__ != "ByteLevel":
                return
            self.added = frozenset(int(i) for i in backend.get_added_tokens_decoder())
            self.ok = True
        except Exception as e:  # (no tail start for this tokenizer)
            logger.warning("DSV41_HP_DETOK_TAIL: tokenizer check failed (%r); stock detokenizer", e)


_INFO: dict[int, _TailInfo] = {}
_INFO_LOCK = threading.Lock()


def _info(backend) -> _TailInfo:
    k = id(backend)
    inf = _INFO.get(k)
    if inf is None:
        with _INFO_LOCK:
            inf = _INFO.get(k)
            if inf is None:
                inf = _INFO[k] = _TailInfo(backend)
    return inf


def tail_start(backend, ids, k: int, skip_special_tokens: bool = False) -> int | None:
    """-> the first index s >= len(ids) - k at which a decode stream over ids[s:] streams the same text as over ids, or None."""
    n = len(ids)
    if n <= k:
        return None
    inf = _info(backend)
    if not inf.ok:
        return None
    for s in range(n - k, n):
        t = int(ids[s])
        if t in inf.added:
            continue
        tok = backend.id_to_token(t)
        if not tok:
            continue
        b = _CHAR_BYTE.get(tok[0])
        if b is None:  # (a vocabulary token outside the byte alphabet: not expected for ByteLevel; leave it)
            continue
        if not 0x80 <= b <= 0xBF:
            if backend.decode([int(x) for x in ids[s:]], skip_special_tokens=skip_special_tokens).endswith("\ufffd"):
                return None
            return s
    return None


_STATS = {"requests": 0, "tail": 0, "fallback": 0, "verified": 0, "mismatch": 0}
_STATS_LOCK = threading.Lock()
_STATS_EVERY = max(1, int(os.environ.get("DSV41_HP_STATS_EVERY", "100")))


def _count(key: str) -> None:
    with _STATS_LOCK:
        _STATS[key] += 1
        if key == "requests" and _STATS["requests"] % _STATS_EVERY == 0:
            logger.info("DSV41_HP_DETOK_TAIL stats %s", dict(_STATS))


class _TailRequest:
    """what FastIncrementalDetokenizer.__init__ (and its base classes) read from an EngineCoreRequest, with the prompt cut to its tail"""

    __slots__ = ("request_id", "sampling_params", "prompt_token_ids", "prompt_embeds")

    def __init__(self, request, tail):
        self.request_id = request.request_id
        self.sampling_params = request.sampling_params
        self.prompt_token_ids = list(tail)
        self.prompt_embeds = None


def _install_detok_tail() -> None:
    import tokenizers.decoders

    from vllm.v1.engine import detokenizer as dmod

    K = dmod.FastIncrementalDetokenizer
    if getattr(K.__init__, _PATCHED_ATTR, False):
        return
    stock_init = K.__init__
    k = int(os.environ.get("DSV41_HP_DETOK_TAIL_K", "32"))

    def __init__(self, tokenizer, request):
        # (the tail stream is built directly: the stock DecodeStream(ids=<whole prompt>) costs ~5 ms to build for 131k ids, besides its
        # ~30-70 ms first step)
        s = None
        try:
            ids = request.prompt_token_ids
            if _on("DSV41_HP_DETOK_TAIL") and ids is not None and len(ids) > 2 * k:
                _count("requests")
                sp = request.sampling_params
                s = tail_start(tokenizer._tokenizer, ids, k, bool(sp.skip_special_tokens))
                if s is None:
                    _count("fallback")
        except Exception as e:  # (stock stream)
            s = None
            logger.warning("DSV41_HP_DETOK_TAIL: tail start failed (%r); stock stream", e)
        if s is None:
            return stock_init(self, tokenizer, request)
        stock_init(self, tokenizer, _TailRequest(request, ids[s:]))
        if _on("DSV41_HP_DETOK_VERIFY"):
            shadow = K.__new__(K)
            stock_init(shadow, tokenizer, request)
            self._hp_shadow = shadow
        _count("tail")

    stock_update = K.update

    def update(self, new_token_ids, stop_terminated):
        shadow = getattr(self, "_hp_shadow", None)
        if shadow is None:
            return stock_update(self, new_token_ids, stop_terminated)
        r = stock_update(self, list(new_token_ids), stop_terminated)
        r2 = stock_update(shadow, list(new_token_ids), stop_terminated)
        if r != r2 or self.output_text != shadow.output_text:
            _count("mismatch")
            logger.warning("DSV41_HP_DETOK_TAIL verify MISMATCH request %s: tail %r stock %r; stock text from here", self.request_id,
                           self.output_text[-40:], shadow.output_text[-40:])
            # (adopt the stock detokenizer's state: text, ids and stream)
            self.output_text, self.token_ids, self.stream = shadow.output_text, list(shadow.token_ids), shadow.stream
            self._hp_shadow = None
            return r2
        return r

    def get_next_output_text(self, finished, delta):
        shadow = getattr(self, "_hp_shadow", None)
        out = stock_get(self, finished, delta)
        if shadow is not None:
            if stock_get(shadow, finished, delta) == out:
                if finished:
                    _count("verified")
            else:
                _count("mismatch")
                logger.warning("DSV41_HP_DETOK_TAIL verify MISMATCH (delta) request %s", self.request_id)
        return out

    stock_get = K.get_next_output_text
    setattr(__init__, _PATCHED_ATTR, True)
    __init__.__wrapped__ = stock_init
    update.__wrapped__ = stock_update
    get_next_output_text.__wrapped__ = stock_get
    K.__init__ = __init__
    # (the per-token methods are wrapped only where the shadow comparison can run: without DSV41_HP_DETOK_VERIFY in the environment or a
    # live directory, the decode path of every request calls vLLM's own update / get_next_output_text, as without the lever)
    if _LIVE_DIR or _flag("DSV41_HP_DETOK_VERIFY"):
        K.update = update
        K.get_next_output_text = get_next_output_text
    logger.info("DSV41_HP_DETOK_TAIL on: detokenizer streams start from the prompt's last %d tokens (ByteLevel, safe start)", k)


# ---------------------------------------------------------------------------------------------------------------------------------
# DSV41_HP_OWN_IDS
# ---------------------------------------------------------------------------------------------------------------------------------
# The API server checks every prompt token id against the vocabulary (InputProcessor._validate_model_input: max() and min() over the
# list, ~6 ms for 131k ids). Ids that the server's own tokenizer produced are in the vocabulary by construction, so for exactly those
# lists (the list object the renderer's _tokenize_prompt returned, matched by identity) the check is skipped; every other part of the
# validation runs, and client token-id prompts (any other list) keep the full check.

_OWN: "dict[int, list]" = {}
_OWN_ORDER: "list[int]" = []
_OWN_LOCK = threading.Lock()
_OWN_STATS = {"own": 0, "skipped": 0, "checked": 0}


def _own_add(ids) -> None:
    with _OWN_LOCK:
        k = id(ids)
        if k not in _OWN:
            _OWN_ORDER.append(k)
        _OWN[k] = ids  # (a reference: the id stays unique while it is listed)
        while len(_OWN_ORDER) > 64:
            _OWN.pop(_OWN_ORDER.pop(0), None)


def _own_pop(ids) -> bool:
    with _OWN_LOCK:
        obj = _OWN.get(id(ids))
        if obj is not None and obj is ids:
            _OWN.pop(id(ids), None)
            _OWN_ORDER.remove(id(ids))
            return True
    return False


class _Unchecked:
    """a prompt-id sequence for _validate_model_input that has its length but is falsy, so the vocabulary range check is skipped"""

    __slots__ = ("_ids",)

    def __init__(self, ids):
        self._ids = ids

    def __len__(self):
        return len(self._ids)

    def __bool__(self):
        return False


def _install_own_ids() -> None:
    from vllm.renderers import base as rbase
    from vllm.v1.engine import input_processor as ip

    R = rbase.BaseRenderer
    P = ip.InputProcessor
    if getattr(P._validate_model_input, _PATCHED_ATTR, False):
        return
    stock_tok = R._tokenize_prompt
    stock_val = P._validate_model_input
    min_len = int(os.environ.get("DSV41_HP_OWN_IDS_MIN", "4096"))

    def _tokenize_prompt(self, prompt, params):
        r = stock_tok(self, prompt, params)
        try:
            ids = r.get("prompt_token_ids") if isinstance(r, dict) else None
            if type(ids) is list and len(ids) >= min_len and _on("DSV41_HP_OWN_IDS"):
                _own_add(ids)
                _OWN_STATS["own"] += 1
        except Exception:
            pass
        return r

    def _validate_model_input(self, prompt_input, prompt_type):
        try:
            ids = prompt_input.get("prompt_token_ids") if prompt_input.get("type") != "embeds" else None
            if type(ids) is list and len(ids) >= min_len and _own_pop(ids) and _on("DSV41_HP_OWN_IDS"):
                _OWN_STATS["skipped"] += 1
                if _OWN_STATS["skipped"] % _STATS_EVERY == 0:
                    logger.info("DSV41_HP_OWN_IDS stats %s", dict(_OWN_STATS))
                return stock_val(self, {**prompt_input, "prompt_token_ids": _Unchecked(ids)}, prompt_type)
        except Exception as e:
            logger.warning("DSV41_HP_OWN_IDS: %r; full check", e)
        _OWN_STATS["checked"] += 1
        return stock_val(self, prompt_input, prompt_type)

    for f, w in ((_tokenize_prompt, stock_tok), (_validate_model_input, stock_val)):
        setattr(f, _PATCHED_ATTR, True)
        f.__wrapped__ = w
    R._tokenize_prompt = _tokenize_prompt
    P._validate_model_input = _validate_model_input
    logger.info("DSV41_HP_OWN_IDS on: the vocabulary range check is skipped for prompt ids the server's own tokenizer produced")


def install() -> None:
    """Install the enabled trims (every process: each one patches only what that process imports and uses)."""
    if _installed("DSV41_HP_DETOK_TAIL"):
        _install_detok_tail()
    if _installed("DSV41_HP_OWN_IDS"):
        _install_own_ids()
