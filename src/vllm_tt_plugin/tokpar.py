# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_PH_TOKPAR=1 (default off): the API server tokenizes a long text as pieces cut at safe points, encoded together by the
Rust tokenizer's thread pool (``encode_batch``), with the ids of each piece kept in an LRU (DSV41_PH_TOKPAR_MB, default 256 MiB).

A safe cut c has ``text[c - 1] == "\\n"`` and ``text[c]`` a letter, mark, number, punctuation or symbol (Unicode category L, M, N, P or S;
never a space, separator, control or format character). With the DSV4.1 tokenizer (no normalizer; pre-tokenizer = Split \\p{N}{1,3},
Split CJK runs, Split the main pattern, ByteLevel without prefix space or regex; BPE; no added token containing "\\r" or "\\n"; a
post-processor that adds no token) no added-token match and no pre-token can contain both c - 1 and c:
- the main pattern's alternatives that can hold a "\\n" (``\\s*[\\r\\n]+``, `` ?[\\p{P}\\p{S}]+[\\r\\n]*``, ``\\s+(?!\\S)``, ``\\s+``) only
  continue through whitespace, "\\r" or "\\n", and the two that can start before a letter / symbol (``[!"#...][A-Za-z]+``,
  ``[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+``) cannot start with "\\n";
- the only look-ahead, ``(?!\\S)``, reads text[c], which is the same character in the whole text and in the right part;
- a digit run or a CJK run cannot contain "\\n".
So the pre-tokens of the text are the pre-tokens of text[:c] followed by those of text[c:], BPE runs per pre-token, and
ids(text) == ids(text[:c]) + ids(text[c:]). The ids of a piece are a function of its text alone, so the LRU is keyed by the exact piece
text (no hash) and serves any text that has the same piece between two of its own safe cuts.

Init checks per tokenizer object (else the stock call, always): the structure above (normalizer, pre-tokenizer JSON digest, model,
post-processor adds nothing, added tokens); a private copy without truncation / padding does the encoding, so a stock call that sets
truncation on the shared tokenizer cannot leak into the pieces. Per call the stock path is kept for: texts shorter than
DSV41_PH_TOKPAR_MIN chars (default 16384), texts without a safe cut, the image placeholder, any argument other than add_special_tokens /
truncation / max_length, offsets, and a result longer than max_length when truncation is on (shorter: truncation is the identity).
DSV41_PH_TOKPAR_VERIFY=1 also runs the stock encode on every call and returns the stock ids on a mismatch (counted, logged).
DSV41_PH_TOKPAR_SWITCH / DSV41_PH_TOKPAR_VERIFY_SWITCH: files whose first byte turns the lever / the verification on ('1') or off at
run time (in-boot A/B), re-read at most every 0.5 s.
The cache holds only text the same server has already been sent (as APC holds its KV): no new exposure across users.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import unicodedata
from collections import OrderedDict

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)

FLAG = "DSV41_PH_TOKPAR"
SWITCH = "DSV41_PH_TOKPAR_SWITCH"
VERIFY_SWITCH = "DSV41_PH_TOKPAR_VERIFY_SWITCH"
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
# sha256 of json.dumps(pre_tokenizer, sort_keys=True, ensure_ascii=True) of the DSV4.1 tokenizer.json (1214 checkpoint)
PRE_TOKENIZER_SHA = "d8d32910cbb77e54a181e9b3f9a6808eed7fc330747bbcd913ef8c390bc1c9f9"
_SAFE_CATEGORIES = frozenset("LMNPS")
_SW: dict[str, dict] = {}


def _file_flag(env: str):
    """The first byte of the file named by `env` ('1' = on), re-read at most every 0.5 s; None without one."""
    path = os.environ.get(env)
    if not path:
        return None
    st = _SW.setdefault(env, {"t": -1.0, "v": None})
    t = time.monotonic()
    if t - st["t"] > 0.5:
        st["t"] = t
        try:
            with open(path, "rb") as f:
                st["v"] = f.read(1) == b"1"
        except OSError:
            st["v"] = None
    return st["v"]


def enabled() -> bool:
    v = _file_flag(SWITCH)
    return v if v is not None else os.environ.get(FLAG, "0") == "1"


def verify_on() -> bool:
    v = _file_flag(VERIFY_SWITCH)
    return v if v is not None else os.environ.get("DSV41_PH_TOKPAR_VERIFY", "0") == "1"


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def safe_cut(text: str, c: int) -> bool:
    return 0 < c < len(text) and text[c - 1] == "\n" and unicodedata.category(text[c])[0] in _SAFE_CATEGORIES


def cuts(text: str, step: int) -> list[int]:
    """[0, c1, ..., len(text)]: the first safe cut at or after each `step` chars past the previous cut (a function of the text up to the
    cut and one character after it, so texts with a common prefix share their cuts inside it)."""
    out, n = [0], len(text)
    pos = step
    while pos < n:
        j = text.find("\n", pos - 1)
        while j != -1 and not safe_cut(text, j + 1):
            j = text.find("\n", j + 1)
        if j == -1:
            break
        out.append(j + 1)
        pos = j + 1 + step
    out.append(n)
    return out


class PieceCache:
    """piece text -> token ids (array of uint32), LRU by bytes (text chars + 4 per id)."""

    def __init__(self, budget_bytes: int):
        self.budget = budget_bytes
        self.used = 0
        self.d: OrderedDict[str, tuple] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, piece: str):
        with self.lock:
            ids = self.d.get(piece)
            if ids is not None:
                self.d.move_to_end(piece)
            return ids

    def put(self, piece: str, ids) -> None:
        cost = len(piece) + 4 * len(ids)
        if cost > self.budget:
            return
        with self.lock:
            if piece in self.d:
                return
            self.d[piece] = tuple(ids)
            self.used += cost
            while self.used > self.budget and self.d:
                k, v = self.d.popitem(last=False)
                self.used -= len(k) + 4 * len(v)


def _check_structure(data: dict) -> str | None:
    """None when the safe-cut lemma holds for this tokenizer.json, else the reason."""
    norm = data.get("normalizer")
    if norm is not None and not (norm.get("type") == "Sequence" and not norm.get("normalizers")):
        return f"normalizer {norm.get('type')}"
    pre = data.get("pre_tokenizer")
    if pre is None:
        return "no pre-tokenizer"
    dig = hashlib.sha256(json.dumps(pre, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    if dig != PRE_TOKENIZER_SHA:
        return f"pre-tokenizer digest {dig[:16]}"
    model = data.get("model") or {}
    if model.get("type") != "BPE" or model.get("dropout") is not None:
        return f"model {model.get('type')} dropout {model.get('dropout')}"
    post = data.get("post_processor")
    if post is not None and post.get("type") != "ByteLevel":
        return f"post-processor {post.get('type')}"
    for t in data.get("added_tokens") or []:
        c = t.get("content", "")
        if "\n" in c or "\r" in c:
            return f"added token with a line break {c!r}"
        if t.get("lstrip") or t.get("rstrip") or t.get("single_word"):
            return f"added token {c!r} strips / single-word"
    return None


class _Plan:
    def __init__(self, backend):
        self.backend = backend
        self.reason = None
        self.enc = None
        try:
            data = json.loads(backend.to_str())
            self.reason = _check_structure(data)
            if self.reason is None:
                data["truncation"] = None
                data["padding"] = None
                self.enc = type(backend).from_str(json.dumps(data, ensure_ascii=False))
                for s in ("", "a", "\n", "x\ny", "<｜begin▁of▁sentence｜>"):
                    if self.enc.encode(s, add_special_tokens=True).ids != self.enc.encode(s, add_special_tokens=False).ids:
                        self.reason = "the post-processor adds tokens"
                        break
                if self.reason is None and not _self_test(self.enc):
                    self.reason = "self-test mismatch"
        except Exception as exc:  # pragma: no cover - any surprise keeps the stock path
            self.reason = f"init error {exc!r}"
        if self.reason is not None:
            self.enc = None
        logger.info("DSV41_PH_TOKPAR: tokenizer %s: %s", id(backend), "safe-cut split on" if self.enc else f"stock ({self.reason})")


_SELF_TEST = [
    "a.\n\nb", "x \n\ny", "12345\n678", "中文\n中", "<｜begin▁of▁sentence｜>\nA", "  \n\t\nB", "!\nabc", "1\n2", "́\ńx",
    "a\r\nb\r\n\r\nc", "{\"k\": 1}\n}\n]", "def f():\n    return 1\n#c\n", " \n x\n　y\n z", "é\nÉ\nß", "\n\n\nq",
]


def _self_test(enc) -> bool:
    for s in _SELF_TEST:
        full = enc.encode(s, add_special_tokens=False).ids
        for c in range(1, len(s)):
            if safe_cut(s, c):
                if full != enc.encode(s[:c], add_special_tokens=False).ids + enc.encode(s[c:], add_special_tokens=False).ids:
                    return False
    return True


_PLANS: dict[int, tuple[object, _Plan]] = {}
_LOCK = threading.Lock()
_CACHE: PieceCache | None = None
STATS = dict(calls=0, split=0, stock=0, pieces=0, piece_hits=0, chars=0, hit_chars=0, ms=0.0, verify_mismatch=0)
_STOCK_WHY: dict[str, int] = {}


def _plan(backend) -> _Plan:
    with _LOCK:
        ent = _PLANS.get(id(backend))
        if ent is None or ent[0] is not backend:
            ent = (backend, _Plan(backend))
            _PLANS[id(backend)] = ent
        return ent[1]


def _cache() -> PieceCache:
    global _CACHE
    with _LOCK:
        if _CACHE is None:
            _CACHE = PieceCache(_int_env("DSV41_PH_TOKPAR_MB", 256) << 20)
        return _CACHE


def stock(why: str, call: bool = True) -> None:
    with _LOCK:
        if call:
            STATS["calls"] += 1
            STATS["stock"] += 1
        _STOCK_WHY[why] = _STOCK_WHY.get(why, 0) + 1


def encode_ids(backend, text: str) -> list[int] | None:
    """The ids of `text` without added special tokens (the post-processor adds none), or None for the stock path."""
    if len(text) < _int_env("DSV41_PH_TOKPAR_MIN", 16384):
        stock("short")
        return None
    if IMAGE_PLACEHOLDER in text:
        stock("image placeholder")
        return None
    plan = _plan(backend)
    if plan.enc is None:
        stock("tokenizer")
        return None
    t0 = time.perf_counter()
    cs = cuts(text, _int_env("DSV41_PH_TOKPAR_STEP", 8192))
    if len(cs) < 3:
        stock("no safe cut")
        return None
    pieces = [text[a:b] for a, b in zip(cs, cs[1:])]
    cache = _cache()
    got = [cache.get(p) for p in pieces]
    miss = [i for i, g in enumerate(got) if g is None]
    if miss:
        enc = plan.enc.encode_batch([pieces[i] for i in miss], add_special_tokens=False)
        for i, e in zip(miss, enc):
            got[i] = e.ids
            cache.put(pieces[i], e.ids)
    ids = [t for g in got for t in g]
    if verify_on():
        ref = plan.enc.encode(text, add_special_tokens=False).ids
        if ref != ids:
            with _LOCK:
                STATS["verify_mismatch"] += 1
            logger.warning("DSV41_PH_TOKPAR: VERIFY mismatch on a %d-char text (%d vs %d ids): stock ids returned", len(text), len(ids), len(ref))
            ids = ref
    dt = 1e3 * (time.perf_counter() - t0)
    with _LOCK:
        STATS["calls"] += 1
        STATS["split"] += 1
        STATS["pieces"] += len(pieces)
        STATS["piece_hits"] += len(pieces) - len(miss)
        STATS["chars"] += len(text)
        STATS["hit_chars"] += len(text) - sum(len(pieces[i]) for i in miss)
        STATS["ms"] += dt
        n = STATS["split"]
    logger.info(
        "DSV41_PH_TOKPAR: %d chars -> %d ids in %.1f ms (%d pieces, %d cached)%s",
        len(text), len(ids), dt, len(pieces), len(pieces) - len(miss),
        "" if n % 64 else f"; totals {dict(STATS)} stock {dict(_STOCK_WHY)} cache {cache.used >> 20} MiB",
    )
    return ids


_CALL_KW = frozenset(("add_special_tokens", "truncation", "max_length"))


def call_ids(backend, text, args, kwargs) -> list[int] | None:
    """For ``tokenizer(text, **kwargs)``: the ids when the split path gives exactly the stock result, else None."""
    if not enabled():
        return None
    if not isinstance(text, str) or args:
        stock("arguments")
        return None
    if not set(kwargs) <= _CALL_KW:
        stock("arguments")
        return None
    trunc = kwargs.get("truncation")
    if trunc not in (None, False, True):
        stock("truncation strategy")
        return None
    ml = kwargs.get("max_length")
    if trunc is True and not isinstance(ml, int):
        stock("truncation without max_length")
        return None
    ids = encode_ids(backend, text)
    if ids is not None and trunc is True and len(ids) > ml:
        stock("truncation would cut", call=False)  # (counted as a split call already; the stock call redoes it)
        return None
    return ids
