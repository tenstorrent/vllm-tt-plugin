# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

"""Prime vLLM's fast incremental detokenizer with the prompt tail only.

vLLM's ``FastIncrementalDetokenizer`` builds a ``tokenizers`` ``DecodeStream``
primed with every prompt id. The stream decodes those ids on the first output
step, on the API server thread, before the first token is sent: about 4 ms at
8K prompt tokens, 15 ms at 32K and 66 ms at 128K (more in TTFT, from contention
on that thread). Only the last few ids matter for decoding the next token's
text, so with ``VLLM_DETOK_PRIME_TAIL=N`` (N > 0) the stream is primed with a
prompt tail of at least N ids. Unset or 0 keeps vLLM's behaviour. ``file:PATH``
reads N from a file at each new request (for in-process A/B tests).

Only a plain ByteLevel decoder (gpt-oss, Llama 3, Qwen and most BPE
tokenizers) gets a tail: there each id decodes to fixed bytes, so once the
tail starts on a character boundary the next ids' text matches full priming.
A composed or rewriting decoder (Sequence, Replace, Metaspace, ...) can join
text across ids, so it keeps vLLM's full priming.

The tail must decode to clean text, or the first output step can emit text the
full priming would not (for example a leading U+FFFD when the tail starts in the
middle of a multi-byte character, or lost context when the tail holds only
skipped special tokens). So the tail grows from N ids, one id at a time, until
its decoded text is non-empty and does not start with U+FFFD; past N + 64 ids,
or with no tokenizer at hand, or when the prompt itself ends inside a
character, the stream gets every prompt id (vLLM's behaviour).

The patch swaps the ``tokenizers`` name inside ``vllm.v1.engine.detokenizer``
only, for a proxy whose ``decoders.DecodeStream`` trims a long ``ids``
argument, and wraps ``FastIncrementalDetokenizer.__init__`` there so the proxy
sees the request's tokenizer; every other use of ``tokenizers`` is untouched.
"""

import logging
import os
import threading
import types
from collections.abc import Sequence
from typing import Any

_ENV = "VLLM_DETOK_PRIME_TAIL"
_GROW = 64  # ids a tail may grow past N before falling back to full priming
_local = threading.local()


def tail_safe(tokenizer: Any) -> bool:
    """Whether a clean-text prompt tail primes a stream exactly as the whole
    prompt does: the tokenizer's decoder is a plain ByteLevel decoder (each id
    maps to fixed bytes, so the text of later ids does not depend on earlier
    ones once the tail starts on a character). Composed or other decoders
    (Sequence, Replace, Metaspace, ...) can rewrite across ids: full priming."""
    dec = getattr(tokenizer, "decoder", None)
    if dec is None:
        return False
    try:
        import tokenizers

        return isinstance(dec, tokenizers.decoders.ByteLevel)
    except Exception:  # pragma: no cover - tokenizers without ByteLevel
        return type(dec).__name__ == "ByteLevel"


def prime_ids(
    tokenizer: Any, ids: Sequence[int], n: int, skip_special_tokens: bool = False
) -> list[int]:
    """The priming ids for a stream: a tail of at least n ids that decodes to
    clean text, else every id (also for a decoder that is not tail_safe)."""
    ids = list(ids)
    if n <= 0 or len(ids) <= n or tokenizer is None or not tail_safe(tokenizer):
        return ids
    for i in range(n, min(len(ids), n + _GROW) + 1):
        tail = ids[-i:]
        text = tokenizer.decode(tail, skip_special_tokens=skip_special_tokens)
        if text.endswith("\ufffd"):
            return ids  # the prompt ends inside a character: keep vLLM's priming
        if text and not text.startswith("\ufffd"):
            return tail
    return ids


def _tail(raw: str) -> int:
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
    if not raw.startswith("file:") and _tail(raw) <= 0:
        return False
    try:
        import vllm.v1.engine.detokenizer as det
    except Exception as exc:  # pragma: no cover - vLLM without the v1 detokenizer
        if logger:
            logger.warning(
                "%s: vllm.v1.engine.detokenizer not importable: %s", _ENV, exc
            )
        return False
    real = getattr(det, "tokenizers", None)
    if real is None or getattr(real, "_tt_detok_tail", False):
        return bool(real is not None)
    real_stream = real.decoders.DecodeStream

    def DecodeStream(*args: Any, **kwargs: Any) -> Any:
        ids = kwargs.get("ids")
        n = _tail(raw)
        if n > 0 and ids is not None and len(ids) > n:
            kwargs["ids"] = prime_ids(
                getattr(_local, "tokenizer", None),
                ids,
                n,
                bool(kwargs.get("skip_special_tokens", False)),
            )
        return real_stream(*args, **kwargs)

    fast = getattr(det, "FastIncrementalDetokenizer", None)
    if fast is not None and not getattr(fast.__init__, "_tt_detok_tail", False):
        real_init = fast.__init__

        def __init__(self: Any, tokenizer: Any, *args: Any, **kwargs: Any) -> None:
            _local.tokenizer = getattr(tokenizer, "_tokenizer", None)
            try:
                real_init(self, tokenizer, *args, **kwargs)
            finally:
                _local.tokenizer = None

        __init__._tt_detok_tail = True
        fast.__init__ = __init__

    decoders = types.SimpleNamespace(
        **{
            k: getattr(real.decoders, k)
            for k in dir(real.decoders)
            if not k.startswith("__")
        }
    )
    decoders.DecodeStream = DecodeStream
    proxy = types.SimpleNamespace(
        **{k: getattr(real, k) for k in dir(real) if not k.startswith("__")}
    )
    proxy.decoders = decoders
    proxy._tt_detok_tail = True
    det.tokenizers = proxy
    if logger:
        logger.info(
            "%s=%s: detokenizer streams primed with the prompt tail only", _ENV, raw
        )
    return True
