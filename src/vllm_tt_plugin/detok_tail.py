# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.

"""Prime vLLM's fast incremental detokenizer with the prompt tail only.

vLLM's ``FastIncrementalDetokenizer`` builds a ``tokenizers`` ``DecodeStream``
primed with every prompt id. The stream decodes those ids on the first output
step, on the API server thread, before the first token is sent: about 4 ms at
8K prompt tokens, 15 ms at 32K and 66 ms at 128K (more in TTFT, from contention
on that thread). Only the last few ids matter for decoding the next token's
text, so with ``VLLM_DETOK_PRIME_TAIL=N`` (N > 0) the stream is primed with the
last N prompt ids. Unset or 0 keeps vLLM's behaviour. ``file:PATH`` reads N
from a file at each new request (for in-process A/B tests).

The patch swaps the ``tokenizers`` name inside ``vllm.v1.engine.detokenizer``
only, for a proxy whose ``decoders.DecodeStream`` trims a long ``ids``
argument; every other use of ``tokenizers`` is untouched.
"""

import os
import types

_ENV = "VLLM_DETOK_PRIME_TAIL"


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


def apply(logger=None) -> bool:
    raw = os.environ.get(_ENV, "0") or "0"
    if not raw.startswith("file:") and _tail(raw) <= 0:
        return False
    try:
        import vllm.v1.engine.detokenizer as det
    except Exception as exc:  # pragma: no cover - vLLM without the v1 detokenizer
        if logger:
            logger.debug("%s: vllm.v1.engine.detokenizer not importable: %s", _ENV, exc)
        return False
    real = getattr(det, "tokenizers", None)
    if real is None or getattr(real, "_tt_detok_tail", False):
        return bool(real is not None)
    real_stream = real.decoders.DecodeStream

    def DecodeStream(*args, **kwargs):
        ids = kwargs.get("ids")
        n = _tail(raw)
        if n > 0 and ids is not None and len(ids) > n:
            kwargs["ids"] = list(ids[-n:])
        return real_stream(*args, **kwargs)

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
