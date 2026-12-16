# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""VLLM_DETOK_PRIME_TAIL and VLLM_HARM_CACHE stay off by default; the detokenizer
patch trims only the priming ids, inside vllm.v1.engine.detokenizer only."""

import sys
import types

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


def test_detok_tail_trims_priming_ids(monkeypatch):
    seen = []

    def decode_stream(*args, **kwargs):
        seen.append(kwargs.get("ids"))
        return "stream"

    real = types.SimpleNamespace(
        decoders=types.SimpleNamespace(DecodeStream=decode_stream),
        other="kept",
    )
    det = types.ModuleType("vllm.v1.engine.detokenizer")
    det.tokenizers = real
    for name in ("vllm", "vllm.v1", "vllm.v1.engine"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.detokenizer", det)
    monkeypatch.setattr(
        sys.modules["vllm.v1.engine"], "detokenizer", det, raising=False
    )
    monkeypatch.setenv("VLLM_DETOK_PRIME_TAIL", "4")

    assert detok_tail.apply() is True
    assert det.tokenizers is not real and det.tokenizers.other == "kept"
    assert det.tokenizers.decoders.DecodeStream(ids=list(range(10))) == "stream"
    det.tokenizers.decoders.DecodeStream(ids=[1, 2])
    det.tokenizers.decoders.DecodeStream(skip_special_tokens=False)
    assert seen == [[6, 7, 8, 9], [1, 2], None]
    assert real.decoders.DecodeStream is decode_stream  # the real module is untouched
    assert detok_tail.apply() is True  # idempotent
