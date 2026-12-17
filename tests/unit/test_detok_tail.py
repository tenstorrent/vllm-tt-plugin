# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""VLLM_DETOK_PRIME_TAIL: off by default, and the priming-tail selection rules."""

import types

import pytest

from vllm_tt_plugin import detok_tail


def test_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset or 0 leaves vLLM's detokenizer alone."""
    monkeypatch.delenv("VLLM_DETOK_PRIME_TAIL", raising=False)
    assert detok_tail.apply() is False
    monkeypatch.setenv("VLLM_DETOK_PRIME_TAIL", "0")
    assert detok_tail.apply() is False


def test_prime_ids_grows_to_a_clean_start() -> None:
    """The tail grows past partial characters and special-only ids, else full."""
    tok = types.SimpleNamespace(
        decoder=pytest.importorskip("tokenizers").decoders.ByteLevel(),
        decode=lambda ids, skip_special_tokens=False: "".join(
            "�" if i < 0 else "" if i == 0 else "a" for i in ids
        ),
    )
    # a partial character (-1) at the tail start, then an all-special (0) tail
    assert detok_tail.prime_ids(tok, [5, -1, 5], 2) == [5, -1, 5]
    assert detok_tail.prime_ids(tok, [5, 5, 0, 0], 2) == [5, 0, 0]
    assert detok_tail.prime_ids(tok, [-1] * 100, 2) == [-1] * 100  # falls back to full
    assert detok_tail.prime_ids(None, [1, 2, 3], 1) == [1, 2, 3]


def test_composed_decoder_keeps_full_priming() -> None:
    """A decoder that rewrites across ids (Fuse + Replace) is not tail-safe."""
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.BPE())
    tok.decoder = tokenizers.decoders.Sequence(
        [tokenizers.decoders.Fuse(), tokenizers.decoders.Replace("xab", "xaY")]
    )
    tok.add_tokens(["x", "a", "b"])
    x, a = tok.token_to_id("x"), tok.token_to_id("a")
    assert not detok_tail.tail_safe(tok)
    assert detok_tail.prime_ids(tok, [x, a], 1) == [x, a]
