# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""DSV41_HP_OWN_IDS: the vocabulary range check is skipped only for the exact list the server's own tokenizer returned; every other
check (prompt length, client token-id prompts, short prompts, flag off) runs as stock."""

import types

import pytest


@pytest.fixture
def env(monkeypatch):
    import importlib

    from vllm.renderers import base as rbase
    from vllm.v1.engine import input_processor as ip

    from vllm_tt_plugin import hostpath

    saved = (rbase.BaseRenderer._tokenize_prompt, ip.InputProcessor._validate_model_input)
    monkeypatch.setenv("DSV41_HP_OWN_IDS", "1")
    hp = importlib.reload(hostpath)
    hp.install()
    class _P(ip.InputProcessor):  # (tokenizer is a property on InputProcessor)
        tokenizer = property(lambda self: types.SimpleNamespace(max_token_id=129279))

    proc = _P.__new__(_P)
    proc.model_config = types.SimpleNamespace(max_model_len=1_000_000, runner_type="generate", get_vocab_size=lambda: 129280)
    proc.mm_encoder_cache_size = 0
    proc.skip_prompt_length_check = False
    proc.supports_mm_inputs = False

    def own(ids):
        """the real (patched) BaseRenderer._tokenize_prompt on a stub renderer whose tokenizer returns ids; -> the prompt's id list"""
        tok = lambda text, **kw: {"input_ids": ids}
        fake = types.SimpleNamespace(get_tokenizer=lambda: tok, _wants_offsets=lambda p, prm: False,
                                     _build_tokens_prompt=rbase.BaseRenderer._build_tokens_prompt)
        params = types.SimpleNamespace(get_encode_kwargs=lambda: {})
        return rbase.BaseRenderer._tokenize_prompt(fake, {"prompt": "x"}, params)["prompt_token_ids"]

    yield hp, proc, own
    rbase.BaseRenderer._tokenize_prompt, ip.InputProcessor._validate_model_input = saved
    monkeypatch.delenv("DSV41_HP_OWN_IDS")
    importlib.reload(hostpath)


def val(proc, ids):
    proc._validate_model_input({"type": "token", "prompt_token_ids": ids}, "decoder")


def test_own_list_skips_only_the_range_check(env):
    from vllm.exceptions import VLLMValidationError

    hp, proc, own = env
    bad = own([5] * 10_000 + [10**9])  # (an id a real tokenizer never returns: shows that the range check is what is skipped)
    val(proc, bad)  # skipped: no error
    assert hp._OWN_STATS["skipped"] >= 1
    with pytest.raises(VLLMValidationError):
        val(proc, bad)  # (one use: the second validation of the same list is a full check)
    with pytest.raises(VLLMValidationError):
        val(proc, list(bad))  # (same contents, another list: a client prompt -> full check)
    neg = [5] * 10_000 + [-1]
    with pytest.raises(VLLMValidationError):
        val(proc, neg)


def test_length_check_still_runs(env):
    from vllm.exceptions import VLLMValidationError

    hp, proc, own = env
    proc.model_config.max_model_len = 8192
    long = own([5] * 9000)
    with pytest.raises(VLLMValidationError):
        val(proc, long)


def test_short_and_flag_off_are_stock(env, monkeypatch):
    from vllm.exceptions import VLLMValidationError

    hp, proc, own = env
    short = own([5] * 100 + [10**9])
    with pytest.raises(VLLMValidationError):
        val(proc, short)
    monkeypatch.setenv("DSV41_HP_OWN_IDS", "0")
    bad = own([5] * 10_000 + [10**9])
    with pytest.raises(VLLMValidationError):
        val(proc, bad)
