# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""DSV41_HP_DETOK_TAIL: the streamed text of a tail-started detokenizer is identical to vLLM's stock FastIncrementalDetokenizer.

The DeepSeek V4.1 tokenizer (DSV41_HP_TOKENIZER, default: the image's copy) runs both detokenizers on the same requests. Each delta
returned by get_next_output_text, and the final text, must match exactly. The cases cover English, code, JSON and CRLF text; CJK, kana,
Hangul, Cyrillic, Arabic, Devanagari, emoji with ZWJ sequences, and combining marks; prompt tails that end mid-word or inside a
multi-byte character; all 256 byte tokens; added and special tokens (also at the window start, with skip_special_tokens on and off,
and spaces_between_special_tokens off); random token ids, including invalid UTF-8 and the stock invalid-prefix reset; multi-token
updates (speculative decoding); and windows with no safe start (stock kept). Case count: DSV41_HP_DETOK_CASES (default 4000 per
group).
"""

import os
import random
import time

import pytest

TOK_DIR = os.environ.get(
    "DSV41_HP_TOKENIZER",
    "/home/container_app_user/tt-inference-server/scripts/dsv41_agentx/hf_tokenizer/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/local",
)
CORPUS = os.environ.get("DSV41_HP_CORPUS", "")
N = int(os.environ.get("DSV41_HP_DETOK_CASES", "4000"))
K = 32

pytestmark = pytest.mark.skipif(not os.path.isdir(TOK_DIR), reason="DeepSeek V4.1 tokenizer not present")


@pytest.fixture(scope="module")
def tk():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOK_DIR)


@pytest.fixture(scope="module")
def hp():
    from vllm_tt_plugin import hostpath

    return hostpath


RANGES = [
    (0x4E00, 0x9FA5), (0x3040, 0x309F), (0x30A0, 0x30FF), (0xAC00, 0xD7A3), (0x0400, 0x04FF), (0x0600, 0x06FF), (0x0900, 0x097F),
    (0x1F300, 0x1FAFF), (0x2600, 0x27BF), (0x2200, 0x22FF), (0x2500, 0x257F), (0xFF01, 0xFF5E), (0x0370, 0x03FF), (0x0E00, 0x0E7F),
]
WORDS = "the of and to in is for with tensor kernel device core matmul layout tile buffer stream token prefill decode".split()


def mixed_text(r: random.Random, n_chars: int) -> str:
    out = []
    while sum(len(x) for x in out) < n_chars:
        k = r.random()
        if k < 0.25:
            out.append(" ".join(r.choice(WORDS) for _ in range(r.randint(1, 12))) + r.choice([" ", ". ", ", ", "\n", "\r\n", "\n\n", "\t"]))
        elif k < 0.55:
            lo, hi = r.choice(RANGES)
            out.append("".join(chr(r.randint(lo, hi)) for _ in range(r.randint(1, 20))))
        elif k < 0.62:
            out.append(r.choice(["\U0001F468‍\U0001F469‍\U0001F467", "\U0001F44D\U0001F3FD", "\U0001F1EF\U0001F1F5", "é", "ạ̈"]))
        elif k < 0.72:
            out.append(r.choice(['{"a": [1, 2.5e-3, null], "b": "x\\n"}', "def f(x):\n    return x**2  # é\n", "for (int i=0;i<n;++i){y[i]+=a*x[i];}"]))
        elif k < 0.8:
            out.append(r.choice([" ", "  ", "　", "    ", "\n\n\n", " \n"]))
        elif k < 0.9:
            out.append(str(r.randint(0, 10**9)) + r.choice(["", " ", "%", ".5"]))
        else:
            out.append("".join(chr(r.randint(0x20, 0x7E)) for _ in range(r.randint(1, 30))))
    return "".join(out)


def make_request(ids, skip_special, spaces):
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    sp = SamplingParams(max_tokens=10_000, skip_special_tokens=skip_special, spaces_between_special_tokens=spaces)
    return EngineCoreRequest(
        request_id="r", prompt_token_ids=list(ids), mm_features=None, sampling_params=sp, pooling_params=None,
        arrival_time=0.0, lora_request=None, cache_salt=None, data_parallel_rank=None,
    )


def stream_text(det, outs, chunks):
    res, i = [], 0
    for c in chunks:
        det.update(outs[i : i + c], False)
        i += c
        res.append(det.get_next_output_text(False, True))
    res.append(det.get_next_output_text(True, True))
    return res, det.output_text


def compare(tk, hp, prompt, outs, chunks, skip_special=True, spaces=True):
    """-> True when the tail stream was used (False: no safe start, stock both sides)"""
    import tokenizers.decoders

    from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer

    stock_init = getattr(FastIncrementalDetokenizer.__init__, "__wrapped__", FastIncrementalDetokenizer.__init__)
    a = FastIncrementalDetokenizer.__new__(FastIncrementalDetokenizer)
    stock_init(a, tk, make_request(prompt, skip_special, spaces))
    b = FastIncrementalDetokenizer.__new__(FastIncrementalDetokenizer)
    stock_init(b, tk, make_request(prompt, skip_special, spaces))
    s = hp.tail_start(b.tokenizer, prompt, K, b.skip_special_tokens)
    if s is not None:
        b.stream = tokenizers.decoders.DecodeStream(ids=list(prompt[s:]), skip_special_tokens=b.skip_special_tokens)
    ra, ta = stream_text(a, outs, chunks)
    rb, tb = stream_text(b, outs, chunks)
    assert ra == rb, (prompt[-K - 4 :], outs, s, ra, rb)
    assert ta == tb
    return s is not None


def chunking(r, n):
    out = []
    while sum(out) < n:
        out.append(min(r.choice([1, 1, 1, 2, 3, 4, 5]), n - sum(out)))
    return out


def corpus_ids(tk, r):
    text = ""
    if CORPUS and os.path.exists(CORPUS):
        t = open(CORPUS, encoding="utf-8", errors="replace").read()
        a = r.randrange(0, max(1, len(t) - 400_000))
        text = t[a : a + 400_000]
    return tk(text + mixed_text(r, 400_000), add_special_tokens=False)["input_ids"]


def test_stream_identical_natural(tk, hp):
    """prompts cut anywhere in mixed text (mid-word, inside a character); outputs = the next real tokens"""
    r = random.Random(1)
    ids = corpus_ids(tk, r)
    bos = tk.bos_token_id
    used = 0
    for _ in range(N):
        e = r.randrange(5000, len(ids) - 200)
        p = ids[e - r.randint(70, 4000) : e]
        if r.random() < 0.5 and bos is not None:
            p = [bos] + p
        outs = ids[e : e + r.randint(1, 96)]
        used += compare(tk, hp, p, outs, chunking(r, len(outs)), skip_special=r.random() < 0.7, spaces=r.random() < 0.7)
    print(f"natural: {N} cases, tail stream used in {used}")
    assert used > 0.7 * N  # (random cuts in this mixed text end inside a character ~13 % of the time: stock kept there)


def test_stream_identical_special_tokens(tk, hp):
    """added / special tokens in the prompt tail (also at and next to the window start) and in the outputs"""
    r = random.Random(2)
    ids = corpus_ids(tk, r)
    added = sorted(int(i) for i in tk._tokenizer.get_added_tokens_decoder())
    used = 0
    for _ in range(N):
        e = r.randrange(5000, len(ids) - 200)
        p = list(ids[e - r.randint(70, 2000) : e])
        for _ in range(r.randint(1, 6)):
            pos = len(p) - r.choice([K, K - 1, K + 1, r.randint(1, 2 * K)])
            p.insert(max(0, pos), r.choice(added))
        outs = list(ids[e : e + r.randint(1, 64)])
        for _ in range(r.randint(0, 4)):
            outs.insert(r.randint(0, len(outs)), r.choice(added))
        used += compare(tk, hp, p, outs, chunking(r, len(outs)), skip_special=r.random() < 0.5, spaces=r.random() < 0.5)
    print(f"special tokens: {N} cases, tail stream used in {used}")


def test_stream_identical_random_ids(tk, hp):
    """random vocabulary ids (byte tokens alone: invalid UTF-8, held-back characters, the stock invalid-prefix reset)"""
    r = random.Random(3)
    vocab = tk._tokenizer.get_vocab_size(with_added_tokens=True)
    ids = corpus_ids(tk, r)
    used = 0
    for _ in range(N):
        e = r.randrange(5000, len(ids) - 200)
        p = list(ids[e - r.randint(70, 1000) : e]) + [r.randrange(vocab) for _ in range(r.randint(0, 2 * K))]
        outs = [r.randrange(vocab) for _ in range(r.randint(1, 48))]
        used += compare(tk, hp, p, outs, chunking(r, len(outs)), skip_special=r.random() < 0.5, spaces=r.random() < 0.5)
    print(f"random ids: {N} cases, tail stream used in {used}")


def test_stream_identical_byte_tokens(tk, hp):
    """every single-byte token at the prompt end, followed by every kind of next byte (lead, continuation, ASCII)"""
    r = random.Random(4)
    ids = corpus_ids(tk, r)
    b2u = hp._bytes_to_unicode()
    byte_id = {b: tk._tokenizer.token_to_id(b2u[b]) for b in range(256)}
    assert all(v is not None for v in byte_id.values())
    for b in range(256):
        for nxt in (0x41, 0x80, 0x9F, 0xBF, 0xC3, 0xE4, 0xF0, 0xFF):
            for tail in ([b], [b, b], [0xF0, 0x9F, b], [0xE4, b]):
                e = r.randrange(5000, len(ids) - 200)
                p = list(ids[e - 200 : e]) + [byte_id[x] for x in tail]
                outs = [byte_id[nxt], byte_id[0x80], byte_id[0x41]] + list(ids[e : e + 8])
                compare(tk, hp, p, outs, chunking(r, len(outs)))


def test_prompt_ending_inside_a_character_keeps_stock(tk, hp):
    """a prompt whose last token leaves a character incomplete keeps the stock stream (tokenizers 0.22's prefilled stream then returns
    the whole prompt text with the completing token; the tail stream would not)"""
    base = tk("Hello world, this is a test", add_special_tokens=False)["input_ids"] * 12
    emo = tk("\U0001F994", add_special_tokens=False)["input_ids"]
    assert len(emo) > 1
    p = base + emo[:1]
    assert hp.tail_start(tk._tokenizer, p, K) is None
    assert compare(tk, hp, p, emo[1:] + tk(" ok", add_special_tokens=False)["input_ids"], [1, 1, 1]) is False
    assert hp.tail_start(tk._tokenizer, base + emo, K) is not None


def test_no_safe_start_keeps_stock(tk, hp):
    """a window made only of continuation-byte tokens has no safe start: tail_start is None (both sides stock)"""
    b2u = hp._bytes_to_unicode()
    cont = tk._tokenizer.token_to_id(b2u[0x80])
    p = tk("hello world", add_special_tokens=False)["input_ids"] + [cont] * (K + 10)
    assert hp.tail_start(tk._tokenizer, p, K) is None
    assert compare(tk, hp, p, [cont, 65, 66], [1, 2]) is False


def test_customer_size_prompt_and_speed(tk, hp):
    """131,072-token prompts: identical text, and the first step costs well under 1 ms instead of tens of ms"""
    from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer

    r = random.Random(5)
    ids = corpus_ids(tk, r)
    while len(ids) < 140_000:
        ids += ids
    stock_init = getattr(FastIncrementalDetokenizer.__init__, "__wrapped__", FastIncrementalDetokenizer.__init__)
    for _ in range(4):
        # (a window with no safe start keeps the stock stream, on both sides: ``compare`` is False by design there; the corpus has such cuts, a quarter of the random ones. The cases below are cuts WITH a safe start)
        for _try in range(200):
            e = r.randrange(131_072, len(ids) - 200)
            if hp.tail_start(tk._tokenizer, ids[e - 131_072 : e], K) is not None:
                break
        else:
            raise AssertionError("no cut with a safe tail start in 200 tries")
        p, outs = ids[e - 131_072 : e], ids[e : e + 64]
        assert compare(tk, hp, p, outs, chunking(r, len(outs)))
    import tokenizers.decoders

    a = FastIncrementalDetokenizer.__new__(FastIncrementalDetokenizer)
    stock_init(a, tk, make_request(p, True, True))
    t0 = time.perf_counter()
    a.update([outs[0]], False)
    t1 = time.perf_counter()
    b = FastIncrementalDetokenizer.__new__(FastIncrementalDetokenizer)
    stock_init(b, tk, make_request(p, True, True))
    b.stream = tokenizers.decoders.DecodeStream(ids=list(p[hp.tail_start(b.tokenizer, p, K, True) :]), skip_special_tokens=True)
    t2 = time.perf_counter()
    b.update([outs[0]], False)
    t3 = time.perf_counter()
    print(f"first step: stock {1e3 * (t1 - t0):.2f} ms, tail {1e3 * (t3 - t2):.3f} ms")
    assert (t3 - t2) < 0.25 * (t1 - t0)


def test_install_switch(tk, hp, monkeypatch):
    """the flag installs the tail start on FastIncrementalDetokenizer; the stream then holds only the tail"""
    from vllm.v1.engine import detokenizer as dmod

    K = dmod.FastIncrementalDetokenizer
    saved = (K.__init__, K.update, K.get_next_output_text)
    try:
        monkeypatch.setenv("DSV41_HP_DETOK_TAIL", "1")
        hp.install()
        assert getattr(dmod.FastIncrementalDetokenizer.__init__, hp._PATCHED_ATTR, False)
        p = tk(mixed_text(random.Random(6), 20_000), add_special_tokens=False)["input_ids"]
        d = dmod.FastIncrementalDetokenizer(tk, make_request(p, True, True))
        d.update(p[:1], False)  # (works on a tail stream)
        assert hp.tail_start(d.tokenizer, p, hp_k()) is not None
    finally:
        K.__init__, K.update, K.get_next_output_text = saved


def test_per_token_methods_are_stock_without_verify(tk, hp, monkeypatch):
    """the lever patches only __init__ (a stream that starts at the prompt tail); update / get_next_output_text, which run for every
    token of every request, stay vLLM's own unless DSV41_HP_DETOK_VERIFY or DSV41_HP_LIVE asks for the shadow comparison"""
    import importlib

    from vllm.v1.engine import detokenizer as dmod

    K = dmod.FastIncrementalDetokenizer
    saved = (K.__init__, K.update, K.get_next_output_text)
    stock_update, stock_get = K.update, K.get_next_output_text
    try:
        monkeypatch.setenv("DSV41_HP_DETOK_TAIL", "1")
        monkeypatch.delenv("DSV41_HP_DETOK_VERIFY", raising=False)
        monkeypatch.delenv("DSV41_HP_LIVE", raising=False)
        h = importlib.reload(hp)
        h.install()
        assert getattr(K.__init__, h._PATCHED_ATTR, False)
        assert K.update is stock_update and K.get_next_output_text is stock_get
        r = random.Random(9)
        ids = corpus_ids(tk, r)
        e = next(c for c in range(20_000, 22_000) if h.tail_start(tk._tokenizer, ids[:c], hp_k()) is not None)
        p, outs = ids[:e], ids[e : e + 48]
        d = K(tk, make_request(p, True, True))
        ref = K.__new__(K)
        K.__init__.__wrapped__(ref, tk, make_request(p, True, True))
        ch = chunking(r, len(outs))
        assert stream_text(d, outs, ch) == stream_text(ref, outs, ch)
        assert not hasattr(d, "_hp_shadow")
        # (with the shadow comparison requested at boot the wrappers are installed)
        K.__init__, K.update, K.get_next_output_text = saved
        monkeypatch.setenv("DSV41_HP_DETOK_VERIFY", "1")
        h = importlib.reload(hp)
        h.install()
        assert K.update is not stock_update and K.get_next_output_text is not stock_get
    finally:
        K.__init__, K.update, K.get_next_output_text = saved
        monkeypatch.delenv("DSV41_HP_DETOK_TAIL", raising=False)
        monkeypatch.delenv("DSV41_HP_DETOK_VERIFY", raising=False)
        importlib.reload(hp)


def hp_k():
    return int(os.environ.get("DSV41_HP_DETOK_TAIL_K", "32"))


def test_live_switch_and_verify(tk, hp, monkeypatch, tmp_path):
    """DSV41_HP_LIVE: the flag files switch the tail start per request; DSV41_HP_DETOK_VERIFY counts 0 mismatches on mixed prompts and
    the streamed text equals a stock detokenizer's"""
    import importlib

    from vllm.v1.engine import detokenizer as dmod

    saved = (dmod.FastIncrementalDetokenizer.__init__, dmod.FastIncrementalDetokenizer.update, dmod.FastIncrementalDetokenizer.get_next_output_text)
    live = tmp_path / "live"
    live.mkdir()
    monkeypatch.setenv("DSV41_HP_LIVE", str(live))
    h = importlib.reload(hp)
    try:
        h.install()
        K = dmod.FastIncrementalDetokenizer
        stock_init = K.__init__.__wrapped__
        # (the live-switch path of the freeze-gate A/B keeps the per-token wrappers: the shadow comparison can be switched on by file)
        assert hasattr(K.update, "__wrapped__") and hasattr(K.get_next_output_text, "__wrapped__")
        r = random.Random(7)
        ids = corpus_ids(tk, r)
        for on, ver in ((0, 0), (1, 0), (1, 1)):
            (live / "DSV41_HP_DETOK_TAIL").write_text(str(on))
            (live / "DSV41_HP_DETOK_VERIFY").write_text(str(ver))
            time.sleep(0.01)
            before = dict(h._STATS)
            for _ in range(200):
                e = r.randrange(5000, len(ids) - 200)
                p, outs = ids[e - r.randint(100, 3000) : e], ids[e : e + r.randint(1, 64)]
                req = make_request(p, True, True)
                d = K(tk, req)
                ref = K.__new__(K)
                stock_init(ref, tk, req)
                ch = chunking(r, len(outs))
                assert stream_text(d, outs, ch) == stream_text(ref, outs, ch)
            got = {k: h._STATS[k] - before[k] for k in before}
            if on:
                assert got["tail"] > 150, got
            else:
                assert got["tail"] == 0, got
            assert got["mismatch"] == 0, got
            if ver:
                assert got["verified"] > 150, got
    finally:
        (dmod.FastIncrementalDetokenizer.__init__, dmod.FastIncrementalDetokenizer.update, dmod.FastIncrementalDetokenizer.get_next_output_text) = saved
        monkeypatch.delenv("DSV41_HP_LIVE")
        importlib.reload(hp)


def test_tail_stream_built_directly(tk, hp, monkeypatch):
    """with the flag the 131k-token prompt never enters a DecodeStream: the detokenizer's construction and first step together cost a
    small fraction of the stock ones, and the text is the same"""
    import importlib

    from vllm.v1.engine import detokenizer as dmod

    K = dmod.FastIncrementalDetokenizer
    saved = (K.__init__, K.update, K.get_next_output_text)
    monkeypatch.setenv("DSV41_HP_DETOK_TAIL", "1")
    h = importlib.reload(hp)
    try:
        h.install()
        r = random.Random(8)
        ids = corpus_ids(tk, r)
        while len(ids) < 140_000:
            ids += ids
        # (the cut must have a safe tail start: with none the stock stream is kept and there is nothing to speed up)
        cut = next(c for c in range(131_072, 131_072 + 2_000) if h.tail_start(tk._tokenizer, ids[:c], 32) is not None)
        p, outs = ids[:cut], ids[cut : cut + 32]
        req = make_request(p, True, True)
        t0 = time.perf_counter()
        a = K.__new__(K)
        K.__init__.__wrapped__(a, tk, req)
        a.update(outs[:1], False)
        t1 = time.perf_counter()
        b = K(tk, req)
        b.update(outs[:1], False)
        t2 = time.perf_counter()
        print(f"init + first step: stock {1e3 * (t1 - t0):.2f} ms, tail {1e3 * (t2 - t1):.3f} ms")
        assert (t2 - t1) < 0.1 * (t1 - t0)
        a.update(outs[1:], False)
        b.update(outs[1:], False)
        assert a.output_text == b.output_text
    finally:
        K.__init__, K.update, K.get_next_output_text = saved
        monkeypatch.delenv("DSV41_HP_DETOK_TAIL")
        importlib.reload(hp)
