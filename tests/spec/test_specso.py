# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Host-only tests of mode m3 (``DSV41_SPECSO``): structured rows speculate on
the masked verify, with per-position masks built by the runner's copy of each
grammar from the drafts the model verifies (``vllm_tt_plugin.specso``).

The grammar here is a toy (a token is allowed when it is the next one of a
fixed sequence, or any even token past it), so no tokenizer is needed; the
closed loop over the real tokenizer and xgrammar is in tt-metal
``tests/test_specso_cpu.py``.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.specso import GrammarMirror, SpecSOMasks

WORDS = 4


class ToyGrammar:
    """Allowed next token: SEQ[pos] inside SEQ, then any even token."""

    SEQ = [5, 9, 3]

    def __init__(self):
        self.hist = []

    def _ok(self, t):
        p = len(self.hist)
        return t == self.SEQ[p] if p < len(self.SEQ) else t % 2 == 0

    def accept_tokens(self, request_id, tokens):
        for t in tokens:
            if not self._ok(int(t)):
                return False
            self.hist.append(int(t))
        return True

    def rollback(self, k):
        del self.hist[len(self.hist) - k :]

    def is_terminated(self):
        return False

    def fill_bitmask(self, bitmask, idx):
        bits = torch.zeros(32 * WORDS, dtype=torch.bool)
        p = len(self.hist)
        if p < len(self.SEQ):
            bits[self.SEQ[p]] = True
        else:
            bits[0::2] = True
        w = torch.zeros(WORDS, dtype=torch.int64)
        for t in torch.nonzero(bits).flatten().tolist():
            w[t // 32] |= 1 << (t % 32)
        bitmask[idx] = (w - ((w >> 31) & 1) * (1 << 32)).to(torch.int32)


class ToyManager:
    reasoner_cls = None
    enable_in_reasoning = False
    tokenizer = None

    def __init__(self, ready=True):
        self.ready = ready

    def grammar_init(self, req):
        req.structured_output_request.grammar = ToyGrammar() if self.ready else None


def _sp(structured=True):
    return SamplingParams(
        temperature=0.0,
        structured_outputs=StructuredOutputsParams(regex="[a-z]+")
        if structured
        else None,
    )


def _engine_block(states, width, mirror_like=True):
    """The scheduler's block: column 0 = the toy grammar after each output."""
    W = len(states)
    blk = torch.full((W, width, WORDS), -1, dtype=torch.int32)
    for i, st in enumerate(states):
        if st.sampling_params.structured_outputs is None:
            continue
        g = ToyGrammar()
        assert g.accept_tokens("x", st.output_token_ids)
        g.fill_bitmask(blk[i], 0)
    return blk


def _setup(outputs, structured=None, ready=True, end_ids=frozenset()):
    structured = structured or [True] * len(outputs)
    reqs = {
        f"r{i}": SimpleNamespace(sampling_params=_sp(s), output_token_ids=list(o))
        for i, (o, s) in enumerate(zip(outputs, structured))
    }
    mirror = GrammarMirror(manager=ToyManager(ready), max_drafts=5)
    mirror.end_ids = end_ids
    states = [reqs[f"r{i}"] for i in range(len(outputs))]
    return mirror, reqs, states


def _expect(out, drafts, width):
    """Reference masks: the toy grammar's column j after the first j drafts,
    the failed column copied after a rejected draft; columns past the
    bonus column (a row with fewer drafts than the block) all ones, never committed."""
    g = ToyGrammar()
    assert g.accept_tokens("x", out)
    exp = torch.full((width, WORDS), -1, dtype=torch.int32)
    failed = None
    for j in range(min(width, len(drafts) + 1)):
        if failed is not None:
            exp[j] = exp[failed]
            continue
        g.fill_bitmask(exp, j)
        if j < len(drafts):
            if g.accept_tokens("x", [drafts[j]]):
                continue
            failed = j
    return exp


@pytest.mark.parametrize(
    "out,drafts",
    [
        ([], [5, 9, 3, 2, 4]),
        ([5], [9, 3, 7, 2, 4]),
        ([5, 9, 3], [2, 4, 6, 8, 10]),
        ([5, 9, 3, 2], [1, 2, 4, 6, 8]),
        ([5, 9], []),
    ],
)
def test_masks_follow_the_verified_drafts(out, drafts):
    mirror, reqs, states = _setup([out])
    prov = SpecSOMasks(mirror, _engine_block(states, 6), ["r0"], reqs)
    assert prov.active_rows([0]) == [0]
    block, caps = prov.build({0: drafts}, 6)
    assert caps == {}
    assert torch.equal(block[0], _expect(out, drafts, 6))
    assert (
        mirror._grammar(mirror.entries["r0"]).hist == out
    )  # (left where the committed output is)


def test_the_copy_follows_the_committed_output_across_rounds():
    mirror, reqs, states = _setup([[]])
    for out in ([5], [5, 9, 3], [5, 9, 3, 2, 4, 6]):
        reqs["r0"].output_token_ids[:] = out
        prov = SpecSOMasks(mirror, _engine_block(states, 4), ["r0"], reqs)
        block, caps = prov.build({0: [2, 4, 6]}, 4)
        assert caps == {} and torch.equal(block[0], _expect(out, [2, 4, 6], 4))


def test_rows_without_a_grammar_stay_all_ones_and_uncapped():
    mirror, reqs, states = _setup([[5], [1, 2, 3]], structured=[True, False])
    prov = SpecSOMasks(mirror, _engine_block(states, 4), ["r0", "r1"], reqs)
    assert prov.active_rows([0, 1]) == [0]
    assert prov.free_caps({0: [9, 3], 1: [7, 7]}) == {}
    block, caps = prov.build({0: [9, 3], 1: [7, 7]}, 4)
    assert caps == {} and bool((block[1] == -1).all())


def test_a_copy_not_ready_serves_the_row_as_m1():
    mirror, reqs, states = _setup([[5]], ready=False)
    eb = _engine_block(states, 4)
    prov = SpecSOMasks(mirror, eb, ["r0"], reqs)
    block, caps = prov.build({0: [9, 3, 2]}, 4)
    assert (
        caps == {0: 0}
        and torch.equal(block[0, 0], eb[0, 0])
        and bool((block[0, 1:] == -1).all())
    )
    assert mirror.stats["fallback"] == 1


def test_without_a_copy_every_structured_row_is_m1():
    mirror, reqs, states = _setup([[5], [5, 9]])
    eb = _engine_block(states, 4)
    eb[1, 0] = -1  # (row 1 not restricted yet)
    prov = SpecSOMasks(None, eb, ["r0", "r1"], reqs)
    assert prov.free_caps({0: [9], 1: [3, 2]}) == {1: 0}
    block, caps = prov.build({0: [9], 1: [3, 2]}, 4)
    assert caps == {0: 0} and torch.equal(block[0, 0], eb[0, 0])
    assert bool((block[0, 1:] == -1).all()) and bool((block[1] == -1).all())


class _Broken(ToyManager):
    def grammar_init(self, req):
        raise ValueError("Unsupported structured output backend: None")


def test_a_grammar_that_cannot_be_built_serves_the_row_as_m1():
    reqs = {"r0": SimpleNamespace(sampling_params=_sp(), output_token_ids=[5])}
    mirror = GrammarMirror(manager=_Broken(), max_drafts=5)
    eb = _engine_block([reqs["r0"]], 4)
    prov = SpecSOMasks(mirror, eb, ["r0"], reqs)
    block, caps = prov.build({0: [9, 3]}, 4)
    assert caps == {0: 0} and torch.equal(block[0, 0], eb[0, 0])


def test_a_copy_that_disagrees_with_the_scheduler_is_rebuilt():
    mirror, reqs, states = _setup([[5, 9]])
    prov = SpecSOMasks(mirror, _engine_block(states, 4), ["r0"], reqs)
    prov.build({0: [3]}, 4)
    mirror._grammar(mirror.entries["r0"]).hist.append(
        3
    )  # the copy runs one token ahead
    reqs["r0"].output_token_ids.append(3)
    prov = SpecSOMasks(mirror, _engine_block(states, 4), ["r0"], reqs)
    block, caps = prov.build(
        {0: [2, 4]}, 4
    )  # (sync sees the last token and moves on; column 0 then differs)
    assert caps == {0: 0} and mirror.stats["fallback"] == 1
    prov = SpecSOMasks(mirror, _engine_block(states, 4), ["r0"], reqs)
    block, caps = prov.build({0: [2, 4]}, 4)
    assert caps == {} and mirror.stats["rebuilds"] >= 1
    assert torch.equal(block[0], _expect([5, 9, 3], [2, 4], 4))


def test_reasoning_rows_stop_before_the_end_token():
    mirror, reqs, states = _setup([[], []], end_ids=frozenset({77}))
    eb = torch.full(
        (2, 6, WORDS), -1, dtype=torch.int32
    )  # the scheduler does not restrict either row yet
    prov = SpecSOMasks(mirror, eb, ["r0", "r1"], reqs)
    assert prov.active_rows([0, 1]) == []
    assert prov.free_caps({0: [11, 12, 77, 5, 9], 1: [11, 12, 13]}) == {0: 2}
    mirror.end_ids = (
        None  # a parser whose end ids are unknown: no draft is accepted before the end
    )
    prov = SpecSOMasks(mirror, eb, ["r0", "r1"], reqs)
    assert prov.free_caps({0: [11], 1: [12]}) == {0: 0, 1: 0}


def test_the_grammar_starts_after_the_reasoning_end():
    mirror, reqs, states = _setup([[40, 41, 77, 5]], end_ids=frozenset({77}))
    eb = torch.full((1, 4, WORDS), -1, dtype=torch.int32)
    g = ToyGrammar()
    g.accept_tokens("x", [5])
    g.fill_bitmask(eb[0], 0)
    prov = SpecSOMasks(mirror, eb, ["r0"], reqs)
    block, caps = prov.build({0: [9, 3]}, 4)
    assert caps == {} and torch.equal(block[0], _expect([5], [9, 3], 4))


# ---- mode selection --------------------------------------------------------


def _model(draft_masks=True, cap=True):
    return SimpleNamespace(
        model_capabilities={
            "supports_verify_grammar_bitmask": True,
            "supports_verify_grammar_draft_masks": cap,
        },
        verify_grammar_enabled=True,
        verify_grammar_positions=False,
        verify_grammar_draft_masks=draft_masks,
    )


def _runner(model, requests=None):
    runner = SimpleNamespace(model=model, requests=requests or {})
    runner.input_batch = SimpleNamespace()
    runner._request_is_argmax_certifiable = (
        TTModelRunner._request_is_argmax_certifiable.__get__(runner)
    )
    runner._request_is_speculable = TTModelRunner._request_is_speculable.__get__(runner)
    runner._proposed_draft_token_ids = {}
    runner._spec_accept_modes = ("argmax_ids",)
    return runner


def test_m3_needs_the_switch_and_the_model(monkeypatch):
    monkeypatch.setenv("VLLM_TT_STRUCTURED_SPEC", "1")
    monkeypatch.setenv("VLLM_TT_STRUCTURED_M2", "0")
    monkeypatch.delenv("VLLM_TT_STRUCTURED_MODE_FILE", raising=False)
    monkeypatch.delenv("DSV41_SPECSO", raising=False)
    assert (
        TTModelRunner._structured_mode(_runner(_model())) == "m1"
    )  # flag off: today's catalog mode
    monkeypatch.setenv("DSV41_SPECSO", "1")
    assert TTModelRunner._structured_mode(_runner(_model())) == "m3"
    assert TTModelRunner._structured_mode(_runner(_model(draft_masks=False))) == "m1"
    assert TTModelRunner._structured_mode(_runner(_model(cap=False))) == "m1"
    monkeypatch.setenv("VLLM_TT_STRUCTURED_SPEC", "0")
    assert TTModelRunner._structured_mode(_runner(_model())) == "m0"


def test_m3_structured_rows_speculate(monkeypatch):
    monkeypatch.setenv("VLLM_TT_STRUCTURED_SPEC", "1")
    monkeypatch.setenv("DSV41_SPECSO", "1")
    monkeypatch.delenv("VLLM_TT_STRUCTURED_MODE_FILE", raising=False)
    requests = {"s": SimpleNamespace(sampling_params=_sp(), output_token_ids=[])}
    runner = _runner(_model(), requests)
    TTModelRunner._publish_draft(runner, "s", [1, 2, 3])
    assert runner._proposed_draft_token_ids["s"] == [1, 2, 3]
    assert TTModelRunner._request_is_structured_verify_row(runner, "s")
    assert not TTModelRunner._request_is_masked_verify_structured(runner, "s")


def test_mode_file_selects_m3_live(monkeypatch, tmp_path):
    f = tmp_path / "mode"
    monkeypatch.setenv("VLLM_TT_STRUCTURED_MODE_FILE", str(f))
    monkeypatch.setenv("VLLM_TT_STRUCTURED_SPEC", "1")
    monkeypatch.setenv("VLLM_TT_STRUCTURED_M2", "0")
    monkeypatch.delenv("DSV41_SPECSO", raising=False)
    runner = _runner(_model())
    for word, want in (("m3", "m3"), ("m1", "m1"), ("m3", "m3")):
        f.write_text(word)
        runner.__dict__.pop("_struct_mode_file_cache", None)
        assert TTModelRunner._structured_mode(runner) == want
    f.write_text("m3")
    runner = _runner(_model(draft_masks=False))
    assert TTModelRunner._structured_mode(runner) == "m1"


def test_specso_input_hands_the_model_a_provider(monkeypatch):
    from vllm_tt_plugin import model_runner as MR

    eb = torch.full((2, 4, WORDS), -1, dtype=torch.int32)
    runner = SimpleNamespace(
        vllm_config=None,
        _num_speculative_tokens=3,
        requests={},
        _reorder_grammar_bitmask=lambda go, mi, lane_total: eb,
    )
    runner._specso_mirror = GrammarMirror(manager=ToyManager(), max_drafts=3)
    mi = SimpleNamespace(row_req_ids=["a", "b"], grammar_bitmask=[None])
    monkeypatch.setattr(
        MR, "replace", lambda obj, **kw: SimpleNamespace(**{**vars(obj), **kw})
    )
    out = TTModelRunner._specso_input(runner, mi, object())
    prov = out.grammar_bitmask[0]
    assert (
        getattr(prov, "specso", False)
        and prov.engine_block is eb
        and prov.mirror is runner._specso_mirror
    )


def test_walk_stops_at_the_model_caps():
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.int32)
    ids.accept_caps = torch.tensor([0, 2, 4], dtype=torch.int32)
    mi = SimpleNamespace(
        spec_mode="argmax_ids",
        row_req_ids=["a", "b", "c"],
        draft_token_ids=torch.tensor([[1, 2, 3]] * 3, dtype=torch.int32),
        num_valid_drafts=torch.tensor([3, 3, 3], dtype=torch.int32),
        max_num_logprobs=[None],
    )
    walk = TTModelRunner.walk_spec_acceptance(SimpleNamespace(), mi, ids)
    assert walk.counts.tolist() == [1, 3, 4]
    del ids.accept_caps
    assert TTModelRunner.walk_spec_acceptance(
        SimpleNamespace(), mi, ids
    ).counts.tolist() == [4, 4, 4]
