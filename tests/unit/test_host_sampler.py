# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Checks that unseeded host rows sample from their largest logits only.

``TTTopKTopPSampler`` avoids sorting the full vocabulary for unseeded CPU rows:
rows with ``1 <= top_k <= 1024`` sample from each row's ``top_k + 64`` largest
logits, and rows without an active ``top_k`` and with ``top_p < 1`` sample from
the 1,024 largest logits whenever they cover ``top_p`` outside the float32
boundary tolerance. These tests compare both fast paths with vLLM's
full-vocabulary path: kept tokens, probabilities, sampled distributions,
per-row routing and fallback, float32 boundary edge cases, and full-path
fallback for batches outside those bounds. Where a top-p cut falls inside a
group of equal logits, both paths keep as many tokens with the same logits, but
may keep different members of the group because vLLM's sort leaves tie order
unspecified.
"""

from collections.abc import Iterator
from typing import NamedTuple

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

from vllm_tt_plugin import host_sampler
from vllm_tt_plugin.host_sampler import TTTopKTopPSampler
from vllm_tt_plugin.sample.topk_topp_sampler import TopKTopPSampler


@pytest.fixture(autouse=True)
def restore_global_rng() -> Iterator[None]:
    """Restores the global torch generator that unseeded rows draw from."""
    state = torch.get_rng_state()
    yield
    torch.set_rng_state(state)


def _logits(rows: int, vocab: int, scale: float, seed: int) -> torch.Tensor:
    """Returns deterministic Gaussian CPU logits of shape ``[rows, vocab]``."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, vocab, generator=generator) * scale


def _kept_and_probs(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns vLLM's full-vocabulary kept mask and probabilities, ``[B, V]``."""
    filtered = apply_top_k_top_p(logits.clone(), k, p)
    return torch.isfinite(filtered), filtered.softmax(dim=-1)


def _spy_full_path_rows(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Records the row count of each call that falls back to ``TopKTopPSampler``."""
    fallback_rows: list[int] = []
    original = TopKTopPSampler.forward_native

    def spy(
        self: TopKTopPSampler,
        values: torch.Tensor,
        generators: dict[int, torch.Generator],
        k: torch.Tensor | None,
        p: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        fallback_rows.append(values.shape[0])
        return original(self, values, generators, k, p)

    monkeypatch.setattr(TopKTopPSampler, "forward_native", spy)
    return fallback_rows


class FullPathCase(NamedTuple):
    """A batch that must take vLLM's full-vocabulary path without candidate sampling.

    Attributes
    ----------
    top_k : list[int] | None
        Per-row ``top_k``; ``None`` passes no top-k tensor.
    seeded_rows : tuple[int, ...]
        Rows that carry their own generator.
    tie_width : int
        Number of leading logits of row 0 set to one value, so that the k-th
        largest value continues past the candidates when it exceeds
        ``top_k + 64``.
    logprobs_mode : str
        The sampler's ``logprobs_mode``.
    top_p : float | None
        Per-row ``top_p``; ``None`` passes no top-p tensor.
    scale : float
        Standard deviation of the generated logits.
    vocab : int
        Vocabulary size of the batch.
    all_neg_inf : bool
        When ``True``, fill the entire logits tensor with ``-inf``.
    dtype : torch.dtype
        Dtype of the logits tensor passed to ``forward_native``.
    """

    top_k: list[int] | None
    seeded_rows: tuple[int, ...] = ()
    tie_width: int = 0
    logprobs_mode: str = "raw_logprobs"
    top_p: float | None = 0.9
    scale: float = 3.0
    vocab: int = 8000
    all_neg_inf: bool = False
    dtype: torch.dtype = torch.float32


FULL_PATH_CASES = {
    "partly_seeded": FullPathCase([20, 20], seeded_rows=(1,)),
    "no_top_k_no_top_p": FullPathCase(None, top_p=None),
    "no_top_k_p_one": FullPathCase(None, top_p=1.0),
    "no_top_k_flat": FullPathCase(None, top_p=0.95, scale=0.05),
    "no_top_k_small_vocab": FullPathCase(None, top_p=0.9, vocab=2048),
    "no_top_k_all_neg_inf": FullPathCase(None, top_p=0.95, all_neg_inf=True),
    "no_top_k_bfloat16": FullPathCase(None, top_p=0.9, scale=8.0, dtype=torch.bfloat16),
    "top_k_above_1024": FullPathCase([1025, 1025]),
    "candidates_cover_vocab": FullPathCase([20, 20], vocab=84),
    "tie_past_candidates": FullPathCase([20, 20], tie_width=200),
    "processed_logits": FullPathCase([20, 20], logprobs_mode="processed_logits"),
    "processed_logprobs": FullPathCase([20, 20], logprobs_mode="processed_logprobs"),
    "processed_logits_top_p_only": FullPathCase(None, logprobs_mode="processed_logits"),
    "processed_logprobs_top_p_only": FullPathCase(
        None, logprobs_mode="processed_logprobs"
    ),
}


class TestTopKCandidates:
    """Checks candidate filtering and sampling for unseeded small-``top_k`` rows."""

    @pytest.mark.parametrize("vocab", [12000, 248320])
    @pytest.mark.parametrize("scale", [1.0, 3.0, 6.0], ids=lambda s: f"scale{s}")
    @pytest.mark.parametrize("k", [1, 20, 50, 1024], ids=lambda k: f"k{k}")
    @pytest.mark.parametrize("p", [None, 0.5, 0.95, 1.0], ids=lambda p: f"p{p}")
    def test_candidates_keep_full_vocabulary_tokens_and_probabilities(
        self, vocab: int, scale: float, k: int, p: float | None
    ) -> None:
        """Matches vLLM's kept tokens and probabilities across k, p, and vocab."""
        logits = _logits(2, vocab, scale, seed=17)
        k_rows = torch.full((2,), k, dtype=torch.int32)
        p_rows = None if p is None else torch.full((2,), p)
        expected_kept, expected_probs = _kept_and_probs(logits, k_rows, p_rows)

        candidates = TTTopKTopPSampler()._top_k_candidates(
            logits.clone(), k_rows, p_rows
        )

        assert candidates is not None
        values, ids = candidates
        kept = torch.zeros_like(expected_kept).scatter_(1, ids, torch.isfinite(values))
        probs = torch.zeros_like(expected_probs).scatter_(
            1, ids, values.softmax(dim=-1)
        )
        assert torch.equal(kept, expected_kept)
        torch.testing.assert_close(probs, expected_probs, rtol=1e-5, atol=1e-7)

    def test_top_p_cut_inside_equal_logits_keeps_same_logits(self) -> None:
        """Keeps the same multiset of logits when top-p cuts inside tied values.

        Logits 2 and five 1s with top-k 6 and top-p 0.6 keep the 2 and two of
        the 1s; which two 1s stay depends on each path's sort of equal values.
        """
        logits = torch.full((1, 4096), float("-inf"))
        logits[0, :6] = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        k, p = torch.tensor([6], dtype=torch.int32), torch.tensor([0.6])
        expected = apply_top_k_top_p(logits.clone(), k, p)

        candidates = TTTopKTopPSampler()._top_k_candidates(logits.clone(), k, p)
        assert candidates is not None
        values, ids = candidates

        kept = values[torch.isfinite(values)]
        assert sorted(kept.tolist()) == sorted(
            expected[torch.isfinite(expected)].tolist()
        )
        assert sorted(kept.tolist()) == [1.0, 1.0, 2.0]
        assert set(ids[torch.isfinite(values)].tolist()) <= set(range(6))
        torch.testing.assert_close(
            kept.softmax(-1).sort().values,
            expected[torch.isfinite(expected)].softmax(-1).sort().values,
        )

    def test_sampled_frequencies_follow_full_vocabulary_probabilities(self) -> None:
        """Samples tokens at frequencies matching vLLM's top-k/top-p distribution."""
        vocab, rows, rounds = 4096, 2000, 10
        row = _logits(1, vocab, scale=3.0, seed=5)
        k = torch.full((rows,), 20, dtype=torch.int32)
        p = torch.full((rows,), 0.95)
        kept, probs = _kept_and_probs(row, k[:1], p[:1])
        sampler = TTTopKTopPSampler()
        torch.manual_seed(7)

        counts = torch.zeros(vocab)
        for _ in range(rounds):
            tokens, scores = sampler(row.expand(rows, vocab).contiguous(), {}, k, p)
            assert scores is None
            counts += torch.bincount(tokens, minlength=vocab)

        assert bool((counts[~kept[0]] == 0).all())
        torch.testing.assert_close(
            counts / (rows * rounds), probs[0], rtol=0, atol=0.01
        )

    def test_mixed_top_k_and_top_p_rows_sample_only_kept_tokens(self) -> None:
        """Respects per-row top_k and top_p bounds in a heterogeneous top-k batch."""
        logits = _logits(4, 12000, scale=3.0, seed=9)
        k = torch.tensor([1, 20, 50, 1024], dtype=torch.int32)
        p = torch.tensor([0.5, 0.95, 1.0, 0.9])
        kept, _ = _kept_and_probs(logits, k, p)
        sampler = TTTopKTopPSampler()
        torch.manual_seed(3)

        for _ in range(50):
            tokens, _ = sampler(logits.clone(), {}, k, p)
            assert kept[torch.arange(4), tokens].all()
        assert torch.equal(tokens[0], logits[0].argmax())

    def test_candidate_rows_do_not_call_full_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keeps eligible unseeded top-k batches off vLLM's full-vocabulary path."""

        def full_vocabulary(*args: object) -> None:
            raise AssertionError("an unseeded top-k batch reached the full path")

        monkeypatch.setattr(TopKTopPSampler, "forward_native", full_vocabulary)
        k = torch.full((2,), 20, dtype=torch.int32)

        tokens, scores = TTTopKTopPSampler()(_logits(2, 8000, 3.0, seed=1), {}, k, None)

        assert tokens.shape == (2,)
        assert scores is None


class TestTopPCandidates:
    """Checks candidate filtering, float32 boundaries, and sampling for top-p rows."""

    @pytest.mark.parametrize(
        "p_value",
        [0.0, 0.5, 0.9, 0.95, 0.99],
        ids=lambda p: f"p{p}",
    )
    def test_peaked_rows_match_full_filter(
        self, monkeypatch: pytest.MonkeyPatch, p_value: float
    ) -> None:
        """Matches vLLM's kept mask and probabilities for peaked top-p-only rows."""
        monkeypatch.setattr(host_sampler, "_TOP_P_CANDIDATES", 256)
        logits = _logits(4, 8192, scale=12.0, seed=5)
        p = torch.full((4,), p_value)
        expected_kept, expected_probs = _kept_and_probs(logits, None, p)

        result = TTTopKTopPSampler()._top_p_candidates(logits.clone(), p)
        assert result is not None
        values, ids, exact = result

        assert bool(exact.all()), f"expected all peaked rows exact for p={p_value}"
        kept = torch.zeros_like(expected_kept).scatter_(1, ids, torch.isfinite(values))
        probs = torch.zeros_like(expected_probs).scatter_(
            1, ids, values.softmax(dim=-1)
        )
        assert torch.equal(kept, expected_kept)
        torch.testing.assert_close(probs, expected_probs, rtol=1e-5, atol=1e-6)

    def test_tied_cut_crossing_candidate_limit_keeps_same_logits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keeps the same multiset of logits when ties extend past C candidates."""
        monkeypatch.setattr(host_sampler, "_TOP_P_CANDIDATES", 64)
        logits = torch.full((1, 4096), float("-inf"))
        logits[0, 0] = 2.0
        logits[0, 1:201] = 1.0
        p = torch.tensor([0.2])
        expected = apply_top_k_top_p(logits.clone(), None, p)

        result = TTTopKTopPSampler()._top_p_candidates(logits.clone(), p)
        assert result is not None
        values, ids, exact = result
        assert bool(exact[0])

        kept = values[0, torch.isfinite(values[0])]
        expected_kept = expected[0, torch.isfinite(expected[0])]
        assert sorted(kept.tolist()) == sorted(expected_kept.tolist())
        assert set(ids[0, torch.isfinite(values[0])].tolist()) <= set(range(201))

    @pytest.mark.parametrize(
        ("shift", "p_value", "expected_count"),
        [
            pytest.param(50_000.0, 0.665, 1, id="low-temp-5e4"),
            pytest.param(1e6, 0.665, 1, id="large-positive-1e6-p0.665"),
            pytest.param(1e6, 0.909, 2, id="large-positive-1e6-p0.909"),
            pytest.param(-1e6, 0.909, 2, id="large-negative-1e6-p0.909"),
        ],
    )
    def test_large_magnitude_logits_match_full_filter(
        self, shift: float, p_value: float, expected_count: int
    ) -> None:
        """Avoids logsumexp precision loss when logits carry a large constant shift."""
        logits = torch.full((1, 4096), float("-inf"))
        logits[0, :3] = torch.tensor([shift, shift - 1.0, shift - 2.0])
        p = torch.tensor([p_value])
        expected_kept, expected_probs = _kept_and_probs(logits, None, p)

        result = TTTopKTopPSampler()._top_p_candidates(logits.clone(), p)
        assert result is not None
        values, ids, exact = result
        assert bool(exact[0])

        kept = torch.zeros_like(expected_kept).scatter_(1, ids, torch.isfinite(values))
        probs = torch.zeros_like(expected_probs).scatter_(
            1, ids, values.softmax(dim=-1)
        )
        assert int(kept.sum().item()) == expected_count
        assert torch.equal(kept, expected_kept)
        torch.testing.assert_close(probs, expected_probs, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize(
        ("logits", "p_value"),
        [
            pytest.param(
                torch.cat(
                    [
                        torch.log(torch.tensor([0.6, 0.4])),
                        torch.full((4094,), float("-inf")),
                    ]
                ).unsqueeze(0),
                0.6,
                id="distinct-float32-boundary",
            ),
            pytest.param(
                torch.cat(
                    [torch.tensor([0.0, -0.3]), torch.full((249_998,), -11.0)]
                ).unsqueeze(0),
                0.1688688,
                id="large-vocab-tail-cumsum-drift",
            ),
        ],
    )
    def test_boundary_ambiguous_rows_fall_back_to_full_path(
        self, logits: torch.Tensor, p_value: float
    ) -> None:
        """Falls back with identical tokens and RNG state on float32-ambiguous cuts."""
        p = torch.tensor([p_value], dtype=torch.float32)

        result = TTTopKTopPSampler()._top_p_candidates(logits.clone(), p)
        assert result is not None
        _, _, exact = result
        assert not bool(exact[0])

        torch.manual_seed(17)
        exp_tok, _ = TopKTopPSampler().forward_native(logits.clone(), {}, None, p)
        exp_rng = torch.get_rng_state()
        torch.manual_seed(17)
        act_tok, act_scores = TTTopKTopPSampler()(logits.clone(), {}, None, p)

        assert act_scores is None
        assert torch.equal(act_tok, exp_tok)
        assert torch.equal(torch.get_rng_state(), exp_rng)

    @pytest.mark.parametrize("use_fp64_gumbel", [False, True])
    @pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "raw_logits"])
    def test_supports_fp64_gumbel_and_raw_logprobs_modes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        use_fp64_gumbel: bool,
        logprobs_mode: str,
    ) -> None:
        """Keeps peaked top-p rows on the fast path for raw modes and Gumbel dtypes."""

        def full_vocabulary(*args: object) -> None:
            raise AssertionError("peaked unseeded top-p row reached the full path")

        monkeypatch.setattr(TopKTopPSampler, "forward_native", full_vocabulary)
        logits = _logits(2, 8192, scale=8.0, seed=31)
        p = torch.full((2,), 0.9)
        sampler = TTTopKTopPSampler(
            logprobs_mode=logprobs_mode, use_fp64_gumbel=use_fp64_gumbel
        )

        tokens, scores = sampler(logits.clone(), {}, None, p)
        assert tokens.shape == (2,)
        assert scores is None

    def test_sampled_frequencies_follow_full_vocabulary_probabilities(self) -> None:
        """Samples top-p-only rows at frequencies matching vLLM's probabilities."""
        vocab, rows, rounds = 4096, 2000, 10
        row = _logits(1, vocab, scale=6.0, seed=5)
        p = torch.full((rows,), 0.95)
        kept, probs = _kept_and_probs(row, None, p[:1])
        sampler = TTTopKTopPSampler()
        torch.manual_seed(7)

        counts = torch.zeros(vocab)
        for _ in range(rounds):
            tokens, scores = sampler(row.expand(rows, vocab).contiguous(), {}, None, p)
            assert scores is None
            counts += torch.bincount(tokens, minlength=vocab)

        assert bool((counts[~kept[0]] == 0).all())
        torch.testing.assert_close(
            counts / (rows * rounds), probs[0], rtol=0, atol=0.01
        )


class TestUnseededRouting:
    """Checks per-row fallback and mixed-batch dispatch in ``_sample_unseeded``."""

    def test_top_p_batch_falls_back_per_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sends only uncovered top-p rows to ``TopKTopPSampler.forward_native``."""
        torch.manual_seed(9)
        monkeypatch.setattr(host_sampler, "_TOP_P_CANDIDATES", 64)
        logits = torch.full((2, 4096), float("-inf"))
        logits[0, [3, 77]] = torch.tensor([0.75, 0.25]).log()
        logits[1, 1000:2024] = 0.0
        p = torch.tensor([0.95, 0.95])
        fallback_rows = _spy_full_path_rows(monkeypatch)
        sampler = TTTopKTopPSampler()

        for _ in range(30):
            tokens, scores = sampler(logits.clone(), {}, None, p)
            assert scores is None
            assert tokens[0].item() in (3, 77)
            assert 1000 <= tokens[1].item() < 2024

        assert fallback_rows == [1] * 30

    def test_mixed_batch_routes_top_k_top_p_and_fallback_per_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Routes top_k, peaked top_p, flat top_p, and large top_k rows per row."""
        torch.manual_seed(13)
        vocab = 8192
        monkeypatch.setattr(host_sampler, "_TOP_P_CANDIDATES", 64)
        logits = _logits(4, vocab, scale=6.0, seed=19)
        logits[2] = _logits(1, vocab, scale=0.05, seed=23)[0]
        k = torch.tensor([20, vocab, vocab, 1025], dtype=torch.int32)
        p = torch.tensor([0.95, 0.95, 0.95, 0.95])
        expected_kept, _ = _kept_and_probs(logits, k, p)
        fallback_rows = _spy_full_path_rows(monkeypatch)
        sampler = TTTopKTopPSampler()

        for _ in range(25):
            tokens, scores = sampler(logits.clone(), {}, k, p)
            assert scores is None
            assert expected_kept[torch.arange(4), tokens].all()

        assert fallback_rows == [2] * 25


class TestFullPathFallback:
    """Checks that ineligible batches match vLLM's full-vocabulary path identically."""

    @pytest.mark.parametrize(
        "case", FULL_PATH_CASES.values(), ids=list(FULL_PATH_CASES.keys())
    )
    def test_batches_outside_bounds_match_full_path_exactly(
        self, case: FullPathCase
    ) -> None:
        """Matches tokens, processed scores, and RNG state when no fast path applies."""
        if case.all_neg_inf:
            logits = torch.full((2, case.vocab), float("-inf"), dtype=case.dtype)
        else:
            logits = _logits(2, case.vocab, scale=case.scale, seed=1).to(case.dtype)
            logits[0, : case.tie_width] = 50.0
        k = None if case.top_k is None else torch.tensor(case.top_k, dtype=torch.int32)
        p = None if case.top_p is None else torch.full((2,), case.top_p)

        if not case.seeded_rows:
            assert (
                TTTopKTopPSampler(case.logprobs_mode)._sample_unseeded(
                    logits.clone(), k, p
                )
                is None
            )

        def sample(
            sampler: TopKTopPSampler,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
            torch.manual_seed(11)
            generators = {
                row: torch.Generator().manual_seed(100 + row)
                for row in case.seeded_rows
            }
            tokens, scores = sampler.forward_native(logits.clone(), generators, k, p)
            return tokens, scores, torch.get_rng_state()

        expected = sample(TopKTopPSampler(case.logprobs_mode))
        actual = sample(TTTopKTopPSampler(case.logprobs_mode))

        assert torch.equal(actual[0], expected[0])
        if expected[1] is None:
            assert actual[1] is None
        else:
            assert torch.equal(actual[1], expected[1])
        assert torch.equal(actual[2], expected[2])
