# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Native CPU sampling for the host sampler that ``create_host_sampler`` builds.

``TTTopKTopPSampler`` keeps vLLM's top-k/top-p results with less host work:
unseeded rows with a small ``top_k`` sample from each row's ``top_k + 64``
largest logits, unseeded rows without an active ``top_k`` and with ``top_p < 1``
sample from the 1,024 largest logits whenever they cover ``top_p`` outside the
boundary tolerance, and seeded rows use bounded, speculative noise prepared on
worker threads.
"""

import os
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Lock

import torch
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

from vllm_tt_plugin.sample.sampler import Sampler
from vllm_tt_plugin.sample.topk_topp_sampler import (
    TopKTopPSampler,
    random_sample,
    sample_with_exponential_noise,
)

# Candidates taken past a row's top_k, so that ties at the k-th largest logit
# usually stay inside them.
_TOP_K_CANDIDATE_MARGIN = 64
# The largest top_k sampled from candidates; a row with a larger finite top_k
# sorts the vocabulary.
_TOP_K_CANDIDATE_MAX_K = 1024
# Largest logits read before sorting the whole vocabulary for unseeded top-p
# rows without an active top_k.
_TOP_P_CANDIDATES = 1024
# Minimum vocabulary size for attempting top-p candidate selection.
_TOP_P_MIN_VOCAB = 4096
# Base margin around 1 - p for float32 rounding differences between candidate
# cumulative sums and full-vocabulary softmax+cumsum. _top_p_candidates adds a
# tail-scaled term for sequential float32 cumsum drift over outside tokens.
_TOP_P_BOUNDARY_TOL = 1e-4


@dataclass
class _PrefetchedNoise:
    state: torch.Tensor
    vocab: int
    size_bytes: int
    future: Future


class TTTopKTopPSampler(TopKTopPSampler):
    def __init__(self, logprobs_mode="raw_logprobs", use_fp64_gumbel=False):
        super().__init__(logprobs_mode, use_fp64_gumbel)
        self._sampling_pool = None
        self._noise_cache = OrderedDict()
        self._cached_bytes = 0
        self._max_prefetch_bytes = 64 * 1024 * 1024
        self._sampling_lock = Lock()

    def _prepare_noise(self, state, vocab):
        # Workers only advance private clones. Preparing or discarding noise
        # must not consume a live request's RNG, including after cancellation.
        clone = torch.Generator(device="cpu").set_state(state)
        dtype = torch.float64 if self.use_fp64_gumbel else torch.float32

        def generate():
            noise = torch.empty(vocab, dtype=dtype)
            noise.exponential_(generator=clone)
            return noise, clone.get_state()

        size = vocab * (8 if self.use_fp64_gumbel else 4)
        return _PrefetchedNoise(
            state, vocab, size, self._sampling_pool.submit(generate)
        )

    def forward_native(
        self,
        logits: torch.Tensor,
        generators: dict[int, torch.Generator],
        k: torch.Tensor | None,
        p: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Sample one token per row under vLLM's top-k/top-p semantics.

        A batch without seeded rows routes through ``_sample_unseeded``, which
        samples small ``top_k`` rows from ``_top_k_candidates`` and unseeded
        ``top_p``-only rows from ``_top_p_candidates`` with per-row fallback to
        vLLM's full-vocabulary path, drawing noise from the global torch
        generator as vLLM does for unseeded rows. A batch whose rows all carry
        distinct CPU generators samples through ``_sample_seeded``. Every other
        batch takes vLLM's ``TopKTopPSampler.forward_native``.

        Parameters
        ----------
        logits : torch.Tensor
            Host logits after temperature, float32 ``[B, V]``. The seeded and
            vLLM paths may modify it in place.
        generators : dict of int to torch.Generator
            Generators of the seeded rows, keyed by row.
        k : torch.Tensor or None
            Per-row ``top_k``, integer ``[B]``, or ``None`` without top-k.
        p : torch.Tensor or None
            Per-row ``top_p``, float32 ``[B]``, or ``None`` without top-p.

        Returns
        -------
        tuple
            Sampled token ids ``[B]``, and the processed scores ``[B, V]``
            that a ``processed_*`` ``logprobs_mode`` asks for, else ``None``.
        """
        if not generators:
            sampled = self._sample_unseeded(logits, k, p)
            if sampled is not None:
                return sampled, None
        batch, vocab = logits.shape
        if (
            logits.device.type != "cpu"
            or batch == 0
            or vocab < 4096
            or set(generators) != set(range(batch))
            or len({id(gen) for gen in generators.values()}) != batch
            or any(gen.device.type != "cpu" for gen in generators.values())
        ):
            return super().forward_native(logits, generators, k, p)

        # A request generator may move to a different batch row. Cache by the
        # generator itself, and verify its complete state before reusing noise.
        with self._sampling_lock:
            return self._sample_seeded(logits, generators, k, p)

    def _sample_candidates(
        self, values: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """Draw one token per row from masked candidate logits and token ids."""
        probs = values.softmax(dim=-1, dtype=torch.float32)
        picked = random_sample(probs, {}, self.use_fp64_gumbel)
        return ids.gather(1, picked.unsqueeze(1)).squeeze(1)

    def _sample_unseeded(
        self,
        logits: torch.Tensor,
        k: torch.Tensor | None,
        p: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Sample unseeded CPU rows through top-k and top-p candidate paths.

        Parameters
        ----------
        logits : torch.Tensor
            Host logits after temperature, float32 ``[B, V]``.
        k : torch.Tensor or None
            Per-row ``top_k``, integer ``[B]``, or ``None`` without top-k.
        p : torch.Tensor or None
            Per-row ``top_p``, float32 ``[B]``, or ``None`` without top-p.

        Returns
        -------
        torch.Tensor or None
            Sampled token ids ``[B]`` when at least one row uses a candidate
            fast path (falling back per row to ``super().forward_native`` for
            remaining rows), or ``None`` when the entire batch must run the
            full-vocabulary path.
        """
        batch, vocab = logits.shape
        if (
            logits.device.type != "cpu"
            or batch == 0
            or self.logprobs_mode in PROCESSED_LOGPROBS_MODES
        ):
            return None

        if (
            k is not None
            and int(k.min()) >= 1
            and int(k.max()) <= _TOP_K_CANDIDATE_MAX_K
        ):
            candidates = self._top_k_candidates(logits, k, p)
            if candidates is not None:
                return self._sample_candidates(*candidates)
            return None

        if k is None:
            if p is None or vocab < _TOP_P_MIN_VOCAB:
                return None
            top_p = self._top_p_candidates(logits, p)
            if top_p is None:
                return None
            values, ids, exact = top_p
            if not exact.any():
                return None
            if exact.all():
                return self._sample_candidates(values, ids)
            tokens = torch.empty(batch, dtype=torch.long)
            tokens[exact] = self._sample_candidates(values[exact], ids[exact])
            rest = ~exact
            tokens[rest] = super().forward_native(logits[rest], {}, None, p[rest])[0]
            return tokens

        small_k = (k >= 1) & (k <= _TOP_K_CANDIDATE_MAX_K)
        top_p_only = (
            (k >= vocab) & (p >= 0.0) & (p < 1.0)
            if p is not None and vocab >= _TOP_P_MIN_VOCAB
            else torch.zeros(batch, dtype=torch.bool)
        )
        if not (small_k.any() or top_p_only.any()):
            return None

        tokens = torch.empty(batch, dtype=torch.long)
        done = torch.zeros(batch, dtype=torch.bool)

        if small_k.any():
            sub_p = None if p is None else p[small_k]
            candidates = self._top_k_candidates(logits[small_k], k[small_k], sub_p)
            if candidates is not None:
                tokens[small_k] = self._sample_candidates(*candidates)
                done[small_k] = True

        if p is not None and top_p_only.any():
            top_p = self._top_p_candidates(logits[top_p_only], p[top_p_only])
            if top_p is not None:
                values, ids, exact = top_p
                if exact.any():
                    top_p_rows = top_p_only.nonzero().squeeze(1)[exact]
                    tokens[top_p_rows] = self._sample_candidates(
                        values[exact], ids[exact]
                    )
                    done[top_p_rows] = True

        if not done.any():
            return None
        if not done.all():
            rest = ~done
            tokens[rest] = super().forward_native(
                logits[rest], {}, k[rest], None if p is None else p[rest]
            )[0]
        return tokens

    def _top_p_candidates(
        self,
        logits: torch.Tensor,
        p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Filter unseeded top-p rows (without top-k) from their largest logits.

        Parameters
        ----------
        logits : torch.Tensor
            Host logits after temperature, float32 ``[B, V]``. Not modified.
        p : torch.Tensor
            Per-row ``top_p``, float32 ``[B]``.

        Returns
        -------
        tuple of torch.Tensor or None
            ``(values, ids, exact)`` where ``values`` and ``ids`` have shape
            ``[B, C]`` with ``C = min(V, _TOP_P_CANDIDATES)`` in ascending
            logit order after vLLM's ``top_p`` mask (removed tokens hold
            ``-inf``), and ``exact`` is a bool mask ``[B]`` marking rows whose
            top-p set lies inside the candidates outside the float32 boundary
            tolerance around ``1 - p``. ``None`` when the batch cannot use
            top-p candidates.

        Notes
        -----
        Full-vocabulary ``softmax`` gathered at the ``C`` largest candidate ids
        avoids sorting the vocabulary and avoids ``logsumexp`` precision loss
        when logits have large magnitudes. Reversing the ``C`` largest
        candidates into ascending order and starting their cumulative sum from
        ``tail_prob = clamp_min(1 - sum(probs_desc), 0)`` reproduces vLLM's
        ascending ``probs_sum <= 1 - p`` test. To cover sequential float32
        ``cumsum`` drift over the ``V - C`` outside probabilities in vLLM's
        ``apply_top_k_top_p_pytorch``, each row uses
        ``boundary_tol = _TOP_P_BOUNDARY_TOL + 0.5 * (V - C) * eps * tail_prob``.
        A row is marked ``exact`` only when all candidate probabilities are
        finite, ``0 <= p < 1``, the outside tail plus the smallest candidate
        stay below ``1 - p - boundary_tol`` (or all outside logits are
        ``-inf``), and no finite non-maximum candidate lies within
        ``boundary_tol`` of ``1 - p``. When the top-p cut falls inside a group
        of equal logits, both paths keep the same number of tied tokens with
        the same logits and probabilities, though which tied ids stay depends
        on sort tie order.
        """
        if (
            logits.device.type != "cpu"
            or logits.dtype != torch.float32
            or logits.shape[0] == 0
            or logits.shape[1] < _TOP_P_MIN_VOCAB
            or self.logprobs_mode in PROCESSED_LOGPROBS_MODES
        ):
            return None
        vocab = logits.shape[1]
        count = min(_TOP_P_CANDIDATES, vocab)
        if count == vocab:
            return None

        p_f32 = p.float()
        p_valid = (p_f32 >= 0.0) & (p_f32 < 1.0)
        if not p_valid.any():
            return None

        values_desc, ids_desc = logits.topk(count, dim=-1)
        probs_desc = logits.softmax(dim=-1).gather(1, ids_desc)
        tail_prob = (1.0 - probs_desc.sum(dim=-1)).clamp_min(0.0)

        values_asc = values_desc.flip(dims=(-1,))
        ids_asc = ids_desc.flip(dims=(-1,))
        probs_asc = probs_desc.flip(dims=(-1,))
        probs_sum = tail_prob.unsqueeze(1) + probs_asc.cumsum(dim=-1)

        threshold = (1.0 - p_f32).unsqueeze(1)
        # Bound sequential float32 cumsum rounding over the vocab - count
        # outside probabilities in vLLM's apply_top_k_top_p_pytorch.
        boundary_tol = (
            _TOP_P_BOUNDARY_TOL
            + 0.5 * (vocab - count) * torch.finfo(torch.float32).eps * tail_prob
        ).unsqueeze(1)
        finite = torch.isfinite(probs_desc).all(dim=-1)
        outside_neg_inf = values_desc[:, -1] == float("-inf")
        tail_dropped = outside_neg_inf | (
            probs_sum[:, 0] <= threshold[:, 0] - boundary_tol[:, 0]
        )
        ambiguous = (
            torch.isfinite(values_asc[:, :-1])
            & ((probs_sum[:, :-1] - threshold).abs() <= boundary_tol)
        ).any(dim=-1)
        exact = finite & p_valid & tail_dropped & ~ambiguous

        top_p_mask = probs_sum <= threshold
        top_p_mask[:, -1] = False
        values_asc = values_asc.masked_fill(top_p_mask, float("-inf"))
        return values_asc, ids_asc, exact

    def _top_k_candidates(
        self,
        logits: torch.Tensor,
        k: torch.Tensor | None,
        p: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Filter each row's largest logits instead of the whole vocabulary.

        Parameters
        ----------
        logits : torch.Tensor
            Host logits after temperature, float32 ``[B, V]``. Not modified.
        k : torch.Tensor or None
            Per-row ``top_k``, integer ``[B]`` in ``[1, V]``, or ``None``
            without top-k.
        p : torch.Tensor or None
            Per-row ``top_p``, float32 ``[B]``, or ``None`` without top-p.

        Returns
        -------
        tuple of torch.Tensor or None
            ``(values, ids)``, both ``[B, C]`` with ``C = max(k) + 64 < V``:
            each row's ``C`` largest logits after vLLM's ``apply_top_k_top_p``
            (removed tokens hold ``-inf``), and their token ids. ``None`` when
            the batch must sort the vocabulary: no ``k``, a ``k`` above 1024,
            ``max(k) + 64 >= V`` (candidates cover the whole vocabulary), a
            ``processed_*`` ``logprobs_mode`` (its scores cover the whole
            vocabulary), or a row whose last candidate still reaches its k-th
            largest logit.

        Notes
        -----
        vLLM's top-k keeps every logit at or above the row's k-th largest
        value. When the last candidate is below that value, so is every logit
        outside the candidates, and vLLM's full-vocabulary path removes them
        all. Top-p and softmax over the candidates then keep as many tokens,
        with the same logits and probabilities, up to float32 rounding of the
        normalization. When the top-p cut falls inside a group of equal
        logits, which members of the group stay follows the order
        ``torch.sort`` gives equal values, which vLLM leaves unspecified: the
        candidates can keep other members of the group than the
        full-vocabulary path does. A tie at the k-th value that reaches the
        last candidate may continue past it, so such a batch returns ``None``.
        """
        if (
            k is None
            or logits.device.type != "cpu"
            or logits.shape[0] == 0
            or self.logprobs_mode in PROCESSED_LOGPROBS_MODES
        ):
            return None
        top_k = int(k.max())
        if top_k > _TOP_K_CANDIDATE_MAX_K:
            return None
        vocab = logits.shape[1]
        count = top_k + _TOP_K_CANDIDATE_MARGIN
        if count >= vocab:
            return None
        values, ids = logits.topk(count, dim=-1)
        kth = values.gather(1, k.long().sub(1).unsqueeze(1)).squeeze(1)
        if bool((values[:, -1] >= kth).any()):
            return None
        return apply_top_k_top_p(values, k, p), ids

    def _sample_seeded(self, logits, generators, k, p):
        batch, vocab = logits.shape
        if self._sampling_pool is None:
            available = (
                len(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity")
                else (os.cpu_count() or 1)
            )
            self._sampling_pool = ThreadPoolExecutor(
                max_workers=min(32, available), thread_name_prefix="tt-sampling"
            )

        prepared = []
        for row in range(batch):
            generator = generators[row]
            state = generator.get_state()
            entry = self._noise_cache.pop(generator, None)
            if entry is not None:
                self._cached_bytes -= entry.size_bytes
            if (
                entry is None
                or entry.vocab != vocab
                or not torch.equal(entry.state, state)
            ):
                if entry is not None:
                    entry.future.cancel()
                entry = self._prepare_noise(state, vocab)
            prepared.append(entry)

        # Resolve generation before submitting sampling tasks to the same pool;
        # a worker must never wait on work queued behind other waiting workers.
        noise_and_states = [entry.future.result() for entry in prepared]

        def sample_row(row):
            values = apply_top_k_top_p(
                logits[row : row + 1],
                k[row : row + 1] if k is not None else None,
                p[row : row + 1] if p is not None else None,
            )
            scores = None
            if self.logprobs_mode == "processed_logits":
                scores = values
            elif self.logprobs_mode == "processed_logprobs":
                scores = values.log_softmax(dim=-1, dtype=torch.float32)
            probs = values.softmax(dim=-1, dtype=torch.float32)
            noise, next_state = noise_and_states[row]
            generators[row].set_state(next_state)
            token = sample_with_exponential_noise(probs, noise.unsqueeze(0))
            return token, scores

        # Each Torch operation may also use intra-op threads. Group rows into
        # a few tasks rather than dispatching one competing Torch job per row.
        if batch == 1:
            results = [sample_row(0)]
        else:
            available = (
                len(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity")
                else (os.cpu_count() or 1)
            )
            workers = max(1, min(4, available // torch.get_num_threads(), batch))
            chunk_size = (batch + workers - 1) // workers

            def sample_chunk(start):
                return [
                    sample_row(row)
                    for row in range(start, min(start + chunk_size, batch))
                ]

            results = [
                result
                for chunk in self._sampling_pool.map(
                    sample_chunk, range(0, batch, chunk_size)
                )
                for result in chunk
            ]

        # This work can overlap the next TT forward pass. The cache is bounded
        # by noise bytes, including pending futures; evicted clones are harmless.
        noise_bytes = vocab * (8 if self.use_fp64_gumbel else 4)
        prefetch_count = min(batch, self._max_prefetch_bytes // noise_bytes)
        for row in range(batch - prefetch_count, batch):
            generator = generators[row]
            entry = self._prepare_noise(noise_and_states[row][1], vocab)
            self._noise_cache[generator] = entry
            self._cached_bytes += entry.size_bytes
            while self._cached_bytes > self._max_prefetch_bytes:
                _, old = self._noise_cache.popitem(last=False)
                self._cached_bytes -= old.size_bytes
                old.future.cancel()

        tokens = torch.cat([result[0] for result in results])
        scores = (
            torch.cat([result[1] for result in results])
            if results[0][1] is not None
            else None
        )
        return tokens, scores


class _MixedLogprobRows(dict):
    """``SamplingMetadata.logprob_token_ids`` for a batch that also has top-N
    rows. Carries the batch top-N width into
    ``TTHostSampler.gather_specific_token_logprobs``."""

    def __init__(self, logprob_token_ids: dict[int, list[int]], num_logprobs: int):
        super().__init__(logprob_token_ids)
        self.num_logprobs = num_logprobs


def _pad_columns(t: torch.Tensor, width: int, value) -> torch.Tensor:
    return torch.nn.functional.pad(t, (0, width - t.shape[1]), value=value)


class TTHostSampler(Sampler):
    def forward(self, logits, sampling_metadata):
        # Sampler returns the named-token result for every row when any row
        # names ids, so a top-N row gets its sampled token plus padding.
        # Clearing max_num_logprobs makes Sampler return the
        # gather_specific_token_logprobs result as is, which here holds the
        # right columns for each row.
        num_logprobs = sampling_metadata.max_num_logprobs
        if sampling_metadata.logprob_token_ids and num_logprobs is not None:
            sampling_metadata = replace(
                sampling_metadata,
                max_num_logprobs=None,
                logprob_token_ids=_MixedLogprobRows(
                    sampling_metadata.logprob_token_ids, num_logprobs
                ),
            )
        return super().forward(logits, sampling_metadata)

    def gather_specific_token_logprobs(self, logprobs, logprob_token_ids, sampled):
        named = super().gather_specific_token_logprobs(
            logprobs, logprob_token_ids, sampled
        )
        if not isinstance(logprob_token_ids, _MixedLogprobRows):
            return named
        top = self.gather_logprobs(
            logprobs, logprob_token_ids.num_logprobs, token_ids=sampled
        )
        # Both results hold the sampled token in column 0 and its rank. The
        # output processor keeps num_logprobs + 1 columns of each request, so
        # the padding (token 0, -inf) of the wider layout never reaches it.
        width = max(top.logprob_token_ids.shape[1], named.logprob_token_ids.shape[1])
        token_ids = _pad_columns(top.logprob_token_ids, width, 0)
        values = _pad_columns(top.logprobs, width, float("-inf"))
        rows = torch.tensor(sorted(logprob_token_ids), device=logprobs.device)
        token_ids[rows] = _pad_columns(named.logprob_token_ids, width, 0)[rows]
        values[rows] = _pad_columns(named.logprobs, width, float("-inf"))[rows]
        return LogprobsTensors(token_ids, values, top.selected_token_ranks)

    @staticmethod
    def apply_temperature(logits, temp, all_random):
        # CPU metadata needs no synchronization. Avoid touching the entire
        # vocabulary when division would leave every value unchanged.
        if (
            all_random
            and logits.device.type == "cpu"
            and temp.device.type == "cpu"
            and torch.all(temp == 1.0).item()
        ):
            return logits
        return Sampler.apply_temperature(logits, temp, all_random)


def create_host_sampler():
    sampler = TTHostSampler()
    sampler.topk_topp_sampler = TTTopKTopPSampler(
        sampler.logprobs_mode, sampler.use_fp64_gumbel
    )
    return sampler
