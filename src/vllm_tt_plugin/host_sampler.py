# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Native CPU sampling for the host sampler that ``create_host_sampler`` builds.

``TTTopKTopPSampler`` keeps vLLM's top-k/top-p results with less host work:
an unseeded batch whose rows all have a small ``top_k`` samples from each
row's largest logits instead of sorting the vocabulary, and seeded rows use
bounded, speculative noise prepared on worker threads.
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
# The largest top_k sampled from candidates; a batch with a larger top_k
# sorts the vocabulary.
_TOP_K_CANDIDATE_MAX_K = 1024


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

        A batch without seeded rows samples from top-k candidates when
        ``_top_k_candidates`` accepts it, drawing its noise from the global
        torch generator as vLLM does for unseeded rows. A batch whose rows
        all carry distinct CPU generators samples through
        ``_sample_seeded``. Every other batch takes vLLM's
        ``TopKTopPSampler.forward_native``.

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
            candidates = self._top_k_candidates(logits, k, p)
            if candidates is not None:
                values, ids = candidates
                probs = values.softmax(dim=-1, dtype=torch.float32)
                picked = random_sample(probs, {}, self.use_fp64_gumbel)
                return ids.gather(1, picked.unsqueeze(1)).squeeze(1), None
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
