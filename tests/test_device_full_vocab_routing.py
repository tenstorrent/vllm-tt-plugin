# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Route unbounded rows to a model's exact full-vocabulary device sampler."""

from types import SimpleNamespace

import pytest

from vllm_tt_plugin.input_batch import SamplingInputBatch
from vllm_tt_plugin.model_runner import TTModelRunner

VOCAB = 1000


def runner(*, full_vocab: bool, max_num_logprobs=None) -> SimpleNamespace:
    """Four sampled rows with OpenAI defaults (temperature 1, top_p 1, no
    top_k: normalized to the vocabulary size) on a model capped at top-k 32."""
    sampling = SamplingInputBatch(4)
    sampling.temperature[:] = 1.0
    sampling.top_k[:] = VOCAB
    capabilities = {"max_device_top_k": 32}
    if full_vocab:
        capabilities["supports_device_full_vocab_sampling"] = True
    return SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=4,
        tt_data_parallel_size=1,
        vocab_size=VOCAB,
        model=SimpleNamespace(model_capabilities=capabilities),
        input_batch=SimpleNamespace(
            sampling=sampling,
            req_id_to_index={"a": 0, "b": 1, "c": 2, "d": 3},
            no_penalties=True,
            no_allowed_token_ids=True,
            max_num_logprobs=max_num_logprobs,
        ),
    )


def route(r) -> bool:
    return TTModelRunner.check_perform_device_sampling(r, True, False)


@pytest.mark.parametrize("full_vocab", [False, True])
def test_unbounded_rows_need_the_capability(full_vocab):
    assert route(runner(full_vocab=full_vocab)) is full_vocab


def test_greedy_rows_ride_along():
    r = runner(full_vocab=True)
    r.input_batch.sampling.temperature[1] = 0.0
    r.input_batch.sampling.top_k[2] = 1
    r.input_batch.sampling.top_p[2] = 0.0
    assert route(r)


@pytest.mark.parametrize("row_top_k, row_top_p", [(20, 1.0), (64, 1.0), (VOCAB, 0.9)])
def test_a_filtered_row_keeps_the_batch_on_host(row_top_k, row_top_p):
    # The device would sample the whole batch from its top-32 candidates.
    r = runner(full_vocab=True)
    r.input_batch.sampling.top_k[3] = row_top_k
    r.input_batch.sampling.top_p[3] = row_top_p
    assert not route(r)


def test_request_seed_keeps_the_batch_on_host():
    r = runner(full_vocab=True)
    r.input_batch.sampling.seed[2] = 1234
    assert not route(r)


def test_logprobs_keep_the_batch_on_host():
    assert not route(runner(full_vocab=True, max_num_logprobs=0))


def test_bounded_batches_are_unchanged():
    r = runner(full_vocab=True)
    r.input_batch.sampling.top_k[:] = 20
    assert route(r)
