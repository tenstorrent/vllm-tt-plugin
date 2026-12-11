# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Route unbounded rows to a model's exact full-vocabulary device sampler."""

from functools import partial
from types import SimpleNamespace

import pytest

from vllm_tt_plugin.input_batch import InputBatch, SamplingInputBatch
from vllm_tt_plugin.model_runner import TTModelRunner

VOCAB = 1000


def runner(*, full_vocab: bool, logprobs: dict[int, int] | None = None):
    """Four sampled rows with OpenAI defaults (temperature 1, top_p 1, no
    top_k: normalized to the vocabulary size) on a model capped at top-k 32.
    ``logprobs`` maps a row to the logprobs its request asks for."""
    sampling = SamplingInputBatch(4)
    sampling.temperature[:] = 1.0
    sampling.top_k[:] = VOCAB
    for row, n in (logprobs or {}).items():
        sampling.num_logprobs[row] = n
    capabilities = {"max_device_top_k": 32}
    if full_vocab:
        capabilities["supports_device_full_vocab_sampling"] = True
    input_batch = SimpleNamespace(
        sampling=sampling,
        req_id_to_index={"a": 0, "b": 1, "c": 2, "d": 3},
        no_penalties=True,
        no_allowed_token_ids=True,
        max_num_logprobs=max(logprobs.values()) if logprobs else None,
    )
    input_batch.max_num_logprobs_for_rows = partial(
        InputBatch.max_num_logprobs_for_rows, input_batch
    )
    return SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=4,
        tt_data_parallel_size=1,
        vocab_size=VOCAB,
        model=SimpleNamespace(model_capabilities=capabilities),
        input_batch=input_batch,
    )


def route(r, **kwargs) -> bool:
    return TTModelRunner.check_perform_device_sampling(r, True, False, **kwargs)


@pytest.mark.parametrize("full_vocab", [False, True])
def test_unbounded_rows_need_the_capability(full_vocab):
    assert route(runner(full_vocab=full_vocab)) is full_vocab


def test_greedy_rows_ride_along():
    r = runner(full_vocab=True)
    r.input_batch.sampling.temperature[1] = 0.0
    r.input_batch.sampling.top_k[2] = 1
    r.input_batch.sampling.top_p[2] = 0.0
    # top_p 0 is argmax too (tt-metal full_vocab.classify_row), also unbounded
    r.input_batch.sampling.top_p[3] = 0.0
    assert route(r)


@pytest.mark.parametrize("row_top_k, row_top_p", [(20, 1.0), (64, 1.0), (VOCAB, 0.9)])
def test_a_filtered_row_keeps_the_batch_on_host(row_top_k, row_top_p):
    # The device would sample the whole batch from its top-32 candidates.
    r = runner(full_vocab=True)
    r.input_batch.sampling.top_k[3] = row_top_k
    r.input_batch.sampling.top_p[3] = row_top_p
    assert not route(r)


@pytest.mark.parametrize(
    "temperature, on_device",
    [(2.0**-64, True), (2.0**64, True), (2.0**-65, False), (2.0**65, False)],
)
def test_temperature_outside_the_exact_range_goes_to_host(temperature, on_device):
    # tt-metal full_vocab.classify_row takes temperatures from 2^-64 to 2^64
    r = runner(full_vocab=True)
    r.input_batch.sampling.temperature[2] = temperature
    assert route(r) is on_device


def test_request_seed_keeps_the_batch_on_host():
    r = runner(full_vocab=True)
    r.input_batch.sampling.seed[2] = 1234
    assert not route(r)


def test_logprobs_keep_the_batch_on_host():
    assert not route(runner(full_vocab=True, logprobs={1: 0}))


def test_logprobs_count_only_for_the_submitted_rows():
    # A lane prefill submits rows 0-2 while request d (row 3) stays resident
    # and asks for its sampled token's logprob: the prefill stays on device.
    r = runner(full_vocab=True, logprobs={3: 0})
    assert not route(r)  # steady decode samples every resident row
    assert TTModelRunner.check_perform_device_sampling(
        r, False, False, sampling_rows=[0, 1, 2]
    )
    # A submitted row that asks for logprobs keeps the prefill on the host.
    r = runner(full_vocab=True, logprobs={1: 0})
    assert not TTModelRunner.check_perform_device_sampling(
        r, False, False, sampling_rows=[0, 1, 2]
    )


def test_bounded_batches_are_unchanged():
    r = runner(full_vocab=True)
    r.input_batch.sampling.top_k[:] = 20
    assert route(r)
