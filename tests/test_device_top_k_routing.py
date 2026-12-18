# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Route bounded device samplers without changing requested distributions."""

from types import SimpleNamespace

import pytest

from vllm_tt_plugin.input_batch import SamplingInputBatch
from vllm_tt_plugin.model_runner import TTModelRunner


@pytest.mark.parametrize("cap", [None, 32])
@pytest.mark.parametrize("top_k", [-1, 0, 1, 20, 32, 33, 64])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_top_k_routes_only_active_sampling_rows(cap, top_k, temperature):
    sampling = SamplingInputBatch(4)
    # Slot gaps and stale rows must not force an otherwise supported batch
    # onto the host. Lane scheduling can leave active rows noncontiguous.
    sampling.top_k[:] = 1000
    sampling.temperature[:] = 1.0
    sampling.top_k[[0, 3]] = top_k
    sampling.temperature[[0, 3]] = temperature
    runner = SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=4,
        tt_data_parallel_size=1,
        model=SimpleNamespace(
            model_capabilities={} if cap is None else {"max_device_top_k": cap}
        ),
        model_config=SimpleNamespace(logits_processors=[]),
        input_batch=SimpleNamespace(
            sampling=sampling,
            req_id_to_index={"first": 0, "last": 3},
            no_penalties=True,
            no_allowed_token_ids=True,
            max_num_logprobs=None,
        ),
    )
    expected = cap is None or temperature == 0 or 1 <= top_k <= cap
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is expected


@pytest.mark.parametrize("supports_device_sampler", [True, False])
def test_loaded_model_without_device_sampler_uses_host(supports_device_sampler):
    runner = SimpleNamespace(
        sample_on_device_mode="decode_only",
        seeded_sampling_policy="auto",
        model=SimpleNamespace(
            model_capabilities={"supports_sample_on_device": supports_device_sampler}
        ),
        num_devices=2,
        tt_data_parallel_size=1,
        model_config=SimpleNamespace(logits_processors=[]),
        input_batch=SimpleNamespace(
            sampling=SamplingInputBatch(1),
            req_id_to_index={"request": 0},
            no_penalties=True,
            no_allowed_token_ids=True,
            max_num_logprobs=None,
        ),
    )

    assert (
        TTModelRunner.check_perform_device_sampling(runner, True, False)
        is supports_device_sampler
    )


@pytest.mark.parametrize("unset_support", [False, True])
@pytest.mark.parametrize("top_k", [-1, 0, 32, 64, 65, 1000])
@pytest.mark.parametrize("is_decode", [False, True])
def test_opt_in_unset_device_sampling(unset_support, top_k, is_decode):
    # supports_device_top_k_unset: unset top-k (normalized to vocab_size) samples on
    # device; explicit values above max_device_top_k keep the host route.
    sampling = SamplingInputBatch(1)
    sampling.top_k[0] = top_k
    sampling.temperature[0] = 0.6
    runner = SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=4,
        tt_data_parallel_size=1,
        vocab_size=1000,
        model=SimpleNamespace(
            model_capabilities={
                "max_device_top_k": 64,
                "supports_device_top_k_unset": unset_support,
            }
        ),
        model_config=SimpleNamespace(logits_processors=[]),
        input_batch=SimpleNamespace(
            sampling=sampling,
            req_id_to_index={"a": 0},
            no_penalties=True,
            no_allowed_token_ids=True,
            max_num_logprobs=None,
        ),
    )
    expected = 1 <= top_k <= 64 or (unset_support and (top_k <= 0 or top_k == 1000))
    assert (
        TTModelRunner.check_perform_device_sampling(runner, is_decode, False)
        is expected
    )


def test_unset_top_k_capability_rejects_non_boolean():
    sampling = SamplingInputBatch(1)
    sampling.top_k[0] = 1000
    sampling.temperature[0] = 0.6
    runner = SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        num_devices=4,
        tt_data_parallel_size=1,
        vocab_size=1000,
        model=SimpleNamespace(
            model_capabilities={"max_device_top_k": 64, "supports_device_top_k_unset": 1}
        ),
        model_config=SimpleNamespace(logits_processors=[]),
        input_batch=SimpleNamespace(
            sampling=sampling,
            req_id_to_index={"a": 0},
            no_penalties=True,
            no_allowed_token_ids=True,
            max_num_logprobs=None,
        ),
    )
    with pytest.raises(ValueError, match="supports_device_top_k_unset"):
        TTModelRunner.check_perform_device_sampling(runner, True, False)
