# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Route bounded device samplers without changing requested distributions."""

from types import SimpleNamespace

import pytest

from tests.support.sampling_routing import routing_runner
from vllm_tt_plugin.model_runner import TTModelRunner


@pytest.mark.parametrize("cap", [None, 0, 1, 32])
@pytest.mark.parametrize("top_k", [-1, 0, 1, 20, 32, 33, 64])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_top_k_routes_only_active_sampling_rows(
    cap: int | None, top_k: int, temperature: float
) -> None:
    """Only live stochastic rows are subject to max_device_top_k."""
    runner = routing_runner("auto", cap=cap)
    sampling = runner.input_batch.sampling
    # Slot gaps and stale rows must not force an otherwise supported batch
    # onto the host. Lane scheduling can leave active rows noncontiguous.
    sampling.top_k[:] = 1000
    sampling.temperature[:] = 1.0
    sampling.top_k[[0, 3]] = top_k
    sampling.temperature[[0, 3]] = temperature
    expected = cap is None or temperature == 0 or 1 <= top_k <= cap
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is expected


@pytest.mark.parametrize(
    "model, expected",
    [
        (SimpleNamespace(), False),
        (SimpleNamespace(model_capabilities=None), False),
        (SimpleNamespace(model_capabilities={}), False),
        (SimpleNamespace(model_capabilities={"max_device_top_k": 32}), False),
        (
            SimpleNamespace(model_capabilities={"supports_sample_on_device": False}),
            False,
        ),
        (SimpleNamespace(model_capabilities={"supports_sample_on_device": True}), True),
    ],
)
def test_loaded_model_requires_device_sampling_support(
    model: SimpleNamespace, expected: bool
) -> None:
    """The loaded adapter must opt into device sampling, just like its class."""
    runner = routing_runner("auto")
    runner.sample_on_device_mode = "decode_only"
    runner.model = model
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is expected
    assert not TTModelRunner.check_perform_device_sampling(runner, False, False)
