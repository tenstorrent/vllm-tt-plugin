# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Check that the loaded model's bound decides admission even for mixed batches."""

import pytest

from tests.support.sampling_routing import routing_runner
from vllm_tt_plugin.model_runner import TTModelRunner


@pytest.mark.parametrize("top_k,top_p", [(1, 1.0), (20, 1.0), (64, 0.9), (0, 1.0)])
@pytest.mark.parametrize("seed", [None, 42])
@pytest.mark.parametrize("bound", [32, None])
def test_unbounded_request_with_companion(
    top_k: int, top_p: float, seed: int | None, bound: int | None
) -> None:
    """An unrestricted request needs an unbounded sampler for every companion."""
    runner = routing_runner("auto", cap=bound)
    sampling = runner.input_batch.sampling
    sampling.top_k[0] = 64  # The test vocabulary size after normalization.
    sampling.top_p[0] = 1.0
    sampling.top_k[3] = top_k
    sampling.top_p[3] = top_p
    if seed is not None:
        sampling.seed[0] = seed
    assert TTModelRunner.check_perform_device_sampling(runner, True, False) is (
        bound is None
    )


def test_retired_full_vocab_declaration_cannot_override_bound() -> None:
    """A legacy adapter keeps its declared limit for unfiltered draws."""
    runner = routing_runner("auto", cap=32)
    runner.model.model_capabilities["supports_device_full_vocab_sampling"] = True
    runner.input_batch.sampling.top_k[:] = 64
    runner.input_batch.sampling.top_p[:] = 1.0
    assert not TTModelRunner.check_perform_device_sampling(runner, True, False)


@pytest.mark.parametrize("score_slot", [0, 3])
def test_logprobs_count_only_for_the_submitted_rows(score_slot: int) -> None:
    """Only submitted rows need a sampled-token score on this four-chip mesh."""
    runner = routing_runner("auto", cap=None)
    sampling = runner.input_batch.sampling
    sampling.top_k[:] = 64
    sampling.num_logprobs[score_slot] = 0
    assert not TTModelRunner.check_perform_device_sampling(runner, True, False)
    assert TTModelRunner.check_perform_device_sampling(
        runner, False, False, sampling_rows=[0]
    ) is (score_slot == 3)
