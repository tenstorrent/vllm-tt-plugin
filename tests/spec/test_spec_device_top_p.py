# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Top-p rows with top-k off on device verifies (``supports_spec_device_top_p``).

The engine-level behavior (such a row's steps are device-sampled verifies that
never chain and never have a prefill behind them) is covered by
``tests/test_mamba_spec_async.py``; these cases pin the declaration check and
the row test on their own.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_tt_plugin.model_input import spec_verify_holds_top_p_rows
from vllm_tt_plugin.model_runner import TTModelRunner
from vllm_tt_plugin.spec_admission import validate_spec_device_top_p
from vllm_tt_plugin.spec_decode import (
    ACCEPT_MODE_ARGMAX_IDS,
    ACCEPT_MODE_FUSED_SAMPLE,
    ACCEPT_MODE_LOGITS,
)

VOCAB = 100


@pytest.mark.parametrize(
    "capabilities, match",
    [
        pytest.param({"supports_spec_device_top_p": 1}, "is a bool", id="not-bool"),
        pytest.param(
            {"supports_spec_device_top_p": True}, "spec_ids_are_sampled", id="no-draws"
        ),
    ],
)
def test_a_declaration_the_plugin_cannot_honor_raises(capabilities, match):
    with pytest.raises(ValueError, match=match):
        validate_spec_device_top_p(capabilities, "M")


def test_a_declaration_with_device_draws_is_accepted():
    validate_spec_device_top_p(
        {"supports_spec_device_top_p": True, "spec_ids_are_sampled": True}, "M"
    )
    validate_spec_device_top_p({}, "M")


def _verify(temperature, top_k, top_p, mode=ACCEPT_MODE_ARGMAX_IDS, device=True):
    return SimpleNamespace(
        spec_mode=mode,
        perform_device_sampling=device,
        tt_sampling_params=SimpleNamespace(
            temperature=torch.tensor(temperature),
            top_k=torch.tensor(top_k),
            top_p=torch.tensor(top_p),
        ),
        row_req_ids=[f"r{i}" for i in range(len(temperature))],
        live_rows=None,
    )


@pytest.mark.parametrize(
    "temperature, top_k, top_p, holds",
    [
        pytest.param([0.8, 0.0], [VOCAB, 1], [0.9, 1.0], True, id="top-k-off-top-p"),
        pytest.param([0.8], [VOCAB], [1.0], False, id="top-p-one"),
        pytest.param([0.8], [20], [0.9], False, id="top-k-on"),
        pytest.param([0.0], [VOCAB], [0.9], False, id="greedy"),
    ],
)
def test_a_verify_holds_a_top_p_row_with_top_k_off(temperature, top_k, top_p, holds):
    assert (
        spec_verify_holds_top_p_rows(_verify(temperature, top_k, top_p), VOCAB) is holds
    )


def test_only_a_device_sampled_argmax_ids_verify_draws_such_rows():
    row = ([0.8], [VOCAB], [0.9])
    assert not spec_verify_holds_top_p_rows(_verify(*row, device=False), VOCAB)
    assert not spec_verify_holds_top_p_rows(
        _verify(*row, mode=ACCEPT_MODE_LOGITS), VOCAB
    )


def _sampling_runner(accept_modes: tuple[str, ...]) -> SimpleNamespace:
    """A one-row decode runner on a model declaring ``supports_spec_device_top_p``
    with ``max_device_top_k`` 32, whose row samples with top-k off and
    ``top_p`` 0.9 (``check_perform_device_sampling`` reads only these
    fields)."""
    runner = SimpleNamespace(
        sample_on_device_mode="decode_only",
        seeded_sampling_policy="auto",
        num_devices=1,
        tt_data_parallel_size=1,
        vocab_size=VOCAB,
        _spec_accept_modes=accept_modes,
        model=SimpleNamespace(
            model_capabilities={
                "supports_spec_device_top_p": True,
                "spec_ids_are_sampled": True,
                "max_device_top_k": 32,
            }
        ),
        model_config=SimpleNamespace(logits_processors=[]),
        input_batch=SimpleNamespace(
            no_penalties=True,
            no_allowed_token_ids=True,
            max_num_logprobs_for_rows=lambda rows: None,
            sampling=SimpleNamespace(
                temperature=torch.tensor([0.8]),
                top_k=torch.tensor([VOCAB]),
                top_p=torch.tensor([0.9]),
                seed=torch.tensor([-1]),
                bad_words_token_ids={},
                logprob_token_ids={},
                has_active_logitsprocs=lambda **_: False,
            ),
        ),
    )
    runner.check_perform_device_sampling = (
        TTModelRunner.check_perform_device_sampling.__get__(runner)
    )
    return runner


@pytest.mark.parametrize(
    "accept_modes, device",
    [
        pytest.param(
            (ACCEPT_MODE_ARGMAX_IDS, ACCEPT_MODE_LOGITS), True, id="argmax_ids"
        ),
        pytest.param(
            (ACCEPT_MODE_FUSED_SAMPLE, ACCEPT_MODE_ARGMAX_IDS, ACCEPT_MODE_LOGITS),
            False,
            id="fused_sample",
        ),
    ],
)
def test_only_an_argmax_ids_launch_keeps_a_top_p_row_on_the_device(
    accept_modes: tuple[str, ...], device: bool
) -> None:
    """A verify keeps a top-p row with top-k off on the device only on a launch
    whose plan offers no ``fused_sample``: such a plan asks for ``fused_sample``
    in place of ``argmax_ids``, and a ``fused_sample`` verify carries no top-p
    certificate. A step that cannot be a verify never keeps the row."""
    decide = _sampling_runner(accept_modes).check_perform_device_sampling
    assert decide(True, False, sampling_rows=[0], spec_verify=True) is device
    assert decide(True, False, sampling_rows=[0]) is False
