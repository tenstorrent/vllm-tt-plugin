# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A runner fake for ``TTModelRunner.check_perform_device_sampling``.

The fake carries the attributes that method reads to choose between device and
host sampling, over a four-row batch whose rows sample with temperature 1.0 and
top-k 5, which the device sampler supports.
"""

from functools import partial
from types import SimpleNamespace

from vllm_tt_plugin.input_batch import InputBatch, SamplingInputBatch


def routing_runner(policy: str, *, cap: int | None = 32) -> SimpleNamespace:
    """A four-device runner that samples on device whenever it can.

    Parameters
    ----------
    policy : str
        The ``seeded_sampling_policy``.
    cap : int | None
        The model's ``max_device_top_k`` declaration; None declares no
        capabilities.
    """
    sampling = SamplingInputBatch(4)
    sampling.temperature[:] = 1.0
    sampling.top_k[:] = 5
    input_batch = SimpleNamespace(
        sampling=sampling,
        req_id_to_index={"target": 0, "companion": 3},
        no_penalties=True,
        no_allowed_token_ids=True,
        max_num_logprobs=None,
    )
    # The real row-scoped maximum, read from the fake's sampling rows.
    input_batch.max_num_logprobs_for_rows = partial(
        InputBatch.max_num_logprobs_for_rows, input_batch
    )
    return SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy=policy,
        num_devices=4,
        tt_data_parallel_size=1,
        model=SimpleNamespace(
            model_capabilities={} if cap is None else {"max_device_top_k": cap}
        ),
        input_batch=input_batch,
    )
