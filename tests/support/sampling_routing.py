# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""A runner fake for ``TTModelRunner.check_perform_device_sampling``.

The fake carries the attributes that method reads to choose between device and
host sampling, over a four-row batch whose rows sample with temperature 1.0 and
top-k 5, which the device sampler supports.
"""

from types import SimpleNamespace

from vllm_tt_plugin.input_batch import TTLaneInputBatch


def routing_runner(policy: str, *, cap: int | None = 32) -> SimpleNamespace:
    """A four-device runner that samples on device whenever it can.

    Parameters
    ----------
    policy : str
        The ``seeded_sampling_policy``.
    cap : int | None
        The model's ``max_device_top_k`` declaration. None permits every k.
    """
    batch = TTLaneInputBatch(
        num_lanes=2, per_lane=2, max_model_len=16, vocab_size=64, block_sizes=[16]
    )
    batch.req_id_to_index.update(target=0, companion=3)
    batch.sampling.temperature[:] = 1.0
    batch.sampling.top_k[:] = 5
    capabilities = {"supports_sample_on_device": True}
    if cap is not None:
        capabilities["max_device_top_k"] = cap
    return SimpleNamespace(
        sample_on_device_mode="all",
        seeded_sampling_policy=policy,
        num_devices=4,
        tt_data_parallel_size=1,
        model=SimpleNamespace(model_capabilities=capabilities),
        input_batch=batch,
    )
