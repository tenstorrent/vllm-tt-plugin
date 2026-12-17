# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The TT diffusion worker opens vLLM's process groups on the host."""

import pytest

pytest.importorskip("vllm_omni")

import vllm.config  # noqa: E402,F401  # finish vLLM init before the plugin package
from vllm.platforms import current_platform  # noqa: E402

from vllm_tt_plugin.omni.diffusion_worker import (  # noqa: E402
    TTDiffusionWorker,
    host_process_group_device,
)
from vllm_tt_plugin.omni.platform import TTOmniPlatform  # noqa: E402


def test_diffusion_stages_run_the_tt_diffusion_worker():
    """vLLM-Omni builds a diffusion stage's worker from the platform's class."""
    cls = TTOmniPlatform.get_diffusion_worker_cls()

    assert cls == f"{TTDiffusionWorker.__module__}.{TTDiffusionWorker.__qualname__}"


def test_the_device_name_is_the_host_only_inside_the_context():
    """vLLM names an out-of-tree platform's process-group device after
    ``device_name``; torch knows no ``tt`` device, so the groups get the host."""
    assert current_platform.device_name == "tt"

    with host_process_group_device():
        assert current_platform.device_name == "cpu"

    assert current_platform.device_name == "tt"


def test_the_device_name_is_restored_when_initialization_fails():
    """A failed worker initialization leaves the platform as it found it."""
    with pytest.raises(RuntimeError), host_process_group_device():
        raise RuntimeError("init failed")

    assert current_platform.device_name == "tt"


def test_vllms_world_group_opens_on_the_host(tmp_path):
    """A one-rank world group, as vLLM-Omni's diffusion worker opens it."""
    from vllm.distributed import parallel_state

    with host_process_group_device():
        parallel_state.init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path / 'store'}",
            local_rank=0,
            backend=TTOmniPlatform.dist_backend,
        )
    try:
        assert parallel_state.get_world_group().device.type == "cpu"
    finally:
        parallel_state.destroy_distributed_environment()
