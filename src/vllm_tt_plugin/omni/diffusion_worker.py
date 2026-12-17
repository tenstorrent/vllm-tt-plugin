# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The worker for a TT vLLM-Omni diffusion stage.

vLLM-Omni's ``DiffusionWorker`` runs unchanged except for one step: its
``init_device`` opens vLLM's process groups, which plain TT serving never does.
vLLM gives an out-of-tree platform's groups the torch device
``"<device_name>:<index>"``, and torch knows no ``tt`` device, so the TT worker
opens them while the platform names the host. The groups run on gloo, and TT's
torch tensors stay on the host; the model's pipeline opens the TT device itself.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

_HOST_DEVICE_NAME = "cpu"


@contextmanager
def host_process_group_device() -> Iterator[None]:
    """Have vLLM's current platform name the host device inside the block.

    Notes
    -----
    Sets ``device_name`` on vLLM's ``current_platform`` instance, shadowing the
    class's ``"tt"``, and removes it on exit, also when the block raises. Only
    vLLM's process-group setup should run inside.
    """
    from vllm.platforms import current_platform

    current_platform.device_name = _HOST_DEVICE_NAME
    try:
        yield
    finally:
        del current_platform.device_name


class TTDiffusionWorker(DiffusionWorker):
    """vLLM-Omni's diffusion worker with its process groups on the host."""

    def init_device(self) -> None:
        """Initialize as ``DiffusionWorker`` does, process groups on the host."""
        with host_process_group_device():
            super().init_device()
