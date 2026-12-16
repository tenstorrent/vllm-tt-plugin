# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The TT platform as vLLM-Omni sees it.

vLLM-Omni resolves its own platform beside vLLM's ``current_platform``, which stays
``TTPlatform``. Omni asks this one which worker runs each stage and which environment
variable confines a stage process to its devices; ``TTPlatform`` already answers the
second with ``TT_VISIBLE_DEVICES``.
"""

import glob

import torch
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

from vllm_tt_plugin.platform import TTPlatform

TT_OMNI_AR_WORKER_CLS = "vllm_tt_plugin.omni.worker.TTOmniARWorker"
TT_OMNI_GENERATION_WORKER_CLS = "vllm_tt_plugin.omni.worker.TTOmniGenerationWorker"
TT_DIFFUSION_WORKER_CLS = "vllm_tt_plugin.omni.diffusion_worker.TTDiffusionWorker"


class TTOmniPlatform(OmniPlatform, TTPlatform):
    _omni_enum = OmniPlatformEnum.OOT
    # vLLM-Omni's diffusion worker opens a torch process group; TT's torch
    # tensors live on the host, so it is the CPU backend.
    dist_backend = "gloo"

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        return TT_OMNI_AR_WORKER_CLS

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        return TT_OMNI_GENERATION_WORKER_CLS

    @classmethod
    def get_diffusion_worker_cls(cls) -> str:
        return TT_DIFFUSION_WORKER_CLS

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/deploy"

    @classmethod
    def get_device_count(cls) -> int:
        """Devices this host exposes, counted from the driver's device nodes.

        Opening a cluster here would fix the process's visible set before any stage
        binds its own.
        """
        return len(glob.glob("/dev/tenstorrent/[0-9]*"))

    # Torch device queries. vLLM's platform forwards a name it lacks to
    # `torch.<device_type>` and returns None when torch has none, and vLLM-Omni calls
    # these three. Torch here runs on the host (`get_torch_device`), so it sees no
    # accelerator; the TT devices are `get_device_count`'s.
    @classmethod
    def device_count(cls) -> int:
        return 0

    @classmethod
    def is_available(cls) -> bool:
        return False

    @classmethod
    def empty_cache(cls) -> None:
        """Nothing torch-side to free; ttnn owns device memory."""

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        # Torch tensors in the TT path live on the host; ttnn owns the device.
        return torch.device("cpu")

    # Torch's device-memory statistics, which vLLM-Omni's diffusion runner keeps
    # per request. ttnn allocates TT device memory; torch holds none of it.
    @classmethod
    def reset_peak_memory_stats(cls, device=None) -> None:
        """Nothing to reset: torch holds no TT device memory."""

    @classmethod
    def max_memory_reserved(cls, device=None) -> int:
        """Peak torch-reserved TT device memory: none."""
        return 0

    @classmethod
    def max_memory_allocated(cls, device=None) -> int:
        """Peak torch-allocated TT device memory: none."""
        return 0

    @classmethod
    def current_device(cls) -> int:
        """The stage's device index: ``TT_VISIBLE_DEVICES`` shows it its card as 0."""
        return 0

    @classmethod
    def set_device(cls, device) -> None:
        """Make ``device`` current; a torch device is the host and needs nothing.

        vLLM-Omni's diffusion worker sets the torch device
        :meth:`get_torch_device` reports. A ttnn device still goes to
        ``TTPlatform.set_device``.
        """
        if isinstance(device, torch.device):
            return
        super().set_device(device)

    @classmethod
    def synchronize(cls) -> None:
        """Nothing torch-side to wait for; ttnn synchronizes its own work."""

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return False

    @classmethod
    def supports_talker_mtp_graph_capture(cls) -> bool:
        return False
