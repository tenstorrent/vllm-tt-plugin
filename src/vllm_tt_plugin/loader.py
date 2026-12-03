# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
"""Construct TT adapters through their factories and attach converted embedding poolers.

``TTModelLoader.load_model`` retains TT weight and mesh ownership. Embedding
conversion supplies an upstream LAST pooler without using the upstream model
constructor; native pooling adapters retain their own factory and pooler.
"""

__all__ = ("TTModelLoader",)

from torch import nn
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.layers.pooler.seqwise.poolers import pooler_for_embed
from vllm.model_executor.model_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import get_model_architecture

from vllm_tt_plugin.config import (
    get_tt_config,
    get_tt_data_parallel_size,
    get_tt_max_batch_size,
)
from vllm_tt_plugin.exceptions import VTTNotImplementedError, VTTValueError
from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)


class TTModelLoader(BaseModelLoader):
    """Load TT models using their model-owned initialization and weight loading."""

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
    ) -> nn.Module:
        """Construct the TT model and, for embedding conversion, its LAST pooler.

        Parameters
        ----------
        vllm_config
            Worker configuration containing the borrowed device mesh, batch
            capacity, and TT options. The caller activates this configuration
            with ``set_current_vllm_config`` when constructing poolers.
        model_config
            Checkpoint and pooling configuration for the adapter being loaded.

        Notes
        -----
        The returned model borrows the worker's mesh and owns its weights.
        Converted models keep their original class and gain an instance-owned
        pooler. Their prefill must implement ``return_hidden_states=True``;
        the pooling runner validates its ``[1, hidden_size]`` output.

        Raises
        ------
        VTTValueError
            An embedding conversion requests pooling other than LAST.
        """
        device_config = vllm_config.device_config
        convert_embedding = False
        if model_config.convert_type == "embed":
            # TT factories need the original class, including for native poolers.
            model_class, _ = model_config.registry.resolve_model_cls(
                model_config.hf_config.architectures, model_config=model_config
            )
            convert_embedding = not getattr(model_class, "is_pooling_model", False)
            if convert_embedding:
                pooler_config = model_config.pooler_config
                pooling_type = (
                    pooler_config.get_seq_pooling_type()
                    if pooler_config is not None
                    else None
                )
                if pooling_type != "LAST":
                    raise VTTValueError(
                        "TT embedding conversion requires seq_pooling_type='LAST'; "
                        f"got {pooling_type!r}"
                    )
        else:
            model_class, _ = get_model_architecture(model_config)

        optimizations = get_tt_config(vllm_config).get("optimizations")
        tt_data_parallel = get_tt_data_parallel_size(vllm_config)
        max_batch_size = get_tt_max_batch_size(vllm_config)
        model = model_class.initialize_vllm_model(
            model_config.hf_config,
            device_config.device,
            max_batch_size,
            max_seq_len=model_config.max_model_len,
            tt_data_parallel=tt_data_parallel,
            optimizations=optimizations,
        )

        if convert_embedding:
            model.pooler = pooler_for_embed(model_config.pooler_config)

        return model

    def download_model(self, model_config: ModelConfig) -> None:
        """Reject standalone downloads; TT factories prepare model weights."""
        raise VTTNotImplementedError(
            "Standalone weight downloads are unsupported; use initialize_vllm_model"
        )

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        """Reject standalone weight loading; TT factories prepare model weights."""
        raise VTTNotImplementedError(
            "Standalone weight loading is unsupported; use initialize_vllm_model"
        )
